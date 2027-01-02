import {
  DEFAULT_SCORING_WEIGHTS,
  type FramingType,
  type HockeyAction,
  type HockeyPoseArchetype,
  type JerseyColor,
  type MatchedPlayer,
  type PhotoRecord,
  type PortfolioConfig,
  type RankedGameOutput,
  type RosterCoverageSummary,
  type RosterPlayer,
  type ScoringWeights,
  type SiglipMomentScores,
} from "../types";
import {
  effectiveExposureScore,
  measuredPlayerSharpness,
  isPhotoBlurry,
} from "./photoAnalysis";
import { resolveCaptureTime } from "./captureTime";
import {
  getTargetTeamRoster,
  isConfirmedMatch,
  normalizeJerseyNumber,
  resolvePhotoPlayers,
  teamsFuzzyMatch,
} from "./roster";
import { isMainPlayerOpponentByJersey, matchPhotoPlayers } from "./teamJersey";
import {
  evaluatePanoramicAction,
  hasTargetTeamPanoramicAnchor,
  isActivePanoramicPhoto,
} from "./panoramicDetection";
import { adjustedScore } from "../learning/ranking";
import { evaluateOffBalance } from "./offBalance";
import {
  computeGroupRankingBonus,
  fuseGroupSemanticsAndTeam,
  withAppliedGroupRankingBonus,
} from "./groupInteraction";
import { evaluateHockeyVisionEvidence } from "./hockeyVisionScoring";
import { assessPrimaryOcclusion } from "./primaryOcclusion";
import { analyzeScoreboardBacktracking } from "./scoreboardBacktrack";

const HIGH_INTENSITY_ACTIONS = new Set<HockeyAction>([
  "goal",
  "goalie_save",
  "shooting",
  "checking",
  "battle",
  "celebration",
]);

const ACTIVE_PLAY_ACTIONS = new Set<HockeyAction>([
  "skating",
  "stickhandling",
  "passing",
  "faceoff",
]);

const TIMELINE_BUCKET_COUNT = 12;

/** Selection only. Large enough to put opponents behind our own team in most cases. */
const OPPONENT_JERSEY_PENALTY = 12;

const HIGH_DRAMA_POSE_ARCHETYPES = new Set<HockeyPoseArchetype>([
  "flying",
  "celebration",
  "goalie_save",
  "collision",
  "falling",
  "shooting_reach",
]);

/**
 * Editorial target shares across a balanced ~200-photo hockey game album.
 * Used as a soft diversity guide in Pass 3 so rare dramatic moments (flying dives,
 * falls, collisions, goalie saves, celebrations, shots) are showcased alongside
 * dynamic skating strides and portraits rather than crowded out by upright glides.
 */
const POSE_TARGET_SHARE: Record<HockeyPoseArchetype, number> = {
  flying: 0.04,
  celebration: 0.05,
  falling: 0.07,
  goalie_save: 0.1,
  collision: 0.16,
  shooting_reach: 0.18,
  skating_stride: 0.24,
  portrait_upper: 0.12,
  gliding_upright: 0.04,
  unknown: 0,
};

export interface PhotoSubScores {
  sharpnessSubScore: number;
  faceEyeSubScore: number;
  movementSubScore: number;
  framingSubScore: number;
  editorialSubScore: number;
  finalScore: number;
  isBlurry: boolean;
  groupRankingBonus: number;
  /** Puck and goalie evidence from Hockey-Vision detections (0..5). */
  hockeyVisionBonus: number;
}

function clamp100(value: number): number {
  if (!Number.isFinite(value)) {
    return 0;
  }
  return Math.max(0, Math.min(100, value));
}

function round2(value: number): number {
  return Math.round(value * 100) / 100;
}

/**
 * Computes normalized 0..100 sub-scores and composite finalScore for a single photo.
 * Photos that fail the player focus gate
 * are capped strictly into 0..24.9 while crisp frames score >= 25.0, guaranteeing
 * blurry photos always rank below crisp photos in deterministic order.
 */
/**
 * Collapses SigLIP's hockey-specific moment contrast axes into a single
 * non-additive peak-moment score (0..100). Using `Math.max` ensures an active
 * shot, goalie save, net-front battle, or goal celebration each earn full credit
 * without letting multiple moderate cues stack linearly on routine play.
 */
export function computePeakMomentScore(moments: SiglipMomentScores): number {
  const shotMoment = clamp100(moments.effortScore * 1.25);
  const goalieMoment = clamp100(moments.goalieSaveScore);
  const netFrontMoment = clamp100(
    0.65 * moments.netActionScore + 0.35 * Math.max(shotMoment, goalieMoment),
  );
  const reactionMoment = clamp100(moments.reactionScore);
  return round2(Math.max(shotMoment, goalieMoment, netFrontMoment, reactionMoment));
}

function hasGenuinePoseMoments(photo: PhotoRecord): boolean {
  const l2 = photo.layer2;
  return (
    l2 != null &&
    l2.playerCount > 0 &&
    !l2.fallbackReason &&
    Array.isArray(l2.primaryKeypoints) &&
    l2.primaryKeypoints.length > 0 &&
    l2.poseScores != null
  );
}

function computePoseMomentCue(photo: PhotoRecord): number {
  const scores = photo.layer2?.poseScores;
  if (!scores) return 0;
  return Math.max(
    scores.shootingReach,
    scores.goalieSave,
    scores.celebration,
    scores.flying,
    scores.collision,
  );
}

function confirmedTargetIdentityKey(photo: PhotoRecord): string {
  const jerseys = new Set<string>();
  for (const player of photo.matchedPlayers) {
    if (player.isTargetTeam && isConfirmedMatch(photo, player)) {
      jerseys.add(normalizeJerseyNumber(player.jerseyNumber));
    }
  }
  return [...jerseys].sort().join(",");
}

const PASS3_BURST_MOMENT_SCORE_BAND = 3.0;
const PASS3_BURST_MOMENT_MIN_GAIN = 6.0;

export function computePhotoScores(
  photo: PhotoRecord,
  weights: ScoringWeights,
  portfolioConfig: PortfolioConfig,
): PhotoSubScores {
  const { layer1, layer2, layer3 } = photo;

  // Keep the blur gate, softness penalty and sharpness sort independent of the sliders.
  const measured = measuredPlayerSharpness(photo);
  const playerSharpness = clamp100(measured ?? 0);
  let rawSharpness = playerSharpness;
  if (measured !== null && layer2?.playerFocusQuality === "back_focused") {
    const backFocusGate = Math.max(50, portfolioConfig.minSharpnessGate + 6);
    if (playerSharpness < backFocusGate) {
      rawSharpness = Math.min(
        Math.max(0, playerSharpness - 14),
        Math.max(0, portfolioConfig.minSharpnessGate - 2),
      );
    } else {
      // Sharp player in a deep-DOF arena frame: penalize ranking without tripping blur gate.
      rawSharpness = Math.max(
        portfolioConfig.minSharpnessGate,
        playerSharpness - 10,
      );
    }
  }
  const sharpnessSubScore = round2(clamp100(rawSharpness));

  // 2. Face & Eye visibility sub-score (0..100)
  let faceBase = 0;
  const hasL2Face = layer2 !== null;
  const hasSiglipPortrait =
    layer3 !== null && layer3.siglipPortraitScore !== null;

  if (hasL2Face && hasSiglipPortrait) {
    faceBase =
      0.62 * clamp100(layer2.faceEyeScore) +
      0.38 * clamp100(layer3.siglipPortraitScore!);
  } else if (hasL2Face) {
    faceBase = clamp100(layer2.faceEyeScore);
  } else if (hasSiglipPortrait) {
    faceBase = clamp100(layer3.siglipPortraitScore!);
  }

  if (layer2?.eyesVisible && layer2.faceOrientation === "frontal") {
    faceBase += 4;
  }
  if (layer3?.vlmFaceEyesVisible === true) {
    faceBase += 12;
    if (layer2?.eyesVisible) {
      faceBase = Math.max(faceBase, 68);
    }
  } else if (layer3?.vlmFaceEyesVisible === false) {
    faceBase -= 8;
  }
  const faceEyeSubScore = round2(clamp100(faceBase));

  // 3. Movement / Action sub-score (0..100)
  let moveWeightedSum = 0;
  let moveWeightTotal = 0;
  if (layer2 !== null) {
    const poseSignal =
      layer2.poseAestheticScore !== undefined
        ? 0.65 * clamp100(layer2.poseMovementScore) +
          0.35 * clamp100(layer2.poseAestheticScore)
        : clamp100(layer2.poseMovementScore);
    moveWeightedSum += 0.45 * poseSignal;
    moveWeightTotal += 0.45;
  }
  if (layer1 !== null) {
    const l1Motion = clamp100(layer1.opticalMotionScore);
    const l1Effective =
      layer2 === null && layer3 === null ? l1Motion * 0.65 : l1Motion;
    moveWeightedSum += 0.35 * l1Effective;
    moveWeightTotal += 0.35;
  }
  if (layer3 !== null && layer3.siglipActionScore !== null) {
    let siglipMoveSignal = clamp100(layer3.siglipActionScore);
    if (layer3.siglipMoments && !layer3.siglipFallbackReason) {
      const peakMoment = computePeakMomentScore(layer3.siglipMoments);
      siglipMoveSignal = Math.max(siglipMoveSignal, peakMoment * 0.92);
    }
    moveWeightedSum += 0.35 * siglipMoveSignal;
    moveWeightTotal += 0.35;
  }

  let moveBase =
    moveWeightTotal > 0 ? moveWeightedSum / moveWeightTotal : 0;
  let moveActionBoost = 0;
  if (layer3?.actions?.length) {
    if (layer3.actions.some((a) => HIGH_INTENSITY_ACTIONS.has(a))) {
      moveActionBoost = 6;
      moveBase += 6;
    } else if (layer3.actions.some((a) => ACTIVE_PLAY_ACTIONS.has(a))) {
      moveActionBoost = 3;
      moveBase += 3;
    }
  }
  const movementSubScore = round2(clamp100(moveBase));

  // 4. Framing / Cinematographic angle sub-score (0..100)
  let frameBase = 0;
  const hasL2Frame = layer2 !== null;
  const hasSiglipFrame =
    layer3 !== null && layer3.siglipFramingScore !== null;

  if (hasL2Frame && hasSiglipFrame) {
    frameBase =
      0.6 * clamp100(layer2.framingScore) +
      0.4 * clamp100(layer3.siglipFramingScore!);
  } else if (hasL2Frame) {
    frameBase = clamp100(layer2.framingScore);
  } else if (hasSiglipFrame) {
    frameBase = clamp100(layer3.siglipFramingScore!);
  }

  if (layer2) {
    switch (layer2.framingType) {
      case "whole_body":
      case "portrait_closeup":
        frameBase += 3;
        if (frameBase >= 50) {
          frameBase = Math.max(frameBase, 72);
        }
        break;
      case "three_quarter":
        break;
      case "distant_wide":
        // Active panoramic shooter+goalie compositions are intentionally wide
        if (!isActivePanoramicPhoto(photo)) {
          frameBase -= 10;
        }
        break;
      case "awkward_crop":
        frameBase -= 18;
        break;
      case "no_subject":
        frameBase -= 25;
        break;
    }
  }
  let portraitActionBoost = 0;
  // A main player sliced by the frame edge, head hidden or buried behind another player.
  const occlusion = assessPrimaryOcclusion(layer2);
  frameBase -= 30 * occlusion.severity;
  if (
    layer3?.actions?.includes("portrait") &&
    layer3.siglipPortraitScore !== null &&
    layer3.siglipPortraitScore >= 70
  ) {
    portraitActionBoost = 5;
    frameBase += 5;
  }
  const framingSubScore = round2(clamp100(frameBase));

  // 5. Editorial / Coolness / Exposure sub-score (0..100)
  let editBase = 0;
  const exposure = effectiveExposureScore(photo);
  const hasVlmCool = layer3 !== null && layer3.vlmCoolnessScore !== null;

  if (exposure !== null && hasVlmCool) {
    // Preserve the action score in good light, taper its influence as detail is lost.
    editBase =
      0.35 * clamp100(exposure) +
      0.65 * clamp100(layer3.vlmCoolnessScore!) * Math.min(1, exposure / 75);
  } else if (hasVlmCool) {
    editBase = clamp100(layer3.vlmCoolnessScore!);
  } else if (exposure !== null) {
    editBase = clamp100(exposure) * 0.85;
  }
  const editorialSubScore = round2(clamp100(editBase));

  // Normalize user scoring weights
  const wPlayerSharp = Math.max(0, weights.playerSharpness);
  const wFace = Math.max(0, weights.faceEyes);
  const wMove = Math.max(0, weights.movement);
  const wFrame = Math.max(0, weights.framing);
  const wEdit = Math.max(0, weights.editorial);
  const wSum = wPlayerSharp + wFace + wMove + wFrame + wEdit;

  const effWeights =
    wSum > 0
      ? {
          playerSharpness: wPlayerSharp / wSum,
          faceEyes: wFace / wSum,
          movement: wMove / wSum,
          framing: wFrame / wSum,
          editorial: wEdit / wSum,
        }
      : {
          playerSharpness: DEFAULT_SCORING_WEIGHTS.playerSharpness / 100,
          faceEyes: DEFAULT_SCORING_WEIGHTS.faceEyes / 100,
          movement: DEFAULT_SCORING_WEIGHTS.movement / 100,
          framing: DEFAULT_SCORING_WEIGHTS.framing / 100,
          editorial: DEFAULT_SCORING_WEIGHTS.editorial / 100,
        };

  // Shot-type-aware quality balance (only shifts between active faceEyes & movement
  // dimensions so custom single-slider weights remain exact):
  // - Face portraits emphasize face/eye sharpness and expression over skating stride.
  // - Full-body poses emphasize whole-body focus and dynamic action over frontal eyes.
  const shotWeights = { ...effWeights };
  if (layer2 && shotWeights.faceEyes > 0 && shotWeights.movement > 0) {
    if (layer2.framingType === "portrait_closeup") {
      const toFace = shotWeights.movement * 0.45;
      const toFocus = shotWeights.playerSharpness > 0 ? shotWeights.movement * 0.1 : 0;
      shotWeights.movement -= toFace + toFocus;
      shotWeights.faceEyes += toFace;
      shotWeights.playerSharpness += toFocus;
    } else if (
      layer2.framingType === "whole_body" ||
      (layer2.framingType === "three_quarter" && !layer2.eyesVisible)
    ) {
      const toMove = shotWeights.faceEyes * 0.25;
      shotWeights.faceEyes -= toMove;
      shotWeights.movement += toMove;
    }
  }

  const rawComposite = clamp100(
    shotWeights.playerSharpness * sharpnessSubScore +
      shotWeights.faceEyes * faceEyeSubScore +
      shotWeights.movement * movementSubScore +
      shotWeights.framing * framingSubScore +
      shotWeights.editorial * editorialSubScore,
  );

  const isBlurry =
    layer1 === null ||
    isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) ||
    (measured !== null && sharpnessSubScore < portfolioConfig.minSharpnessGate);

  // Soft / borderline-blurry players lose perceived quality sharply vs tack-sharp players
  const softnessStart = Math.max(68, portfolioConfig.minSharpnessGate + 16);
  const softnessGap =
    measured !== null && !isBlurry && sharpnessSubScore < softnessStart
      ? Math.min(
          1,
          (softnessStart - sharpnessSubScore) /
            Math.max(1, softnessStart - portfolioConfig.minSharpnessGate),
        )
      : 0;
  const softnessPenalty =
    softnessGap > 0 ? Math.pow(softnessGap, 1.5) * 18 : 0;
  // A passing spectator spoils framing, not player focus. Ramp from
  // zero at 15% coverage to 18 points at 40% without changing the gate.
  const obstruction = layer1?.foregroundObstructionRatio ?? 0;
  const obstructionPenalty = 18 * Math.min(1, Math.max(0, (obstruction - 0.15) / 0.25));
  const occlusionPenalty = 18 * occlusion.severity;
  const adjustedComposite = clamp100(
    rawComposite - softnessPenalty - obstructionPenalty - occlusionPenalty,
  );

  // Empty rink / dasher-board ad / QR-code shots detected with zero players by Layer 2
  // should never outrank real player photos (unless manually picked or player-tagged).
  const hasManualTargetOverride =
    photo.operatorDecision === "pick" ||
    Boolean(photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim());
  const isEmptyNoSubject = hasNoPlayerSubject(photo) && !hasManualTargetOverride;

  // Photos dominated by an opponent player (or flagged by the operator as wrong team)
  // should rank low unless the operator overrode them or a confirmed target roster
  // player is identified in the frame.
  const hasConfirmedTargetRosterPlayer = photo.matchedPlayers.some(
    (mp) => mp.isTargetTeam && Boolean(mp.jerseyNumber) && isConfirmedMatch(photo, mp),
  );
  const isConfirmedOpponentOnly =
    photo.matchedPlayers.length > 0 &&
    !photo.matchedPlayers.some((mp) => mp.isTargetTeam) &&
    !hasTargetTeamPanoramicAnchor(photo);
  const isOpponentDominant =
    !hasManualTargetOverride &&
    (Boolean(photo.operatorWrongTeam) ||
      (isMainPlayerOpponentByJersey(photo) && !hasConfirmedTargetRosterPlayer) ||
      (Boolean(photo.teamJersey) && isConfirmedOpponentOnly));

  // Bounded multi-subject group interaction bonus (0..6.0) with anti-double-counting & 8 guardrails
  const alreadyCreditedBoost =
    shotWeights.movement * moveActionBoost + shotWeights.framing * portraitActionBoost;
  const rankable = !isBlurry && !isEmptyNoSubject && !isOpponentDominant;
  const hockeyVision = rankable ? evaluateHockeyVisionEvidence(photo) : null;
  const hockeyVisionBonus = hockeyVision ? hockeyVision.puckBonus + hockeyVision.goalieBonus : 0;
  const groupRankingBonus =
    rankable
      ? computeGroupRankingBonus(
          photo,
          layer2?.groupInteraction,
          portfolioConfig.minSharpnessGate,
          alreadyCreditedBoost,
        )
      : 0;

  let finalScore: number;
  if (isBlurry) {
    const blurryOrderMetric = clamp100(
      0.75 * sharpnessSubScore + 0.25 * rawComposite,
    );
    finalScore = Math.min(24.9, round2((blurryOrderMetric / 100) * 24.9));
  } else if (isEmptyNoSubject) {
    finalScore = Math.min(24.5, round2((adjustedComposite / 100) * 24.5));
  } else if (isOpponentDominant) {
    // Keep opponent-dominant sharp shots above blurry/empty frames (25.0..44.9)
    // while ranking them well below sharp target-team photos.
    finalScore = round2(25 + (adjustedComposite / 100) * 19.9);
  } else if (adjustedComposite < 35) {
    // Strictly map crisp low-feature frames into 25.0..35.0 so they always outrank blurry (<= 24.9)
    finalScore = round2(clamp100(25 + (adjustedComposite / 35) * 10 + groupRankingBonus + hockeyVisionBonus));
  } else {
    finalScore = round2(clamp100(adjustedComposite + groupRankingBonus + hockeyVisionBonus));
  }

  return {
    sharpnessSubScore,
    faceEyeSubScore,
    movementSubScore,
    framingSubScore,
    editorialSubScore,
    finalScore,
    isBlurry,
    groupRankingBonus,
    hockeyVisionBonus,
  };
}

function hasNoPlayerSubject(photo: PhotoRecord): boolean {
  const { layer2 } = photo;
  return layer2 !== null && (
    layer2.playerCount === 0 ||
    layer2.framingType === "no_subject" ||
    evaluateHockeyVisionEvidence(photo).officialOnly
  );
}

export function syncMatchedPlayers(
  photo: PhotoRecord,
  roster: RosterPlayer[],
  targetTeamName: string,
): MatchedPlayer[] {
  const hasManual = Boolean(photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim());
  if (!roster.length) {
    const saved = photo.matchedPlayers.filter(
      (player) => player.source !== "manual" && (player.jerseyNumber || player.playerName),
    );
    if (saved.length) {
      // A team or color change can hide a saved label without replacing its name or affiliation.
      const opponent = isMainPlayerOpponentByJersey(photo);
      const matches = saved.map((player) => ({
        ...player,
        isTargetTeam: teamsFuzzyMatch(player.team, targetTeamName) && !(player.isPrimary && opponent),
      }));
      if (!hasManual) return matches;
      const [manual] = resolvePhotoPlayers(
        [], roster, targetTeamName, photo.manualJerseyNumber, photo.manualPlayerName,
      );
      return [{ ...manual, source: "manual" }, ...matches];
    }
  }

  const existingSourceByKey = new Map<string, MatchedPlayer["source"]>();
  for (const mp of photo.matchedPlayers) {
    if (mp.source && mp.source !== "manual") {
      const normNum = normalizeJerseyNumber(mp.jerseyNumber);
      existingSourceByKey.set(`${mp.isTargetTeam ? "T" : "O"}:${normNum}`, mp.source);
    }
  }

  const preserveSource = (matches: MatchedPlayer[]): MatchedPlayer[] => {
    return matches.map((mp, idx) => {
      if (hasManual && idx === 0 && mp.isPrimary) {
        return { ...mp, source: "manual" as const };
      }
      const normNum = normalizeJerseyNumber(mp.jerseyNumber);
      const prev = existingSourceByKey.get(`${mp.isTargetTeam ? "T" : "O"}:${normNum}`);
      return prev ? { ...mp, source: prev } : mp;
    });
  };

  const hasFreshEvidence =
    (photo.layer3?.detectedPlayers.length ?? 0) > 0 ||
    isMainPlayerOpponentByJersey(photo) ||
    photo.manualJerseyNumber ||
    photo.manualPlayerName;
  const resolved = preserveSource(
    hasFreshEvidence
      ? matchPhotoPlayers(photo, roster, targetTeamName)
      : resolvePhotoPlayers(
          // Players without a number came from the jersey setting, which can have changed since.
          photo.matchedPlayers
            .filter((player) => player.source !== "manual" && (player.jerseyNumber || player.playerName))
            .map((player) => ({
              team: player.team,
              jerseyNumber: player.jerseyNumber || null,
              confidence: player.confidence,
              isPrimary: player.isPrimary,
            })),
          roster,
          targetTeamName,
        ),
  );

  // Keep pose-inferred player match when no manual override or confirmed target-team read exists
  const hasTargetMatch = resolved.some(
    (mp) => mp.isTargetTeam && Boolean(normalizeJerseyNumber(mp.jerseyNumber)),
  );
  if (
    !hasManual &&
    !hasTargetMatch &&
    photo.poseInference &&
    !isMainPlayerOpponentByJersey(photo)
  ) {
    const poseResolved = resolvePhotoPlayers(
      [
        {
          team: photo.poseInference.team,
          jerseyNumber: photo.poseInference.jerseyNumber,
          confidence: photo.poseInference.confidence,
          isPrimary: true,
        },
      ],
      roster,
      targetTeamName,
    ).map((mp) => ({
      ...mp,
      playerName: mp.playerName ?? photo.poseInference?.playerName ?? null,
      source: "pose_inference" as const,
    }));
    if (poseResolved.length > 0) {
      return [
        ...poseResolved,
        ...resolved.map((mp) => ({ ...mp, isPrimary: false })),
      ];
    }
  }

  return resolved;
}

/** Changes the team color and rechecks existing player matches against it. */
export function withTeamJersey(
  photo: PhotoRecord,
  jersey: JerseyColor | null,
  roster: RosterPlayer[],
  targetTeamName: string,
): PhotoRecord {
  const next: PhotoRecord = { ...photo, teamJersey: jersey ?? undefined };
  return { ...next, matchedPlayers: syncMatchedPlayers(next, roster, targetTeamName) };
}

function comparePhotosDeterministic(a: PhotoRecord, b: PhotoRecord): number {
  if (b.finalScore !== a.finalScore) {
    return b.finalScore - a.finalScore;
  }
  if (b.sharpnessSubScore !== a.sharpnessSubScore) {
    return b.sharpnessSubScore - a.sharpnessSubScore;
  }
  if (b.faceEyeSubScore !== a.faceEyeSubScore) {
    return b.faceEyeSubScore - a.faceEyeSubScore;
  }
  return a.id.localeCompare(b.id);
}

function matchPhotoToRosterKeys(
  photo: PhotoRecord,
  targetRosterByJersey: Map<string, RosterPlayer>,
  targetRosterByName: Map<string, RosterPlayer>,
): string[] {
  const keys = new Set<string>();
  for (const mp of photo.matchedPlayers) {
    if (!isConfirmedMatch(photo, mp)) {
      continue;
    }
    const normNum = mp.jerseyNumber
      ? normalizeJerseyNumber(mp.jerseyNumber)
      : "";
    if (normNum && targetRosterByJersey.has(normNum)) {
      keys.add(normNum);
      continue;
    }
    if (mp.playerName) {
      const byName = targetRosterByName.get(mp.playerName.toLowerCase());
      if (byName) {
        keys.add(byName.jerseyNumber);
      }
    }
  }
  return [...keys];
}

const REQUIRED_FRAMINGS = ["portrait_closeup", "whole_body"] as const;
export type RequiredFraming = (typeof REQUIRED_FRAMINGS)[number];

export type PlayerMinimums = Pick<
  PortfolioConfig,
  "minPortraitsPerPlayer" | "minBodyPerPlayer"
>;

const minimumFor = (framing: RequiredFraming, minimums: PlayerMinimums): number =>
  Math.max(
    0,
    Math.floor(
      framing === "whole_body" ? minimums.minBodyPerPlayer : minimums.minPortraitsPerPlayer,
    ),
  );

/** The framing describes the main player, not the others in the photo. */
function showsPlayerAs(
  photo: PhotoRecord,
  jerseyNumber: string,
  framing: RequiredFraming,
): boolean {
  return (
    photo.layer2?.framingType === framing &&
    photo.matchedPlayers.some(
      (mp) =>
        isConfirmedMatch(photo, mp) &&
        mp.isPrimary &&
        normalizeJerseyNumber(mp.jerseyNumber) === jerseyNumber,
    )
  );
}

/** How many photos of this kind a player still needs. */
export function missingFramedPhotos(
  photos: readonly PhotoRecord[],
  jerseyNumber: string,
  framing: RequiredFraming,
  minimums: PlayerMinimums,
): number {
  const count = photos.filter((p) => showsPlayerAs(p, jerseyNumber, framing)).length;
  return Math.max(0, minimumFor(framing, minimums) - count);
}

function computeFramingComplementarityBonus(
  candidateFraming: FramingType | null,
  existingFramings: Set<FramingType>,
): number {
  if (!candidateFraming) {
    return 0;
  }
  if (
    existingFramings.has("whole_body") &&
    !existingFramings.has("portrait_closeup")
  ) {
    if (candidateFraming === "portrait_closeup") {
      return 12;
    }
    if (candidateFraming === "three_quarter") {
      return 4;
    }
  }
  if (
    existingFramings.has("portrait_closeup") &&
    !existingFramings.has("whole_body")
  ) {
    if (candidateFraming === "whole_body") {
      return 12;
    }
    if (candidateFraming === "three_quarter") {
      return 4;
    }
  }
  if (
    (candidateFraming === "whole_body" ||
      candidateFraming === "portrait_closeup") &&
    !existingFramings.has(candidateFraming)
  ) {
    return 9;
  }
  if (
    candidateFraming !== "awkward_crop" &&
    candidateFraming !== "no_subject" &&
    !existingFramings.has(candidateFraming)
  ) {
    return 3;
  }
  return 0;
}

function computePoseComplementarityBonus(
  candidatePose: HockeyPoseArchetype | null,
  existingPoses: Set<HockeyPoseArchetype>,
): number {
  if (!candidatePose || candidatePose === "unknown" || existingPoses.size === 0) {
    return 0;
  }
  if (existingPoses.has(candidatePose)) {
    return 0;
  }
  if (
    existingPoses.has("gliding_upright") &&
    candidatePose !== "gliding_upright" &&
    candidatePose !== "portrait_upper"
  ) {
    return 8;
  }
  if (HIGH_DRAMA_POSE_ARCHETYPES.has(candidatePose)) {
    return 7;
  }
  if (candidatePose !== "gliding_upright") {
    return 4.5;
  }
  return 0;
}

function computePortfolioPoseDiversityAdjustment(
  candidatePose: HockeyPoseArchetype | null,
  poseSelectedCounts: Map<HockeyPoseArchetype, number>,
  targetCount: number,
): number {
  if (!candidatePose || candidatePose === "unknown" || targetCount <= 0) {
    return 0;
  }

  const count = poseSelectedCounts.get(candidatePose) ?? 0;
  const share = POSE_TARGET_SHARE[candidatePose] ?? 0;
  const idealCount = Math.max(1, targetCount * share);

  if (candidatePose === "gliding_upright") {
    if (count < idealCount) {
      return 0;
    }
    const excessRatio = (count - idealCount) / Math.max(1, idealCount);
    return -Math.min(5.5, 1.5 + excessRatio * 3.5);
  }

  // Ensure the gallery showcases rare dramatic moments when they occur in the game
  if (count === 0) {
    return HIGH_DRAMA_POSE_ARCHETYPES.has(candidatePose) ? 6.5 : 3.5;
  }

  if (count < idealCount) {
    const scarcity = 1 - count / idealCount;
    const maxBoost = HIGH_DRAMA_POSE_ARCHETYPES.has(candidatePose) ? 3.5 : 2.0;
    return scarcity * maxBoost;
  }

  // Gentle saturation damping so one dominant pose doesn't crowd out other archetypes
  const excessRatio = (count - idealCount) / Math.max(1, idealCount);
  return -Math.min(4.5, excessRatio * 3.5);
}

function assignTimelineBuckets(photos: PhotoRecord[]): Map<string, number> {
  const withTime = photos
    .map((p, idx) => ({
      id: p.id,
      time: resolveCaptureTime(p).timestampMs,
      fileName: p.fileName,
      idx,
    }))
    .sort((a, b) => {
      if (a.time !== null && b.time !== null && a.time !== b.time) {
        return a.time - b.time;
      }
      const nameCmp = a.fileName.localeCompare(b.fileName);
      return nameCmp !== 0 ? nameCmp : a.idx - b.idx;
    });

  const bucketMap = new Map<string, number>();
  const total = Math.max(1, withTime.length);
  for (let i = 0; i < withTime.length; i += 1) {
    const bucket = Math.min(
      TIMELINE_BUCKET_COUNT - 1,
      Math.floor((i / total) * TIMELINE_BUCKET_COUNT),
    );
    bucketMap.set(withTime[i].id, bucket);
  }
  return bucketMap;
}

/**
 * Constrained ~200-Photo Portfolio Optimizer (Pass 0 manual overrides, Pass 1 portrait
 * and whole-body minimums per player, Pass 2 preferred player quota >= 2 with burst & framing diversity, Pass 3
 * burst-deduplicated diminishing-returns & timeline-diverse fill).
 * Assumes photos already have sub-scores, finalScore, and globalRank populated.
 */
export function selectGamePortfolio(
  globallyRankedPhotos: PhotoRecord[],
  roster: RosterPlayer[],
  portfolioConfig: PortfolioConfig,
  targetTeamName: string,
  blurryIds?: ReadonlySet<string>,
): RankedGameOutput {
  const targetCount = Math.max(0, Math.floor(portfolioConfig.targetCount));
  const hardMin = REQUIRED_FRAMINGS.reduce(
    (sum, framing) => sum + minimumFor(framing, portfolioConfig),
    0,
  );
  const preferredMin = Math.max(
    hardMin,
    Math.floor(portfolioConfig.preferredMinPerPlayer),
  );
  const maxPerBurst = Math.max(1, Math.floor(portfolioConfig.maxPerBurst));
  const softMaxPerPlayer = Math.max(
    preferredMin,
    Math.floor(portfolioConfig.softMaxPerPlayer),
  );

  const targetRoster = getTargetTeamRoster(roster, targetTeamName);
  const targetRosterByJersey = new Map<string, RosterPlayer>();
  const targetRosterByName = new Map<string, RosterPlayer>();
  for (const player of targetRoster) {
    const normJersey = normalizeJerseyNumber(player.jerseyNumber);
    targetRosterByJersey.set(normJersey, {
      ...player,
      jerseyNumber: normJersey,
    });
    targetRosterByName.set(player.playerName.toLowerCase(), {
      ...player,
      jerseyNumber: normJersey,
    });
  }

  const workingPhotos: PhotoRecord[] = globallyRankedPhotos.map((p) => ({
    ...p,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  }));

  const isBlurryPhoto = (p: PhotoRecord): boolean => {
    if (blurryIds) {
      return blurryIds.has(p.id);
    }
    return (
      p.layer1 === null ||
      isPhotoBlurry(p, portfolioConfig.minSharpnessGate) ||
      (measuredPlayerSharpness(p) !== null && p.sharpnessSubScore < portfolioConfig.minSharpnessGate)
    );
  };

  const photoPlayerKeys = new Map<string, string[]>();
  const playerEligibleCandidates = new Map<string, PhotoRecord[]>();
  const playerAllNonBlurryCandidates = new Map<string, PhotoRecord[]>();

  for (const player of targetRosterByJersey.values()) {
    playerEligibleCandidates.set(player.jerseyNumber, []);
    playerAllNonBlurryCandidates.set(player.jerseyNumber, []);
  }

  const selectedIds = new Set<string>();
  const burstSelectedCount = new Map<string, number>();
  const poseSelectedCounts = new Map<HockeyPoseArchetype, number>();
  const playerSelectedPhotos = new Map<string, PhotoRecord[]>();
  const playerSelectedBursts = new Map<string, Set<string>>();
  const playerSelectedFramings = new Map<string, Set<FramingType>>();
  const playerSelectedPoses = new Map<string, Set<HockeyPoseArchetype>>();

  for (const key of targetRosterByJersey.keys()) {
    playerSelectedPhotos.set(key, []);
    playerSelectedBursts.set(key, new Set());
    playerSelectedFramings.set(key, new Set());
    playerSelectedPoses.set(key, new Set());
  }

  const timelineBuckets = assignTimelineBuckets(workingPhotos);
  const bucketSelectedCounts = new Array<number>(TIMELINE_BUCKET_COUNT).fill(0);
  const selectedScoreboardEvents = new Map<string, number>();

  const markSelected = (
    photo: PhotoRecord,
    reason: PhotoRecord["selectionReason"],
  ): void => {
    if (selectedIds.has(photo.id)) {
      return;
    }
    selectedIds.add(photo.id);
    photo.selectedForGame = true;
    photo.selectionReason = reason;

    const burstKey = photo.burstId || photo.id;
    burstSelectedCount.set(burstKey, (burstSelectedCount.get(burstKey) ?? 0) + 1);

    if (photo.scoreboardBacktrack) {
      const evId = photo.scoreboardBacktrack.eventId;
      selectedScoreboardEvents.set(evId, (selectedScoreboardEvents.get(evId) ?? 0) + 1);
    }

    const poseArchetype = photo.layer2?.poseArchetype;
    if (poseArchetype && poseArchetype !== "unknown") {
      poseSelectedCounts.set(
        poseArchetype,
        (poseSelectedCounts.get(poseArchetype) ?? 0) + 1,
      );
    }

    const bucket = timelineBuckets.get(photo.id) ?? 0;
    bucketSelectedCounts[bucket] += 1;

    const matchedKeys = photoPlayerKeys.get(photo.id) ?? [];
    for (const key of matchedKeys) {
      playerSelectedPhotos.get(key)?.push(photo);
      playerSelectedBursts.get(key)?.add(burstKey);
      if (photo.layer2?.framingType) {
        playerSelectedFramings.get(key)?.add(photo.layer2.framingType);
      }
      if (poseArchetype && poseArchetype !== "unknown") {
        playerSelectedPoses.get(key)?.add(poseArchetype);
      }
    }
  };

  const autoPool: PhotoRecord[] = [];

  // Pass 0: Honor explicit operator decisions and screen automatic candidates.
  for (const photo of workingPhotos) {
    const keys = matchPhotoToRosterKeys(
      photo,
      targetRosterByJersey,
      targetRosterByName,
    );
    photoPlayerKeys.set(photo.id, keys);

    const blurry = isBlurryPhoto(photo);
    if (!blurry && photo.operatorDecision === "auto" && evaluateOffBalance(photo) === "review") {
      photo.selectionReason = "excluded_review";
      continue;
    }
    // Scoreboard anchors still inform backtracking but are not album candidates.
    if (
      photo.operatorDecision === "auto" &&
      !blurry &&
      (photo.scoreboardAnchor || hasNoPlayerSubject(photo))
    ) {
      continue;
    }
    if (
      !blurry &&
      photo.operatorDecision !== "reject" &&
      (photo.stageStatus !== "burst_duplicate" || photo.operatorDecision === "pick")
    ) {
      for (const k of keys) {
        playerAllNonBlurryCandidates.get(k)?.push(photo);
      }
    }

    if (photo.operatorDecision === "reject") {
      photo.selectedForGame = false;
      photo.selectionReason = photo.operatorBlurry
        ? "excluded_blurry"
        : photo.operatorWrongTeam
          ? "excluded_wrong_team"
          : "excluded_manual";
      continue;
    }

    if (photo.operatorDecision === "pick") {
      markSelected(photo, "manual_pick");
      continue;
    }

    if (blurry) {
      photo.selectedForGame = false;
      photo.selectionReason = "excluded_blurry";
      continue;
    }

    // Distinct already collapsed near-duplicate burst frames; keep them out of auto-selection
    // (explicit operator picks were already handled above).
    if (photo.stageStatus === "burst_duplicate") {
      photo.selectedForGame = false;
      photo.selectionReason = "not_selected";
      continue;
    }
    autoPool.push(photo);
    for (const k of keys) {
      playerEligibleCandidates.get(k)?.push(photo);
    }
  }

  // Order roster players rarest-candidate-count first so scarce defenders/backup goalies
  // get first claim on shared multi-player frames.
  const orderedRosterKeys = [...targetRosterByJersey.keys()].sort((ka, kb) => {
    const ca = playerAllNonBlurryCandidates.get(ka)?.length ?? 0;
    const cb = playerAllNonBlurryCandidates.get(kb)?.length ?? 0;
    if (ca !== cb) {
      return ca - cb;
    }
    const bestA = playerAllNonBlurryCandidates.get(ka)?.[0]?.finalScore ?? -1;
    const bestB = playerAllNonBlurryCandidates.get(kb)?.[0]?.finalScore ?? -1;
    if (bestB !== bestA) {
      return bestB - bestA;
    }
    return ka.localeCompare(kb, undefined, { numeric: true });
  });

  // Pass 1: portrait and whole-body minimums. It works in rounds, so that every player
  // gets a photo before anyone gets a second one.
  const missingOf = (playerKey: string, framing: RequiredFraming): number =>
    missingFramedPhotos(
      playerSelectedPhotos.get(playerKey) ?? [],
      playerKey,
      framing,
      portfolioConfig,
    );
  const nextForMinimum = (playerKey: string): PhotoRecord | undefined => {
    const lacking = REQUIRED_FRAMINGS.filter((framing) => missingOf(playerKey, framing) > 0);
    const available = (playerEligibleCandidates.get(playerKey) ?? []).filter(
      (c) => !selectedIds.has(c.id),
    );
    const matching = available.filter((c) =>
      lacking.some((framing) => showsPlayerAs(c, playerKey, framing)),
    );
    const hasEnough = (playerSelectedPhotos.get(playerKey)?.length ?? 0) >= hardMin;
    // Without the right kind of photo, another photo of the player is better than none.
    const pool = matching.length > 0 || hasEnough ? matching : available;
    const usedBursts = playerSelectedBursts.get(playerKey)!;
    return pool.find((c) => !usedBursts.has(c.burstId || c.id)) ?? pool[0];
  };
  // Favorites and shared frames can already cover players before their turn.
  if (preferredMin > 0) {
    for (const playerKey of orderedRosterKeys) {
      if (selectedIds.size >= targetCount) break;
      if (playerSelectedPhotos.get(playerKey)?.length) continue;
      const photo = hardMin > 0
        ? nextForMinimum(playerKey)
        : playerEligibleCandidates.get(playerKey)?.[0];
      if (photo) markSelected(photo, hardMin > 0 ? "player_quota_1" : "player_quota_2");
    }
  }
  for (let added = true; added; ) {
    added = false;
    for (const playerKey of orderedRosterKeys) {
      if (selectedIds.size >= targetCount) break;
      const photo = nextForMinimum(playerKey);
      if (!photo) continue;
      markSelected(photo, "player_quota_1");
      added = true;
    }
  }

  // Pass 2: Preferred minimum >= preferredMinPerPlayer preferring distinct burst & complementary framing
  if (preferredMin > hardMin) {
    for (const playerKey of orderedRosterKeys) {
      const candidates = playerEligibleCandidates.get(playerKey) ?? [];
      while (
        (playerSelectedPhotos.get(playerKey)?.length ?? 0) < preferredMin &&
        selectedIds.size < targetCount
      ) {
        const remaining = candidates.filter((c) => !selectedIds.has(c.id));
        if (remaining.length === 0) {
          break;
        }

        const usedBursts = playerSelectedBursts.get(playerKey)!;
        const existingFramings = playerSelectedFramings.get(playerKey)!;
        const existingPoses = playerSelectedPoses.get(playerKey)!;

        const distinctBurstPool = remaining.filter(
          (c) => !usedBursts.has(c.burstId || c.id),
        );
        const pool =
          distinctBurstPool.length > 0 ? distinctBurstPool : remaining;

        let bestCandidate = pool[0];
        let bestEffectiveScore = -Infinity;

        for (const cand of pool) {
          const burstKey = cand.burstId || cand.id;
          const globalBurstUses = burstSelectedCount.get(burstKey) ?? 0;
          const framingBonus = computeFramingComplementarityBonus(
            cand.layer2?.framingType ?? null,
            existingFramings,
          );
          const poseBonus = computePoseComplementarityBonus(
            cand.layer2?.poseArchetype ?? null,
            existingPoses,
          );
          const freshGlobalBurstBonus = globalBurstUses === 0 ? 4 : -4 * globalBurstUses;
          const primaryPlayerBonus = cand.matchedPlayers.some(
            (mp) =>
              mp.isTargetTeam &&
              mp.isPrimary &&
              normalizeJerseyNumber(mp.jerseyNumber) === playerKey,
          )
            ? 2.5
            : 0;

          const eff =
            cand.finalScore +
            framingBonus +
            poseBonus +
            freshGlobalBurstBonus +
            primaryPlayerBonus;
          if (eff > bestEffectiveScore) {
            bestEffectiveScore = eff;
            bestCandidate = cand;
          }
        }

        markSelected(bestCandidate, "player_quota_2");
      }
    }
  }

  // Pass 3: Greedy fill up to targetCount with burst cap, per-player diminishing returns, and timeline diversity
  const idealPerBucket = Math.max(1, targetCount / TIMELINE_BUCKET_COUNT);
  const selectedPanoramicFrames: Array<{ captureMs: number; phaseGroup: "shot" | "save" | "other" }> = [];
  const panoPhaseGroup = (cand: PhotoRecord): "shot" | "save" | "other" => {
    const ph = cand.panoramicAction?.phase;
    if (ph === "windup" || ph === "release" || ph === "puck_in_flight" || ph === "approach" || ph === "deflection") return "shot";
    if (ph === "save" || ph === "goalie_reaction" || ph === "goal" || ph === "aftermath") return "save";
    return "other";
  };
  for (const p of workingPhotos) {
    if (selectedIds.has(p.id) && isActivePanoramicPhoto(p)) {
      selectedPanoramicFrames.push({
        captureMs: resolveCaptureTime(p).timestampMs ?? 0,
        phaseGroup: panoPhaseGroup(p),
      });
    }
  }

  const computePass3EffectiveScore = (
    cand: PhotoRecord,
    currentBurstUses: number,
  ): number => {
    const keys = photoPlayerKeys.get(cand.id) ?? [];
    let playerPenalty = 0;

    if (keys.length > 0) {
      // Check least-represented target player in the frame so shared frames with scarce players aren't over-penalized
      let minCount = Infinity;
      for (const k of keys) {
        const cnt = playerSelectedPhotos.get(k)?.length ?? 0;
        if (cnt < minCount) {
          minCount = cnt;
        }
      }
      if (minCount > preferredMin) {
        const extraBeyondPreferred = minCount - preferredMin;
        const extraBeyondSoftMax = Math.max(0, minCount - softMaxPerPlayer);
        playerPenalty =
          extraBeyondPreferred * 3.5 + extraBeyondSoftMax * 6.5;
      }
    } else {
      // Unnumbered photos compete purely on photographic quality (jersey numbers
      // govern minimum player representation, not quality). Only gently deprioritize
      // frames explicitly confirmed to feature opponent-only players.
      const hasAnyTargetTeam =
        cand.matchedPlayers.some((mp) => mp.isTargetTeam) ||
        hasTargetTeamPanoramicAnchor(cand);
      const isConfirmedOpponentOnly =
        cand.matchedPlayers.length > 0 && !hasAnyTargetTeam;
      if (isConfirmedOpponentOnly && targetRosterByJersey.size > 0) {
        // The operator told us which jersey is ours, so an opponent is not a guess.
        playerPenalty = cand.teamJersey ? OPPONENT_JERSEY_PENALTY : 1.5;
      }
    }

    const bucket = timelineBuckets.get(cand.id) ?? 0;
    const bucketCount = bucketSelectedCounts[bucket];
    const timelineAdjustment =
      bucketCount === 0
        ? 2.5
        : -1.5 * Math.max(0, (bucketCount - idealPerBucket) / idealPerBucket);

    const poseDiversityAdjustment = computePortfolioPoseDiversityAdjustment(
      cand.layer2?.poseArchetype ?? null,
      poseSelectedCounts,
      targetCount,
    );

    const relaxedBurstPenalty =
      currentBurstUses >= maxPerBurst ? currentBurstUses * 8 : 0;

    // Unified competition for active panoramic action compositions (`specs/panoramic-action.md` §10):
    // Keep `finalScore` untouched, but allow strong panoramic compositions to compete using
    // `max(finalScore, panoramicScore)` with soft diversity bonus and play-level deduplication.
    let baseCompetitionScore = cand.finalScore;
    let panoramicAdjustment = 0;
    if (isActivePanoramicPhoto(cand) && !(blurryIds?.has(cand.id) ?? false)) {
      const panoScore = cand.panoramicAction?.scoreBreakdown?.panoramicScore ?? 0;
      if (panoScore > baseCompetitionScore) {
        baseCompetitionScore = panoScore;
      }
      const softTargetPano = Math.max(3, Math.min(12, Math.round(targetCount * 0.06)));
      const maxSoftPano = Math.max(softTargetPano + 2, Math.round(targetCount * 0.15));
      if (selectedPanoramicFrames.length < softTargetPano && panoScore >= 70) {
        panoramicAdjustment += 3.5;
      } else if (selectedPanoramicFrames.length >= maxSoftPano) {
        panoramicAdjustment -= 4.0;
      }
      const candMs = resolveCaptureTime(cand).timestampMs ?? 0;
      const candPhase = panoPhaseGroup(cand);
      const samePlayDuplicate = selectedPanoramicFrames.some(
        (prev) =>
          Math.abs(prev.captureMs - candMs) <= 3000 &&
          prev.phaseGroup === candPhase,
      );
      if (samePlayDuplicate) {
        panoramicAdjustment -= 12.0;
      }
    }

    let scoreboardEventAdjustment = 0;
    if (
      cand.scoreboardBacktrack &&
      cand.scoreboardBacktrack.rankingBonus > 0 &&
      !(blurryIds?.has(cand.id) ?? false)
    ) {
      const eventUses = selectedScoreboardEvents.get(cand.scoreboardBacktrack.eventId) ?? 0;
      if (eventUses < 2) {
        scoreboardEventAdjustment = eventUses === 0 ? 4.0 : 2.0;
      }
    }

    return (
      baseCompetitionScore -
      playerPenalty +
      timelineAdjustment +
      poseDiversityAdjustment +
      panoramicAdjustment +
      scoreboardEventAdjustment -
      relaxedBurstPenalty
    );
  };

  let allowedBurstCap = maxPerBurst;
  while (selectedIds.size < targetCount) {
    let bestCand: PhotoRecord | null = null;
    let bestScore = -Infinity;
    let anyUnselectedLeft = false;

    for (const cand of autoPool) {
      if (selectedIds.has(cand.id)) {
        continue;
      }
      anyUnselectedLeft = true;
      const burstKey = cand.burstId || cand.id;
      const uses = burstSelectedCount.get(burstKey) ?? 0;
      if (uses >= allowedBurstCap) {
        continue;
      }

      const eff = computePass3EffectiveScore(cand, uses);
      if (eff > bestScore) {
        bestScore = eff;
        bestCand = cand;
      }
    }

    if (bestCand) {
      let chosen = bestCand;
      if (bestCand.burstId) {
        const burstKey = bestCand.burstId;
        const bestUses = burstSelectedCount.get(burstKey) ?? 0;
        const bestOpponent = isMainPlayerOpponentByJersey(bestCand);
        const bestIdentity = confirmedTargetIdentityKey(bestCand);
        const bestSharp = measuredPlayerSharpness(bestCand) ?? bestCand.sharpnessSubScore;
        const bestMoments =
          bestCand.layer3?.siglipMoments && !bestCand.layer3.siglipFallbackReason
            ? computePeakMomentScore(bestCand.layer3.siglipMoments)
            : null;
        const bestPoseMoment = hasGenuinePoseMoments(bestCand)
          ? computePoseMomentCue(bestCand)
          : null;

        let chosenMomentGain = 0;
        let chosenEff = bestScore;

        for (const alt of autoPool) {
          if (
            alt.id === bestCand.id ||
            selectedIds.has(alt.id) ||
            alt.burstId !== burstKey
          ) {
            continue;
          }
          if (
            isMainPlayerOpponentByJersey(alt) !== bestOpponent ||
            confirmedTargetIdentityKey(alt) !== bestIdentity
          ) {
            continue;
          }
          const altSharp = measuredPlayerSharpness(alt) ?? alt.sharpnessSubScore;
          // Never trade a sharper player for a noticeably softer one within a burst
          if (altSharp < bestSharp - 4) {
            continue;
          }
          const altEff = computePass3EffectiveScore(alt, bestUses);
          if (bestScore - altEff > PASS3_BURST_MOMENT_SCORE_BAND) {
            continue;
          }

          let momentGain: number | null = null;
          if (
            bestMoments !== null &&
            alt.layer3?.siglipMoments &&
            !alt.layer3.siglipFallbackReason
          ) {
            momentGain = computePeakMomentScore(alt.layer3.siglipMoments) - bestMoments;
          } else if (bestPoseMoment !== null && hasGenuinePoseMoments(alt)) {
            momentGain = computePoseMomentCue(alt) - bestPoseMoment;
          }

          // Also allow a confirmed peak multi-subject interaction frame to win its burst slot
          const altGroup = alt.layer2?.groupInteraction;
          const bestGroup = bestCand.layer2?.groupInteraction;
          if (
            altGroup &&
            altGroup.confirmationState !== "provisional" &&
            altGroup.subjects.length >= 2 &&
            altGroup.primaryCategory !== "incidental_group" &&
            altGroup.primaryCategory !== "unknown" &&
            altGroup.groupInteractionScore >= 70 &&
            (altGroup.sharpness.weightedSharpness ?? altSharp) >=
              portfolioConfig.minSharpnessGate + 10
          ) {
            const bestGroupScore =
              bestGroup &&
              bestGroup.primaryCategory !== "incidental_group" &&
              bestGroup.primaryCategory !== "unknown"
                ? bestGroup.groupInteractionScore
                : 0;
            const groupGain = altGroup.groupInteractionScore - bestGroupScore;
            if (groupGain >= 14 && (momentGain === null || groupGain > momentGain)) {
              momentGain = groupGain;
            }
          }

          // Allow a significantly stronger pre-scoreboard event frame to win its burst slot
          if (alt.scoreboardBacktrack && alt.scoreboardBacktrack.rankingBonus > 0) {
            const bestSbConf = bestCand.scoreboardBacktrack?.confidence ?? 0;
            const sbGain = alt.scoreboardBacktrack.confidence - bestSbConf;
            if (sbGain >= 14 && (momentGain === null || sbGain > momentGain)) {
              momentGain = sbGain;
            }
          }

          if (
            momentGain !== null &&
            momentGain >= PASS3_BURST_MOMENT_MIN_GAIN &&
            (momentGain > chosenMomentGain ||
              (momentGain === chosenMomentGain && altEff > chosenEff))
          ) {
            chosen = alt;
            chosenMomentGain = momentGain;
            chosenEff = altEff;
          }
        }
      }
      markSelected(chosen, "top_ranked");
      if (isActivePanoramicPhoto(chosen)) {
        selectedPanoramicFrames.push({
          captureMs: resolveCaptureTime(chosen).timestampMs ?? 0,
          phaseGroup: panoPhaseGroup(chosen),
        });
      }
    } else if (anyUnselectedLeft && allowedBurstCap < Math.max(maxPerBurst, 2)) {
      // All distinct bursts up to allowedBurstCap are exhausted; relax cap by 1 (capped at max(maxPerBurst, 2))
      allowedBurstCap += 1;
    } else {
      break;
    }
  }

  // Assign selectionRank 1..M sorted by finalScore descending (tie-break by globalRank ascending)
  const selectedPhotos = workingPhotos
    .filter((p) => p.selectedForGame)
    .sort((a, b) => {
      if (b.finalScore !== a.finalScore) {
        return b.finalScore - a.finalScore;
      }
      return a.globalRank - b.globalRank;
    });

  for (let i = 0; i < selectedPhotos.length; i += 1) {
    selectedPhotos[i].selectionRank = i + 1;
  }

  // Build RosterCoverageSummary & underrepresentedPlayers preserving original roster order
  const rosterCoverage: RosterCoverageSummary[] = [];
  const underrepresentedPlayers: RosterPlayer[] = [];

  for (const rawPlayer of targetRoster) {
    const normJersey = normalizeJerseyNumber(rawPlayer.jerseyNumber);
    const player = targetRosterByJersey.get(normJersey) ?? {
      ...rawPlayer,
      jerseyNumber: normJersey,
    };
    const candidates = playerAllNonBlurryCandidates.get(normJersey) ?? [];
    const selectedForThisPlayer = playerSelectedPhotos.get(normJersey) ?? [];

    const bestCandidate = candidates.length > 0 ? candidates[0] : null;
    const selectedCount = selectedForThisPlayer.length;
    const candidateCount = candidates.length;

    const missingPortraits = missingOf(normJersey, "portrait_closeup");
    const missingBody = missingOf(normJersey, "whole_body");

    const status: RosterCoverageSummary["status"] =
      selectedCount === 0
        ? "missing"
        : selectedCount >= preferredMin && missingPortraits + missingBody === 0
          ? "met"
          : "partial";

    rosterCoverage.push({
      player,
      selectedCount,
      missingPortraits,
      missingBody,
      candidateCount,
      bestScore: bestCandidate ? bestCandidate.finalScore : null,
      bestPhotoId: bestCandidate ? bestCandidate.id : null,
      status,
    });

    if (candidateCount < preferredMin) {
      underrepresentedPlayers.push(player);
    }
  }

  return {
    photos: workingPhotos,
    selectedPhotos,
    rosterCoverage,
    underrepresentedPlayers,
  };
}

/**
 * Layer 4 entry point: resolves players, scores all 4,000-8,000 photos in the game,
 * assigns deterministic globalRank 1..N, and selects the constrained ~200-photo portfolio.
 */
export function scoreAndRankAllPhotos(
  photos: PhotoRecord[],
  weights: ScoringWeights,
  roster: RosterPlayer[],
  portfolioConfig: PortfolioConfig,
  targetTeamName: string,
): RankedGameOutput {
  const blurryIds = new Set<string>();

  const effectiveTeamForGroup =
    targetTeamName || (roster[0]?.team ?? "");

  const scored: PhotoRecord[] = photos.map((photo) => {
    const matchedPlayers = syncMatchedPlayers(
      photo,
      roster,
      effectiveTeamForGroup,
    );
    const withMatched: PhotoRecord = { ...photo, matchedPlayers };
    const refreshedGroup = withMatched.layer2?.groupInteraction
      ? fuseGroupSemanticsAndTeam(withMatched, {
          targetTeamName: effectiveTeamForGroup,
          minSharpnessGate: portfolioConfig.minSharpnessGate,
        })
      : withMatched.layer2?.groupInteraction;
    const withGroup: PhotoRecord =
      withMatched.layer2 && refreshedGroup !== withMatched.layer2.groupInteraction
        ? {
            ...withMatched,
            layer2: {
              ...withMatched.layer2,
              groupInteraction: refreshedGroup,
            },
          }
        : withMatched;
    const panoramicAction = withGroup.layer2
      ? evaluatePanoramicAction(withGroup)
      : withGroup.panoramicAction ?? null;
    const enrichedPhoto: PhotoRecord = {
      ...withGroup,
      panoramicAction,
    };
    const sub = computePhotoScores(enrichedPhoto, weights, portfolioConfig);
    if (sub.isBlurry) {
      blurryIds.add(enrichedPhoto.id);
    }
    const syncedGroup = enrichedPhoto.layer2?.groupInteraction
      ? withAppliedGroupRankingBonus(enrichedPhoto.layer2.groupInteraction, sub.groupRankingBonus)
      : enrichedPhoto.layer2?.groupInteraction;
    const finalLayer2 =
      enrichedPhoto.layer2 && syncedGroup !== enrichedPhoto.layer2.groupInteraction
        ? { ...enrichedPhoto.layer2, groupInteraction: syncedGroup }
        : enrichedPhoto.layer2;
    return {
      ...enrichedPhoto,
      ...(finalLayer2 !== enrichedPhoto.layer2 ? { layer2: finalLayer2 } : {}),
      sharpnessSubScore: sub.sharpnessSubScore,
      faceEyeSubScore: sub.faceEyeSubScore,
      movementSubScore: sub.movementSubScore,
      framingSubScore: sub.framingSubScore,
      editorialSubScore: sub.editorialSubScore,
      finalScore: sub.finalScore,
    };
  });

  const effectiveTargetTeam =
    targetTeamName.trim() ||
    (roster.length > 0 &&
    roster.every((r) => teamsFuzzyMatch(r.team, roster[0].team))
      ? roster[0].team
      : targetTeamName);

  // Chronological scoreboard backtracking: when the operator photographs the arena scoreboard
  // after a goal or penalty, backtrack in the photo stream to locate and boost preceding
  // goal-scoring shots, goal celebrations, and penalty plays.
  const scoreboardAnalysis = analyzeScoreboardBacktracking(scored, {
    portfolioConfig,
    targetTeamName: effectiveTargetTeam,
    blurryIds,
  });
  for (let i = 0; i < scored.length; i += 1) {
    const p = scored[i]!;
    const anchor = scoreboardAnalysis.anchorsById.get(p.id) ?? null;
    const backtrack = scoreboardAnalysis.backtracksById.get(p.id) ?? null;
    p.scoreboardAnchor = anchor;
    p.scoreboardBacktrack = backtrack;
    if (backtrack && backtrack.rankingBonus > 0 && !blurryIds.has(p.id)) {
      p.finalScore = round2(clamp100(p.finalScore + backtrack.rankingBonus));
    }
  }

  scored.sort(comparePhotosDeterministic);
  for (let i = 0; i < scored.length; i += 1) {
    scored[i].globalRank = i + 1;
  }

  const select = (rows: PhotoRecord[]) =>
    selectGamePortfolio(rows, roster, portfolioConfig, effectiveTargetTeam, blurryIds);
  const mode = scored.find((p) => p.personalization)?.personalization?.mode;
  if (!mode) return select(scored);

  const start = performance.now();
  const personalized = scored.map((photo) => {
    const settings = photo.personalization;
    if (!settings) return { ...photo };
    photo.personalization = { ...settings, baselineRank: photo.globalRank, baselineScore: photo.finalScore };
    const eligible = photo.operatorDecision === "auto" && !blurryIds.has(photo.id);
    return { ...photo, finalScore: eligible
      ? adjustedScore(photo.finalScore, settings.prediction.contribution, settings.strength)
      : photo.finalScore };
  }).sort(comparePhotosDeterministic);
  for (const [i, photo] of personalized.entries()) {
    photo.globalRank = i + 1;
    if (photo.personalization) photo.personalization.personalizedRank = i + 1;
  }
  const proposed = select(personalized);
  const comparisonMs = performance.now() - start;
  const baseline = select(scored);
  const covered = (output: RankedGameOutput) => new Set(output.rosterCoverage
    .filter((row) => row.selectedCount > 0).map((row) => row.player.jerseyNumber));
  const before = covered(baseline);
  const after = covered(proposed);
  const preservedBaseline = [...before].some((player) => !after.has(player));
  const result = mode === "assisted" && !preservedBaseline ? proposed : baseline;
  result.learningComparison = {
    baselineCovered: before.size, personalizedCovered: after.size,
    eligiblePlayers: baseline.rosterCoverage.length, comparisonMs, preservedBaseline,
  };
  return result;
}

/**
 * Ranks each game on its own so every game gets its own portfolio of
 * `portfolioConfig.targetCount` picks. Ranks restart at 1 in each game, matching
 * the per-game export folders. Photos outside every game are ranked together.
 */
export function scoreAndRankGames(
  photos: PhotoRecord[],
  gameGroups: readonly (readonly string[])[],
  weights: ScoringWeights,
  roster: RosterPlayer[],
  portfolioConfig: PortfolioConfig,
  targetTeamName: string,
): RankedGameOutput {
  const groupOf = new Map<string, number>();
  gameGroups.forEach((ids, index) => {
    for (const id of ids) if (!groupOf.has(id)) groupOf.set(id, index);
  });
  const buckets: PhotoRecord[][] = gameGroups.map(() => []);
  const ungrouped: PhotoRecord[] = [];
  for (const photo of photos) {
    const index = groupOf.get(photo.id);
    if (index === undefined) ungrouped.push(photo);
    else buckets[index]!.push(photo);
  }
  if (ungrouped.length) buckets.push(ungrouped);
  const groups = buckets.filter((bucket) => bucket.length > 0);
  if (groups.length <= 1) {
    return scoreAndRankAllPhotos(photos, weights, roster, portfolioConfig, targetTeamName);
  }

  const outputs = groups.map((group) =>
    scoreAndRankAllPhotos(group, weights, roster, portfolioConfig, targetTeamName));
  const coverage = new Map<string, RosterCoverageSummary>();
  for (const output of outputs) {
    for (const row of output.rosterCoverage) {
      const key = row.player.jerseyNumber;
      const prev = coverage.get(key);
      if (!prev) {
        coverage.set(key, { ...row });
        continue;
      }
      const best = (row.bestScore ?? -Infinity) > (prev.bestScore ?? -Infinity) ? row : prev;
      const selectedCount = prev.selectedCount + row.selectedCount;
      const missingPortraits = Math.min(prev.missingPortraits, row.missingPortraits);
      const missingBody = Math.min(prev.missingBody, row.missingBody);
      coverage.set(key, {
        ...prev,
        selectedCount,
        missingPortraits,
        missingBody,
        candidateCount: prev.candidateCount + row.candidateCount,
        bestScore: best.bestScore,
        bestPhotoId: best.bestPhotoId,
        status: selectedCount === 0
          ? "missing"
          : prev.status === "met" || row.status === "met" ? "met" : "partial",
      });
    }
  }
  const underrepresented = new Map<string, RosterPlayer>();
  for (const output of outputs) {
    for (const player of output.underrepresentedPlayers) {
      if (!underrepresented.has(player.jerseyNumber)) underrepresented.set(player.jerseyNumber, player);
    }
  }
  const comparisons = outputs.flatMap((output) => output.learningComparison ? [output.learningComparison] : []);
  const merged: RankedGameOutput = {
    photos: outputs.flatMap((output) => output.photos),
    selectedPhotos: outputs.flatMap((output) => output.selectedPhotos),
    rosterCoverage: [...coverage.values()],
    underrepresentedPlayers: [...underrepresented.values()],
  };
  if (comparisons.length) {
    merged.learningComparison = {
      baselineCovered: Math.max(...comparisons.map((c) => c.baselineCovered)),
      personalizedCovered: Math.max(...comparisons.map((c) => c.personalizedCovered)),
      eligiblePlayers: Math.max(...comparisons.map((c) => c.eligiblePlayers)),
      comparisonMs: comparisons.reduce((sum, c) => sum + c.comparisonMs, 0),
      preservedBaseline: comparisons.some((c) => c.preservedBaseline),
    };
  }
  return merged;
}
