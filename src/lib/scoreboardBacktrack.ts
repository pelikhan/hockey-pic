import type {
  PhotoRecord,
  PortfolioConfig,
  ScoreboardAnchorAnnotation,
  ScoreboardBacktrackAnnotation,
  ScoreboardBacktrackEventKind,
  ScoreboardDetectionSource,
} from "../types";
import { isPhotoBlurry } from "./photoAnalysis";
import { resolveCaptureTime } from "./captureTime";
import { hasTargetTeamPanoramicAnchor, isActivePanoramicPhoto } from "./panoramicDetection";
import { isMainPlayerOpponentByJersey } from "./teamJersey";

function isOpponentDominantPhoto(photo: PhotoRecord): boolean {
  const hasManualTargetOverride = Boolean(
    photo.manualJerseyNumber || photo.manualPlayerName,
  );
  if (hasManualTargetOverride) return false;
  if (photo.operatorWrongTeam) return true;
  const matched = photo.matchedPlayers ?? [];
  const hasTargetMatch = matched.some((mp) => mp.isTargetTeam);
  if (isMainPlayerOpponentByJersey(photo) && !hasTargetMatch) return true;
  const isOpponentOnly =
    matched.length > 0 &&
    !hasTargetMatch &&
    !hasTargetTeamPanoramicAnchor(photo);
  return Boolean(photo.teamJersey) && isOpponentOnly;
}

/** Default chronological backtrack window before a scoreboard bookmark photo (90 seconds). */
export const SCOREBOARD_LOOKBACK_WINDOW_MS = 90_000;

/** Consecutive scoreboard photos within this gap collapse into a single scoreboard event. */
export const SCOREBOARD_CLUSTER_GAP_MS = 15_000;

/** Fallback backtrack depth (frames) when EXIF/file timestamps are missing or identical. */
export const SCOREBOARD_INDEX_LOOKBACK = 24;

/** Maximum distinct bursts boosted per scoreboard event so one event never floods the Top N. */
const MAX_BURSTS_PER_SCOREBOARD = 4;

/** Minimum raw event evidence (0..100) before temporal weighting. */
const MIN_EVENT_EVIDENCE = 32;

/** Minimum combined confidence (0..100) required to link a photo to a scoreboard event. */
const MIN_BACKTRACK_CONFIDENCE = 34;

/** Maximum ranking bonus added to finalScore for a high-confidence backtracked event photo. */
export const MAX_SCOREBOARD_RANKING_BONUS = 10.5;

const SCOREBOARD_CAPTION_RE =
  /\b(?:scoreboard|score\s+board|jumbotron|game\s+clock|period\s+clock|penalty\s+clock|shot\s+clock|led\s+score\s*display)\b/i;

const INCIDENTAL_SCOREBOARD_BG_RE =
  /\b(?:under|below|beneath|in\s+front\s+of|near|beside|background)\s+(?:the\s+)?(?:arena\s+)?scoreboard\b/i;

const SCOREBOARD_PENALTY_HINT_RE =
  /\b(?:penalty|penalties|power\s*play|shorthanded|\bpp\b|\bsh\b|2:00|4:00|5:00)\b/i;

const SCOREBOARD_GOAL_HINT_RE = /\b(?:goal|scored|score\s+change|lights?\s+up)\b/i;

const GOAL_SHOT_CAPTION_RE =
  /\b(?:goal|scores?|scoring|shot\s+on\s+goal|slap\s*shot|wrist\s*shot|snap\s*shot|one[\s-]?timer|breakaway|rebound|backhand\s+shot|deflect\w*|crease|red\s+post|goal\s+net|goalie\s+save|puck\s+(?:cross|enter|behind|past|into\s+the\s+net))\b/i;

const CELEBRATION_CAPTION_RE =
  /\b(?:celebrat\w*|raised?\s+arms?|arms?\s+raised|fist\s+pump|hugging|teammate\s+hug|huddle|cheering|bench\s+cheer|high[\s-]?five|goal\s+horn)\b/i;

const PENALTY_DIRECT_CAPTION_RE =
  /\b(?:penalty|penalties|tripping|hooking|slashing|boarding|roughing|interference|high[\s-]?stick\w*|cross[\s-]?check\w*|holding|elbowing|charging|penalty\s+box|sin\s+bin|referee|official|arm\s+raised|whistle)\b/i;

const PENALTY_COLLISION_CAPTION_RE =
  /\b(?:body\s*check|board\s*check|collision|knocked\s+down|tumble|tripped|sprawled|scrum|altercation|pileup|shoving|board\s+battle)\b/i;

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function round1(val: number): number {
  return Math.round(val * 10) / 10;
}

export function getPhotoStreamTimestampMs(
  photo: { exif?: Pick<PhotoRecord["exif"], "captureTimeMs"> | null; lastModified?: number },
): number {
  return resolveCaptureTime(photo).timestampMs ?? 0;
}

function compareChronological(a: PhotoRecord, b: PhotoRecord): number {
  const ta = getPhotoStreamTimestampMs(a);
  const tb = getPhotoStreamTimestampMs(b);
  if (ta !== tb) return ta - tb;
  const pathCmp = (a.relativePath ?? "").localeCompare(b.relativePath ?? "");
  if (pathCmp !== 0) return pathCmp;
  const nameCmp = (a.fileName ?? "").localeCompare(b.fileName ?? "");
  if (nameCmp !== 0) return nameCmp;
  return (a.id ?? "").localeCompare(b.id ?? "");
}

export interface ScoreboardDetectionResult {
  isScoreboard: boolean;
  confidence: number;
  source: ScoreboardDetectionSource;
  captionHint: "goal" | "penalty" | null;
}

function extractScoreboardCaptionHint(caption: string): "goal" | "penalty" | null {
  if (!caption) return null;
  if (SCOREBOARD_PENALTY_HINT_RE.test(caption)) return "penalty";
  if (SCOREBOARD_GOAL_HINT_RE.test(caption)) return "goal";
  return null;
}

/**
 * Determines whether a photo is an arena scoreboard bookmark taken by the operator.
 * Combines explicit operator overrides, VLM actions/captions, SigLIP zero-shot cues,
 * and Layer 1 deterministic LED-scoreboard pixel metrics while guarding against
 * on-ice player frames.
 */
export function detectScoreboardPhoto(photo: PhotoRecord): ScoreboardDetectionResult {
  const caption = photo.layer3?.caption ?? "";
  const captionHint = extractScoreboardCaptionHint(caption);

  if (photo.scoreboardOverride === "rejected") {
    return {
      isScoreboard: false,
      confidence: 0,
      source: "operator",
      captionHint: null,
    };
  }

  if (photo.scoreboardOverride === "confirmed") {
    return {
      isScoreboard: true,
      confidence: 100,
      source: "operator",
      captionHint,
    };
  }

  const hasPlayers =
    photo.layer2 !== null &&
    photo.layer2.playerCount > 0 &&
    photo.layer2.framingType !== "no_subject";

  const vlmHasAction = Boolean(
    photo.layer3?.vlmAnalyzed && photo.layer3.actions.includes("scoreboard"),
  );
  const vlmCaptionMatch =
    Boolean(caption) &&
    SCOREBOARD_CAPTION_RE.test(caption) &&
    !(hasPlayers && INCIDENTAL_SCOREBOARD_BG_RE.test(caption));

  const siglipScore =
    !photo.layer3?.siglipFallbackReason &&
    typeof photo.layer3?.siglipMoments?.scoreboardScore === "number"
      ? photo.layer3.siglipMoments.scoreboardScore
      : null;

  const visualScore =
    typeof photo.layer1?.scoreboardLikelihood === "number"
      ? photo.layer1.scoreboardLikelihood
      : null;

  const signals: Array<{ source: ScoreboardDetectionSource; score: number }> = [];

  if (vlmHasAction) {
    signals.push({ source: "vlm", score: 94 });
  } else if (vlmCaptionMatch && !hasPlayers) {
    signals.push({ source: "vlm", score: 88 });
  } else if (
    vlmCaptionMatch &&
    hasPlayers &&
    !photo.layer3?.actions.some((a) =>
      a === "shooting" ||
      a === "goal" ||
      a === "skating" ||
      a === "checking" ||
      a === "goalie_save" ||
      a === "celebration",
    )
  ) {
    signals.push({ source: "vlm", score: 78 });
  }

  if (siglipScore !== null) {
    if (!hasPlayers && siglipScore >= 72) {
      signals.push({ source: "siglip", score: round1(clamp(siglipScore, 72, 98)) });
    } else if (hasPlayers && siglipScore >= 86) {
      signals.push({ source: "siglip", score: round1(clamp(siglipScore - 6, 75, 92)) });
    }
  }

  if (!hasPlayers && visualScore !== null) {
    if (visualScore >= 60) {
      signals.push({ source: "visual_led", score: round1(clamp(visualScore, 60, 95)) });
    } else if (visualScore >= 46 && siglipScore !== null && siglipScore >= 58) {
      signals.push({
        source: "combined",
        score: round1(clamp(0.55 * visualScore + 0.45 * siglipScore + 12, 62, 94)),
      });
    }
  }

  if (signals.length === 0) {
    return {
      isScoreboard: false,
      confidence: 0,
      source: "visual_led",
      captionHint: null,
    };
  }

  const maxSignal = signals.reduce((best, cur) => (cur.score > best.score ? cur : best));
  const combinedConfidence =
    signals.length >= 2
      ? round1(clamp(maxSignal.score + Math.min(8, (signals.length - 1) * 5), 0, 99))
      : maxSignal.score;

  return {
    isScoreboard: true,
    confidence: combinedConfidence,
    source: signals.length >= 2 ? "combined" : maxSignal.source,
    captionHint,
  };
}

interface CandidateEventEvaluation {
  eventKind: ScoreboardBacktrackEventKind;
  rawEvidence: number;
  reasons: string[];
}

function hasRefereeInFrame(photo: PhotoRecord): boolean {
  const l2 = photo.layer2;
  if (!l2) return false;
  if (l2.otherPlayerBoxes?.some((b) => b.isReferee)) return true;
  if (l2.candidatePoses?.some((c) => c.isReferee)) return true;
  return false;
}

function evaluateCandidateForEvent(
  photo: PhotoRecord,
  scoreboardHint: "goal" | "penalty" | null,
): CandidateEventEvaluation | null {
  const l2 = photo.layer2;
  const l3 = photo.layer3;
  const caption = l3?.caption ?? "";
  const actions = l3?.actions ?? [];
  const moments = !l3?.siglipFallbackReason ? l3?.siglipMoments : undefined;
  const siglipGroup = !l3?.siglipFallbackReason ? l3?.siglipGroup : undefined;
  const poseScores = l2?.poseScores;
  const poseArchetype = l2?.poseArchetype;
  const groupCategory = l2?.groupInteraction?.primaryCategory;

  // --- 1. Goal-scoring shot / crease / goalie save evidence ---
  let goalShotScore = 0;
  const goalShotReasons: string[] = [];

  if (actions.includes("goal")) {
    goalShotScore += 54;
    goalShotReasons.push("goal action");
  }
  if (actions.includes("shooting")) {
    goalShotScore += 42;
    goalShotReasons.push("shot on goal");
  }
  if (actions.includes("goalie_save")) {
    goalShotScore += 36;
    goalShotReasons.push("goalie save");
  }
  if (caption && GOAL_SHOT_CAPTION_RE.test(caption)) {
    goalShotScore += goalShotScore > 0 ? 12 : 28;
    goalShotReasons.push("scoring play caption");
  }

  if (isActivePanoramicPhoto(photo) && photo.panoramicAction) {
    const pType = photo.panoramicAction.type;
    const pPhase = photo.panoramicAction.phase;
    if (
      pType === "goal_scored" ||
      pType === "shot_on_goal" ||
      pType === "breakaway" ||
      pType === "one_timer" ||
      pType === "goalie_save"
    ) {
      const phaseBoost =
        pType === "goal_scored" ||
        pPhase === "goal" ||
        pPhase === "release" ||
        pPhase === "puck_in_flight" ||
        pPhase === "save"
          ? 8
          : 0;
      goalShotScore += 36 + phaseBoost;
      goalShotReasons.push(
        pType === "goal_scored" ? "panoramic goal play" : "panoramic shot on goal",
      );
    }
  }

  if (moments) {
    if (moments.effortScore >= 58) {
      goalShotScore += clamp((moments.effortScore - 50) * 0.75, 0, 28);
      goalShotReasons.push("shot release effort");
    }
    if (moments.netActionScore >= 58) {
      goalShotScore += clamp((moments.netActionScore - 50) * 0.7, 0, 26);
      goalShotReasons.push("goal crease action");
    }
    if (moments.goalieSaveScore >= 60) {
      goalShotScore += clamp((moments.goalieSaveScore - 52) * 0.65, 0, 24);
      goalShotReasons.push("active goalie save");
    }
    if (typeof moments.panoShotOnGoalScore === "number" && moments.panoShotOnGoalScore >= 60) {
      goalShotScore += clamp((moments.panoShotOnGoalScore - 52) * 0.55, 0, 20);
    }
  }

  const shootingPose = poseScores?.shootingReach ?? 0;
  if (poseArchetype === "shooting_reach" || shootingPose >= 48) {
    goalShotScore += clamp(18 + (Math.max(48, shootingPose) - 45) * 0.45, 18, 34);
    goalShotReasons.push("shooting pose");
  }
  const goaliePose = poseScores?.goalieSave ?? 0;
  if (poseArchetype === "goalie_save" || goaliePose >= 52) {
    goalShotScore += clamp(16 + (Math.max(52, goaliePose) - 50) * 0.35, 16, 28);
    goalShotReasons.push("goalie save pose");
  }
  if (groupCategory === "goal_mouth_action") {
    goalShotScore += 24;
    goalShotReasons.push("goal-mouth battle");
  }

  // --- 2. Goal celebration evidence ---
  let celebrationScore = 0;
  const celebrationReasons: string[] = [];

  if (actions.includes("celebration")) {
    celebrationScore += 48;
    celebrationReasons.push("goal celebration");
  }
  if (caption && CELEBRATION_CAPTION_RE.test(caption)) {
    celebrationScore += celebrationScore > 0 ? 10 : 28;
    celebrationReasons.push("celebration caption");
  }
  if (moments && moments.reactionScore >= 60) {
    celebrationScore += clamp((moments.reactionScore - 52) * 0.8, 0, 32);
    celebrationReasons.push("celebration reaction");
  }
  if (siglipGroup && siglipGroup.celebrationGroupScore >= 60) {
    celebrationScore += clamp((siglipGroup.celebrationGroupScore - 52) * 0.75, 0, 30);
    celebrationReasons.push("team celebration");
  }
  const celebPose = poseScores?.celebration ?? 0;
  if (poseArchetype === "celebration" || celebPose >= 48) {
    celebrationScore += clamp(20 + (Math.max(48, celebPose) - 45) * 0.45, 20, 36);
    celebrationReasons.push("arms-raised celebration");
  }
  if (groupCategory === "group_celebration") {
    celebrationScore += 32;
    celebrationReasons.push("group celebration");
  } else if (groupCategory === "group_reaction") {
    celebrationScore += 20;
    celebrationReasons.push("bench/team reaction");
  }

  // --- 3. Penalty / foul / referee call evidence ---
  let penaltyScore = 0;
  const penaltyReasons: string[] = [];

  if (actions.includes("penalty")) {
    penaltyScore += 54;
    penaltyReasons.push("penalty call");
  }
  if (actions.includes("checking")) {
    penaltyScore += 36;
    penaltyReasons.push("heavy body check");
  }
  if (actions.includes("battle")) {
    penaltyScore += 20;
    penaltyReasons.push("physical battle");
  }
  if (caption && PENALTY_DIRECT_CAPTION_RE.test(caption)) {
    penaltyScore += penaltyScore > 0 ? 16 : 36;
    penaltyReasons.push("referee/penalty caption");
  } else if (caption && PENALTY_COLLISION_CAPTION_RE.test(caption)) {
    penaltyScore += penaltyScore > 0 ? 10 : 24;
    penaltyReasons.push("collision/fall caption");
  }
  if (moments && typeof moments.penaltyScore === "number" && moments.penaltyScore >= 58) {
    penaltyScore += clamp((moments.penaltyScore - 50) * 0.85, 0, 34);
    penaltyReasons.push("penalty/foul cue");
  }
  if (siglipGroup && siglipGroup.duelGroupScore >= 62) {
    penaltyScore += clamp((siglipGroup.duelGroupScore - 56) * 0.55, 0, 20);
    penaltyReasons.push("intense physical duel");
  }
  if (hasRefereeInFrame(photo)) {
    penaltyScore += 26;
    penaltyReasons.push("referee in frame");
  }
  const collisionPose = poseScores?.collision ?? 0;
  if (poseArchetype === "collision" || collisionPose >= 48) {
    penaltyScore += clamp(18 + (Math.max(48, collisionPose) - 45) * 0.45, 18, 34);
    penaltyReasons.push("collision impact");
  }
  const fallingPose = poseScores?.falling ?? 0;
  if (poseArchetype === "falling" || fallingPose >= 52) {
    penaltyScore += clamp(16 + (Math.max(52, fallingPose) - 50) * 0.4, 16, 30);
    penaltyReasons.push("tripped/fallen player");
  }
  const flyingPose = poseScores?.flying ?? 0;
  if (poseArchetype === "flying" || flyingPose >= 58) {
    penaltyScore += 14;
    penaltyReasons.push("airborne tumble");
  }
  if (groupCategory === "duel") {
    penaltyScore += 18;
    penaltyReasons.push("board/ice duel");
  }

  // Apply modest nudge if the scoreboard photo itself carries an explicit caption hint.
  if (scoreboardHint === "goal") {
    if (goalShotScore > 0) goalShotScore += 8;
    if (celebrationScore > 0) celebrationScore += 8;
  } else if (scoreboardHint === "penalty") {
    if (penaltyScore > 0) penaltyScore += 10;
  }

  goalShotScore = clamp(goalShotScore, 0, 100);
  celebrationScore = clamp(celebrationScore, 0, 100);
  penaltyScore = clamp(penaltyScore, 0, 100);

  const candidates: CandidateEventEvaluation[] = [
    { eventKind: "goal_shot", rawEvidence: goalShotScore, reasons: goalShotReasons },
    { eventKind: "goal_celebration", rawEvidence: celebrationScore, reasons: celebrationReasons },
    { eventKind: "penalty", rawEvidence: penaltyScore, reasons: penaltyReasons },
  ];

  candidates.sort((a, b) => b.rawEvidence - a.rawEvidence);
  const best = candidates[0]!;
  if (best.rawEvidence < MIN_EVENT_EVIDENCE) {
    return null;
  }

  return {
    eventKind: best.eventKind,
    rawEvidence: round1(best.rawEvidence),
    reasons: [...new Set(best.reasons)].slice(0, 3),
  };
}

function computeTemporalWeight(
  eventKind: ScoreboardBacktrackEventKind,
  secondsBefore: number | null,
  stepBack: number,
  lookbackWindowMs: number,
): number {
  if (secondsBefore === null) {
    return clamp(1 - 0.45 * (stepBack / Math.max(1, SCOREBOARD_INDEX_LOOKBACK)), 0.5, 1);
  }
  const windowSec = Math.max(10, lookbackWindowMs / 1000);
  const s = clamp(secondsBefore, 0, windowSec);

  if (eventKind === "goal_celebration") {
    // Celebrations occur right before the photographer aims up at the scoreboard.
    if (s <= 35) return 1.0;
    return clamp(1.0 - ((s - 35) / Math.max(1, windowSec - 35)) * 0.48, 0.52, 1.0);
  }

  if (eventKind === "goal_shot") {
    // Goal shots often precede celebrations by 3..55s before the scoreboard shot.
    if (s <= 55) return s < 2 ? 0.94 : 1.0;
    return clamp(1.0 - ((s - 55) / Math.max(1, windowSec - 55)) * 0.42, 0.58, 1.0);
  }

  // Penalties: infraction/whistle typically happens 3..60s before the penalty clock photo.
  if (s <= 60) return 1.0;
  return clamp(1.0 - ((s - 60) / Math.max(1, windowSec - 60)) * 0.42, 0.58, 1.0);
}

function computeRankingBonus(confidence: number, isBurstPrimary: boolean, opponentDominant: boolean): number {
  if (opponentDominant) return 0;
  const normalized = clamp((confidence - MIN_BACKTRACK_CONFIDENCE) / (100 - MIN_BACKTRACK_CONFIDENCE), 0, 1);
  const fullBonus = 2.5 + normalized * (MAX_SCOREBOARD_RANKING_BONUS - 2.5);
  return round1(isBurstPrimary ? fullBonus : fullBonus * 0.72);
}

export interface ScoreboardBacktrackOptions {
  portfolioConfig?: PortfolioConfig;
  targetTeamName?: string;
  blurryIds?: ReadonlySet<string>;
  lookbackWindowMs?: number;
}

export interface ScoreboardBacktrackResult {
  anchorsById: Map<string, ScoreboardAnchorAnnotation>;
  backtracksById: Map<string, ScoreboardBacktrackAnnotation>;
}

interface ScoreboardCluster {
  eventId: string;
  anchorIndices: number[];
  firstIndex: number;
  anchorPhoto: PhotoRecord;
  anchorTimestampMs: number;
  confidence: number;
  source: ScoreboardDetectionSource;
  captionHint: "goal" | "penalty" | null;
}

/**
 * Scans the chronologically ordered photo stream for arena scoreboard photos and
 * backtracks before each scoreboard event to locate potential goal-scoring shots,
 * goal celebrations, and penalty moments.
 */
export function analyzeScoreboardBacktracking(
  photos: readonly PhotoRecord[],
  options: ScoreboardBacktrackOptions = {},
): ScoreboardBacktrackResult {
  const anchorsById = new Map<string, ScoreboardAnchorAnnotation>();
  const backtracksById = new Map<string, ScoreboardBacktrackAnnotation>();

  if (photos.length === 0) {
    return { anchorsById, backtracksById };
  }

  const lookbackWindowMs = options.lookbackWindowMs ?? SCOREBOARD_LOOKBACK_WINDOW_MS;
  const sorted = [...photos].sort(compareChronological);

  // Step 1: Detect all scoreboard bookmark frames and collapse consecutive scoreboard bursts.
  const detections = sorted.map((p) => detectScoreboardPhoto(p));
  const clusters: ScoreboardCluster[] = [];

  for (let i = 0; i < sorted.length; i += 1) {
    const det = detections[i]!;
    if (!det.isScoreboard) continue;

    const photo = sorted[i]!;
    const ts = getPhotoStreamTimestampMs(photo);
    const prevCluster = clusters.length > 0 ? clusters[clusters.length - 1]! : null;

    let mergeWithPrev = false;
    if (prevCluster) {
      const lastPrevIdx = prevCluster.anchorIndices[prevCluster.anchorIndices.length - 1]!;
      const lastPrevTs = getPhotoStreamTimestampMs(sorted[lastPrevIdx]!);
      const hasDistinctTime = ts > 0 && lastPrevTs > 0 && ts !== lastPrevTs;
      const withinTimeGap = hasDistinctTime && ts - lastPrevTs <= SCOREBOARD_CLUSTER_GAP_MS;
      const consecutiveIndex = i - lastPrevIdx <= 2;
      if (withinTimeGap || (!hasDistinctTime && consecutiveIndex)) {
        mergeWithPrev = true;
      }
    }

    if (mergeWithPrev && prevCluster) {
      prevCluster.anchorIndices.push(i);
      if (det.confidence > prevCluster.confidence) {
        prevCluster.confidence = det.confidence;
        prevCluster.source = det.source;
      }
      if (!prevCluster.captionHint && det.captionHint) {
        prevCluster.captionHint = det.captionHint;
      }
    } else {
      clusters.push({
        eventId: `sb_${photo.id}`,
        anchorIndices: [i],
        firstIndex: i,
        anchorPhoto: photo,
        anchorTimestampMs: ts,
        confidence: det.confidence,
        source: det.source,
        captionHint: det.captionHint,
      });
    }
  }

  if (clusters.length === 0) {
    return { anchorsById, backtracksById };
  }

  const scoreboardIndexSet = new Set<number>();
  for (const cluster of clusters) {
    for (const idx of cluster.anchorIndices) {
      scoreboardIndexSet.add(idx);
    }
  }

  // Step 2: Backtrack chronologically before each scoreboard event cluster.
  for (const cluster of clusters) {
    interface RawMatch {
      photo: PhotoRecord;
      eventKind: ScoreboardBacktrackEventKind;
      confidence: number;
      secondsBefore: number | null;
      reasons: string[];
      burstKey: string;
    }

    const matches: RawMatch[] = [];

    for (let i = cluster.firstIndex - 1; i >= 0; i -= 1) {
      if (scoreboardIndexSet.has(i)) {
        // Stop at an earlier scoreboard event boundary.
        break;
      }

      const cand = sorted[i]!;
      const candTs = getPhotoStreamTimestampMs(cand);
      const stepBack = cluster.firstIndex - i;

      const bothHaveExifTime =
        cluster.anchorPhoto.exif.captureTimeMs !== null && cand.exif.captureTimeMs !== null;
      const hasDistinctTime =
        bothHaveExifTime ||
        (cluster.anchorTimestampMs > 0 && candTs > 0 && cluster.anchorTimestampMs !== candTs);

      let secondsBefore: number | null = null;
      if (hasDistinctTime) {
        const deltaMs = cluster.anchorTimestampMs - candTs;
        if (deltaMs > lookbackWindowMs) {
          break;
        }
        secondsBefore = Math.max(0, Math.round(deltaMs / 1000));
      } else if (stepBack > SCOREBOARD_INDEX_LOOKBACK) {
        break;
      }

      if (cand.operatorDecision === "reject") continue;

      const blurry = options.blurryIds
        ? options.blurryIds.has(cand.id)
        : isPhotoBlurry(cand, options.portfolioConfig?.minSharpnessGate);
      if (blurry) continue;

      const isEmptyNoSubject =
        cand.layer2 !== null &&
        (cand.layer2.playerCount === 0 || cand.layer2.framingType === "no_subject");
      if (isEmptyNoSubject) continue;

      const evaluation = evaluateCandidateForEvent(cand, cluster.captionHint);
      if (!evaluation) continue;

      const temporalWeight = computeTemporalWeight(
        evaluation.eventKind,
        secondsBefore,
        stepBack,
        lookbackWindowMs,
      );
      const confidence = round1(clamp(evaluation.rawEvidence * temporalWeight, 0, 100));
      if (confidence < MIN_BACKTRACK_CONFIDENCE) continue;

      matches.push({
        photo: cand,
        eventKind: evaluation.eventKind,
        confidence,
        secondsBefore,
        reasons: evaluation.reasons,
        burstKey: cand.burstId || cand.id,
      });
    }

    // Group qualifying candidates by burst and retain up to MAX_BURSTS_PER_SCOREBOARD
    // distinct bursts, ensuring goal_shot, goal_celebration, and penalty moments each get
    // represented when present.
    const byBurst = new Map<string, RawMatch[]>();
    for (const m of matches) {
      const list = byBurst.get(m.burstKey) ?? [];
      list.push(m);
      byBurst.set(m.burstKey, list);
    }

    const burstLeaders: Array<{ burstKey: string; best: RawMatch; members: RawMatch[] }> = [];
    for (const [burstKey, members] of byBurst.entries()) {
      members.sort(
        (a, b) =>
          b.confidence - a.confidence ||
          b.photo.finalScore - a.photo.finalScore ||
          a.photo.id.localeCompare(b.photo.id),
      );
      burstLeaders.push({ burstKey, best: members[0]!, members });
    }
    burstLeaders.sort(
      (a, b) =>
        b.best.confidence - a.best.confidence ||
        b.best.photo.finalScore - a.best.photo.finalScore,
    );

    const selectedBursts: typeof burstLeaders = [];
    const selectedKeys = new Set<string>();
    const eventKindsPriority: ScoreboardBacktrackEventKind[] = [
      "goal_shot",
      "penalty",
      "goal_celebration",
    ];
    for (const kind of eventKindsPriority) {
      const topOfKind = burstLeaders.find(
        (b) => b.best.eventKind === kind && !selectedKeys.has(b.burstKey),
      );
      if (topOfKind) {
        selectedBursts.push(topOfKind);
        selectedKeys.add(topOfKind.burstKey);
      }
    }
    for (const b of burstLeaders) {
      if (selectedBursts.length >= MAX_BURSTS_PER_SCOREBOARD) break;
      if (!selectedKeys.has(b.burstKey)) {
        selectedBursts.push(b);
        selectedKeys.add(b.burstKey);
      }
    }

    let linkedCount = 0;
    const kindScoreTotals: Record<ScoreboardBacktrackEventKind, number> = {
      goal_shot: 0,
      goal_celebration: 0,
      penalty: 0,
    };

    for (const burst of selectedBursts) {
      for (let mIdx = 0; mIdx < burst.members.length; mIdx += 1) {
        const m = burst.members[mIdx]!;
        const opponentDominant = isOpponentDominantPhoto(m.photo);
        const bonus = computeRankingBonus(m.confidence, mIdx === 0, opponentDominant);
        const annotation: ScoreboardBacktrackAnnotation = {
          eventId: cluster.eventId,
          anchorPhotoId: cluster.anchorPhoto.id,
          anchorFileName: cluster.anchorPhoto.fileName,
          secondsBeforeScoreboard: m.secondsBefore,
          eventKind: m.eventKind,
          confidence: m.confidence,
          rankingBonus: bonus,
          reasons: m.reasons,
        };

        const existing = backtracksById.get(m.photo.id);
        if (!existing || annotation.confidence > existing.confidence) {
          backtracksById.set(m.photo.id, annotation);
        }
        linkedCount += 1;
        kindScoreTotals[m.eventKind] += m.confidence;
      }
    }

    let inferredEventKind: ScoreboardAnchorAnnotation["inferredEventKind"] = "unknown";
    const bestKind = (
      ["goal_shot", "penalty", "goal_celebration"] as ScoreboardBacktrackEventKind[]
    ).reduce<ScoreboardBacktrackEventKind | null>((best, k) => {
      if (kindScoreTotals[k] <= 0) return best;
      if (!best || kindScoreTotals[k] > kindScoreTotals[best]) return k;
      return best;
    }, null);
    if (bestKind) {
      inferredEventKind = bestKind;
    } else if (cluster.captionHint === "goal") {
      inferredEventKind = "goal_shot";
    } else if (cluster.captionHint === "penalty") {
      inferredEventKind = "penalty";
    }

    for (const idx of cluster.anchorIndices) {
      const anchorFrame = sorted[idx]!;
      const det = detections[idx]!;
      anchorsById.set(anchorFrame.id, {
        eventId: cluster.eventId,
        confidence: det.confidence,
        source: det.source,
        linkedPhotoCount: linkedCount,
        inferredEventKind,
      });
    }
  }

  return { anchorsById, backtracksById };
}

/**
 * Identifies photo IDs that immediately precede any detected scoreboard photo
 * so earlier pipeline stages (SigLIP / VLM candidate selection) prioritize inspecting
 * potential goal shots and penalties before ranking runs.
 */
export function collectPreScoreboardPhotoIds(
  photos: readonly PhotoRecord[],
  lookbackWindowMs = SCOREBOARD_LOOKBACK_WINDOW_MS,
): Set<string> {
  const result = new Set<string>();
  if (photos.length < 2) return result;

  const sorted = [...photos].sort(compareChronological);
  const isSb = sorted.map((p) => detectScoreboardPhoto(p).isScoreboard);

  for (let i = 0; i < sorted.length; i += 1) {
    if (!isSb[i]) continue;
    const anchor = sorted[i]!;
    const anchorTs = getPhotoStreamTimestampMs(anchor);

    for (let j = i - 1; j >= 0; j -= 1) {
      if (isSb[j]) break;
      const cand = sorted[j]!;
      const candTs = getPhotoStreamTimestampMs(cand);
      const stepBack = i - j;
      const bothHaveExifTime =
        anchor.exif.captureTimeMs !== null && cand.exif.captureTimeMs !== null;
      const hasDistinctTime =
        bothHaveExifTime || (anchorTs > 0 && candTs > 0 && anchorTs !== candTs);

      if (hasDistinctTime) {
        if (anchorTs - candTs > lookbackWindowMs) break;
      } else if (stepBack > SCOREBOARD_INDEX_LOOKBACK) {
        break;
      }
      result.add(cand.id);
    }
  }

  return result;
}
