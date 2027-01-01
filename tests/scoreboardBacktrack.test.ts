import { describe, expect, it } from "vitest";
import { computeLayer1MetricsFromRgba } from "../src/lib/imageMetrics";
import {
  analyzeScoreboardBacktracking,
  collectPreScoreboardPhotoIds,
  detectScoreboardPhoto,
  SCOREBOARD_LOOKBACK_WINDOW_MS,
} from "../src/lib/scoreboardBacktrack";
import { scoreAndRankAllPhotos } from "../src/lib/portfolioRanker";
import {
  selectLayer3VlmCandidates,
  selectPreSiglipCandidates,
} from "../src/pipeline/recoveryPlanner";
import {
  applyEdits,
  EMPTY_OPERATOR_HISTORY,
  recordEdits,
  scoreboardOverrideEdit,
  undoEdits,
} from "../src/lib/operatorEdits";
import {
  DEFAULT_GALLERY_VIEW,
  filterAndSortPhotos,
} from "../src/components/photoPresentation";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import {
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type ExifMetadata,
  type HockeyAction,
  type HockeyPoseArchetype,
  type PhotoRecord,
  type PoseArchetypeScores,
  type SiglipMomentScores,
} from "../src/types";

const EMPTY_EXIF: ExifMetadata = {
  captureTimeMs: null,
  exposureTimeSec: null,
  shutterLabel: null,
  fNumber: null,
  iso: null,
  focalLengthMm: null,
  orientation: 1,
  cameraModel: null,
  width: null,
  height: null,
};

function makeSolidRgba(
  width: number,
  height: number,
  r: number,
  g: number,
  b: number,
): Uint8ClampedArray {
  const rgba = new Uint8ClampedArray(width * height * 4);
  for (let i = 0; i < width * height; i += 1) {
    rgba[i * 4] = r;
    rgba[i * 4 + 1] = g;
    rgba[i * 4 + 2] = b;
    rgba[i * 4 + 3] = 255;
  }
  return rgba;
}

/**
 * Draws a synthetic arena LED scoreboard: dark matte cabinet filling most of the frame
 * with glowing red, amber, green, and bright white 7-segment digital blocks.
 */
function makeSyntheticScoreboardRgba(width = 160, height = 120): Uint8ClampedArray {
  const rgba = makeSolidRgba(width, height, 18, 22, 26);

  const fillRect = (
    x0: number,
    y0: number,
    w: number,
    h: number,
    r: number,
    g: number,
    b: number,
  ) => {
    for (let y = Math.max(0, y0); y < Math.min(height, y0 + h); y += 1) {
      for (let x = Math.max(0, x0); x < Math.min(width, x0 + w); x += 1) {
        const idx = (y * width + x) * 4;
        rgba[idx] = r;
        rgba[idx + 1] = g;
        rgba[idx + 2] = b;
        rgba[idx + 3] = 255;
      }
    }
  };

  // Draw glowing 7-segment digits (clock in amber, home/away scores in red, period in green, labels in white)
  const drawSevenSegDigit = (
    ox: number,
    oy: number,
    r: number,
    g: number,
    b: number,
  ) => {
    // Top, middle, bottom horizontal bars + left/right vertical bars
    fillRect(ox + 2, oy, 10, 2, r, g, b);
    fillRect(ox + 2, oy + 9, 10, 2, r, g, b);
    fillRect(ox + 2, oy + 18, 10, 2, r, g, b);
    fillRect(ox, oy + 2, 2, 7, r, g, b);
    fillRect(ox + 12, oy + 2, 2, 7, r, g, b);
    fillRect(ox, oy + 11, 2, 7, r, g, b);
    fillRect(ox + 12, oy + 11, 2, 7, r, g, b);
  };

  // Period clock digits (amber LEDs)
  drawSevenSegDigit(38, 18, 255, 190, 20);
  drawSevenSegDigit(58, 18, 255, 190, 20);
  fillRect(78, 23, 3, 3, 255, 190, 20);
  fillRect(78, 31, 3, 3, 255, 190, 20);
  drawSevenSegDigit(86, 18, 255, 190, 20);
  drawSevenSegDigit(106, 18, 255, 190, 20);

  // Home / Visitor score digits (red LEDs)
  drawSevenSegDigit(24, 58, 255, 32, 24);
  drawSevenSegDigit(120, 58, 255, 32, 24);

  // Period indicator (green LED) + penalty clock digits (amber)
  drawSevenSegDigit(72, 58, 35, 245, 70);
  drawSevenSegDigit(42, 90, 255, 175, 18);
  drawSevenSegDigit(96, 90, 255, 175, 18);

  // Crisp white painted headers ("HOME", "GUEST", "PERIOD")
  for (let x = 20; x <= 44; x += 4) {
    fillRect(x, 48, 2, 5, 235, 240, 245);
  }
  for (let x = 114; x <= 138; x += 4) {
    fillRect(x, 48, 2, 5, 235, 240, 245);
  }

  return rgba;
}

const DEFAULT_POSE_SCORES: PoseArchetypeScores = {
  onSkates: 72,
  skatingStride: 68,
  shootingReach: 25,
  collision: 12,
  falling: 8,
  flying: 5,
  goalieSave: 5,
  celebration: 10,
};

function makePhoto(
  id: string,
  captureTimeMs: number,
  opts: {
    fileName?: string;
    burstId?: string;
    burstIndex?: number;
    burstSize?: number;
    sharpness?: number;
    scoreboardLikelihood?: number;
    playerCount?: number;
    framingType?: NonNullable<PhotoRecord["layer2"]>["framingType"];
    poseArchetype?: HockeyPoseArchetype;
    poseScores?: Partial<PoseArchetypeScores>;
    hasReferee?: boolean;
    actions?: HockeyAction[];
    caption?: string;
    vlmCoolnessScore?: number;
    siglipMoments?: Partial<SiglipMomentScores>;
    operatorDecision?: PhotoRecord["operatorDecision"];
    operatorWrongTeam?: boolean;
    scoreboardOverride?: PhotoRecord["scoreboardOverride"];
    jerseyNumber?: string;
    isTargetTeam?: boolean;
  } = {},
): PhotoRecord {
  const fileName = opts.fileName ?? `${id}.JPG`;
  const photo = buildInitialPhotoRecord(
    {
      id,
      stemKey: id.toLowerCase(),
      fileName,
      relativePath: `DCIM/${fileName}`,
      fileSize: 4_000_000,
      lastModified: captureTimeMs,
    },
    "test-session",
  );
  photo.exif = {
    ...EMPTY_EXIF,
    captureTimeMs,
    iso: 3200,
    exposureTimeSec: 1 / 1250,
    shutterLabel: "1/1250",
    fNumber: 2.8,
    width: 6000,
    height: 4000,
  };
  photo.burstId = opts.burstId ?? `burst-${id}`;
  photo.burstIndex = opts.burstIndex ?? 0;
  photo.burstSize = opts.burstSize ?? 1;
  photo.operatorDecision = opts.operatorDecision ?? "auto";
  photo.operatorWrongTeam = opts.operatorWrongTeam;
  photo.scoreboardOverride = opts.scoreboardOverride;

  const sharpness = opts.sharpness ?? 78;
  photo.layer1 = {
    width: 6000,
    height: 4000,
    exposureScore: 80,
    dHashHex: id.padEnd(16, "a").slice(0, 16),
    dominantSwatchHex: "#1c6b36",
    technicalQuality: sharpness,
    opticalMotionScore: 68,
    scoreboardLikelihood: opts.scoreboardLikelihood ?? 0,
  };

  const playerCount = opts.playerCount ?? 1;
  const primarySubjectBox =
    playerCount > 0 ? { x1: 0.34, y1: 0.22, x2: 0.64, y2: 0.86 } : null;
  photo.layer2 = {
    playerCount,
    primarySubjectBox,
    jerseyCropBox: primarySubjectBox,
    eyeFocusBox:
      playerCount > 0 ? { x1: 0.44, y1: 0.24, x2: 0.54, y2: 0.36 } : null,
    otherPlayerBoxes: opts.hasReferee
      ? [
          {
            box: { x1: 0.72, y1: 0.2, x2: 0.88, y2: 0.82 },
            score: 0.9,
            isReferee: true,
          },
        ]
      : [],
    framingType:
      opts.framingType ?? (playerCount === 0 ? "no_subject" : "whole_body"),
    framingScore: playerCount === 0 ? 10 : 80,
    eyesVisible: playerCount > 0,
    faceOrientation: playerCount > 0 ? "frontal" : "unknown",
    faceEyeScore: playerCount > 0 ? 78 : 0,
    poseMovementScore: playerCount > 0 ? 74 : 8,
    subjectSharpnessScore: sharpness,
    torsoSharpnessScore: sharpness,
    playerFocusQuality: sharpness < 42 ? "blurry" : "sharp",
    poseArchetype: opts.poseArchetype ?? (playerCount === 0 ? "unknown" : "skating_stride"),
    poseScores: {
      ...DEFAULT_POSE_SCORES,
      ...(opts.poseScores ?? {}),
    },
    primaryKeypoints: [],
  };

  if (opts.actions || opts.caption || opts.siglipMoments || opts.vlmCoolnessScore !== undefined) {
    photo.layer3 = {
      modelUsed: "test-vlm",
      vlmAnalyzed: Boolean(opts.actions || opts.caption || opts.vlmCoolnessScore !== undefined),
      detectedPlayers:
        opts.jerseyNumber
          ? [
              {
                jerseyNumber: opts.jerseyNumber,
                team: opts.isTargetTeam === false ? "Opponent" : "Thunderbirds",
                confidence: 0.92,
                isPrimary: true,
              },
            ]
          : [],
      actions: opts.actions ?? ["skating"],
      caption: opts.caption ?? "",
      vlmCoolnessScore: opts.vlmCoolnessScore ?? 72,
      vlmFaceEyesVisible: playerCount > 0,
      needsJerseyReview: false,
      siglipActionScore: 70,
      siglipPortraitScore: 60,
      siglipFramingScore: 72,
      siglipMoments: opts.siglipMoments
        ? {
            effortScore: 50,
            reactionScore: 45,
            goalieSaveScore: 30,
            netActionScore: 35,
            scoreboardScore: 15,
            penaltyScore: 20,
            ...opts.siglipMoments,
          }
        : undefined,
    };
  }

  if (opts.jerseyNumber) {
    photo.matchedPlayers = [
      {
        jerseyNumber: opts.jerseyNumber,
        playerName: opts.isTargetTeam === false ? "Opponent Skater" : "Claire Tremblay",
        team: opts.isTargetTeam === false ? "Opponent" : "Thunderbirds",
        confidence: 0.92,
        isTargetTeam: opts.isTargetTeam !== false,
        isPrimary: true,
        source: "vlm",
      },
    ];
  }

  photo.stageStatus = "layer3_scored";
  return photo;
}

describe("Scoreboard detection & chronological event backtracking", () => {
  it("detects dark LED arena scoreboards in Layer 1 while rejecting ice, solid black, and bright white frames", () => {
    const scoreboard = computeLayer1MetricsFromRgba(
      makeSyntheticScoreboardRgba(160, 120),
      160,
      120,
      EMPTY_EXIF,
    );
    const brightIce = computeLayer1MetricsFromRgba(
      makeSolidRgba(160, 120, 215, 225, 238),
      160,
      120,
      EMPTY_EXIF,
    );
    const solidBlack = computeLayer1MetricsFromRgba(
      makeSolidRgba(160, 120, 10, 10, 12),
      160,
      120,
      EMPTY_EXIF,
    );
    const solidWhite = computeLayer1MetricsFromRgba(
      makeSolidRgba(160, 120, 248, 248, 248),
      160,
      120,
      EMPTY_EXIF,
    );

    expect(scoreboard.scoreboardLikelihood ?? 0).toBeGreaterThanOrEqual(58);
    expect(brightIce.scoreboardLikelihood ?? 0).toBeLessThan(15);
    expect(solidBlack.scoreboardLikelihood ?? 0).toBeLessThan(15);
    expect(solidWhite.scoreboardLikelihood ?? 0).toBeLessThan(15);
  });

  it("requires 0 players for Layer-1-only scoreboard detection and honors VLM, SigLIP, and operator overrides", () => {
    const baseMs = 1_710_000_000_000;
    const ledEmpty = makePhoto("SB_LED", baseMs, {
      playerCount: 0,
      scoreboardLikelihood: 72,
    });
    const darkJerseyPlayer = makePhoto("DARK_JERSEY", baseMs + 1000, {
      playerCount: 1,
      scoreboardLikelihood: 78,
    });
    const siglipScoreboard = makePhoto("SB_SIGLIP", baseMs + 2000, {
      playerCount: 0,
      scoreboardLikelihood: 30,
      siglipMoments: { scoreboardScore: 84 },
    });
    const vlmScoreboard = makePhoto("SB_VLM", baseMs + 3000, {
      playerCount: 0,
      scoreboardLikelihood: 20,
      actions: ["scoreboard"],
      caption: "Arena LED scoreboard showing 3-2 score and penalty clock",
    });
    const rejectedOverride = makePhoto("SB_REJECTED", baseMs + 4000, {
      playerCount: 0,
      scoreboardLikelihood: 90,
      actions: ["scoreboard"],
      scoreboardOverride: "rejected",
    });
    const confirmedOverride = makePhoto("SB_CONFIRMED", baseMs + 5000, {
      playerCount: 1,
      scoreboardLikelihood: 5,
      scoreboardOverride: "confirmed",
    });

    expect(detectScoreboardPhoto(ledEmpty)).toMatchObject({
      isScoreboard: true,
      source: "visual_led",
    });
    expect(detectScoreboardPhoto(darkJerseyPlayer).isScoreboard).toBe(false);
    expect(detectScoreboardPhoto(siglipScoreboard)).toMatchObject({
      isScoreboard: true,
      source: "siglip",
    });
    expect(detectScoreboardPhoto(vlmScoreboard)).toMatchObject({
      isScoreboard: true,
      source: "vlm",
      captionHint: "penalty",
    });
    expect(detectScoreboardPhoto(rejectedOverride).isScoreboard).toBe(false);
    expect(detectScoreboardPhoto(confirmedOverride)).toMatchObject({
      isScoreboard: true,
      source: "operator",
    });
  });

  it("backtracks from a post-goal scoreboard shot to locate goal shots and celebrations while ignoring stale skating", () => {
    const t0 = 1_710_000_000_000;
    const oldSkating = makePhoto("IMG_001", t0 - SCOREBOARD_LOOKBACK_WINDOW_MS - 30_000, {
      actions: ["skating"],
      poseArchetype: "skating_stride",
    });
    const goalShot = makePhoto("IMG_002", t0 - 18_000, {
      actions: ["shooting"],
      caption: "Forward firing a wrist shot toward the top corner past the goalie",
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 88 },
      siglipMoments: { effortScore: 84, netActionScore: 82 },
    });
    const celebration = makePhoto("IMG_003", t0 - 8_000, {
      actions: ["celebration"],
      caption: "Teammates raising arms in a goal celebration hug",
      poseArchetype: "celebration",
      poseScores: { celebration: 92 },
      siglipMoments: { reactionScore: 88 },
    });
    // Consecutive 2-frame scoreboard burst should collapse into 1 event
    const sb1 = makePhoto("IMG_004", t0, {
      playerCount: 0,
      scoreboardLikelihood: 76,
    });
    const sb2 = makePhoto("IMG_005", t0 + 1_200, {
      playerCount: 0,
      scoreboardLikelihood: 74,
    });

    const result = analyzeScoreboardBacktracking([
      oldSkating,
      goalShot,
      celebration,
      sb1,
      sb2,
    ]);

    const distinctEventIds = new Set(
      [...result.anchorsById.values()].map((a) => a.eventId),
    );
    expect(distinctEventIds.size).toBe(1);
    expect(result.anchorsById.get("IMG_004")?.linkedPhotoCount).toBe(2);
    expect(result.anchorsById.get("IMG_005")?.eventId).toBe(
      result.anchorsById.get("IMG_004")?.eventId,
    );

    expect(result.backtracksById.get("IMG_001")).toBeUndefined();
    const shotBt = result.backtracksById.get("IMG_002");
    const celebBt = result.backtracksById.get("IMG_003");
    expect(shotBt?.eventKind).toBe("goal_shot");
    expect(shotBt?.rankingBonus).toBeGreaterThan(3);
    expect(shotBt?.secondsBeforeScoreboard).toBe(18);
    expect(celebBt?.eventKind).toBe("goal_celebration");
    expect(celebBt?.rankingBonus).toBeGreaterThan(3);
    expect(celebBt?.secondsBeforeScoreboard).toBe(8);
  });

  it("backtracks from a scoreboard photo to locate penalty plays with referee / collision cues", () => {
    const t0 = 1_710_000_200_000;
    const penaltyPlay = makePhoto("IMG_P1", t0 - 14_000, {
      actions: ["penalty", "checking"],
      caption: "Referee raises arm to call tripping penalty after hard collision near boards",
      poseArchetype: "collision",
      poseScores: { collision: 86, falling: 78 },
      hasReferee: true,
      siglipMoments: { penaltyScore: 86 },
    });
    const scoreboard = makePhoto("IMG_SB_PEN", t0, {
      playerCount: 0,
      scoreboardLikelihood: 68,
      actions: ["scoreboard"],
      caption: "Arena scoreboard showing 2:00 penalty clock",
    });

    const result = analyzeScoreboardBacktracking([penaltyPlay, scoreboard]);
    const penBt = result.backtracksById.get("IMG_P1");
    expect(penBt).toBeDefined();
    expect(penBt?.eventKind).toBe("penalty");
    expect(penBt?.rankingBonus).toBeGreaterThan(4);
    expect(result.anchorsById.get("IMG_SB_PEN")?.inferredEventKind).toBe("penalty");
  });

  it("stops backtracking at an earlier scoreboard event and enforces blurry, rejected, opponent, and burst caps", () => {
    const t0 = 1_710_000_500_000;
    const earlierGoal = makePhoto("EARLY_GOAL", t0 - 45_000, {
      actions: ["shooting"],
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 85 },
      siglipMoments: { netActionScore: 84 },
    });
    const sbEarly = makePhoto("SB_1", t0 - 30_000, {
      playerCount: 0,
      scoreboardLikelihood: 74,
    });
    const blurryShot = makePhoto("BLURRY_SHOT", t0 - 20_000, {
      sharpness: 25,
      actions: ["shooting"],
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 90 },
    });
    const rejectedShot = makePhoto("REJECTED_SHOT", t0 - 18_000, {
      operatorDecision: "reject",
      actions: ["shooting"],
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 90 },
    });
    const opponentShot = makePhoto("OPP_SHOT", t0 - 15_000, {
      operatorWrongTeam: true,
      jerseyNumber: "88",
      isTargetTeam: false,
      actions: ["shooting"],
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 90 },
      siglipMoments: { netActionScore: 85 },
    });
    const latePenalty = makePhoto("LATE_PEN", t0 - 10_000, {
      actions: ["penalty"],
      poseArchetype: "collision",
      poseScores: { collision: 88 },
      hasReferee: true,
      siglipMoments: { penaltyScore: 84 },
    });
    const sbLate = makePhoto("SB_2", t0, {
      playerCount: 0,
      scoreboardLikelihood: 76,
    });

    const result = analyzeScoreboardBacktracking([
      earlierGoal,
      sbEarly,
      blurryShot,
      rejectedShot,
      opponentShot,
      latePenalty,
      sbLate,
    ]);

    // Earlier goal links ONLY to SB_1, never stolen by SB_2
    expect(result.backtracksById.get("EARLY_GOAL")?.anchorPhotoId).toBe("SB_1");
    expect(result.backtracksById.get("LATE_PEN")?.anchorPhotoId).toBe("SB_2");
    // Blurry and rejected frames are never boosted
    expect(result.backtracksById.get("BLURRY_SHOT")).toBeUndefined();
    expect(result.backtracksById.get("REJECTED_SHOT")).toBeUndefined();
    // Opponent-dominant frames get zero ranking bonus
    const oppBt = result.backtracksById.get("OPP_SHOT");
    expect(oppBt?.rankingBonus ?? 0).toBe(0);
  });

  it("elevates backtracked goal shots in Layer 4 scoreAndRankAllPhotos while keeping the scoreboard photo itself unpicked", () => {
    const t0 = 1_710_000_900_000;
    const routineSkating1 = makePhoto("SKATE_1", t0 - 300_000, {
      sharpness: 84,
      vlmCoolnessScore: 76,
      actions: ["skating"],
      jerseyNumber: "14",
    });
    const routineSkating2 = makePhoto("SKATE_2", t0 - 240_000, {
      sharpness: 83,
      vlmCoolnessScore: 75,
      actions: ["skating"],
      jerseyNumber: "14",
    });
    const goalShot = makePhoto("GOAL_SHOT", t0 - 12_000, {
      sharpness: 76,
      vlmCoolnessScore: 72,
      actions: ["shooting"],
      caption: "Wrist shot flying into the top corner of the net for a goal",
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 88 },
      siglipMoments: { effortScore: 84, netActionScore: 85 },
      jerseyNumber: "14",
    });
    const scoreboard = makePhoto("SCOREBOARD", t0, {
      scoreboardLikelihood: 78,
      sharpness: 82,
      scoreboardOverride: "confirmed",
    });

    const config = {
      ...DEFAULT_PORTFOLIO_CONFIG,
      targetCount: 2,
      preferredMinPerPlayer: 0,
      minPortraitsPerPlayer: 0,
      minBodyPerPlayer: 0,
    };
    const withoutSb = scoreAndRankAllPhotos(
      [routineSkating1, routineSkating2, goalShot],
      DEFAULT_SCORING_WEIGHTS,
      [],
      config,
      "Thunderbirds",
    );
    const withSb = scoreAndRankAllPhotos(
      [routineSkating1, routineSkating2, goalShot, scoreboard],
      DEFAULT_SCORING_WEIGHTS,
      [],
      config,
      "Thunderbirds",
    );

    const shotWithout = withoutSb.photos.find((p) => p.id === "GOAL_SHOT")!;
    const shotWith = withSb.photos.find((p) => p.id === "GOAL_SHOT")!;
    const sbRanked = withSb.photos.find((p) => p.id === "SCOREBOARD")!;

    expect(shotWithout.scoreboardBacktrack).toBeNull();
    expect(shotWith.scoreboardBacktrack?.eventKind).toBe("goal_shot");
    expect(shotWith.finalScore).toBeGreaterThan(shotWithout.finalScore + 3);
    expect(shotWith.globalRank).toBe(1);
    expect(shotWith.selectedForGame).toBe(true);
    // The scoreboard photo itself is a bookmark and must not displace action photos in Top N
    expect(sbRanked.scoreboardAnchor).not.toBeNull();
    expect(sbRanked.selectedForGame).toBe(false);

    const withSpareSlot = scoreAndRankAllPhotos(
      [routineSkating1, routineSkating2, goalShot, scoreboard],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...config, targetCount: 4 },
      "Thunderbirds",
    );
    expect(withSpareSlot.selectedPhotos).toHaveLength(3);
    expect(withSpareSlot.selectedPhotos.map((p) => p.id)).not.toContain("SCOREBOARD");
  });

  it("prioritizes pre-scoreboard frames in pre-SigLIP and Layer 3 VLM candidate selection", () => {
    const t0 = 1_710_001_200_000;
    const routine1 = makePhoto("ROUTINE_1", t0 - 300_000, { sharpness: 76 });
    const routine2 = makePhoto("ROUTINE_2", t0 - 250_000, { sharpness: 76 });
    const preGoal = makePhoto("PRE_GOAL", t0 - 10_000, { sharpness: 75 });
    const scoreboard = makePhoto("SB_PRE", t0, {
      playerCount: 0,
      scoreboardLikelihood: 76,
    });
    const stream = [routine1, routine2, preGoal, scoreboard];

    const preIds = collectPreScoreboardPhotoIds(stream);
    expect(preIds.has("PRE_GOAL")).toBe(true);
    expect(preIds.has("ROUTINE_1")).toBe(false);

    const siglipTop1 = selectPreSiglipCandidates(stream, 1);
    expect(siglipTop1.map((p) => p.id)).toEqual(["PRE_GOAL"]);

    const vlmTop1 = selectLayer3VlmCandidates(stream, 1);
    expect(vlmTop1.map((p) => p.id)).toEqual(["PRE_GOAL"]);
  });

  it("supports undoable operator scoreboardOverride edits and gallery search terms", () => {
    const t0 = 1_710_001_500_000;
    const shot = makePhoto("SHOT_UI", t0 - 9_000, {
      actions: ["shooting"],
      poseArchetype: "shooting_reach",
      poseScores: { shootingReach: 88 },
      siglipMoments: { netActionScore: 84 },
    });
    const manualSb = makePhoto("MANUAL_SB", t0, {
      playerCount: 0,
      scoreboardLikelihood: 20, // Below auto threshold until operator confirms
    });

    const step = recordEdits(
      EMPTY_OPERATOR_HISTORY,
      (id) => [shot, manualSb].find((p) => p.id === id),
      "Confirm scoreboard",
      [scoreboardOverrideEdit(manualSb, "confirmed")],
    );
    expect(step).not.toBeNull();

    const updated = applyEdits([shot, manualSb], step!.edits, (p) => p.matchedPlayers);
    const ranked = scoreAndRankAllPhotos(
      updated,
      DEFAULT_SCORING_WEIGHTS,
      [],
      DEFAULT_PORTFOLIO_CONFIG,
      "Thunderbirds",
    );

    const goalResults = filterAndSortPhotos(ranked.photos, {
      ...DEFAULT_GALLERY_VIEW,
      filter: "all",
      query: "goal shot",
    });
    expect(goalResults.map((p) => p.id)).toEqual(["SHOT_UI"]);

    const sbResults = filterAndSortPhotos(ranked.photos, {
      ...DEFAULT_GALLERY_VIEW,
      filter: "all",
      query: "scoreboard",
    });
    expect(sbResults.map((p) => p.id)).toContain("MANUAL_SB");

    const undone = undoEdits(step!.history);
    expect(undone).not.toBeNull();
    const reverted = applyEdits(updated, undone!.edits, (p) => p.matchedPlayers);
    expect(reverted.find((p) => p.id === "MANUAL_SB")?.scoreboardOverride).toBeUndefined();
  });
});
