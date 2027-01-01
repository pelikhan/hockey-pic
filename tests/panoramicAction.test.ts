import { describe, expect, it } from "vitest";
import {
  classifyShotOnGoalPhase,
  computeJointSubjectSharpness,
  detectRedGoalStructureNearAnchor,
  evaluatePanoramicAction,
  isActivePanoramicPhoto,
  resolveEffectivePanoramicAction,
  selectPanoramicVitPosePriorityIndices,
  selectPanoramicVlmAnchor,
  selectPanoramicVlmAnchorBox,
} from "../src/lib/panoramicDetection";
import { computePhotoAutoCrop } from "../src/lib/smartCrop";
import { assignBursts } from "../src/lib/sdScanner";
import { isMainPlayerOpponentByJersey, playersByJersey } from "../src/lib/teamJersey";
import { scoreAndRankAllPhotos } from "../src/lib/portfolioRanker";
import { clearAnalysis } from "../src/lib/photoAnalysis";
import { galleryHash, parseGalleryLink } from "../src/components/galleryLink";
import { SNOKING_ORGANIZATION } from "../src/types";
import {
  panoramicOverrideEdit,
  recordEdits,
  redoEdits,
  undoEdits,
} from "../src/lib/operatorEdits";
import {
  FEATURE_VERSION,
  NUMERICAL_FEATURE_NAMES,
  numericalFeatures,
} from "../src/learning/features";
import { applyLabels } from "../src/learning/decisions";
import type { CullingDecision, TrainingSample } from "../src/learning/contracts";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import {
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type BoundingBoxNormalized,
  type CandidatePlayerPose,
  type HockeyAction,
  type JerseyColor,
  type Keypoint2D,
  type PhotoRecord,
} from "../src/types";

function makeKeypoints(
  box: BoundingBoxNormalized,
  dir: 1 | -1,
  style: "shooter" | "goalie",
): Keypoint2D[] {
  const cx = (box.x1 + box.x2) / 2;
  const w = box.x2 - box.x1;
  const h = box.y2 - box.y1;
  const kps: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: cx, y: box.y1 + h * 0.5, score: 0.9 }));
  kps[0] = { x: cx + dir * w * 0.14, y: box.y1 + h * 0.12, score: 0.95 };
  kps[1] = { x: cx + dir * w * 0.18, y: box.y1 + h * 0.10, score: 0.92 };
  kps[2] = { x: cx + dir * w * 0.10, y: box.y1 + h * 0.10, score: 0.92 };
  kps[5] = { x: cx - w * 0.18, y: box.y1 + h * 0.28, score: 0.95 };
  kps[6] = { x: cx + w * 0.18, y: box.y1 + h * 0.28, score: 0.95 };
  kps[11] = { x: cx - w * 0.14, y: box.y1 + h * 0.58, score: 0.92 };
  kps[12] = { x: cx + w * 0.14, y: box.y1 + h * 0.58, score: 0.92 };
  if (style === "shooter") {
    kps[9] = { x: cx + dir * w * 0.48, y: box.y1 + h * 0.42, score: 0.94 };
    kps[10] = { x: cx + dir * w * 0.42, y: box.y1 + h * 0.48, score: 0.94 };
    kps[13] = { x: cx - w * 0.18, y: box.y1 + h * 0.78, score: 0.9 };
    kps[14] = { x: cx + w * 0.22, y: box.y1 + h * 0.76, score: 0.9 };
    kps[15] = { x: cx - w * 0.22, y: box.y1 + h * 0.96, score: 0.88 };
    kps[16] = { x: cx + w * 0.26, y: box.y1 + h * 0.95, score: 0.88 };
  } else {
    kps[9] = { x: cx - w * 0.46, y: box.y1 + h * 0.36, score: 0.94 };
    kps[10] = { x: cx + w * 0.46, y: box.y1 + h * 0.38, score: 0.94 };
    kps[13] = { x: cx - w * 0.38, y: box.y1 + h * 0.78, score: 0.92 };
    kps[14] = { x: cx + w * 0.38, y: box.y1 + h * 0.78, score: 0.92 };
    kps[15] = { x: cx - w * 0.45, y: box.y1 + h * 0.96, score: 0.9 };
    kps[16] = { x: cx + w * 0.45, y: box.y1 + h * 0.96, score: 0.9 };
  }
  return kps;
}

function makePanoramicPhoto(
  id: string,
  opts: {
    shooterColor?: JerseyColor;
    goalieColor?: JerseyColor;
    teamJersey?: JerseyColor;
    shooterSharpness?: number;
    goalieSharpness?: number;
    actions?: HockeyAction[];
    caption?: string;
    captureTimeMs?: number;
    siglipShotOnGoal?: number;
    siglipStory?: number;
    iso?: number;
    dHashHex?: string;
  } = {},
): PhotoRecord {
  const shooterBox: BoundingBoxNormalized = { x1: 0.14, y1: 0.38, x2: 0.26, y2: 0.64 };
  const goalieBox: BoundingBoxNormalized = { x1: 0.74, y1: 0.42, x2: 0.88, y2: 0.65 };
  const shooterCand: CandidatePlayerPose = {
    detectionIndex: 0,
    box: shooterBox,
    score: 0.94,
    keypoints: makeKeypoints(shooterBox, 1, "shooter"),
    jerseyColor: opts.shooterColor ?? "color",
    shootingReachScore: 84,
    goalieSaveScore: 8,
    facingDirX: 0.85,
    sharpnessPreview: opts.shooterSharpness ?? 82,
    sharpnessHiRes: opts.shooterSharpness ?? 82,
  };
  const goalieCand: CandidatePlayerPose = {
    detectionIndex: 1,
    box: goalieBox,
    score: 0.93,
    keypoints: makeKeypoints(goalieBox, -1, "goalie"),
    jerseyColor: opts.goalieColor ?? "white",
    shootingReachScore: 10,
    goalieSaveScore: 88,
    facingDirX: -0.85,
    sharpnessPreview: opts.goalieSharpness ?? 78,
    sharpnessHiRes: opts.goalieSharpness ?? 78,
  };

  const photo = buildInitialPhotoRecord(
    {
      id,
      fileName: `${id}.JPG`,
      stemKey: id,
      relativePath: `${id}.JPG`,
      lastModified: opts.captureTimeMs ?? 1_700_000_000_000,
      fileSize: 8_000_000,
    },
    "game-1",
  );
  photo.exif.width = 6000;
  photo.exif.height = 4000;
  photo.exif.iso = opts.iso ?? 1600;
  photo.exif.captureTimeMs = opts.captureTimeMs ?? 1_700_000_000_000;
  photo.teamJersey = opts.teamJersey ?? "color";
  photo.layer1 = {
    width: 6000,
    height: 4000,
    foregroundObstructionRatio: 0.03,
    opticalMotionScore: 76,
    exposureScore: 84,
    technicalQuality: 83,
    dHashHex: opts.dHashHex ?? "0000000000000000",
    dominantSwatchHex: "#204080",
  };
  photo.layer2 = {
    playerCount: 2,
    primarySubjectBox: shooterBox,
    jerseyCropBox: { x1: 0.16, y1: 0.42, x2: 0.24, y2: 0.54 },
    eyeFocusBox: { x1: 0.18, y1: 0.39, x2: 0.23, y2: 0.43 },
    primaryKeypoints: shooterCand.keypoints!,
    otherPlayerBoxes: [{ box: goalieBox, score: 0.93 }],
    candidatePoses: [shooterCand, goalieCand],
    jerseyColor: opts.shooterColor ?? "color",
    eyesVisible: true,
    faceOrientation: "profile",
    faceEyeScore: 76,
    framingType: "distant_wide",
    framingScore: 54,
    subjectSharpnessScore: opts.shooterSharpness ?? 82,
    playerSharpnessScore: opts.shooterSharpness ?? 82,
    playerFocusQuality: "tack_sharp",
    poseMovementScore: 84,
    poseAestheticScore: 80,
    poseArchetype: "shooting_reach",
    poseScores: {
      onSkates: 86,
      skatingStride: 74,
      shootingReach: 84,
      collision: 8,
      falling: 5,
      flying: 6,
      goalieSave: 12,
      celebration: 10,
    },
  };
  photo.layer3 = {
    siglipActionScore: 86,
    siglipPortraitScore: 34,
    siglipFramingScore: 78,
    siglipMoments: {
      effortScore: 88,
      goalieSaveScore: 78,
      netActionScore: 82,
      reactionScore: 22,
      panoShotOnGoalScore: opts.siglipShotOnGoal ?? 86,
      panoActionStoryScore: opts.siglipStory ?? 84,
    },
    vlmAnalyzed: true,
    vlmCoolnessScore: 82,
    vlmFaceEyesVisible: true,
    detectedPlayers: [],
    caption: opts.caption ?? "Forward fires wrist shot across the crease as goalie drops into butterfly",
    actions: opts.actions ?? ["shooting", "goalie_save"],
    needsJerseyReview: false,
    modelUsed: "qwen3-vl",
  };
  return photo;
}

describe("Panoramic Action detection, cropping, pipeline & learning", () => {
  it("detects wide shot-on-goal plays and rejects posed team photos", () => {
    const shot = makePanoramicPhoto("pano-shot");
    const analysis = evaluatePanoramicAction(shot)!;
    expect(analysis).not.toBeNull();
    expect(analysis.isCandidate).toBe(true);
    expect(analysis.shooter).not.toBeNull();
    expect(analysis.goalie).not.toBeNull();
    expect(analysis.corridor?.playDirection).toBe(1);
    expect(analysis.scoreBreakdown?.panoramicScore ?? 0).toBeGreaterThanOrEqual(70);
    expect(isActivePanoramicPhoto({ ...shot, panoramicAction: analysis })).toBe(true);

    // Posed team photo must be rejected even if multiple players are spread horizontally
    const teamPhoto = makePanoramicPhoto("team-photo", {
      actions: ["team"],
      caption: "Team lineup photo on the ice",
    });
    const teamAnalysis = evaluatePanoramicAction(teamPhoto)!;
    expect(teamAnalysis.isCandidate).toBe(false);
    expect(isActivePanoramicPhoto({ ...teamPhoto, panoramicAction: teamAnalysis })).toBe(false);
  });

  it("enforces the epistemic 'goal' guard unless explicit goal evidence exists", () => {
    const photo = makePanoramicPhoto("phase-guard", {
      actions: ["shooting", "celebration"],
      caption: "Shooter releases puck while goalie watches",
    });
    const analysis = evaluatePanoramicAction(photo)!;
    expect(analysis.phase).not.toBe("goal");

    const goalPhoto = makePanoramicPhoto("explicit-goal", {
      actions: ["goal"],
      caption: "Puck crosses the line into the back of the net for a goal",
    });
    const explicitGoal = classifyShotOnGoalPhase({
      shooter: analysis.shooter,
      goalie: analysis.goalie,
      puck: null,
      layer2: goalPhoto.layer2,
      layer3: goalPhoto.layer3,
      corridor: analysis.corridor,
      burstContext: { hasSubsequentCelebration: true },
    });
    expect(explicitGoal.phase).toBe("goal");

    // Co-present goalie must NOT shadow active shooter release or windup phases
    const releaseWithGoalie = makePanoramicPhoto("release-co-present-goalie", {
      actions: ["shooting", "goalie_save"],
    });
    releaseWithGoalie.layer3!.siglipMoments = {
      effortScore: 84,
      goalieSaveScore: 78,
      netActionScore: 82,
      reactionScore: 10,
      panoShotOnGoalScore: 88,
      panoActionStoryScore: 86,
    };
    expect(evaluatePanoramicAction(releaseWithGoalie)?.phase).toBe("release");

    const windupWithGoalie = makePanoramicPhoto("windup-co-present-goalie", {
      actions: ["shooting"],
    });
    windupWithGoalie.layer3!.siglipMoments = {
      effortScore: 70,
      goalieSaveScore: 70,
      netActionScore: 76,
      reactionScore: 6,
      panoShotOnGoalScore: 80,
      panoActionStoryScore: 78,
    };
    expect(evaluatePanoramicAction(windupWithGoalie)?.phase).toBe("windup");

    const divingGoalieSave = makePanoramicPhoto("diving-goalie-save", {
      actions: ["goalie_save"],
    });
    divingGoalieSave.layer2!.poseArchetype = "goalie_save";
    divingGoalieSave.layer3!.siglipMoments = {
      effortScore: 86,
      goalieSaveScore: 90,
      netActionScore: 84,
      reactionScore: 8,
      panoShotOnGoalScore: 86,
      panoActionStoryScore: 88,
    };
    expect(evaluatePanoramicAction(divingGoalieSave)?.phase).toBe("save");
  });

  it("protects defensive panoramic shots where an opponent shoots on our target-team goalie", () => {
    const defensive = makePanoramicPhoto("defensive-save", {
      shooterColor: "white",
      goalieColor: "color",
      teamJersey: "color",
    });
    const analysis = evaluatePanoramicAction(defensive)!;
    expect(analysis.perspective).toBe("defensive");
    const enriched: PhotoRecord = { ...defensive, panoramicAction: analysis };
    // Even though primarySubjectBox is the white-jersey opponent shooter,
    // our goalie wears "color" (target team), so it must NOT be suppressed as opponent-only!
    expect(isMainPlayerOpponentByJersey(enriched)).toBe(false);
    // VLM anchor targeting should aim at the target-team goalie anchor rather than the opponent shooter
    const vlmBox = selectPanoramicVlmAnchorBox(enriched);
    expect(vlmBox).toEqual(analysis.goalie?.box);
  });

  it("computes joint sharpness with harmonic/min-gated collapse on blurry anchors and detects red goal frames", () => {
    const bothSharp = computeJointSubjectSharpness(84, 80, "offensive", "harmonic_mean")!;
    const oneBlurry = computeJointSubjectSharpness(88, 16, "offensive", "harmonic_mean")!;
    expect(bothSharp).toBeGreaterThan(75);
    expect(oneBlurry).toBeLessThan(35);

    // Synthesize a 160x100 RGBA buffer with a bright red goalpost strip right behind the goalie
    const w = 160;
    const h = 100;
    const rgba = new Uint8ClampedArray(w * h * 4);
    rgba.fill(230); // ice white background
    for (let y = 40; y < 70; y++) {
      for (let x = 136; x < 144; x++) {
        const i = (y * w + x) * 4;
        rgba[i] = 220;
        rgba[i + 1] = 24;
        rgba[i + 2] = 28;
        rgba[i + 3] = 255;
      }
    }
    const goal = detectRedGoalStructureNearAnchor(
      rgba,
      w,
      h,
      { x1: 0.72, y1: 0.42, x2: 0.84, y2: 0.68 },
      1,
    );
    expect(goal).not.toBeNull();
    expect(goal!.confidence).toBeGreaterThan(0.35);
  });

  it("computes ultra-wide panoramic crops without clipping shooter or goalie and honors operator aspect/disable overrides", () => {
    const shot = makePanoramicPhoto("crop-shot");
    shot.panoramicAction = evaluatePanoramicAction(shot)!;
    const crop = computePhotoAutoCrop(shot, "adaptive");
    expect(crop?.applied).toBe(true);
    expect(crop?.profile).toBe("panoramic_action");
    expect(crop!.aspectRatio).toBeGreaterThanOrEqual(3.2);
    expect(crop!.aspectRatio).toBeLessThanOrEqual(5.4);
    // Zero clipping of shooter or goalie anchor boxes
    expect(crop!.rect.x1).toBeLessThanOrEqual(shot.panoramicAction.shooter!.box.x1);
    expect(crop!.rect.x2).toBeGreaterThanOrEqual(shot.panoramicAction.goalie!.box.x2);
    expect(crop!.rect.y1).toBeLessThanOrEqual(shot.panoramicAction.shooter!.box.y1);
    expect(crop!.rect.y2).toBeGreaterThanOrEqual(shot.panoramicAction.goalie!.box.y2);

    // Operator 4:1 preset override
    const preset41 = computePhotoAutoCrop(
      { ...shot, panoramicOverride: { preferredAspect: 4.0 } },
      "adaptive",
    );
    expect(preset41?.applied).toBe(true);
    expect(preset41?.aspectRatio).toBeCloseTo(4.0, 1);

    // Operator disable panoramic crop keeps full uncropped frame
    const disabled = computePhotoAutoCrop(
      { ...shot, panoramicOverride: { disablePanoramicCrop: true } },
      "adaptive",
    );
    expect(disabled?.applied).toBe(false);
    expect(disabled?.reason).toBe("disabled");
  });

  it("preserves both shot-phase and save-phase panoramic frames in burst culling", () => {
    const t0 = 1_700_000_010_000;
    const f1 = makePanoramicPhoto("burst-1-release", {
      captureTimeMs: t0,
      actions: ["shooting"],
      caption: "Forward releases shot from slot",
      dHashHex: "0000000000000000",
    });
    f1.layer2!.candidatePoses![1]!.goalieSaveScore = 45;
    f1.layer3!.siglipMoments!.goalieSaveScore = 45;
    f1.panoramicAction = evaluatePanoramicAction(f1);
    expect(f1.panoramicAction?.phase).toBe("release");

    const f2 = makePanoramicPhoto("burst-2-save", {
      captureTimeMs: t0 + 180,
      actions: ["goalie_save"],
      caption: "Goalie kicks out pad to make a diving save",
      dHashHex: "0000000000000001",
    });
    f2.layer2!.candidatePoses![0]!.shootingReachScore = 30;
    f2.layer2!.candidatePoses![1]!.goalieSaveScore = 95;
    f2.layer3!.siglipMoments!.goalieSaveScore = 92;
    f2.panoramicAction = evaluatePanoramicAction(f2);
    expect(f2.panoramicAction?.phase).toBe("save");

    const f3 = makePanoramicPhoto("burst-3-standard", {
      captureTimeMs: t0 + 360,
      actions: ["skating"],
      dHashHex: "0000000000000000",
    });
    f3.layer2!.playerSharpnessScore = 70;
    f3.layer2!.subjectSharpnessScore = 70;

    const clustered = assignBursts([f1, f2, f3], 3_000, 14, 1);
    const byId = new Map(clustered.map((p) => [p.id, p]));
    expect(byId.get("burst-1-release")?.stageStatus).not.toBe("burst_duplicate");
    expect(byId.get("burst-2-save")?.stageStatus).not.toBe("burst_duplicate");
    expect(byId.get("burst-3-standard")?.stageStatus).toBe("burst_duplicate");
  });

  it("exempts active panoramic shots from distant_wide penalty and prioritizes them in Pass 3 without mutating finalScore", () => {
    const pano = makePanoramicPhoto("rank-pano");
    pano.panoramicAction = evaluatePanoramicAction(pano);
    const plainWide = makePanoramicPhoto("rank-wide", {
      actions: ["team"],
      caption: "Team photo on ice",
    });
    plainWide.exif.captureTimeMs = pano.exif.captureTimeMs! + 30_000;
    const ranked = scoreAndRankAllPhotos(
      [pano, plainWide],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      "",
    );
    const rankedPano = ranked.photos.find((p) => p.id === "rank-pano")!;
    expect(rankedPano.selectedForGame).toBe(true);
    expect(rankedPano.panoramicAction?.isCandidate).toBe(true);
    // ViTPose priority selects both shooter and goalie indices
    const priority = selectPanoramicVitPosePriorityIndices(
      pano.layer2!.candidatePoses!.map((c) => ({
        box: c.box,
        score: c.score,
        keypoints: c.keypoints!,
      })),
      6000,
      4000,
    );
    expect(priority).toContain(0);
    expect(priority).toContain(1);
  });

  it("records, undoes, and redoes panoramic overrides cleanly and maintains hockey-3 anti-leakage", () => {
    const photo = makePanoramicPhoto("edit-pano");
    photo.panoramicAction = evaluatePanoramicAction(photo);

    const step1 = recordEdits(
      { past: [], future: [] },
      (id) => (id === photo.id ? photo : undefined),
      "Set 4:1 panoramic crop",
      [panoramicOverrideEdit(photo, { status: "confirmed", preferredAspect: 4.0 }, "adjust_panoramic_crop")],
    );
    expect(step1).not.toBeNull();
    expect(step1!.edits[0]!.patch.panoramicOverride?.preferredAspect).toBe(4.0);

    const undone = undoEdits(step1!.history);
    expect(undone).not.toBeNull();
    expect(undone!.edits[0]!.patch.panoramicOverride).toBeUndefined();

    const redone = redoEdits(undone!.history);
    expect(redone?.edits[0]!.patch.panoramicOverride?.preferredAspect).toBe(4.0);

    // hockey-3 features & strict anti-leakage
    const baseFeatures = numericalFeatures(photo);
    expect(FEATURE_VERSION).toBe("hockey-3");
    expect(baseFeatures.featureVersion).toBe("hockey-3");
    const panoIdx = NUMERICAL_FEATURE_NAMES.indexOf("panoScore");
    expect(panoIdx).toBeGreaterThan(-1);
    expect(baseFeatures.missingFeatures[panoIdx]).toBe(0);
    expect(baseFeatures.numericalFeatures[panoIdx]).toBeGreaterThan(0.6);

    const mutatedOperator: PhotoRecord = {
      ...photo,
      operatorDecision: "pick",
      starRating: 5,
      selectedForGame: true,
      globalRank: 1,
      panoramicOverride: { status: "rejected", preferredAspect: 4.0 },
    };
    expect(numericalFeatures(mutatedOperator)).toEqual(baseFeatures);

    // Panoramic learning decision actions must NOT clobber editorial pick or star rating
    const sample: TrainingSample = {
      gameId: "game-1",
      photoId: photo.id,
      features: baseFeatures,
      weight: 1,
    };
    const events: CullingDecision[] = [
      {
        id: "d1",
        schemaVersion: 1,
        timestamp: "2026-01-01T00:00:01Z",
        gameId: "game-1",
        photoId: photo.id,
        operationId: "op1",
        action: "pick",
        context: { surface: "loupe", pipelineVersion: "2.0", automaticallySelected: false },
      },
      {
        id: "d2",
        schemaVersion: 1,
        timestamp: "2026-01-01T00:00:02Z",
        gameId: "game-1",
        photoId: photo.id,
        operationId: "op2",
        action: "reject_panoramic",
        context: { surface: "loupe", pipelineVersion: "2.0", automaticallySelected: false },
      },
    ];
    const labeled = applyLabels([sample], events);
    expect(labeled[0]!.editorial).toBe(1);
    expect(labeled[0]!.technical).toBe(1);
  });

  it("preserves target-team goalie jersey on defensive panoramic plays and scales panoGeomScore in [0,1]", () => {
    const defPhoto = makePanoramicPhoto("def-jersey", {
      shooterColor: "white",
      goalieColor: "color",
      teamJersey: "color",
    });
    defPhoto.panoramicAction = evaluatePanoramicAction(defPhoto);
    const vlmAnchor = selectPanoramicVlmAnchor(defPhoto);
    expect(vlmAnchor?.jerseyColor).toBe("color");

    // Primary subject is the white opponent shooter, but VLM read our colored goalie
    defPhoto.layer3 = {
      ...defPhoto.layer3!,
      detectedPlayers: [
        {
          jerseyNumber: "31",
          confidence: 0.9,
          team: "My Team",
          isPrimary: true,
        },
      ],
    };
    const players = playersByJersey(defPhoto, "My Team");
    expect(players[0]!.team).not.toBe("Opponent");

    // panoGeomScore must not be double-divided by 100
    const feats = numericalFeatures(defPhoto);
    const geomIdx = NUMERICAL_FEATURE_NAMES.indexOf("panoGeomScore");
    expect(geomIdx).toBeGreaterThan(-1);
    expect(feats.numericalFeatures[geomIdx]).toBeGreaterThan(0.4);
  });

  it("keeps photo.panoramicAction objective across reject/undo and honors operator confirm + aspect preset", () => {
    const photo = makePanoramicPhoto("obj-preserve");
    const objective = evaluatePanoramicAction(photo)!;
    photo.panoramicAction = { ...objective, hiResVerified: true };

    const rejected: PhotoRecord = {
      ...photo,
      panoramicOverride: { status: "rejected" },
    };
    // Objective re-evaluation preserves hiResVerified and hockey-3 features
    const reEval = evaluatePanoramicAction(rejected);
    expect(reEval?.hiResVerified).toBe(true);
    expect(isActivePanoramicPhoto(rejected)).toBe(false);
    expect(resolveEffectivePanoramicAction(rejected)).toBeNull();
    expect(numericalFeatures(rejected)).toEqual(numericalFeatures(photo));

    // Confirming a 2-player non-candidate frame activates panoramic mode and honors 48:9 preset
    const falseNeg = makePanoramicPhoto("false-neg-confirm");
    falseNeg.layer2!.candidatePoses![0]!.box = { x1: 0.36, y1: 0.42, x2: 0.46, y2: 0.64 };
    falseNeg.layer2!.candidatePoses![1]!.box = { x1: 0.54, y1: 0.42, x2: 0.64, y2: 0.64 };
    falseNeg.panoramicAction = evaluatePanoramicAction(falseNeg);
    expect(falseNeg.panoramicAction?.isCandidate).toBe(false);

    const confirmed: PhotoRecord = {
      ...falseNeg,
      panoramicOverride: { status: "confirmed", preferredAspect: 48 / 9 },
    };
    expect(isActivePanoramicPhoto(confirmed)).toBe(true);
    const effective = resolveEffectivePanoramicAction(confirmed);
    expect(effective?.isCandidate).toBe(true);
    const crop = computePhotoAutoCrop(confirmed, "adaptive");
    expect(crop?.applied).toBe(true);
    expect(crop?.profile).toBe("panoramic_action");

    // galleryLink supports panoramic filter/sort and clearAnalysis clears panoramicAction
    const link = {
      organization: SNOKING_ORGANIZATION.id,
      game: null,
      filter: "panoramic" as const,
      sort: "panoramic" as const,
      photo: null,
    };
    const hash = galleryHash(link);
    expect(parseGalleryLink(hash)).toEqual(link);
    expect(clearAnalysis(photo).panoramicAction).toBeNull();
  });
});
