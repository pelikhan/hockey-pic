import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_GALLERY_VIEW,
  filterAndSortPhotos,
  formatGroupBadge,
  photoMatchesGroupFilter,
} from "../src/components/photoPresentation";
import { applyLabels, captureDecisions } from "../src/learning/decisions";
import {
  FEATURE_VERSION,
  LEGACY_FEATURE_VERSION,
  migratePhotoFeatures,
  NUMERICAL_FEATURE_NAMES,
  numericalFeatures,
} from "../src/learning/features";
import {
  analyzeGroupInteraction,
  applyGroupSubjectSharpness,
  computeGroupRankingBonus,
  fuseGroupSemanticsAndTeam,
  type GroupCandidateInput,
} from "../src/lib/groupInteraction";
import {
  applyEdits,
  EMPTY_OPERATOR_HISTORY,
  groupAutoCropEdit,
  groupCategoryEdit,
  groupExceptionalEdit,
  groupExcludeSubjectEdit,
  groupSetPrimaryEdit,
  recordEdits,
  undoEdits,
} from "../src/lib/operatorEdits";
import { scoreAndRankAllPhotos } from "../src/lib/portfolioRanker";
import {
  evaluatePlayerSharpnessOnRgba,
  evaluatePoseAndFraming,
} from "../src/lib/poseScoring";
import { assignBursts } from "../src/lib/sdScanner";
import { computePhotoAutoCrop } from "../src/lib/smartCrop";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import { selectPreSiglipCandidates } from "../src/pipeline/recoveryPlanner";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type BoundingBoxNormalized,
  type GroupInteractionAnalysis,
  type Keypoint2D,
  type PhotoRecord,
  type PoseDetection,
} from "../src/types";

function makeKeypoints(
  box: BoundingBoxNormalized,
  options?: {
    facing?: "camera" | "right" | "left" | "away";
    raisedArms?: boolean;
    reachRight?: boolean;
    reachLeft?: boolean;
    eyeScore?: number;
  },
): Keypoint2D[] {
  const cx = (box.x1 + box.x2) / 2;
  const w = box.x2 - box.x1;
  const h = box.y2 - box.y1;
  const facing = options?.facing ?? "camera";
  const eyeScore = options?.eyeScore ?? 0.92;
  const noseX =
    facing === "right" ? cx + w * 0.14 : facing === "left" ? cx - w * 0.14 : cx;
  const noseScore = facing === "away" ? 0.05 : 0.95;
  const lEyeScore = facing === "away" ? 0.04 : facing === "right" ? 0.25 : eyeScore;
  const rEyeScore = facing === "away" ? 0.04 : facing === "left" ? 0.25 : eyeScore;

  const headY = box.y1 + h * 0.12;
  const shY = box.y1 + h * 0.27;
  const hipY = box.y1 + h * 0.56;
  const kneeY = box.y1 + h * 0.77;
  const ankleY = box.y1 + h * 0.95;

  const lWrist = options?.raisedArms
    ? { x: cx - w * 0.30, y: box.y1 - h * 0.08, score: 0.9 }
    : options?.reachLeft
      ? { x: box.x1 - w * 0.25, y: shY + h * 0.05, score: 0.9 }
      : { x: cx - w * 0.22, y: hipY - h * 0.04, score: 0.85 };
  const rWrist = options?.raisedArms
    ? { x: cx + w * 0.30, y: box.y1 - h * 0.08, score: 0.9 }
    : options?.reachRight
      ? { x: box.x2 + w * 0.25, y: shY + h * 0.05, score: 0.9 }
      : { x: cx + w * 0.22, y: hipY - h * 0.04, score: 0.85 };

  return [
    { x: noseX, y: headY, score: noseScore }, // 0 nose
    { x: cx - w * 0.06, y: headY - h * 0.02, score: lEyeScore }, // 1 lEye
    { x: cx + w * 0.06, y: headY - h * 0.02, score: rEyeScore }, // 2 rEye
    { x: cx - w * 0.12, y: headY, score: 0.85 }, // 3 lEar
    { x: cx + w * 0.12, y: headY, score: 0.85 }, // 4 rEar
    { x: cx - w * 0.22, y: shY, score: 0.94 }, // 5 lShoulder
    { x: cx + w * 0.22, y: shY, score: 0.94 }, // 6 rShoulder
    { x: cx - w * 0.28, y: options?.raisedArms ? headY : (shY + hipY) / 2, score: 0.88 }, // 7 lElbow
    { x: cx + w * 0.28, y: options?.raisedArms ? headY : (shY + hipY) / 2, score: 0.88 }, // 8 rElbow
    lWrist, // 9 lWrist
    rWrist, // 10 rWrist
    { x: cx - w * 0.16, y: hipY, score: 0.92 }, // 11 lHip
    { x: cx + w * 0.16, y: hipY, score: 0.92 }, // 12 rHip
    { x: cx - w * 0.18, y: kneeY, score: 0.88 }, // 13 lKnee
    { x: cx + w * 0.18, y: kneeY, score: 0.88 }, // 14 rKnee
    { x: cx - w * 0.16, y: ankleY, score: 0.85 }, // 15 lAnkle
    { x: cx + w * 0.16, y: ankleY, score: 0.85 }, // 16 rAnkle
  ];
}

function makeCandidate(
  detectionIndex: number,
  box: BoundingBoxNormalized,
  overrides?: Partial<GroupCandidateInput> & {
    facing?: "camera" | "right" | "left" | "away";
    raisedArms?: boolean;
    reachRight?: boolean;
    reachLeft?: boolean;
    sharpnessScore?: number;
  },
): GroupCandidateInput {
  const kp = overrides?.keypoints ?? makeKeypoints(box, overrides);
  const sharpScore = overrides?.sharpnessScore ?? 78;
  return {
    detectionIndex,
    box,
    score: overrides?.score ?? 0.94,
    keypoints: kp,
    refinedWithVitPose: overrides?.refinedWithVitPose ?? true,
    eyeFocusBox: overrides?.eyeFocusBox ?? {
      x1: box.x1 + (box.x2 - box.x1) * 0.25,
      y1: box.y1 + (box.y2 - box.y1) * 0.04,
      x2: box.x2 - (box.x2 - box.x1) * 0.25,
      y2: box.y1 + (box.y2 - box.y1) * 0.26,
    },
    jerseyCropBox: overrides?.jerseyCropBox ?? {
      x1: box.x1 + (box.x2 - box.x1) * 0.15,
      y1: box.y1 + (box.y2 - box.y1) * 0.22,
      x2: box.x2 - (box.x2 - box.x1) * 0.15,
      y2: box.y1 + (box.y2 - box.y1) * 0.58,
    },
    faceEyeScore: overrides?.faceEyeScore ?? (overrides?.facing === "away" ? 15 : 86),
    eyesVisible: overrides?.eyesVisible ?? overrides?.facing !== "away",
    faceOrientation:
      overrides?.faceOrientation ??
      (overrides?.facing === "away"
        ? "away"
        : overrides?.facing === "left" || overrides?.facing === "right"
          ? "three_quarter"
          : "frontal"),
    framingType: overrides?.framingType ?? "three_quarter",
    poseArchetype: overrides?.poseArchetype ?? "skating_stride",
    poseMovementScore: overrides?.poseMovementScore ?? 58,
    poseAestheticScore: overrides?.poseAestheticScore ?? 74,
    jerseyColor: overrides?.jerseyColor ?? "color",
    playerExposureScore: overrides?.playerExposureScore ?? 82,
    sharpness: overrides?.sharpness ?? {
      playerSharpnessScore: sharpScore,
      headSharpnessScore: sharpScore,
      eyeDetailScore: sharpScore,
      torsoSharpnessScore: sharpScore - 2,
      subjectSharpnessScore: sharpScore,
      subjectFocusRatio: 1.8,
      subjectBackgroundBlurRatio: 1.6,
      playerFocusQuality: sharpScore >= 60 ? "tack_sharp" : sharpScore >= 44 ? "sharp" : "blurry",
      sharpnessChecked: true,
    },
    isPrimary: overrides?.isPrimary,
  };
}

function makePhoto(
  id: string,
  groupInteraction?: GroupInteractionAnalysis,
  overrides?: Partial<PhotoRecord>,
): PhotoRecord {
  const base = buildInitialPhotoRecord(
    {
      id,
      fileName: `${id}.JPG`,
      stemKey: id,
      relativePath: `${id}.JPG`,
      lastModified: 1_700_000_000_000,
      fileSize: 2_000_000,
    },
    "game-1",
  );
  base.layer1 = {
    width: 3000,
    height: 2000,
    exposureScore: 82,
    foregroundObstructionRatio: 0.02,
    opticalMotionScore: 22,
    dHashHex: id.padEnd(16, "0").slice(0, 16),
    dominantSwatchHex: "#1c3366",
    technicalQuality: 80,
  };
  base.layer2 = {
    playerCount: groupInteraction ? groupInteraction.subjects.length : 1,
    primarySubjectBox: groupInteraction?.subjects[0]?.box ?? {
      x1: 0.34,
      y1: 0.16,
      x2: 0.62,
      y2: 0.88,
    },
    jerseyCropBox: { x1: 0.38, y1: 0.30, x2: 0.58, y2: 0.56 },
    eyeFocusBox: { x1: 0.42, y1: 0.19, x2: 0.54, y2: 0.31 },
    primaryKeypoints: groupInteraction?.subjects[0]?.keypoints ?? null,
    ...(groupInteraction ? { groupInteraction } : {}),
    playerSharpnessScore: 80,
    headSharpnessScore: 80,
    eyeDetailScore: 80,
    torsoSharpnessScore: 78,
    subjectSharpnessScore: 80,
    subjectFocusRatio: 1.9,
    subjectBackgroundBlurRatio: 1.7,
    playerFocusQuality: "tack_sharp",
    faceEyeScore: 84,
    eyesVisible: true,
    faceOrientation: "frontal",
    poseMovementScore: 68,
    framingType: "three_quarter",
    framingScore: 82,
    jerseyColor: "color",
    playerExposureScore: 82,
    poseArchetype: "celebration",
    poseScores: {
      onSkates: 80,
      skatingStride: 55,
      shootingReach: 30,
      collision: 20,
      falling: 5,
      flying: 5,
      goalieSave: 0,
      celebration: 85,
    },
    poseAestheticScore: 80,
  };
  base.layer3 = {
    siglipActionScore: 78,
    siglipFramingScore: 80,
    siglipPortraitScore: 74,
    siglipGroup: {
      celebrationGroupScore: 88,
      sharedPortraitScore: 42,
      connectionGroupScore: 76,
      duelGroupScore: 24,
    },
    vlmAnalyzed: true,
    vlmCoolnessScore: 84,
    vlmFaceEyesVisible: true,
    detectedPlayers: [
      { jerseyNumber: "12", team: "Sno-King", confidence: 0.94, isPrimary: true },
      { jerseyNumber: "24", team: "Sno-King", confidence: 0.91, isPrimary: false },
    ],
    caption: "Two teammates embracing in goal celebration",
    actions: ["celebration", "goal"],
    needsJerseyReview: false,
    modelUsed: "test-vlm",
  };
  base.teamJersey = "color";
  base.matchedPlayers = [
    {
      jerseyNumber: "12",
      playerName: "Alex Rivera",
      team: "Sno-King",
      isTargetTeam: true,
      confidence: 0.95,
      isPrimary: true,
    },
    {
      jerseyNumber: "24",
      playerName: "Jordan Lee",
      team: "Sno-King",
      isTargetTeam: true,
      confidence: 0.92,
      isPrimary: false,
    },
  ];
  return Object.assign(base, overrides);
}

describe("Phase 1–2: Multi-subject extraction, geometry, sharpness & referee exclusion", () => {
  it("extracts a 2-player celebration huddle and promotes a coherent 3rd teammate", () => {
    const p1 = makeCandidate(0, { x1: 0.24, y1: 0.16, x2: 0.44, y2: 0.84 }, {
      isPrimary: true,
      facing: "right",
      raisedArms: true,
      poseArchetype: "celebration",
      poseMovementScore: 72,
      jerseyColor: "color",
    });
    const p2 = makeCandidate(1, { x1: 0.41, y1: 0.18, x2: 0.61, y2: 0.84 }, {
      facing: "left",
      raisedArms: true,
      poseArchetype: "celebration",
      poseMovementScore: 70,
      jerseyColor: "color",
    });
    const p3 = makeCandidate(2, { x1: 0.56, y1: 0.19, x2: 0.74, y2: 0.83 }, {
      facing: "left",
      raisedArms: true,
      poseArchetype: "celebration",
      poseMovementScore: 68,
      jerseyColor: "color",
    });

    const pairAnalysis = analyzeGroupInteraction({
      candidates: [p1, p2],
      refereeCount: 1,
      imageWidth: 1200,
      imageHeight: 800,
    });
    expect(pairAnalysis).not.toBeNull();
    expect(pairAnalysis!.subjects).toHaveLength(2);
    expect(pairAnalysis!.refereeCount).toBe(1);
    expect(pairAnalysis!.confirmationState).toBe("provisional");
    expect(pairAnalysis!.primaryCategory).toBe("group_celebration");
    expect(pairAnalysis!.geometry.raisedArmsGroupScore).toBeGreaterThan(60);
    expect(pairAnalysis!.appliedRankingBonus).toBe(0);

    const tripleAnalysis = analyzeGroupInteraction({
      candidates: [p1, p2, p3],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    });
    expect(tripleAnalysis).not.toBeNull();
    expect(tripleAnalysis!.subjects.length).toBeGreaterThanOrEqual(2);
    expect(tripleAnalysis!.primaryCategory).toBe("group_celebration");
  });

  it("classifies co-facing aligned teammates as shared_portrait and opposing skaters as duel", () => {
    const portrait = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.25, y1: 0.16, x2: 0.48, y2: 0.86 }, {
          isPrimary: true,
          facing: "camera",
          poseArchetype: "gliding_upright",
          poseMovementScore: 22,
          jerseyColor: "color",
        }),
        makeCandidate(1, { x1: 0.50, y1: 0.17, x2: 0.73, y2: 0.86 }, {
          facing: "camera",
          poseArchetype: "gliding_upright",
          poseMovementScore: 24,
          jerseyColor: "color",
        }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    });
    expect(portrait).not.toBeNull();
    expect(portrait!.primaryCategory).toBe("shared_portrait");
    expect(portrait!.geometry.coFacingCameraScore).toBeGreaterThan(70);

    const duel = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.28, y1: 0.18, x2: 0.49, y2: 0.86 }, {
          isPrimary: true,
          facing: "right",
          reachRight: true,
          poseArchetype: "collision",
          poseMovementScore: 86,
          jerseyColor: "color",
        }),
        makeCandidate(1, { x1: 0.46, y1: 0.19, x2: 0.67, y2: 0.86 }, {
          facing: "left",
          reachLeft: true,
          poseArchetype: "collision",
          poseMovementScore: 84,
          jerseyColor: "white",
        }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    });
    expect(duel).not.toBeNull();
    expect(["duel", "player_connection"]).toContain(duel!.primaryCategory);
    expect(duel!.categories.find((c) => c.category === "duel")!.geometricScore).toBeGreaterThan(55);
  });

  it("excludes soft foreground occluders from group selection and returns null for solo frames", () => {
    const primary = makeCandidate(0, { x1: 0.34, y1: 0.18, x2: 0.56, y2: 0.84 }, {
      isPrimary: true,
      sharpnessScore: 82,
    });
    const blurryForegroundPasserby = makeCandidate(1, { x1: 0.0, y1: 0.02, x2: 0.42, y2: 0.99 }, {
      sharpnessScore: 22,
      faceEyeScore: 5,
      eyesVisible: false,
      facing: "away",
    });

    expect(
      analyzeGroupInteraction({
        candidates: [primary],
        refereeCount: 0,
        imageWidth: 1200,
        imageHeight: 800,
      }),
    ).toBeNull();

    const withOccluder = analyzeGroupInteraction({
      candidates: [primary, blurryForegroundPasserby],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    });
    expect(withOccluder).toBeNull();
  });

  it("evaluates multi-subject sharpness with background-exclusion so a sharp peer does not cause false back-focus", () => {
    const width = 320;
    const height = 240;
    const rgba = new Uint8ClampedArray(width * height * 4);
    // Smooth ice background
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = 215;
      rgba[i + 1] = 222;
      rgba[i + 2] = 230;
      rgba[i + 3] = 255;
    }
    const drawCrispBox = (box: BoundingBoxNormalized) => {
      const x0 = Math.floor(box.x1 * width);
      const x1 = Math.ceil(box.x2 * width);
      const y0 = Math.floor(box.y1 * height);
      const y1 = Math.ceil(box.y2 * height);
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const idx = (y * width + x) * 4;
          const detail = (Math.floor(x / 5) + Math.floor(y / 5)) % 4 === 0;
          rgba[idx] = detail ? 235 : 22;
          rgba[idx + 1] = detail ? 235 : 44;
          rgba[idx + 2] = detail ? 235 : 108;
          rgba[idx + 3] = 255;
        }
      }
    };

    const box1: BoundingBoxNormalized = { x1: 0.16, y1: 0.16, x2: 0.44, y2: 0.86 };
    const box2: BoundingBoxNormalized = { x1: 0.48, y1: 0.18, x2: 0.76, y2: 0.86 };
    drawCrispBox(box1);
    drawCrispBox(box2);

    const baseGroup = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, box1, { isPrimary: true, facing: "camera" }),
        makeCandidate(1, box2, { facing: "camera" }),
      ],
      refereeCount: 0,
      imageWidth: width,
      imageHeight: height,
    })!;

    const measurements = baseGroup.subjects.map((s) => {
      const peerBoxes = baseGroup.subjects
        .filter((other) => other.subjectId !== s.subjectId)
        .map((other) => other.box);
      const sharp = evaluatePlayerSharpnessOnRgba(
        rgba,
        width,
        height,
        s.box,
        s.eyeFocusBox,
        s.keypoints,
        s.visibility.eyesVisible,
        s.visibility.framingType,
        peerBoxes,
      );
      return {
        subjectId: s.subjectId,
        sharpness: {
          playerSharpnessScore: sharp.playerSharpnessScore ?? 0,
          headSharpnessScore: sharp.headSharpnessScore ?? null,
          eyeDetailScore: sharp.eyeDetailScore ?? null,
          torsoSharpnessScore: sharp.torsoSharpnessScore ?? null,
          subjectSharpnessScore: sharp.subjectSharpnessScore ?? 0,
          subjectFocusRatio: sharp.subjectFocusRatio ?? 1,
          subjectBackgroundBlurRatio: sharp.subjectBackgroundBlurRatio ?? 1,
          playerFocusQuality: sharp.playerFocusQuality ?? "sharp",
          sharpnessChecked: true,
        },
      };
    });
    expect(measurements).toHaveLength(2);
    expect(measurements[0]!.sharpness.playerFocusQuality).not.toBe("back_focused");
    expect(measurements[1]!.sharpness.playerFocusQuality).not.toBe("back_focused");
    expect(measurements[0]!.sharpness.playerSharpnessScore).toBeGreaterThan(55);
    expect(measurements[1]!.sharpness.playerSharpnessScore).toBeGreaterThan(55);

    const merged = applyGroupSubjectSharpness(baseGroup, measurements)!;
    expect(merged.sharpness.measuredSubjectCount).toBe(2);
    expect(merged.sharpness.sharpSubjectCount).toBe(2);
    expect(merged.sharpness.weightedSharpness).toBeGreaterThan(55);
  });

  it("keeps officials out of groupInteraction.subjects while persisting them in otherPlayerBoxes", () => {
    const width = 320;
    const height = 240;
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = 212;
      rgba[i + 1] = 220;
      rgba[i + 2] = 230;
      rgba[i + 3] = 255;
    }
    const skater1: PoseDetection = {
      box: { x1: 0.08, y1: 0.16, x2: 0.30, y2: 0.86 },
      score: 0.95,
      keypoints: makeKeypoints({ x1: 0.08, y1: 0.16, x2: 0.30, y2: 0.86 }, { facing: "camera" }),
    };
    const skater2: PoseDetection = {
      box: { x1: 0.32, y1: 0.18, x2: 0.54, y2: 0.86 },
      score: 0.93,
      keypoints: makeKeypoints({ x1: 0.32, y1: 0.18, x2: 0.54, y2: 0.86 }, { facing: "camera" }),
    };
    const official: PoseDetection = {
      box: { x1: 0.60, y1: 0.10, x2: 0.94, y2: 0.92 },
      score: 0.96,
      keypoints: makeKeypoints({ x1: 0.60, y1: 0.10, x2: 0.94, y2: 0.92 }, { facing: "camera" }),
    };
    // Paint navy jerseys on skaters and crisp vertical black/white stripes across official torso
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        if (x >= Math.floor(0.62 * width) && x <= Math.ceil(0.92 * width) && y >= Math.floor(0.24 * height) && y <= Math.ceil(0.62 * height)) {
          const v = Math.floor(x / 8) % 2 === 0 ? 18 : 238;
          rgba[idx] = v;
          rgba[idx + 1] = v;
          rgba[idx + 2] = v;
        } else if (x >= Math.floor(0.10 * width) && x <= Math.ceil(0.52 * width) && y >= Math.floor(0.25 * height) && y <= Math.ceil(0.65 * height)) {
          rgba[idx] = 20;
          rgba[idx + 1] = 45;
          rgba[idx + 2] = 115;
        }
      }
    }
    const pose = evaluatePoseAndFraming([official, skater1, skater2], width, height, rgba);
    expect(pose.playerCount).toBe(2);
    expect(pose.otherPlayerBoxes?.some((b) => b.isReferee)).toBe(true);
    expect(pose.groupInteraction?.subjects).toHaveLength(2);
    expect(pose.groupInteraction?.refereeCount).toBe(1);
  });
});

describe("Phase 2 & 4: Stage-2 confirmation, ranking guardrails, bursts, recovery & smart crop", () => {
  function makeConfirmedCelebrationPhoto(id: string): PhotoRecord {
    const baseGroup = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.24, y1: 0.16, x2: 0.45, y2: 0.85 }, {
          isPrimary: true,
          facing: "right",
          raisedArms: true,
          poseArchetype: "celebration",
          poseMovementScore: 72,
          jerseyColor: "color",
          sharpnessScore: 84,
        }),
        makeCandidate(1, { x1: 0.42, y1: 0.18, x2: 0.63, y2: 0.85 }, {
          facing: "left",
          raisedArms: true,
          poseArchetype: "celebration",
          poseMovementScore: 70,
          jerseyColor: "color",
          sharpnessScore: 82,
        }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const photo = makePhoto(id, baseGroup);
    photo.layer2!.groupInteraction = fuseGroupSemanticsAndTeam(photo, {
      targetTeamName: "Sno-King",
    })!;
    return photo;
  }

  it("enforces Stage-2 confirmation, sharpness/team/face guardrails, and anti-double-counting cap", () => {
    const photo = makeConfirmedCelebrationPhoto("celeb-1");
    const gi = photo.layer2!.groupInteraction!;
    expect(gi.confirmationState).toBe("confirmed");
    expect(gi.sameTeamConfirmedCount).toBe(2);
    expect(gi.appliedRankingBonus).toBeGreaterThan(0);
    expect(gi.appliedRankingBonus).toBeLessThanOrEqual(6.0);

    // Anti-double-counting discount: when Layer 4 already credited 4.5 from celebration/emotion, group bonus is strictly discounted
    const uncredited = computeGroupRankingBonus(photo, gi, 44, 0);
    const discounted = computeGroupRankingBonus(photo, gi, 44, 4.5);
    expect(discounted).toBeLessThan(uncredited);
    expect(uncredited - discounted).toBeCloseTo(2.25, 1);

    // Guardrail 1: blurry primary => 0 bonus
    const blurryPhoto = makeConfirmedCelebrationPhoto("celeb-blur");
    blurryPhoto.layer2!.groupInteraction!.subjects[0]!.sharpness.playerSharpnessScore = 30;
    blurryPhoto.layer2!.groupInteraction!.subjects[0]!.sharpness.playerFocusQuality = "blurry";
    expect(computeGroupRankingBonus(blurryPhoto, blurryPhoto.layer2!.groupInteraction!)).toBe(0);

    // Guardrail 5: opponent present in teammate celebration => 0 bonus
    const mixedPhoto = makeConfirmedCelebrationPhoto("celeb-mixed");
    mixedPhoto.layer2!.groupInteraction!.opponentCount = 1;
    mixedPhoto.layer2!.groupInteraction!.sameTeamConfirmedCount = 1;
    expect(computeGroupRankingBonus(mixedPhoto, mixedPhoto.layer2!.groupInteraction!)).toBe(0);

    // Guardrail 6: shared_portrait with < 2 visible faces => 0 bonus
    const portraitPhoto = makeConfirmedCelebrationPhoto("portrait-1face");
    portraitPhoto.layer2!.groupInteraction!.primaryCategory = "shared_portrait";
    portraitPhoto.layer2!.groupInteraction!.subjects[1]!.visibility.eyesVisible = false;
    expect(computeGroupRankingBonus(portraitPhoto, portraitPhoto.layer2!.groupInteraction!)).toBe(0);
  });

  it("preserves burst slot-2 for group frames and reserves pre-SigLIP groupMoment cues", () => {
    const mkBurst = (id: string, captureTimeMs: number, tech: number) => {
      const p = makePhoto(id);
      p.exif = { ...p.exif, captureTimeMs };
      p.layer1 = { ...p.layer1!, dHashHex: "0000000000000000", technicalQuality: tech };
      return p;
    };
    const burst = [
      mkBurst("b-0", 1000, 86),
      mkBurst("b-1", 1120, 82),
      mkBurst("b-2", 1240, 76),
      mkBurst("b-3", 1360, 74),
    ];
    burst[0]!.layer2!.playerSharpnessScore = 92;
    burst[1]!.layer2!.playerSharpnessScore = 88;
    const groupPhoto = makeConfirmedCelebrationPhoto("b-2");
    burst[2]!.layer2 = groupPhoto.layer2;
    burst[2]!.layer2!.playerSharpnessScore = 85;
    burst[3]!.layer2!.playerSharpnessScore = 74;

    const assigned = assignBursts(burst, 1500, 12, 2);
    const byId = new Map(assigned.map((p) => [p.id, p]));
    // Slot 1 goes to sharpest solo b-0; slot 2 preserves the high-value group frame b-2 over b-1
    expect(byId.get("b-0")!.isBurstLeader).toBe(true);
    expect(byId.get("b-0")!.stageStatus).not.toBe("burst_duplicate");
    expect(byId.get("b-2")!.stageStatus).not.toBe("burst_duplicate");
    expect(byId.get("b-1")!.stageStatus).toBe("burst_duplicate");

    // Pre-SigLIP recovery planner keeps high-interaction groupMoment cues even when solo ranks fill top budget
    const soloPool = Array.from({ length: 12 }, (_, idx) => {
      const p = makePhoto(`solo-${idx}`);
      p.burstId = `solo_burst_${idx}`;
      p.layer2!.poseMovementScore = 85;
      p.layer2!.framingScore = 88;
      p.layer2!.playerSharpnessScore = 90;
      p.layer3 = null;
      return p;
    });
    const groupCue = makeConfirmedCelebrationPhoto("group-cue");
    groupCue.burstId = "group_burst";
    groupCue.layer2!.poseMovementScore = 50;
    groupCue.layer2!.framingScore = 62;
    groupCue.layer2!.playerSharpnessScore = 76;
    groupCue.layer3 = null;

    const survivors = selectPreSiglipCandidates([...soloPool, groupCue], 6, 1, {
      actionCueReserveRatio: 0.35,
    });
    expect(survivors.some((p) => p.id === "group-cue")).toBe(true);
  });

  it("applies bounded group bonus & Pass 3 burst tie-break in portfolioRanker", () => {
    const celebSoft = makeConfirmedCelebrationPhoto("burst-a");
    celebSoft.burstId = "burst-celeb";
    celebSoft.burstSize = 2;
    celebSoft.burstIndex = 0;
    for (const s of celebSoft.layer2!.groupInteraction!.subjects) {
      s.sharpness.playerSharpnessScore = 54;
      s.sharpness.subjectSharpnessScore = 54;
      s.sharpness.playerFocusQuality = "sharp";
    }
    celebSoft.layer2!.groupInteraction!.sharpness.weightedSharpness = 54;
    celebSoft.layer2!.groupInteraction!.sharpness.minSubjectSharpness = 50;

    const celebSharp = makeConfirmedCelebrationPhoto("burst-b");
    celebSharp.burstId = "burst-celeb";
    celebSharp.burstSize = 2;
    celebSharp.burstIndex = 1;
    for (const s of celebSharp.layer2!.groupInteraction!.subjects) {
      s.sharpness.playerSharpnessScore = 92;
      s.sharpness.subjectSharpnessScore = 92;
      s.sharpness.playerFocusQuality = "tack_sharp";
    }
    celebSharp.layer2!.groupInteraction!.sharpness.weightedSharpness = 92;
    celebSharp.layer2!.groupInteraction!.sharpness.minSubjectSharpness = 90;

    const ranked = scoreAndRankAllPhotos(
      [celebSoft, celebSharp],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1, maxPerBurst: 1 },
      "Sno-King",
    );
    const picked = ranked.photos.find((p) => p.selectedForGame);
    expect(picked?.id).toBe("burst-b");
    expect(picked?.layer2?.groupInteraction?.appliedRankingBonus).toBeLessThanOrEqual(6.0);
  });

  it("computes group-aware smart crops covering all participating subjects and honors disableGroupAutoCrop", () => {
    const celeb = makeConfirmedCelebrationPhoto("crop-celeb");
    const groupCrop = computePhotoAutoCrop(celeb, "adaptive");
    expect(groupCrop).not.toBeNull();
    expect(groupCrop!.profile).toBe("group_celebration");
    // Must contain both participating players' heads/eyes without amputation
    for (const subj of celeb.layer2!.groupInteraction!.subjects) {
      expect(groupCrop!.rect.x1).toBeLessThanOrEqual(subj.box.x1 + 0.02);
      expect(groupCrop!.rect.x2).toBeGreaterThanOrEqual(subj.box.x2 - 0.02);
      expect(groupCrop!.rect.y1).toBeLessThanOrEqual(subj.box.y1 + 0.02);
    }

    // Disabling group crop falls back to solo primary framing even when otherPlayerBoxes has a close peer
    const smallGroupGi = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.20, y1: 0.30, x2: 0.34, y2: 0.72 }, {
          isPrimary: true,
          facing: "right",
          raisedArms: true,
          poseArchetype: "celebration",
          jerseyColor: "color",
          sharpnessScore: 84,
        }),
        makeCandidate(1, { x1: 0.40, y1: 0.30, x2: 0.56, y2: 0.72 }, {
          facing: "left",
          raisedArms: true,
          poseArchetype: "celebration",
          jerseyColor: "color",
          sharpnessScore: 82,
        }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const smallCeleb = makePhoto("crop-small-celeb", smallGroupGi);
    smallCeleb.layer2!.groupInteraction = fuseGroupSemanticsAndTeam(smallCeleb, {
      targetTeamName: "Sno-King",
    })!;
    smallCeleb.layer2!.otherPlayerBoxes = [
      {
        box: smallCeleb.layer2!.groupInteraction!.subjects[1]!.box,
        score: 0.92,
        isReferee: false,
      },
    ];
    const smallGroupCrop = computePhotoAutoCrop(smallCeleb, "adaptive")!;
    smallCeleb.disableGroupAutoCrop = true;
    const soloFallback = computePhotoAutoCrop(smallCeleb, "adaptive")!;
    expect(soloFallback.profile).not.toBe("group_celebration");
    expect(soloFallback.profile).not.toBe("group_portrait");
    expect(soloFallback.profile).not.toBe("two_player_interaction");
    expect(soloFallback.profile).not.toBe("multi_player");
    expect(soloFallback.rect.x2).toBeLessThan(smallGroupCrop.rect.x2);

    // Excluding P2 or marking incidental_group updates crop & badges immediately without re-ranking
    smallCeleb.disableGroupAutoCrop = false;
    smallCeleb.manualExcludedSubjectIds = ["p2"];
    const excludedCrop = computePhotoAutoCrop(smallCeleb, "adaptive");
    expect(excludedCrop!.profile).not.toBe("group_celebration");
    expect(formatGroupBadge(smallCeleb)).toBeNull();
    expect(photoMatchesGroupFilter(smallCeleb, "groups_only")).toBe(false);
  });

  it("keeps fuseGroupSemanticsAndTeam idempotent and lossless across swaps, exclusions, and ranking bonus sync", () => {
    const baseGroup = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.24, y1: 0.16, x2: 0.45, y2: 0.85 }, {
          isPrimary: true,
          facing: "right",
          raisedArms: true,
          poseArchetype: "celebration",
          jerseyColor: "white",
          sharpnessScore: 84,
        }),
        makeCandidate(1, { x1: 0.42, y1: 0.18, x2: 0.63, y2: 0.85 }, {
          facing: "left",
          raisedArms: true,
          poseArchetype: "celebration",
          jerseyColor: "color",
          sharpnessScore: 82,
        }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const photo = makePhoto("idem-1", baseGroup);
    photo.teamJersey = "color";

    const first = fuseGroupSemanticsAndTeam(photo, { targetTeamName: "Sno-King" })!;
    photo.layer2!.groupInteraction = first;
    const second = fuseGroupSemanticsAndTeam(photo, { targetTeamName: "Sno-King" })!;
    expect(second.subjects.map((s) => s.subjectId)).toEqual(first.subjects.map((s) => s.subjectId));
    expect(second.subjects.map((s) => s.team.affiliation)).toEqual(
      first.subjects.map((s) => s.team.affiliation),
    );

    // Excluding a subject moves it into excludedSubjects instead of dropping it, and clearing restores it
    photo.manualExcludedSubjectIds = ["p2"];
    const excluded = fuseGroupSemanticsAndTeam(photo, { targetTeamName: "Sno-King" })!;
    expect(excluded.subjects).toHaveLength(1);
    expect(excluded.excludedSubjects).toHaveLength(1);
    expect(excluded.excludedSubjects![0]!.subjectId).toBe("p2");

    photo.layer2!.groupInteraction = excluded;
    photo.manualExcludedSubjectIds = undefined;
    const restored = fuseGroupSemanticsAndTeam(photo, { targetTeamName: "Sno-King" })!;
    expect(restored.subjects).toHaveLength(2);
    expect(restored.excludedSubjects).toBeUndefined();

    // scoreAndRankAllPhotos syncs appliedRankingBonus with actual blur-gated / discounted bonus
    const blurryCeleb = makeConfirmedCelebrationPhoto("blur-sync");
    blurryCeleb.layer2!.groupInteraction!.subjects[0]!.sharpness.playerSharpnessScore = 30;
    blurryCeleb.layer2!.groupInteraction!.subjects[0]!.sharpness.playerFocusQuality = "blurry";
    blurryCeleb.layer2!.groupInteraction!.appliedRankingBonus = 4.2;
    const ranked = scoreAndRankAllPhotos(
      [blurryCeleb],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      "Sno-King",
    );
    expect(ranked.photos[0]!.layer2!.groupInteraction!.appliedRankingBonus).toBe(0);
  });
});

describe("Phase 5: Undoable operator group edits & Gallery filters/badges", () => {
  it("applies and cleanly undoes every group operator edit", () => {
    const gi = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.22, y1: 0.16, x2: 0.44, y2: 0.84 }, { isPrimary: true, facing: "camera" }),
        makeCandidate(1, { x1: 0.48, y1: 0.17, x2: 0.70, y2: 0.85 }, { facing: "camera" }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const photo = makePhoto("edit-1", gi);

    let current = [photo];
    let history = EMPTY_OPERATOR_HISTORY;
    const dispatch = (label: string, edit: ReturnType<typeof groupCategoryEdit>) => {
      const step = recordEdits(
        history,
        (id) => current.find((p) => p.id === id),
        label,
        [edit],
      );
      expect(step).not.toBeNull();
      history = step!.history;
      current = applyEdits(current, step!.edits, (p) => p.matchedPlayers);
    };

    dispatch("Set category", groupCategoryEdit(current[0]!, "group_celebration", "group_relabel"));
    dispatch("Exclude subject", groupExcludeSubjectEdit(current[0]!, "p2", true));
    dispatch("Promote primary", groupSetPrimaryEdit(current[0]!, "p2"));
    dispatch("Mark exceptional", groupExceptionalEdit(current[0]!, true));
    dispatch("Disable group crop", groupAutoCropEdit(current[0]!, true));

    const applied = current[0]!;
    expect(applied.manualGroupCategory).toBe("group_celebration");
    expect(applied.manualExcludedSubjectIds).toEqual(["p2"]);
    expect(applied.manualPrimarySubjectId).toBe("p2");
    expect(applied.exceptionalGroup).toBe(true);
    expect(applied.disableGroupAutoCrop).toBe(true);

    // Undo all 5 steps back to the exact original state
    for (let i = 0; i < 5; i++) {
      const undoStep = undoEdits(history);
      expect(undoStep).not.toBeNull();
      history = undoStep!.history;
      current = applyEdits(current, undoStep!.edits, (p) => p.matchedPlayers);
    }
    const undone = current[0]!;
    expect(undone.manualGroupCategory).toBeUndefined();
    expect(undone.manualExcludedSubjectIds).toBeUndefined();
    expect(undone.manualPrimarySubjectId).toBeUndefined();
    expect(undone.exceptionalGroup).toBeUndefined();
    expect(undone.disableGroupAutoCrop).toBeUndefined();
  });

  it("formats group badges, filters categories, and sorts by group_score", () => {
    const celebGi = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.22, y1: 0.16, x2: 0.44, y2: 0.84 }, { isPrimary: true, facing: "right", raisedArms: true, poseArchetype: "celebration" }),
        makeCandidate(1, { x1: 0.42, y1: 0.18, x2: 0.64, y2: 0.84 }, { facing: "left", raisedArms: true, poseArchetype: "celebration" }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const portraitGi = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.24, y1: 0.16, x2: 0.46, y2: 0.85 }, { isPrimary: true, facing: "camera", poseMovementScore: 20 }),
        makeCandidate(1, { x1: 0.50, y1: 0.16, x2: 0.72, y2: 0.85 }, { facing: "camera", poseMovementScore: 20 }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const celeb = makePhoto("g-celeb", { ...celebGi, groupInteractionScore: 86 });
    const portrait = makePhoto("g-portrait", { ...portraitGi, groupInteractionScore: 72 });
    const solo = makePhoto("g-solo");

    expect(formatGroupBadge(celeb)).toBe("2P · Celebration");
    expect(formatGroupBadge(portrait)).toBe("2P · Portrait");
    expect(formatGroupBadge(solo)).toBeNull();

    expect(photoMatchesGroupFilter(celeb, "celebrations")).toBe(true);
    expect(photoMatchesGroupFilter(portrait, "celebrations")).toBe(false);
    expect(photoMatchesGroupFilter(portrait, "portraits")).toBe(true);
    expect(photoMatchesGroupFilter(solo, "groups_only")).toBe(false);

    const sorted = filterAndSortPhotos([solo, portrait, celeb], {
      ...DEFAULT_GALLERY_VIEW,
      filter: "all",
      sort: "group_interaction",
    });
    expect(sorted.map((p) => p.id)).toEqual(["g-celeb", "g-portrait", "g-solo"]);
  });
});

describe("Phase 6 & 3: hockey-3 feature migration, non-leakage, group decisions & eval CLI", () => {
  it("migrates legacy hockey-2 vectors to hockey-3 and never leaks operator overrides into features", () => {
    expect(FEATURE_VERSION).toBe("hockey-3");
    const legacyLen = NUMERICAL_FEATURE_NAMES.indexOf("groupSubjectCount");
    expect(legacyLen).toBeGreaterThan(30);

    const legacy = {
      photoId: "legacy-1",
      featureVersion: LEGACY_FEATURE_VERSION,
      encoderId: DEFAULT_PIPELINE_CONFIG.siglipModelId,
      preprocessingVersion: "rgb256-pooler-fp32-l2-v1-pad0.2",
      numericalFeatures: Float32Array.from({ length: legacyLen }, (_, i) => i * 0.01),
      missingFeatures: Uint8Array.from({ length: legacyLen }, () => 0),
      provenance: {
        poseAvailable: true,
        semanticModelAvailable: true,
        playerCropAvailable: true,
        editedDerivative: false,
      },
    };
    const migrated = migratePhotoFeatures(legacy);
    expect(migrated.featureVersion).toBe("hockey-3");
    expect(migrated.numericalFeatures.length).toBe(NUMERICAL_FEATURE_NAMES.length);
    expect(migrated.missingFeatures.length).toBe(NUMERICAL_FEATURE_NAMES.length);
    expect(migrated.numericalFeatures[0]).toBeCloseTo(0);
    expect(migrated.numericalFeatures[legacyLen - 1]).toBeCloseTo((legacyLen - 1) * 0.01);
    // All newly added hockey-3 group slots are flagged missing (1) with 0 value
    for (let i = legacyLen; i < NUMERICAL_FEATURE_NAMES.length; i++) {
      expect(migrated.missingFeatures[i]).toBe(1);
      expect(migrated.numericalFeatures[i]).toBe(0);
    }

    // Anti-leakage: operator override fields do not alter numericalFeatures even after fuseGroupSemanticsAndTeam runs
    const gi = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.24, y1: 0.16, x2: 0.46, y2: 0.85 }, { isPrimary: true, facing: "camera", jerseyColor: "color" }),
        makeCandidate(1, { x1: 0.50, y1: 0.16, x2: 0.72, y2: 0.85 }, { facing: "camera", jerseyColor: "color" }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const photo = makePhoto("leak-check", gi);
    photo.layer2 = {
      ...photo.layer2!,
      groupInteraction: fuseGroupSemanticsAndTeam(photo, { targetTeamName: "Sno-King" }),
    };
    const baseline = numericalFeatures(photo);
    const editedPhoto: PhotoRecord = {
      ...photo,
      manualGroupCategory: "group_celebration",
      manualExcludedSubjectIds: ["p2"],
      exceptionalGroup: true,
      disableGroupAutoCrop: true,
    };
    editedPhoto.layer2 = {
      ...editedPhoto.layer2!,
      groupInteraction: fuseGroupSemanticsAndTeam(editedPhoto, { targetTeamName: "Sno-King" }),
    };
    expect(editedPhoto.layer2.groupInteraction!.confirmationState).toBe("operator_override");
    const withEdits = numericalFeatures(editedPhoto);
    expect(withEdits).toEqual(baseline);
  });

  it("logs group decision actions without clobbering existing pick/reject outcomes", () => {
    const gi = analyzeGroupInteraction({
      candidates: [
        makeCandidate(0, { x1: 0.22, y1: 0.16, x2: 0.44, y2: 0.84 }, { isPrimary: true, facing: "camera" }),
        makeCandidate(1, { x1: 0.48, y1: 0.17, x2: 0.70, y2: 0.85 }, { facing: "camera" }),
      ],
      refereeCount: 0,
      imageWidth: 1200,
      imageHeight: 800,
    })!;
    const photo = makePhoto("p1", gi);
    const step = recordEdits(
      EMPTY_OPERATOR_HISTORY,
      (id) => (id === photo.id ? photo : undefined),
      "Confirm group",
      [
        groupCategoryEdit(photo, "group_celebration", "group_relabel"),
        groupExceptionalEdit(photo, true),
      ],
    )!;
    const events = captureDecisions(step, "apply", (id) => ({
      gameId: "g1",
      photoId: id,
      context: { surface: "loupe", pipelineVersion: "2.0.0", automaticallySelected: false },
    }));
    expect(events.map((e) => e.action)).toContain("group_relabel");
    expect(events.map((e) => e.action)).toContain("group_exceptional");

    const sample = {
      gameId: "g1",
      photoId: "p1",
      features: numericalFeatures(photo),
      editorial: 1,
      weight: 1,
    };
    const labeled = applyLabels([sample], events);
    // Group metadata actions never clobber existing solo pick editorial=1
    expect(labeled[0]!.editorial).toBe(1);

    // And group_exceptional alone promotes an unlabeled sample to positive editorial=1
    const unlabeled = {
      gameId: "g1",
      photoId: "p1",
      features: numericalFeatures(photo),
      weight: 1,
    };
    const labeledFromGroup = applyLabels([unlabeled], events);
    expect(labeledFromGroup[0]!.editorial).toBe(1);
  });

  it("runs scripts/eval-group-interaction.mjs on a synthetic benchmark dataset", () => {
    const dir = mkdtempSync(join(tmpdir(), "group-eval-"));
    try {
      const celebGi = analyzeGroupInteraction({
        candidates: [
          makeCandidate(0, { x1: 0.24, y1: 0.16, x2: 0.45, y2: 0.85 }, { isPrimary: true, facing: "right", raisedArms: true, poseArchetype: "celebration", jerseyColor: "color" }),
          makeCandidate(1, { x1: 0.42, y1: 0.18, x2: 0.63, y2: 0.85 }, { facing: "left", raisedArms: true, poseArchetype: "celebration", jerseyColor: "color" }),
        ],
        refereeCount: 0,
        imageWidth: 1200,
        imageHeight: 800,
      })!;
      const p1 = makePhoto("f1", celebGi);
      p1.exif.width = 3000;
      p1.exif.height = 2000;
      const p2 = makePhoto("f2");

      const inputPath = join(dir, "photos.json");
      const labelsPath = join(dir, "labels.json");
      const outPath = join(dir, "report.json");
      writeFileSync(inputPath, JSON.stringify([p1, p2]));
      writeFileSync(
        labelsPath,
        JSON.stringify([
          { photoId: "f1", category: "group_celebration", isGenuineGroup: true },
          { photoId: "f2", category: "incidental_group", isGenuineGroup: false },
        ]),
      );

      execFileSync(
        "node",
        [
          "scripts/eval-group-interaction.mjs",
          "--input",
          inputPath,
          "--annotations",
          labelsPath,
          "--compare-variants",
          "--json",
          outPath,
        ],
        { encoding: "utf8" },
      );
      const report = JSON.parse(readFileSync(outPath, "utf8"));
      expect(report.photoCount).toBe(2);
      expect(report.variants).toHaveLength(3);
      const baseline = report.variants.find((v: { variant: string }) => v.variant === "baseline_single_subject");
      const geomOnly = report.variants.find((v: { variant: string }) => v.variant === "geometry_only");
      const full = report.variants.find((v: { variant: string }) => v.variant === "full_stage2");
      expect(baseline.groupDetectedCount).toBe(0);
      expect(baseline.bonusDistribution.boostedCount).toBe(0);
      expect(geomOnly.groupDetectedCount).toBe(1);
      expect(geomOnly.bonusDistribution.boostedCount).toBe(0);
      expect(full.groupDetectedCount).toBe(1);
      expect(full.bonusDistribution.boostedCount).toBe(1);
      expect(full.metrics.f1).toBeGreaterThan(0.9);
      expect(full.metrics.incidentalFalsePositiveRate).toBe(0);
      expect(full.metrics.cropSafetyRate).toBe(1);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
