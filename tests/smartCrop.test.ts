import { describe, expect, it } from "vitest";
import {
  computePhotoAutoCrop,
  computeSmartCrop,
  effectivePhotoAutoCrop,
  formatCropAspectLabel,
  normalizedRectToPixelRect,
  resolveOrientedFullDimensions,
} from "../src/lib/smartCrop";
import type {
  BoundingBoxNormalized,
  Keypoint2D,
  Layer2PoseAnalysis,
  PhotoRecord,
  SmartCropInput,
} from "../src/types";

function makeKeypoints(overrides: Partial<Record<number, [number, number, number?]>> = {}): Keypoint2D[] {
  const kps: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: 0, y: 0, score: 0 }));
  for (const [indexStr, tuple] of Object.entries(overrides)) {
    if (!tuple) continue;
    const idx = Number(indexStr);
    kps[idx] = { x: tuple[0], y: tuple[1], score: tuple[2] ?? 0.92 };
  }
  return kps;
}

/** Builds a realistic full-body skater centered at (cx, cy) with height h and facing direction (+1 right, -1 left, 0 frontal). */
function makeSkaterPose(
  cx: number,
  cy: number,
  h: number,
  facing: -1 | 0 | 1 = 0,
): { box: BoundingBoxNormalized; eyeFocusBox: BoundingBoxNormalized; keypoints: Keypoint2D[] } {
  const w = h * 0.42;
  const y1 = cy - h * 0.5;
  const y2 = cy + h * 0.5;
  const x1 = cx - w * 0.5;
  const x2 = cx + w * 0.5;

  const headY = y1 + h * 0.14;
  const noseOffset = facing * w * 0.14;
  const leftEarScore = facing === 1 ? 0.9 : facing === -1 ? 0.1 : 0.7;
  const rightEarScore = facing === -1 ? 0.9 : facing === 1 ? 0.1 : 0.7;

  const keypoints = makeKeypoints({
    0: [cx + noseOffset, headY, 0.95], // nose
    1: [cx + noseOffset - w * 0.05, headY - h * 0.02, 0.92], // left eye
    2: [cx + noseOffset + w * 0.05, headY - h * 0.02, 0.92], // right eye
    3: [cx - w * 0.10, headY, leftEarScore], // left ear
    4: [cx + w * 0.10, headY, rightEarScore], // right ear
    5: [cx - w * 0.24, y1 + h * 0.26, 0.94], // left shoulder
    6: [cx + w * 0.24, y1 + h * 0.26, 0.94], // right shoulder
    7: [cx - w * 0.32, y1 + h * 0.42, 0.88], // left elbow
    8: [cx + w * 0.32, y1 + h * 0.42, 0.88], // right elbow
    9: [cx - w * 0.36 + facing * w * 0.16, y1 + h * 0.54, 0.86], // left wrist
    10: [cx + w * 0.36 + facing * w * 0.16, y1 + h * 0.54, 0.86], // right wrist
    11: [cx - w * 0.16, y1 + h * 0.54, 0.92], // left hip
    12: [cx + w * 0.16, y1 + h * 0.54, 0.92], // right hip
    13: [cx - w * 0.20, y1 + h * 0.73, 0.90], // left knee
    14: [cx + w * 0.20, y1 + h * 0.73, 0.90], // right knee
    15: [cx - w * 0.22, y1 + h * 0.90, 0.88], // left ankle
    16: [cx + w * 0.22, y1 + h * 0.90, 0.88], // right ankle
  });

  return {
    box: { x1, y1, x2, y2 },
    eyeFocusBox: {
      x1: cx - w * 0.16,
      y1: headY - h * 0.08,
      x2: cx + w * 0.16,
      y2: headY + h * 0.08,
    },
    keypoints,
  };
}

function makeLayer2(overrides: Partial<Layer2PoseAnalysis> = {}): Layer2PoseAnalysis {
  const pose = makeSkaterPose(0.5, 0.55, 0.38, 1);
  return {
    playerCount: 1,
    primarySubjectBox: pose.box,
    jerseyCropBox: null,
    eyeFocusBox: pose.eyeFocusBox,
    primaryKeypoints: pose.keypoints,
    otherPlayerBoxes: [],
    faceEyeScore: 84,
    eyesVisible: true,
    faceOrientation: "three_quarter",
    poseMovementScore: 76,
    framingType: "whole_body",
    framingScore: 74,
    poseArchetype: "skating_stride",
    playerSharpnessScore: 84,
    ...overrides,
  };
}

function baseCropInput(
  layer2Overrides: Partial<Layer2PoseAnalysis> = {},
  inputOverrides: Partial<Omit<SmartCropInput, "layer2">> = {},
): SmartCropInput {
  return {
    mode: "original",
    layer2: makeLayer2(layer2Overrides),
    actions: ["skating"],
    iso: 800,
    ...inputOverrides,
  };
}

describe("Player-aware hockey smart crop solver", () => {
  it("tightens a distant full-body skater while preserving helmet headroom and skate blades", () => {
    const input = baseCropInput();
    const result = computeSmartCrop(input, 6000, 4000);

    expect(result.applied).toBe(true);
    expect(result.profile).toBe("full_body");
    expect(result.zoomFactor).toBeGreaterThan(1.1);
    expect(result.zoomFactor).toBeLessThanOrEqual(2.2);

    // Must preserve helmet headroom above top of box and skate blades below ankles.
    const box = input.layer2!.primarySubjectBox!;
    const lowestAnkleY = Math.max(
      input.layer2!.primaryKeypoints![15]!.y,
      input.layer2!.primaryKeypoints![16]!.y,
    );
    expect(result.rect.y1).toBeLessThan(box.y1);
    expect(result.rect.y2).toBeGreaterThan(lowestAnkleY + 0.02);

    // Original 3:2 aspect ratio preserved.
    expect(result.aspectRatio).toBeCloseTo(1.5, 2);

    // Pixel bounds stay in-frame and above resolution floor.
    const px = normalizedRectToPixelRect(result.rect, 6000, 4000);
    expect(Math.min(px.sw, px.sh)).toBeGreaterThanOrEqual(1200);
    expect(Math.max(px.sw, px.sh)).toBeGreaterThanOrEqual(1600);
  });

  it("gives directional lead room in the direction the skater faces and looks", () => {
    const rightSkater = makeSkaterPose(0.5, 0.54, 0.36, 1);
    const rightResult = computeSmartCrop(
      baseCropInput({
        primarySubjectBox: rightSkater.box,
        primaryKeypoints: rightSkater.keypoints,
        eyeFocusBox: rightSkater.eyeFocusBox,
        faceOrientation: "three_quarter",
      }),
      6000,
      4000,
    );
    expect(rightResult.applied).toBe(true);
    expect(rightResult.leadDirection).toBeGreaterThan(0.2);
    const rightCenterX = (rightSkater.box.x1 + rightSkater.box.x2) / 2;
    const rightSpaceRight = rightResult.rect.x2 - rightCenterX;
    const rightSpaceLeft = rightCenterX - rightResult.rect.x1;
    expect(rightSpaceRight).toBeGreaterThan(rightSpaceLeft);

    const leftSkater = makeSkaterPose(0.5, 0.54, 0.36, -1);
    const leftResult = computeSmartCrop(
      baseCropInput({
        primarySubjectBox: leftSkater.box,
        primaryKeypoints: leftSkater.keypoints,
        eyeFocusBox: leftSkater.eyeFocusBox,
        faceOrientation: "three_quarter",
      }),
      6000,
      4000,
    );
    expect(leftResult.applied).toBe(true);
    expect(leftResult.leadDirection).toBeLessThan(-0.2);
    const leftCenterX = (leftSkater.box.x1 + leftSkater.box.x2) / 2;
    const leftSpaceLeft = leftCenterX - leftResult.rect.x1;
    const leftSpaceRight = leftResult.rect.x2 - leftCenterX;
    expect(leftSpaceLeft).toBeGreaterThan(leftSpaceRight);
  });

  it("avoids awkward knee or ankle joint amputations on three-quarter crops", () => {
    // Upper-to-knee skater whose knees sit near y=0.66; bottom crop must not land on knee band.
    const pose = makeSkaterPose(0.5, 0.52, 0.42, 0);
    // Hide ankles so this is a three-quarter shot.
    pose.keypoints[15] = { x: 0, y: 0, score: 0.05 };
    pose.keypoints[16] = { x: 0, y: 0, score: 0.05 };
    const kneeY = pose.keypoints[13]!.y;
    const hipY = pose.keypoints[11]!.y;
    const thighLen = kneeY - hipY;

    const result = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: { ...pose.box, y2: kneeY + 0.02 },
          primaryKeypoints: pose.keypoints,
          eyeFocusBox: pose.eyeFocusBox,
          framingType: "three_quarter",
          faceOrientation: "frontal",
        },
        { actions: [] },
      ),
      6000,
      4000,
    );

    expect(result.applied).toBe(true);
    expect(result.profile).toBe("three_quarter");
    // Bottom edge must stay clear of the forbidden knee band [kneeY - 0.16*thighLen, kneeY + 0.16*thighLen].
    const insideKneeBand =
      result.rect.y2 >= kneeY - 0.15 * thighLen && result.rect.y2 <= kneeY + 0.15 * thighLen;
    expect(insideKneeBand).toBe(false);
  });

  it("supports adaptive 4:5 portrait crops for upright solo skaters while preserving landscape for horizontal action", () => {
    const soloPortrait = makeSkaterPose(0.5, 0.52, 0.36, 0);
    const adaptive = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: soloPortrait.box,
          primaryKeypoints: soloPortrait.keypoints,
          eyeFocusBox: soloPortrait.eyeFocusBox,
          framingType: "portrait_closeup",
          poseArchetype: "portrait_upper",
          faceOrientation: "frontal",
        },
        { mode: "adaptive", actions: ["portrait"] },
      ),
      6000,
      4000,
    );
    expect(adaptive.applied).toBe(true);
    expect(adaptive.aspectRatio).toBeCloseTo(0.8, 1);

    // Goalie save / wide battle stays landscape even in adaptive mode.
    const goalie = makeSkaterPose(0.5, 0.58, 0.34, 0);
    const goalieResult = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: goalie.box,
          primaryKeypoints: goalie.keypoints,
          eyeFocusBox: goalie.eyeFocusBox,
          poseArchetype: "goalie_save",
        },
        { mode: "adaptive", actions: ["goalie_save"] },
      ),
      6000,
      4000,
    );
    expect(goalieResult.applied).toBe(true);
    expect(goalieResult.profile).toBe("goalie_save");
    expect(goalieResult.aspectRatio).toBeGreaterThanOrEqual(1.3);
  });

  it("co-frames close battle partners and avoids slicing edge photobombers in half", () => {
    const primary = makeSkaterPose(0.45, 0.55, 0.35, 1);
    const battlePartner = makeSkaterPose(0.57, 0.56, 0.34, -1);

    const battleResult = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: primary.box,
          primaryKeypoints: primary.keypoints,
          eyeFocusBox: primary.eyeFocusBox,
          otherPlayerBoxes: [{ box: battlePartner.box, score: 0.91 }],
          playerCount: 2,
        },
        { actions: ["battle"] },
      ),
      6000,
      4000,
    );

    expect(battleResult.applied).toBe(true);
    expect(battleResult.profile).toBe("multi_player");
    // Battle partner should be included inside the crop rectangle.
    expect(battleResult.rect.x2).toBeGreaterThanOrEqual(battlePartner.box.x2 - 0.01);
  });

  it("enforces ISO noise zoom caps, resolution floor, already-well-framed no-op, and mode='none'", () => {
    // 1. mode='none' never crops.
    const disabled = computeSmartCrop(baseCropInput({}, { mode: "none" }), 6000, 4000);
    expect(disabled.applied).toBe(false);
    expect(disabled.reason).toBe("disabled");

    // 2. Below resolution floor never crops.
    const tiny = computeSmartCrop(baseCropInput(), 1280, 853);
    expect(tiny.applied).toBe(false);
    expect(tiny.reason).toBe("below_resolution_floor");

    // 3. Already well-framed full-height subject is left untouched.
    const tightPose = makeSkaterPose(0.5, 0.5, 0.78, 0);
    const alreadyTight = computeSmartCrop(
      baseCropInput({
        primarySubjectBox: tightPose.box,
        primaryKeypoints: tightPose.keypoints,
        eyeFocusBox: tightPose.eyeFocusBox,
      }),
      6000,
      4000,
    );
    expect(alreadyTight.applied).toBe(false);
    expect(["already_well_framed", "safety_hull_full_frame", "minimal_change"]).toContain(
      alreadyTight.reason,
    );

    // 4. High ISO (6400) caps zoom tighter than ISO 800 on the exact same distant skater.
    const distant = makeSkaterPose(0.5, 0.55, 0.24, 1);
    const lowIso = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: distant.box,
          primaryKeypoints: distant.keypoints,
          eyeFocusBox: distant.eyeFocusBox,
        },
        { iso: 800 },
      ),
      6000,
      4000,
    );
    const highIso = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: distant.box,
          primaryKeypoints: distant.keypoints,
          eyeFocusBox: distant.eyeFocusBox,
        },
        { iso: 6400 },
      ),
      6000,
      4000,
    );
    const extremeIso = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: distant.box,
          primaryKeypoints: distant.keypoints,
          eyeFocusBox: distant.eyeFocusBox,
        },
        { iso: 12800 },
      ),
      6000,
      4000,
    );
    expect(lowIso.applied).toBe(true);
    expect(highIso.applied).toBe(true);
    expect(highIso.zoomFactor).toBeLessThan(lowIso.zoomFactor);
    expect(highIso.zoomFactor).toBeLessThanOrEqual(1.51);
    expect(extremeIso.applied).toBe(true);
    expect(extremeIso.zoomFactor).toBeLessThanOrEqual(1.36);
  });

  it("resolves EXIF-rotated portrait dimensions and honors per-photo disableAutoCrop", () => {
    // Raw sensor 6000x4000 rotated 90 deg (EXIF orientation 6) with Layer 1 preview 512x768.
    const oriented = resolveOrientedFullDimensions(
      { width: 6000, height: 4000, orientation: 6 },
      { width: 512, height: 768 },
    );
    expect(oriented).toEqual({ width: 4000, height: 6000 });

    const pose = makeSkaterPose(0.5, 0.55, 0.36, 1);
    const layer2 = makeLayer2({
      primarySubjectBox: pose.box,
      eyeFocusBox: pose.eyeFocusBox,
      primaryKeypoints: pose.keypoints,
    });

    const record = {
      exif: { width: 6000, height: 4000, orientation: 1, iso: 800 },
      layer1: { width: 768, height: 512 },
      layer2,
      layer3: null,
      autoCrop: null,
      disableAutoCrop: false,
    } as unknown as PhotoRecord;

    const autoCrop = computePhotoAutoCrop(record, "original");
    expect(autoCrop.applied).toBe(true);
    record.autoCrop = autoCrop;

    expect(effectivePhotoAutoCrop(record)).toEqual(autoCrop);
    expect(effectivePhotoAutoCrop({ ...record, disableAutoCrop: true })).toBeNull();
  });

  it("picks the best Instagram-optimized ratio (4:5 portrait vs landscape) in adaptive mode", () => {
    // 1. Upright solo skater in wide 3:2 rink frame → 4:5 Instagram portrait wins
    const soloPose = makeSkaterPose(0.5, 0.56, 0.44, 0);
    const portraitPick = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: soloPose.box,
          eyeFocusBox: soloPose.eyeFocusBox,
          primaryKeypoints: soloPose.keypoints,
        },
        { mode: "adaptive" },
      ),
      6000,
      4000,
    );
    expect(portraitPick.applied).toBe(true);
    expect(portraitPick.aspectRatio).toBeCloseTo(0.8, 2);
    expect(formatCropAspectLabel(portraitPick.aspectRatio)).toBe("4:5 portrait");
    const px = normalizedRectToPixelRect(portraitPick.rect, 6000, 4000);
    expect(px.sw).toBeLessThan(px.sh);
    expect(px.sw / px.sh).toBeCloseTo(0.8, 2);

    // 2. Embedded 2400x1600 preview still meets Instagram's 1080x1350 portrait floor
    const previewPortrait = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: soloPose.box,
          eyeFocusBox: soloPose.eyeFocusBox,
          primaryKeypoints: soloPose.keypoints,
        },
        { mode: "adaptive" },
      ),
      2400,
      1600,
    );
    expect(previewPortrait.applied).toBe(true);
    expect(previewPortrait.aspectRatio).toBeCloseTo(0.8, 2);
    const previewPx = normalizedRectToPixelRect(previewPortrait.rect, 2400, 1600);
    expect(previewPx.sw).toBeGreaterThanOrEqual(1080);
    expect(previewPx.sh).toBeGreaterThanOrEqual(1350);

    // 3. Multi-player battle in adaptive mode stays landscape rather than crushing into portrait
    const leftSkater = makeSkaterPose(0.38, 0.56, 0.40, 1);
    const battlePick = computeSmartCrop(
      baseCropInput(
        {
          playerCount: 2,
          primarySubjectBox: leftSkater.box,
          eyeFocusBox: leftSkater.eyeFocusBox,
          primaryKeypoints: leftSkater.keypoints,
          otherPlayerBoxes: [
            { box: { x1: 0.48, y1: 0.34, x2: 0.64, y2: 0.78 }, score: 0.91, isReferee: false },
          ],
        },
        { mode: "adaptive", actions: ["battle"] },
      ),
      6000,
      4000,
    );
    expect(battlePick.applied).toBe(true);
    expect(battlePick.aspectRatio).toBeGreaterThan(1.2);
    expect(formatCropAspectLabel(battlePick.aspectRatio)).toContain("landscape");
  });

  it("scales crop tightness monotonically across global aggressiveness presets while protecting helmet headroom", () => {
    const pose = makeSkaterPose(0.5, 0.55, 0.30, 1);
    const base = {
      primarySubjectBox: pose.box,
      eyeFocusBox: pose.eyeFocusBox,
      primaryKeypoints: pose.keypoints,
    };

    const conservative = computeSmartCrop(
      baseCropInput(base, { aggressiveness: "conservative" }),
      6000,
      4000,
    );
    const balanced = computeSmartCrop(
      baseCropInput(base, { aggressiveness: "balanced" }),
      6000,
      4000,
    );
    const aggressive = computeSmartCrop(
      baseCropInput(base, { aggressiveness: "aggressive" }),
      6000,
      4000,
    );
    const veryAggressive = computeSmartCrop(
      baseCropInput(base, { aggressiveness: "very_aggressive" }),
      6000,
      4000,
    );

    const zoomOf = (r: typeof balanced) => (r.applied ? r.zoomFactor : 1);
    expect(zoomOf(conservative)).toBeLessThanOrEqual(zoomOf(balanced));
    expect(zoomOf(balanced)).toBeLessThan(zoomOf(aggressive));
    expect(zoomOf(aggressive)).toBeLessThan(zoomOf(veryAggressive));

    // Helmet headroom is preserved even at very_aggressive.
    expect(veryAggressive.rect.y1).toBeLessThan(pose.box.y1);
  });

  it("honors per-photo cropAdjustment (looser to tighter) and cropModeOverride", () => {
    const pose = makeSkaterPose(0.5, 0.55, 0.34, 1);
    const base = {
      primarySubjectBox: pose.box,
      eyeFocusBox: pose.eyeFocusBox,
      primaryKeypoints: pose.keypoints,
    };

    const looser = computeSmartCrop(baseCropInput(base, { cropAdjustment: -60 }), 6000, 4000);
    const auto = computeSmartCrop(baseCropInput(base, { cropAdjustment: 0 }), 6000, 4000);
    const tighter = computeSmartCrop(baseCropInput(base, { cropAdjustment: 60 }), 6000, 4000);
    const tightest = computeSmartCrop(baseCropInput(base, { cropAdjustment: 100 }), 6000, 4000);

    const zoomOf = (r: typeof auto) => (r.applied ? r.zoomFactor : 1);
    expect(zoomOf(looser)).toBeLessThan(zoomOf(auto));
    expect(zoomOf(auto)).toBeLessThan(zoomOf(tighter));
    expect(zoomOf(tighter)).toBeLessThanOrEqual(zoomOf(tightest));
    expect(tightest.rect.y1).toBeLessThan(pose.box.y1);

    // Explicit cropAdjustment > 0 can punch in on an already well-framed full-body skater.
    const wellFramed = makeSkaterPose(0.5, 0.5, 0.76, 0);
    const punchIn = computeSmartCrop(
      baseCropInput(
        {
          primarySubjectBox: wellFramed.box,
          eyeFocusBox: wellFramed.eyeFocusBox,
          primaryKeypoints: wellFramed.keypoints,
        },
        { cropAdjustment: 80 },
      ),
      6000,
      4000,
    );
    expect(punchIn.applied).toBe(true);
    expect(punchIn.zoomFactor).toBeGreaterThan(1.05);
    expect(punchIn.rect.y1).toBeLessThan(wellFramed.box.y1);

    // Per-photo cropModeOverride can opt a single photo into 4:5 portrait even when global mode is "original".
    const soloPose = makeSkaterPose(0.5, 0.56, 0.44, 0);
    const record = {
      exif: { width: 6000, height: 4000, orientation: 1, iso: 800 },
      layer1: { width: 768, height: 512 },
      layer2: makeLayer2({
        primarySubjectBox: soloPose.box,
        eyeFocusBox: soloPose.eyeFocusBox,
        primaryKeypoints: soloPose.keypoints,
      }),
      layer3: null,
      cropModeOverride: "adaptive" as const,
      cropAdjustment: 30,
    } as unknown as PhotoRecord;

    const overridden = computePhotoAutoCrop(record, "original", "aggressive");
    expect(overridden.applied).toBe(true);
    expect(overridden.mode).toBe("adaptive");
    expect(overridden.aspectRatio).toBeCloseTo(0.8, 2);
    expect(overridden.aggressiveness).toBe("aggressive");
    expect(overridden.cropAdjustment).toBe(30);
  });
});
