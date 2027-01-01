import { afterEach, describe, expect, it, vi } from "vitest";
import {
  AutoModel,
  AutoModelForImageTextToText,
  AutoProcessor,
  AutoTokenizer,
  Florence2ForConditionalGeneration,
  RawImage,
  env,
} from "@huggingface/transformers";

import {
  DEFAULT_PIPELINE_CONFIG,
  type Keypoint2D,
  type PipelineConfig,
  type PoseDetection,
} from "../src/types";
import {
  computeBoxIoU,
  evaluateFramedPlayerSharpness,
  evaluatePoseAndFraming,
  postProcessRtmoPoseOutput,
  postProcessYolo26End2EndPoseOutput,
  postProcessYoloPoseOutput,
  transposeYoloOutput,
} from "../src/lib/poseScoring";
import {
  applyHockeyIdentityHeuristics,
  buildHockeyVlmPrompt,
  detectOpponentTorsoFromRgb,
  parseVlmJsonResponse,
} from "../src/lib/vlmPrompt";
import {
  buildCachedSiglipTextBank,
  capSiglipTokenizerLength,
  configureTransformersEnv,
  decodePoseModelOutputs,
  probeWebGpuCapabilities,
  runJerseyOcrInference,
  runPoseInference,
  runSiglipZeroShot,
  runVlmInference,
  scoreSkatingBalance,
  scoreSiglipContrastAxis,
  unloadAllModels,
} from "../src/lib/inferenceStack";
import { handleInferenceWorkerRequest } from "../src/workers/inferenceWorker";

function makeKeypoints(
  overrides: Partial<Record<number, Keypoint2D>> = {},
): Keypoint2D[] {
  return Array.from({ length: 17 }, (_, idx) => {
    return overrides[idx] ?? { x: 0.5, y: 0.5, score: 0 };
  });
}

function createFullBodySkaterKeypoints(opts?: {
  crouch?: boolean;
  orientation?: "frontal" | "three_quarter" | "profile" | "away";
  noseScoreOverride?: number;
}): Keypoint2D[] {
  const crouch = opts?.crouch ?? true;
  const orientation = opts?.orientation ?? "frontal";

  const faceMap: Record<
    NonNullable<typeof opts>["orientation"] & string,
    Record<number, Keypoint2D>
  > = {
    frontal: {
      0: { x: 0.5, y: 0.2, score: opts?.noseScoreOverride ?? 0.88 }, // nose
      1: { x: 0.515, y: 0.185, score: 0.86 }, // left_eye
      2: { x: 0.485, y: 0.185, score: 0.85 }, // right_eye
      3: { x: 0.535, y: 0.195, score: 0.72 }, // left_ear
      4: { x: 0.465, y: 0.195, score: 0.72 }, // right_ear
    },
    three_quarter: {
      0: { x: 0.475, y: 0.2, score: 0.78 }, // nose shifted toward side
      1: { x: 0.495, y: 0.185, score: 0.82 }, // one strong eye
      2: { x: 0.468, y: 0.188, score: 0.24 }, // far eye occluded
      3: { x: 0.53, y: 0.196, score: 0.78 },
      4: { x: 0.46, y: 0.198, score: 0.12 },
    },
    profile: {
      0: { x: 0.44, y: 0.2, score: 0.34 }, // weak nose in profile
      1: { x: 0.455, y: 0.188, score: 0.26 }, // weak eye < 0.35
      2: { x: 0.45, y: 0.188, score: 0.08 },
      3: { x: 0.51, y: 0.195, score: 0.84 }, // strong ear
      4: { x: 0.49, y: 0.195, score: 0.05 },
    },
    away: {
      0: { x: 0.5, y: 0.2, score: 0.05 }, // back of helmet: no nose
      1: { x: 0.51, y: 0.19, score: 0.06 }, // eyes < 0.22
      2: { x: 0.49, y: 0.19, score: 0.04 },
      3: { x: 0.53, y: 0.2, score: 0.68 }, // ears visible from back
      4: { x: 0.47, y: 0.2, score: 0.66 },
    },
  };

  if (crouch) {
    // Dynamic forward/lateral skating crouch + wide stride + extended stickhandling arms
    return makeKeypoints({
      ...faceMap[orientation],
      5: { x: 0.56, y: 0.28, score: 0.92 }, // left_shoulder
      6: { x: 0.44, y: 0.29, score: 0.92 }, // right_shoulder
      7: { x: 0.63, y: 0.38, score: 0.88 }, // left_elbow bent
      8: { x: 0.37, y: 0.37, score: 0.88 }, // right_elbow bent
      9: { x: 0.7, y: 0.34, score: 0.86 }, // left_wrist extended on stick
      10: { x: 0.31, y: 0.41, score: 0.86 }, // right_wrist extended
      11: { x: 0.48, y: 0.52, score: 0.9 }, // left_hip (shifted -> torso lean > 18 deg)
      12: { x: 0.4, y: 0.53, score: 0.9 }, // right_hip
      13: { x: 0.58, y: 0.65, score: 0.89 }, // left_knee flexed forward (~120 deg)
      14: { x: 0.33, y: 0.68, score: 0.89 }, // right_knee stride push
      15: { x: 0.52, y: 0.84, score: 0.86 }, // left_ankle tucked under flexed knee
      16: { x: 0.24, y: 0.79, score: 0.85 }, // right_ankle wide push-off + lifted
    });
  }

  // Upright standing-still stoppage pose: vertical torso, straight legs, narrow ankles, passive arms
  return makeKeypoints({
    ...faceMap[orientation],
    5: { x: 0.54, y: 0.27, score: 0.92 },
    6: { x: 0.46, y: 0.27, score: 0.92 },
    7: { x: 0.55, y: 0.4, score: 0.88 },
    8: { x: 0.45, y: 0.4, score: 0.88 },
    9: { x: 0.55, y: 0.52, score: 0.85 },
    10: { x: 0.45, y: 0.52, score: 0.85 },
    11: { x: 0.53, y: 0.52, score: 0.9 },
    12: { x: 0.47, y: 0.52, score: 0.9 },
    13: { x: 0.53, y: 0.7, score: 0.89 },
    14: { x: 0.47, y: 0.7, score: 0.89 },
    15: { x: 0.53, y: 0.88, score: 0.87 },
    16: { x: 0.47, y: 0.88, score: 0.87 },
  });
}

describe("YOLOv8-pose tensor post-processing & IoU NMS", () => {
  it("transposes [1, 56, N] output, normalizes letterboxed coordinates, and deduplicates overlapping boxes via NMS", () => {
    const numChannels = 56;
    const numAnchors = 5;
    // Simulate [1, 56, 5] channel-major tensor for a 1200x800 image scaled to 640x427 inside 640x640
    const scaledWidth = 640;
    const scaledHeight = 427;
    const origWidth = 1200;
    const origHeight = 800;

    const channelMajor = new Float32Array(numChannels * numAnchors);
    const setAnchorChannel = (anchor: number, ch: number, val: number) => {
      channelMajor[ch * numAnchors + anchor] = val;
    };

    // Anchor 0: Strong primary player at center (320, 213.5), size 160x300, conf 0.91
    setAnchorChannel(0, 0, 320);
    setAnchorChannel(0, 1, 213.5);
    setAnchorChannel(0, 2, 160);
    setAnchorChannel(0, 3, 300);
    setAnchorChannel(0, 4, 0.91);
    // Nose keypoint at center-top
    setAnchorChannel(0, 5, 320);
    setAnchorChannel(0, 6, 100);
    setAnchorChannel(0, 7, 0.88);

    // Anchor 1: Duplicate high-IoU overlapping box around same player, lower conf 0.76 -> should be suppressed
    setAnchorChannel(1, 0, 324);
    setAnchorChannel(1, 1, 215);
    setAnchorChannel(1, 2, 158);
    setAnchorChannel(1, 3, 296);
    setAnchorChannel(1, 4, 0.76);

    // Anchor 2: Distinct secondary player on left side (110, 220), conf 0.68 -> should survive
    setAnchorChannel(2, 0, 110);
    setAnchorChannel(2, 1, 220);
    setAnchorChannel(2, 2, 100);
    setAnchorChannel(2, 3, 240);
    setAnchorChannel(2, 4, 0.68);

    // Anchor 3: Below confidence threshold (conf 0.12) -> filtered out
    setAnchorChannel(3, 0, 500);
    setAnchorChannel(3, 1, 200);
    setAnchorChannel(3, 2, 120);
    setAnchorChannel(3, 3, 240);
    setAnchorChannel(3, 4, 0.12);

    // Anchor 4: Ghost box deep inside bottom letterbox padding (cy = 580 > scaledHeight 427) -> filtered out
    setAnchorChannel(4, 0, 320);
    setAnchorChannel(4, 1, 580);
    setAnchorChannel(4, 2, 80);
    setAnchorChannel(4, 3, 80);
    setAnchorChannel(4, 4, 0.85);

    const transposed = transposeYoloOutput(channelMajor, numChannels, numAnchors);
    const detections = postProcessYoloPoseOutput(
      transposed,
      numAnchors,
      numChannels,
      scaledWidth,
      scaledHeight,
      origWidth,
      origHeight,
      0.25,
      0.45,
    );

    expect(detections).toHaveLength(2);
    expect(detections[0].score).toBeCloseTo(0.91, 2);
    expect(detections[1].score).toBeCloseTo(0.68, 2);

    // Center X = 320 / 640 = 0.5, Width = 160 / 640 = 0.25 -> x1 = 0.375, x2 = 0.625
    expect(detections[0].box.x1).toBeCloseTo(0.375, 3);
    expect(detections[0].box.x2).toBeCloseTo(0.625, 3);
    expect(detections[0].keypoints).toHaveLength(17);
    expect(detections[0].keypoints[0].x).toBeCloseTo(0.5, 3);
    expect(detections[0].keypoints[0].y).toBeCloseTo(100 / 427, 3);
    expect(detections[0].keypoints[0].score).toBeCloseTo(0.88, 2);

    expect(computeBoxIoU(detections[0].box, detections[1].box)).toBe(0);
  });
});

describe("Player selection around officials", () => {
  const width = 480;
  const height = 360;
  const center = 0.55;
  const official: PoseDetection = {
    box: { x1: 0.22, y1: 0.09, x2: 0.82, y2: 0.94 },
    score: 0.98,
    keypoints: createFullBodySkaterKeypoints({ crouch: false }).map((p) => ({
      ...p,
      x: center + (p.x - 0.5) * 1.8 - (p.y - 0.27) * 0.4,
    })),
  };
  const skater: PoseDetection = {
    box: { x1: 0.04, y1: 0.24, x2: 0.34, y2: 0.86 },
    score: 0.78,
    keypoints: createFullBodySkaterKeypoints().map((p) => ({
      ...p,
      x: 0.2 + (p.x - 0.5) * 0.6,
      y: 0.18 + p.y * 0.75,
    })),
  };
  type RGB = [number, number, number];
  const dark: RGB = [31, 24, 44];
  const light: RGB = [183, 175, 202];
  const navy: RGB = [15, 30, 95];

  // A small navy skater beside a larger, leaning subject. Draw in jersey coordinates.
  function scene(jersey: (x: number, y: number) => RGB, includeSkater = true) {
    const rgba = new Uint8ClampedArray(width * height * 4);
    rgba.fill(255);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const dy = y - height * 0.27;
        const dx = x - width * center + dy * 0.4 * width / height;
        const index = (y * width + x) * 4;
        if (Math.abs(dx) < 42 && dy >= 0 && dy < 90) rgba.set(jersey(dx, dy), index);
        if (includeSkater && x > 50 && x < 134 && y > 100 && y < 214) {
          const detail = (Math.floor(x / 5) + Math.floor(y / 5)) % 4 === 0;
          rgba.set(detail ? light : navy, index);
        }
      }
    }
    return rgba;
  }

  const striped = scene((x, y) => {
    if (y > 58 && x > 0) return navy; // foreground skater partially covers the official
    return Math.floor((x + 2 * Math.sin(y / 12)) / 8) % 2 === 0 ? dark : light;
  });

  it("keeps the skater's boxes, joints, jersey, focus and pose scores regardless of order", () => {
    const poses = [official, skater];
    expect(evaluatePoseAndFraming(poses, width, height).primarySubjectBox).toEqual(official.box);
    const player = evaluatePoseAndFraming([skater], width, height, striped);
    expect(player.primarySubjectBox).toEqual(skater.box);
    expect(player.jerseyColor).toBe("color");
    expect(player.eyeFocusBox).not.toBeNull();
    expect(player.jerseyCropBox).not.toBeNull();
    expect(player.playerSharpnessScore).toBeGreaterThan(44);
    const withOfficialFirst = evaluatePoseAndFraming(poses, width, height, striped);
    expect(withOfficialFirst.otherPlayerBoxes).toEqual([
      { box: official.box, score: official.score, isReferee: true },
    ]);
    const { otherPlayerBoxes: _ref1, ...skaterFields1 } = withOfficialFirst;
    expect(skaterFields1).toEqual(player);
    const deferred = { includePlayerSharpness: false };
    const withOfficialDeferred = evaluatePoseAndFraming([skater, official], width, height, striped, deferred);
    expect(withOfficialDeferred.otherPlayerBoxes).toEqual([
      { box: official.box, score: official.score, isReferee: true },
    ]);
    const { otherPlayerBoxes: _ref2, ...skaterFields2 } = withOfficialDeferred;
    expect(skaterFields2).toEqual(evaluatePoseAndFraming([skater], width, height, striped, deferred));
  });

  it("returns the normal no-subject result for an official alone", () => {
    const alone = scene((x) => Math.floor(x / 9) % 2 ? light : dark, false);
    expect(evaluatePoseAndFraming([official], width, height, alone))
      .toEqual(evaluatePoseAndFraming([], width, height, alone));
  });

  it("does not infer stripes without a reliable torso", () => {
    const incomplete = { ...official, keypoints: official.keypoints.slice(0, 11) };
    expect(evaluatePoseAndFraming([incomplete], width, height, striped).playerCount).toBe(1);
  });

  const jerseys: Record<string, (x: number, y: number) => RGB> = {
    "black with white trim": (x, y) => Math.abs(x) > 29 || y > 70 ? light : dark,
    "white with black 11": (x) => Math.abs(Math.abs(x) - 10) < 4 ? dark : light,
    "black with white 00": (x, y) => largeDigits(x, y, false) ? light : dark,
    "white with black 88": (x, y) => largeDigits(x, y, true) ? dark : light,
    "two vertical accent bands": (x) => Math.abs(Math.abs(x) - 18) < 6 ? light : dark,
    "horizontal stripes": (_, y) => Math.floor(y / 8) % 2 ? light : dark,
    "navy and white stripes": (x) => Math.floor(x / 8) % 2 ? navy : light,
    "checkered pattern": (x, y) => (Math.floor(x / 8) + Math.floor(y / 8)) % 2 ? light : dark,
  };
  function largeDigits(x: number, y: number, middleBar: boolean) {
    const dx = Math.abs(Math.abs(x) - 16);
    return dx < 14 && y > 13 && y < 79 &&
      (dx > 8 || y < 21 || y > 72 || (middleBar && Math.abs(y - 46) < 4));
  }

  it.each(Object.keys(jerseys))("keeps a player wearing %s", (name) => {
    const result = evaluatePoseAndFraming([official, skater], width, height, scene(jerseys[name]));
    expect(result.playerCount).toBe(2);
    expect(result.primarySubjectBox).toEqual(official.box);
  });
});

describe("Pose face/eye scoring & local eye-plane focus sharpness", () => {
  const baseBox = { x1: 0.34, y1: 0.12, x2: 0.66, y2: 0.88 };

  it("measures lost detail on the player before the separate sharpness pass, not on surrounding ice", () => {
    const width = 300;
    const height = 200;
    const detection = { box: baseBox, score: 0.92, keypoints: createFullBodySkaterKeypoints() };
    function measure(headGain: number, shirt: number[], flat = false) {
      const rgba = new Uint8ClampedArray(width * height * 4).fill(255);
      for (let y = 20; y < 110; y++) {
        for (let x = 105; x < 186; x++) {
          const stripe = ((x >> 2) ^ (y >> 2)) & 1;
          const head = flat ? 205 : headGain * (stripe ? 160 : 55);
          rgba.set(y < 54 ? [head, head, head] : shirt, (y * width + x) * 4);
        }
      }
      return evaluatePoseAndFraming([detection], width, height, rgba, { includePlayerSharpness: false });
    }
    const navy = [22, 45, 89];
    const white = [236, 242, 255];
    const normal = measure(1, navy);
    const dim = measure(0.4, navy);
    const black = measure(0, navy);
    expect(normal.playerSharpnessScore).toBeUndefined();
    expect(normal.playerExposureScore).toBeGreaterThanOrEqual(90);
    expect(measure(1, white).playerExposureScore).toBeCloseTo(normal.playerExposureScore!);
    expect(dim.playerExposureScore).toBeLessThan(normal.playerExposureScore! - 10);
    expect(black.playerExposureScore).toBeLessThan(dim.playerExposureScore!);
    expect(measure(1, navy, true).playerExposureScore).toBeLessThan(85);
    expect(measure(1, [255, 255, 255]).playerExposureScore).toBeLessThan(60);
    expect(measure(1, [5, 7, 9]).playerExposureScore).toBeLessThan(60);
    expect(evaluatePoseAndFraming([detection], width, height).playerExposureScore).toBeNull();
  });

  it("ranks frontal > three_quarter > profile > away (back of helmet) accurately", () => {
    const frontal = evaluatePoseAndFraming(
      [{ box: baseBox, score: 0.92, keypoints: createFullBodySkaterKeypoints({ orientation: "frontal" }) }],
      1200,
      800,
    );
    const frontalCageBar = evaluatePoseAndFraming(
      [
        {
          box: baseBox,
          score: 0.92,
          keypoints: createFullBodySkaterKeypoints({
            orientation: "frontal",
            noseScoreOverride: 0.18, // Center wire cage bar attenuating nose
          }),
        },
      ],
      5472,
      3648,
    );
    const threeQuarter = evaluatePoseAndFraming(
      [{ box: baseBox, score: 0.92, keypoints: createFullBodySkaterKeypoints({ orientation: "three_quarter" }) }],
      1200,
      800,
    );
    const profile = evaluatePoseAndFraming(
      [{ box: baseBox, score: 0.92, keypoints: createFullBodySkaterKeypoints({ orientation: "profile" }) }],
      1200,
      800,
    );
    const away = evaluatePoseAndFraming(
      [{ box: baseBox, score: 0.92, keypoints: createFullBodySkaterKeypoints({ orientation: "away" }) }],
      1200,
      800,
    );

    expect(frontal.faceOrientation).toBe("frontal");
    expect(frontal.eyesVisible).toBe(true);
    expect(frontal.faceEyeScore).toBeGreaterThanOrEqual(80);
    expect(frontal.faceEyeScore).toBeLessThanOrEqual(100);

    expect(frontalCageBar.faceOrientation).toBe("frontal");
    expect(frontalCageBar.eyesVisible).toBe(true);
    expect(frontalCageBar.faceEyeScore).toBeGreaterThanOrEqual(80);

    expect(threeQuarter.faceOrientation).toBe("three_quarter");
    expect(threeQuarter.eyesVisible).toBe(true);
    expect(threeQuarter.faceEyeScore).toBeGreaterThanOrEqual(55);
    expect(threeQuarter.faceEyeScore).toBeLessThanOrEqual(82);

    expect(profile.faceOrientation).toBe("profile");
    expect(profile.eyesVisible).toBe(false);
    expect(profile.faceEyeScore).toBeGreaterThanOrEqual(25);
    expect(profile.faceEyeScore).toBeLessThanOrEqual(50);

    expect(away.faceOrientation).toBe("away");
    expect(away.eyesVisible).toBe(false);
    expect(away.faceEyeScore).toBeGreaterThanOrEqual(0);
    expect(away.faceEyeScore).toBeLessThanOrEqual(18);

    expect(frontal.faceEyeScore).toBeGreaterThan(threeQuarter.faceEyeScore);
    expect(threeQuarter.faceEyeScore).toBeGreaterThan(profile.faceEyeScore);
    expect(profile.faceEyeScore).toBeGreaterThan(away.faceEyeScore);
  });

  it("boosts tack-sharp cage/eye plane focus and penalizes blurry back-focused faces", () => {
    const width = 200;
    const height = 200;
    const det: PoseDetection = {
      box: baseBox,
      score: 0.93,
      keypoints: createFullBodySkaterKeypoints({ orientation: "frontal" }),
    };

    // Flat/blurry uniform gray RGBA buffer simulating severe back-focus / motion blur on face
    const blurryRgba = new Uint8ClampedArray(width * height * 4);
    blurryRgba.fill(140);

    // High-contrast crisp wire-cage + eye detail inside the upper face region
    const sharpRgba = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const val = (x + y) % 2 === 0 ? 25 : 235;
        sharpRgba[idx] = val;
        sharpRgba[idx + 1] = val;
        sharpRgba[idx + 2] = val;
        sharpRgba[idx + 3] = 255;
      }
    }

    const baseline = evaluatePoseAndFraming([det], width, height);
    const sharpEval = evaluatePoseAndFraming([det], width, height, sharpRgba);
    const blurryEval = evaluatePoseAndFraming([det], width, height, blurryRgba);

    expect(sharpEval.faceEyeScore).toBeGreaterThan(baseline.faceEyeScore);
    expect(blurryEval.faceEyeScore).toBeLessThan(baseline.faceEyeScore - 15);
    expect(sharpEval.faceEyeScore - blurryEval.faceEyeScore).toBeGreaterThan(25);
  });

  it("rejects back-focused frames with sharp rink boards and a blurry skater, while rewarding sharp players on bokeh", () => {
    const width = 240;
    const height = 160;
    const det: PoseDetection = {
      box: baseBox,
      score: 0.94,
      keypoints: createFullBodySkaterKeypoints({ orientation: "frontal", crouch: false }),
    };

    // Helper: inside upright skater's body silhouette (narrower than baseBox [0.34..0.66],
    // so the outer corners of primarySubjectBox contain sharp background boards).
    const isInsideSkater = (nx: number, ny: number): boolean =>
      nx >= 0.4 && nx <= 0.6 && ny >= 0.14 && ny <= 0.89;

    // 1. Back-focused frame: razor-sharp rink boards everywhere outside the skater
    // (including inside the top/side corners of primarySubjectBox!), while the skater
    // has only a soft out-of-focus dark/light jersey gradient.
    const backFocusedRgba = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const nx = x / width;
        const ny = y / height;
        let val: number;
        if (isInsideSkater(nx, ny)) {
          // Smooth low-frequency gradient across jersey/pants (high Sobel, near-zero Laplacian)
          val = Math.round(95 + 55 * Math.sin((ny - 0.16) * Math.PI * 3));
        } else {
          // Tack-sharp board ads & lettering in background
          val = (x % 2 === 0 ? 35 : 225) ^ ((y % 4 === 0 ? 15 : 0));
        }
        backFocusedRgba[idx] = val;
        backFocusedRgba[idx + 1] = val;
        backFocusedRgba[idx + 2] = val;
        backFocusedRgba[idx + 3] = 255;
      }
    }

    // 2. Sharp player on creamy telephoto bokeh background
    const sharpPlayerRgba = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const idx = (y * width + x) * 4;
        const nx = x / width;
        const ny = y / height;
        let val: number;
        if (isInsideSkater(nx, ny)) {
          // Crisp jersey weave, crest, and helmet cage detail
          val = (x + y) % 2 === 0 ? 30 : 210;
        } else {
          // Smooth out-of-focus arena background
          val = Math.round(135 + 10 * Math.sin(nx * Math.PI));
        }
        sharpPlayerRgba[idx] = val;
        sharpPlayerRgba[idx + 1] = val;
        sharpPlayerRgba[idx + 2] = val;
        sharpPlayerRgba[idx + 3] = 255;
      }
    }

    const noPixels = evaluatePoseAndFraming([det], width, height);
    expect(noPixels.subjectSharpnessScore).toBeNull();
    expect(noPixels.subjectBackgroundBlurRatio).toBeNull();

    const backFocused = evaluatePoseAndFraming([det], width, height, backFocusedRgba);
    expect(backFocused.subjectSharpnessScore).not.toBeNull();
    expect(backFocused.subjectSharpnessScore!).toBeLessThan(44);
    expect(backFocused.subjectBackgroundBlurRatio).not.toBeNull();
    expect(backFocused.subjectBackgroundBlurRatio!).toBeLessThan(0.8);

    const sharpPlayer = evaluatePoseAndFraming([det], width, height, sharpPlayerRgba);
    expect(sharpPlayer.subjectSharpnessScore).not.toBeNull();
    expect(sharpPlayer.subjectSharpnessScore!).toBeGreaterThanOrEqual(70);
    expect(sharpPlayer.subjectBackgroundBlurRatio).not.toBeNull();
    expect(sharpPlayer.subjectBackgroundBlurRatio!).toBeGreaterThan(1.25);
  });
});

describe("Athletic skating kinematics & framing classification", () => {
  it("scores dynamic skating crouch/stride/stick reach much higher than upright stoppage stance", () => {
    const box = { x1: 0.24, y1: 0.12, x2: 0.74, y2: 0.88 };
    const skatingAction = evaluatePoseAndFraming(
      [
        {
          box,
          score: 0.94,
          keypoints: createFullBodySkaterKeypoints({ crouch: true }),
        },
      ],
      1500,
      1000,
    );

    const standingStoppage = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.42, y1: 0.12, x2: 0.58, y2: 0.9 },
          score: 0.94,
          keypoints: createFullBodySkaterKeypoints({ crouch: false }),
        },
      ],
      1500,
      1000,
    );

    expect(skatingAction.poseMovementScore).toBeGreaterThanOrEqual(70);
    expect(standingStoppage.poseMovementScore).toBeLessThanOrEqual(25);
    expect(skatingAction.poseMovementScore).toBeGreaterThan(
      standingStoppage.poseMovementScore + 45,
    );
  });

  it("distinguishes whole_body, portrait_closeup, three_quarter, awkward_crop, distant_wide, and no_subject", () => {
    // 1. Whole body (helmet to unclipped skates, box height ~0.74)
    const wholeBody = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.3, y1: 0.12, x2: 0.7, y2: 0.86 },
          score: 0.95,
          keypoints: createFullBodySkaterKeypoints({ crouch: true, orientation: "frontal" }),
        },
      ],
      1500,
      1000,
    );
    expect(wholeBody.framingType).toBe("whole_body");
    expect(wholeBody.framingScore).toBeGreaterThanOrEqual(80);
    expect(wholeBody.framingScore).toBeLessThanOrEqual(100);
    // Ensure jerseyCropBox includes headroom above box.y1 for helmet-front decals
    expect(wholeBody.jerseyCropBox).not.toBeNull();
    expect(wholeBody.jerseyCropBox!.y1).toBeLessThanOrEqual(0.12);

    // 2. Cinematographic portrait close-up (large frontal face & shoulders, ankles/knees off-frame)
    const portraitCloseup = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.2, y1: 0.08, x2: 0.8, y2: 0.94 },
          score: 0.96,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.34, score: 0.92 },
            1: { x: 0.55, y: 0.29, score: 0.91 },
            2: { x: 0.45, y: 0.29, score: 0.9 },
            3: { x: 0.61, y: 0.33, score: 0.82 },
            4: { x: 0.39, y: 0.33, score: 0.82 },
            5: { x: 0.7, y: 0.62, score: 0.93 },
            6: { x: 0.3, y: 0.62, score: 0.93 },
            7: { x: 0.76, y: 0.9, score: 0.72 },
            8: { x: 0.24, y: 0.9, score: 0.72 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(portraitCloseup.framingType).toBe("portrait_closeup");
    expect(portraitCloseup.framingScore).toBeGreaterThanOrEqual(82);
    expect(portraitCloseup.framingScore).toBeLessThanOrEqual(100);

    // 3. Clean three-quarter knee-up action shot (knees at y=0.68, well clear of bottom edge y2=0.78)
    const threeQuarterCrop = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.34, y1: 0.14, x2: 0.66, y2: 0.78 },
          score: 0.9,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.22, score: 0.85 },
            1: { x: 0.52, y: 0.2, score: 0.85 },
            2: { x: 0.48, y: 0.2, score: 0.85 },
            5: { x: 0.57, y: 0.32, score: 0.9 },
            6: { x: 0.43, y: 0.32, score: 0.9 },
            11: { x: 0.55, y: 0.54, score: 0.88 },
            12: { x: 0.45, y: 0.54, score: 0.88 },
            13: { x: 0.56, y: 0.68, score: 0.82 },
            14: { x: 0.44, y: 0.68, score: 0.82 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(threeQuarterCrop.framingType).toBe("three_quarter");
    expect(threeQuarterCrop.framingScore).toBeGreaterThanOrEqual(62);
    expect(threeQuarterCrop.framingScore).toBeLessThanOrEqual(80);

    // 4. Awkward crop (legs chopped right below knees at bottom edge y2 = 0.99)
    const awkwardChoppedLegs = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.34, y1: 0.18, x2: 0.66, y2: 0.99 },
          score: 0.9,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.24, score: 0.88 },
            1: { x: 0.52, y: 0.22, score: 0.88 },
            2: { x: 0.48, y: 0.22, score: 0.88 },
            5: { x: 0.58, y: 0.36, score: 0.9 },
            6: { x: 0.42, y: 0.36, score: 0.9 },
            11: { x: 0.55, y: 0.62, score: 0.88 },
            12: { x: 0.45, y: 0.62, score: 0.88 },
            13: { x: 0.56, y: 0.84, score: 0.86 },
            14: { x: 0.44, y: 0.85, score: 0.86 },
            15: { x: 0.56, y: 0.992, score: 0.65 }, // Clipped right at bottom edge
          }),
        },
      ],
      1500,
      1000,
    );
    expect(awkwardChoppedLegs.framingType).toBe("awkward_crop");
    expect(awkwardChoppedLegs.framingScore).toBeGreaterThanOrEqual(20);
    expect(awkwardChoppedLegs.framingScore).toBeLessThanOrEqual(42);

    // 5. Distant wide shot (tiny box height 0.12 < 0.18)
    const distantWide = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.46, y1: 0.44, x2: 0.52, y2: 0.56 },
          score: 0.78,
          keypoints: makeKeypoints({
            0: { x: 0.49, y: 0.455, score: 0.6 },
            5: { x: 0.5, y: 0.475, score: 0.7 },
            15: { x: 0.5, y: 0.55, score: 0.6 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(distantWide.framingType).toBe("distant_wide");
    expect(distantWide.framingScore).toBeGreaterThanOrEqual(15);
    expect(distantWide.framingScore).toBeLessThanOrEqual(35);

    // 6. Empty detections -> no_subject
    const noSubject = evaluatePoseAndFraming([], 1500, 1000);
    expect(noSubject.framingType).toBe("no_subject");
    expect(noSubject.framingScore).toBe(0);
    expect(noSubject.playerCount).toBe(0);
    expect(noSubject.poseArchetype).toBe("unknown");
    expect(noSubject.poseAestheticScore).toBe(0);
  });

  it("distinguishes bracing and stumbling from a supported lean or unreliable skates", () => {
    const keypoints = createFullBodySkaterKeypoints();
    const cue = () => evaluatePoseAndFraming([{
      box: { x1: 0.1, y1: 0.1, x2: 0.9, y2: 0.95 }, score: 0.92, keypoints,
    }], 1000, 1000).candidatePoses![0].offBalance;
    keypoints[5] = { x: 0.28, y: 0.38, score: 0.9 };
    keypoints[6] = { x: 0.32, y: 0.38, score: 0.9 };
    keypoints[11] = { x: 0.48, y: 0.55, score: 0.9 };
    keypoints[12] = { x: 0.52, y: 0.55, score: 0.9 };
    keypoints[15] = { x: 0.52, y: 0.9, score: 0.9 };
    keypoints[16] = { x: 0.8, y: 0.85, score: 0.9 };
    expect(cue()).toBeUndefined();
    keypoints[9] = { x: 0.15, y: 0.86, score: 0.9 };
    expect(cue()?.kind).toBe("bracing");
    keypoints[9] = { x: 0.15, y: 0.3, score: 0.9 };
    keypoints[10] = { x: 0.75, y: 0.5, score: 0.9 };
    keypoints[16].y = 0.6;
    expect(cue()?.kind).toBe("stumble");
    keypoints[16].score = 0.1;
    expect(cue()).toBeUndefined();
  });

  it("classifies distinct hockey pose archetypes (gliding, skating, shooting, falling, flying, collision, goalie_save, celebration) with aesthetic score differentiation", () => {
    // 1. Upright gliding on skates (low aesthetic & movement score, high onSkates)
    const gliding = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.42, y1: 0.12, x2: 0.58, y2: 0.9 },
          score: 0.94,
          keypoints: createFullBodySkaterKeypoints({ crouch: false }),
        },
      ],
      1500,
      1000,
    );
    expect(gliding.poseArchetype).toBe("gliding_upright");
    expect(gliding.poseScores!.onSkates).toBeGreaterThanOrEqual(75);
    expect(gliding.poseAestheticScore!).toBeLessThanOrEqual(45);

    // 2. Dynamic skating stride on skates
    const stride = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.24, y1: 0.12, x2: 0.74, y2: 0.88 },
          score: 0.94,
          keypoints: createFullBodySkaterKeypoints({ crouch: true }),
        },
      ],
      1500,
      1000,
    );
    expect(["skating_stride", "shooting_reach"]).toContain(stride.poseArchetype);
    expect(stride.poseScores!.onSkates).toBeGreaterThanOrEqual(65);
    expect(stride.poseAestheticScore!).toBeGreaterThan(gliding.poseAestheticScore! + 30);

    // 3. Falling / sprawled down on ice (hips, knees, and ankles collapsed horizontally near ice plane)
    const falling = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.28, y1: 0.56, x2: 0.72, y2: 0.84 },
          score: 0.92,
          keypoints: makeKeypoints({
            0: { x: 0.36, y: 0.62, score: 0.85 },
            5: { x: 0.42, y: 0.65, score: 0.9 },
            6: { x: 0.44, y: 0.69, score: 0.9 },
            9: { x: 0.32, y: 0.75, score: 0.8 },
            10: { x: 0.38, y: 0.77, score: 0.8 },
            11: { x: 0.56, y: 0.74, score: 0.9 },
            12: { x: 0.58, y: 0.77, score: 0.9 },
            13: { x: 0.62, y: 0.8, score: 0.88 },
            14: { x: 0.64, y: 0.81, score: 0.88 },
            15: { x: 0.68, y: 0.82, score: 0.85 },
            16: { x: 0.7, y: 0.83, score: 0.85 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(falling.poseArchetype).toBe("falling");
    expect(falling.candidatePoses![0].offBalance?.kind).toBe("fall");
    expect(falling.poseScores!.falling).toBeGreaterThanOrEqual(55);
    expect(falling.poseScores!.onSkates).toBeLessThanOrEqual(35);
    expect(falling.poseAestheticScore!).toBeGreaterThan(gliding.poseAestheticScore! + 35);

    // 4. Flying / horizontal diving lunge with feet kicked above hip level
    const flyingDive = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.22, y1: 0.36, x2: 0.78, y2: 0.66 },
          score: 0.93,
          keypoints: makeKeypoints({
            0: { x: 0.28, y: 0.49, score: 0.85 },
            5: { x: 0.36, y: 0.5, score: 0.9 },
            6: { x: 0.38, y: 0.54, score: 0.9 },
            9: { x: 0.24, y: 0.56, score: 0.85 },
            10: { x: 0.26, y: 0.58, score: 0.85 },
            11: { x: 0.54, y: 0.55, score: 0.9 },
            12: { x: 0.56, y: 0.57, score: 0.9 },
            13: { x: 0.66, y: 0.51, score: 0.88 },
            14: { x: 0.68, y: 0.54, score: 0.88 },
            15: { x: 0.75, y: 0.44, score: 0.86 }, // Skate kicked above hip height
            16: { x: 0.76, y: 0.5, score: 0.86 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(flyingDive.poseArchetype).toBe("flying");
    expect(flyingDive.candidatePoses![0].offBalance?.kind).toBe("airborne");
    expect(flyingDive.poseScores!.flying).toBeGreaterThanOrEqual(72);
    expect(flyingDive.poseScores!.onSkates).toBeLessThanOrEqual(20);
    expect(flyingDive.poseAestheticScore!).toBeGreaterThanOrEqual(90);

    // 5. Multi-player physical collision / board battle
    const collision = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.32, y1: 0.16, x2: 0.58, y2: 0.86 },
          score: 0.95,
          keypoints: createFullBodySkaterKeypoints({ crouch: true }),
        },
        {
          box: { x1: 0.42, y1: 0.18, x2: 0.68, y2: 0.87 }, // Heavy overlap with primary skater
          score: 0.91,
          keypoints: createFullBodySkaterKeypoints({ crouch: true }),
        },
      ],
      1500,
      1000,
    );
    expect(collision.poseArchetype).toBe("collision");
    expect(collision.poseScores!.collision).toBeGreaterThanOrEqual(55);
    expect(collision.poseAestheticScore!).toBeGreaterThanOrEqual(80);

    // 6. Goalie butterfly / pad split crease save
    const goalieSave = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.32, y1: 0.36, x2: 0.68, y2: 0.84 },
          score: 0.94,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.42, score: 0.9 },
            5: { x: 0.44, y: 0.5, score: 0.92 },
            6: { x: 0.56, y: 0.5, score: 0.92 },
            9: { x: 0.36, y: 0.58, score: 0.85 },
            10: { x: 0.64, y: 0.58, score: 0.85 },
            11: { x: 0.45, y: 0.68, score: 0.9 },
            12: { x: 0.55, y: 0.68, score: 0.9 },
            13: { x: 0.35, y: 0.78, score: 0.9 }, // Wide splayed butterfly knees near ice
            14: { x: 0.65, y: 0.78, score: 0.9 },
            15: { x: 0.38, y: 0.82, score: 0.75 },
            16: { x: 0.62, y: 0.82, score: 0.75 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(goalieSave.poseArchetype).toBe("goalie_save");
    expect(goalieSave.poseScores!.goalieSave).toBeGreaterThanOrEqual(65);
    expect(goalieSave.poseAestheticScore!).toBeGreaterThanOrEqual(85);

    // 7. Goal celebration (both wrists raised clearly above shoulders and separated)
    const celebration = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.36, y1: 0.14, x2: 0.64, y2: 0.88 },
          score: 0.94,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.24, score: 0.9 },
            5: { x: 0.45, y: 0.34, score: 0.92 },
            6: { x: 0.55, y: 0.34, score: 0.92 },
            7: { x: 0.4, y: 0.24, score: 0.88 },
            8: { x: 0.6, y: 0.24, score: 0.88 },
            9: { x: 0.38, y: 0.16, score: 0.9 }, // Raised celebrating fists
            10: { x: 0.62, y: 0.16, score: 0.9 },
            11: { x: 0.47, y: 0.56, score: 0.9 },
            12: { x: 0.53, y: 0.56, score: 0.9 },
            13: { x: 0.47, y: 0.72, score: 0.88 },
            14: { x: 0.53, y: 0.72, score: 0.88 },
            15: { x: 0.47, y: 0.86, score: 0.88 },
            16: { x: 0.53, y: 0.86, score: 0.88 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(celebration.poseArchetype).toBe("celebration");
    expect(celebration.poseScores!.celebration).toBeGreaterThanOrEqual(75);
    expect(celebration.poseAestheticScore!).toBeGreaterThanOrEqual(88);

    // 8. Depth perspective guard: a smaller farther-away upright skater with a larger foreground
    // skater standing lower in the frame must NOT falsely trigger "flying"!
    const depthPerspectiveCheck = evaluatePoseAndFraming(
      [
        {
          // Closer foreground skater (larger box, lower y2)
          box: { x1: 0.68, y1: 0.36, x2: 0.92, y2: 0.97 },
          score: 0.85,
          keypoints: createFullBodySkaterKeypoints({ crouch: false }),
        },
        {
          // Centered smaller upright skater higher up in image due to perspective
          box: { x1: 0.43, y1: 0.2, x2: 0.57, y2: 0.68 },
          score: 0.96,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.24, score: 0.9 },
            5: { x: 0.47, y: 0.31, score: 0.9 },
            6: { x: 0.53, y: 0.31, score: 0.9 },
            11: { x: 0.48, y: 0.46, score: 0.9 },
            12: { x: 0.52, y: 0.46, score: 0.9 },
            13: { x: 0.48, y: 0.57, score: 0.9 },
            14: { x: 0.52, y: 0.57, score: 0.9 },
            15: { x: 0.48, y: 0.67, score: 0.9 },
            16: { x: 0.52, y: 0.67, score: 0.9 },
          }),
        },
      ],
      1500,
      1000,
    );
    expect(depthPerspectiveCheck.poseArchetype).not.toBe("flying");
    expect(depthPerspectiveCheck.poseScores!.flying).toBe(0);
  });

  it("requires resolved eyes and jersey detail even on a sharply isolated helmet cage", () => {
    const size = 240;
    const box = { x1: 0.225, y1: 0.05, x2: 0.775, y2: 0.95 };
    const eyes = { x1: 0.35, y1: 0.1, x2: 0.65, y2: 0.3 };
    const points = makeKeypoints({
      1: { x: 0.55, y: 0.19, score: 0.95 },
      2: { x: 0.45, y: 0.19, score: 0.95 },
      5: { x: 0.65, y: 0.36, score: 0.95 },
      6: { x: 0.35, y: 0.36, score: 0.95 },
      11: { x: 0.62, y: 0.7, score: 0.95 },
      12: { x: 0.38, y: 0.7, score: 0.95 },
    });
    const check = (blur: "none" | "eyes" | "jersey" | "motion", head = eyes) => {
      const pixels = new Uint8ClampedArray(size * size * 4).fill(180);
      const grid = (x: number, y: number) =>
        (Math.floor(x / 6) + Math.floor(y / 6)) % 2 ? 236 : 16;
      for (let y = 12; y < 228; y++) {
        for (let x = 54; x < 186; x++) {
          let value = grid(x, y);
          if (blur === "motion") {
            value = 0;
            for (let dx = -2; dx <= 2; dx++) value += grid(x + dx, y) / 5;
          } else if (
            (blur === "jersey" && y >= 80) ||
            (blur === "eyes" && Math.abs(x - 120) < 25 && Math.abs(y - 46) < 13)
          ) {
            value = 126;
          }
          const offset = (y * size + x) * 4;
          pixels.fill(value, offset, offset + 3);
        }
      }
      return evaluateFramedPlayerSharpness(
        pixels, size, size, box, head, points, true, "portrait_closeup",
      )!;
    };

    expect(check("none").playerFocusQuality).toBe("tack_sharp");
    const lostEyes = check("eyes");
    expect(lostEyes.eyeDetailScore).toBeLessThan(20);
    expect(lostEyes.torsoSharpnessScore).toBeGreaterThan(80);
    expect(lostEyes.playerFocusQuality).toBe("soft");
    const lostJersey = check("jersey");
    expect(lostJersey.headSharpnessScore).toBeGreaterThan(80);
    expect(lostJersey.torsoSharpnessScore).toBeLessThan(20);
    expect(lostJersey.playerFocusQuality).toBe("soft");
    const motion = check("motion");
    expect(motion.subjectFocusRatio).toBeGreaterThan(4);
    expect(motion.playerFocusQuality).toBe("soft");
    const tiny = check("none", { x1: 0.48, y1: 0.17, x2: 0.52, y2: 0.21 });
    expect(tiny.eyeDetailScore).toBeUndefined();
    expect(tiny.playerFocusQuality).toBe("sharp");

    // Medium head (48x48px < 56px) on a whole-body skater must NOT be capped at 50.0 when cage wires
    // soften tiny eye patches while helmet shell and jersey crest remain tack-sharp (>80).
    const mediumHead = { x1: 0.4, y1: 0.1, x2: 0.6, y2: 0.3 };
    const pixels = new Uint8ClampedArray(size * size * 4).fill(180);
    const grid = (x: number, y: number) =>
      (Math.floor(x / 6) + Math.floor(y / 6)) % 2 ? 236 : 16;
    for (let y = 12; y < 228; y++) {
      for (let x = 54; x < 186; x++) {
        const value = Math.abs(x - 120) < 25 && Math.abs(y - 46) < 13 ? 126 : grid(x, y);
        const offset = (y * size + x) * 4;
        pixels.fill(value, offset, offset + 3);
      }
    }
    const wholeBodyCage = evaluateFramedPlayerSharpness(
      pixels, size, size, box, mediumHead, points, true, "whole_body",
    )!;
    const closeupCage = evaluateFramedPlayerSharpness(
      pixels, size, size, box, mediumHead, points, true, "portrait_closeup",
    )!;
    expect(wholeBodyCage.eyeDetailScore).toBeUndefined();
    expect(wholeBodyCage.playerSharpnessScore!).toBeGreaterThan(75);
    expect(wholeBodyCage.playerFocusQuality).toBe("tack_sharp");
    expect(closeupCage.eyeDetailScore).toBeLessThan(25);
    expect(closeupCage.playerSharpnessScore!).toBeLessThanOrEqual(50);
    expect(closeupCage.playerFocusQuality).toBe("soft");
  });

  it("measures framed-player optical sharpness, detects AF back-focus on rink boards, and rejects high-ISO noisy blur", () => {
    const W = 200;
    const H = 200;
    const playerBox = { x1: 0.35, y1: 0.15, x2: 0.65, y2: 0.85 };
    const det: PoseDetection = {
      box: playerBox,
      score: 0.96,
      keypoints: createFullBodySkaterKeypoints({ crouch: true, orientation: "frontal" }),
    };

    const fillRect = (
      luma: Float32Array,
      x0: number,
      y0: number,
      x1: number,
      y1: number,
      pattern: "sharp_stripes" | "smooth",
    ) => {
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          if (pattern === "sharp_stripes") {
            const stripe = ((Math.floor(x / 6) + Math.floor(y / 6)) % 2 === 0) ? 235 : 25;
            luma[y * W + x] = stripe;
          } else {
            luma[y * W + x] = 170 + Math.sin(x * 0.03) * 8;
          }
        }
      }
    };

    const boxBlur = (src: Float32Array, radius: number, passes = 2): Float32Array => {
      let cur = new Float32Array(src);
      for (let p = 0; p < passes; p++) {
        const tmp = new Float32Array(W * H);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            let sum = 0;
            let cnt = 0;
            for (let dx = -radius; dx <= radius; dx++) {
              const xx = Math.max(0, Math.min(W - 1, x + dx));
              sum += cur[y * W + xx]!;
              cnt++;
            }
            tmp[y * W + x] = sum / cnt;
          }
        }
        const next = new Float32Array(W * H);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            let sum = 0;
            let cnt = 0;
            for (let dy = -radius; dy <= radius; dy++) {
              const yy = Math.max(0, Math.min(H - 1, y + dy));
              sum += tmp[yy * W + x]!;
              cnt++;
            }
            next[y * W + x] = sum / cnt;
          }
        }
        cur = next;
      }
      return cur;
    };

    const toRgba = (luma: Float32Array): Uint8ClampedArray => {
      const out = new Uint8ClampedArray(W * H * 4);
      for (let i = 0; i < W * H; i++) {
        const v = Math.max(0, Math.min(255, Math.round(luma[i]!)));
        out[i * 4] = v;
        out[i * 4 + 1] = v;
        out[i * 4 + 2] = v;
        out[i * 4 + 3] = 255;
      }
      return out;
    };

    // 1. Tack-sharp framed player isolated on smooth bokeh ice/boards
    const sharpPlayerLuma = new Float32Array(W * H);
    fillRect(sharpPlayerLuma, 0, 0, W, H, "smooth");
    fillRect(sharpPlayerLuma, 70, 30, 130, 170, "sharp_stripes");
    const tackSharp = evaluatePoseAndFraming([det], W, H, toRgba(sharpPlayerLuma));
    expect(tackSharp.playerSharpnessScore).toBeGreaterThanOrEqual(80);
    expect(tackSharp.headSharpnessScore).toBeGreaterThanOrEqual(75);
    expect(tackSharp.subjectFocusRatio).toBeGreaterThan(2.0);
    expect(tackSharp.playerFocusQuality).toBe("tack_sharp");

    // 2. AF back-focus: sharp rink boards outside player box + soft blurred player inside box
    const sharpBgLuma = new Float32Array(W * H);
    fillRect(sharpBgLuma, 0, 0, W, H, "sharp_stripes");
    const blurredPlayerSource = boxBlur(sharpPlayerLuma, 2, 2);
    for (let y = 30; y < 170; y++) {
      for (let x = 70; x < 130; x++) {
        sharpBgLuma[y * W + x] = blurredPlayerSource[y * W + x]!;
      }
    }
    const backFocused = evaluatePoseAndFraming([det], W, H, toRgba(sharpBgLuma));
    expect(backFocused.playerSharpnessScore!).toBeLessThan(55);
    expect(backFocused.subjectFocusRatio!).toBeLessThan(0.75);
    expect(["back_focused", "blurry"]).toContain(backFocused.playerFocusQuality);

    // 3. High-ISO noisy blurred player: sensor grain must NOT fake tack-sharp edges
    const noisySoftLuma = new Float32Array(blurredPlayerSource);
    let seed = 98765;
    for (let i = 0; i < noisySoftLuma.length; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const grain = (seed / 4294967296 - 0.5) * 44;
      noisySoftLuma[i] = Math.max(0, Math.min(255, noisySoftLuma[i]! + grain));
    }
    const noisySoft = evaluatePoseAndFraming([det], W, H, toRgba(noisySoftLuma));
    expect(noisySoft.playerSharpnessScore!).toBeLessThan(35);
    expect(noisySoft.playerFocusQuality).toBe("blurry");
    expect(tackSharp.playerSharpnessScore! - noisySoft.playerSharpnessScore!).toBeGreaterThan(50);
  });

  it("prefers a sharp skater over a larger blurry foreground passer-by in selectPrimarySubject", () => {
    const W = 240;
    const H = 200;
    const rgba = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        // Uniform smooth ice background
        let v = 185;
        // Blurry foreground passer-by on the left (x: 12..115, y: 12..192) — smooth low-frequency gradient
        if (x >= 12 && x <= 115 && y >= 12 && y <= 192) {
          v = 110 + Math.round(12 * Math.sin(x * 0.04) * Math.cos(y * 0.04));
        }
        // Slightly smaller tack-sharp skater on the right (x: 132..204, y: 30..176) — crisp edges
        if (x >= 132 && x <= 204 && y >= 30 && y <= 176) {
          v = ((Math.floor(x / 5) + Math.floor(y / 5)) % 2 === 0) ? 235 : 30;
        }
        const i = (y * W + x) * 4;
        rgba[i] = v;
        rgba[i + 1] = v;
        rgba[i + 2] = v;
        rgba[i + 3] = 255;
      }
    }

    const blurryPasserby: PoseDetection = {
      box: { x1: 0.05, y1: 0.06, x2: 0.48, y2: 0.96 },
      score: 0.96,
      keypoints: makeKeypoints({
        0: { x: 0.26, y: 0.2, score: 0.9 },
        5: { x: 0.16, y: 0.35, score: 0.9 },
        6: { x: 0.36, y: 0.35, score: 0.9 },
        11: { x: 0.18, y: 0.62, score: 0.9 },
        12: { x: 0.34, y: 0.62, score: 0.9 },
        15: { x: 0.18, y: 0.92, score: 0.9 },
        16: { x: 0.34, y: 0.92, score: 0.9 },
      }),
    };
    const sharpSkater: PoseDetection = {
      box: { x1: 0.55, y1: 0.15, x2: 0.85, y2: 0.88 },
      score: 0.94,
      keypoints: makeKeypoints({
        0: { x: 0.7, y: 0.25, score: 0.92 },
        1: { x: 0.68, y: 0.23, score: 0.9 },
        2: { x: 0.72, y: 0.23, score: 0.9 },
        5: { x: 0.63, y: 0.36, score: 0.92 },
        6: { x: 0.77, y: 0.36, score: 0.92 },
        11: { x: 0.65, y: 0.58, score: 0.92 },
        12: { x: 0.75, y: 0.58, score: 0.92 },
        15: { x: 0.64, y: 0.84, score: 0.92 },
        16: { x: 0.76, y: 0.84, score: 0.92 },
      }),
    };

    const res = evaluatePoseAndFraming([blurryPasserby, sharpSkater], W, H, rgba);
    expect(res.primarySubjectBox!.x1).toBeCloseTo(0.55, 2);
    expect(res.playerSharpnessScore!).toBeGreaterThanOrEqual(75);
    expect(["tack_sharp", "sharp"]).toContain(res.playerFocusQuality);
  });

  it("evaluates player sharpness differently for portrait close-ups vs full-body poses", () => {
    const W = 200;
    const H = 200;
    const makeRgba = (headMode: "sharp" | "blur", torsoMode: "sharp" | "bokeh") => {
      const luma = new Float32Array(W * H).fill(130);
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) {
          if (x >= 70 && x <= 130 && y >= 20 && y <= 76) {
            luma[y * W + x] = headMode === "sharp"
              ? (((Math.floor(x / 3) + Math.floor(y / 3)) % 2 === 0) ? 240 : 20)
              : 130 + 6 * Math.sin(x * 0.08);
          } else if (x >= 56 && x <= 144 && y >= 80 && y <= 176) {
            luma[y * W + x] = ((Math.floor(x / 14) + Math.floor(y / 14)) % 2 === 0) ? 225 : 40;
          }
        }
      }
      if (torsoMode === "bokeh") {
        // Real 1-pass 3x3 box blur (optical PSF) over the torso region to simulate f/2.8 shoulder bokeh
        const next = new Float32Array(luma);
        for (let y = 80; y <= 176; y++) {
          for (let x = 56; x <= 144; x++) {
            let sum = 0;
            for (let dy = -1; dy <= 1; dy++) {
              for (let dx = -1; dx <= 1; dx++) {
                sum += luma[(y + dy) * W + (x + dx)]!;
              }
            }
            next[y * W + x] = 0.25 * luma[y * W + x]! + 0.75 * (sum / 9);
          }
        }
        luma.set(next);
      }
      const out = new Uint8ClampedArray(W * H * 4);
      for (let i = 0; i < W * H; i++) {
        const v = Math.max(0, Math.min(255, Math.round(luma[i]!)));
        out[i * 4] = v;
        out[i * 4 + 1] = v;
        out[i * 4 + 2] = v;
        out[i * 4 + 3] = 255;
      }
      return out;
    };

    const portraitBox = { x1: 0.28, y1: 0.1, x2: 0.72, y2: 0.88 };
    const portraitHead = { x1: 0.35, y1: 0.1, x2: 0.65, y2: 0.38 };
    const portraitKps = makeKeypoints({
      0: { x: 0.5, y: 0.24, score: 0.92 },
      1: { x: 0.45, y: 0.2, score: 0.92 },
      2: { x: 0.55, y: 0.2, score: 0.92 },
      5: { x: 0.34, y: 0.44, score: 0.92 },
      6: { x: 0.66, y: 0.44, score: 0.92 },
      11: { x: 0.38, y: 0.84, score: 0.9 },
      12: { x: 0.62, y: 0.84, score: 0.9 },
    });

    // 1. Portrait with blurry face + sharp jersey must stay blurry (< 50), not rescued by jersey
    const blurryFacePortrait = evaluateFramedPlayerSharpness(
      makeRgba("blur", "sharp"), W, H, portraitBox, portraitHead, portraitKps, true, "portrait_closeup",
    )!;
    expect(blurryFacePortrait.headSharpnessScore!).toBeLessThan(35);
    expect(blurryFacePortrait.playerSharpnessScore!).toBeLessThan(45);
    expect(blurryFacePortrait.playerFocusQuality).toBe("blurry");

    // 2. Portrait with sharp face + soft f/2.8 shoulder bokeh stays sharp, whereas whole_body caps it lower
    const bokehRgba = makeRgba("sharp", "bokeh");
    const sharpFacePortrait = evaluateFramedPlayerSharpness(
      bokehRgba, W, H, portraitBox, portraitHead, portraitKps, true, "portrait_closeup",
    )!;
    const sameAsWholeBody = evaluateFramedPlayerSharpness(
      bokehRgba, W, H, portraitBox, portraitHead, portraitKps, true, "whole_body",
    )!;
    expect(sharpFacePortrait.torsoSharpnessScore!).toBeGreaterThanOrEqual(30);
    expect(sharpFacePortrait.playerSharpnessScore!).toBeGreaterThan(sameAsWholeBody.playerSharpnessScore! + 10);
    expect(["tack_sharp", "sharp"]).toContain(sharpFacePortrait.playerFocusQuality);
  });

  it("scores SigLIP multi-negative contrast axes cleanly and omits siglipMoments on fallback", async () => {
    const highPos = new Map([["pos", 0.85], ["neg1", 0.2], ["neg2", 0.15]]);
    expect(scoreSiglipContrastAxis(highPos, ["pos"], ["neg1", "neg2"])).toBeGreaterThan(75);
    const highNeg = new Map([["pos", 0.1], ["neg1", 0.2], ["neg2", 0.8]]);
    expect(scoreSiglipContrastAxis(highNeg, ["pos"], ["neg1", "neg2"])).toBeLessThan(25);
    // Max-negative semantics: a strong second negative suppresses the axis even if neg1 is low
    expect(scoreSiglipContrastAxis(highNeg, ["pos"], ["neg1"])).toBeGreaterThan(
      scoreSiglipContrastAxis(highNeg, ["pos"], ["neg1", "neg2"]) + 10,
    );
    expect(scoreSiglipContrastAxis(new Map(), ["pos"], ["neg1", "neg2"])).toBe(50);

    const invalidBlob = new Blob([new Uint8Array([0, 1, 2, 3])]);
    const fallback = await runSiglipZeroShot(
      invalidBlob,
      "onnx-community/siglip2-base-patch16-256-ONNX",
    );
    expect(fallback.siglipMoments).toBeUndefined();
    expect(fallback.siglipPromptVersion).toBeUndefined();
  });

  it("caches SigLIP2 text embeddings and recovers exact logit scale and bias", async () => {
    const dim = 4;
    const scaleTrue = 11.75;
    const biasTrue = -9.85;
    const fakeTokenizer = vi.fn((labels: string[]) => ({
      input_ids: { dims: [labels.length, 8], dispose: vi.fn() },
    }));
    const fakeProcessor = vi.fn(async () => ({
      pixel_values: { dims: [1, 3, 256, 256], dispose: vi.fn() },
    }));
    let cachedLabelsCount = 0;
    let textEmbedData = new Float32Array(0);
    const fakeModel = Object.assign(
      vi.fn(async (inputs: { input_ids?: { dims: number[] }; pixel_values?: unknown }) => {
        const numLabels = inputs.input_ids?.dims[0] ?? cachedLabelsCount;
        cachedLabelsCount = numLabels;
        if (textEmbedData.length !== numLabels * dim) {
          textEmbedData = new Float32Array(numLabels * dim);
          for (let i = 0; i < numLabels; i++) {
            const a = (i + 1) * 0.17;
            const v = [Math.cos(a), Math.sin(a), Math.cos(2 * a) * 0.5, Math.sin(2 * a) * 0.5];
            const norm = Math.hypot(...v);
            for (let d = 0; d < dim; d++) textEmbedData[i * dim + d] = v[d]! / norm;
          }
        }
        const imgRaw = [0.6, -0.3, 0.5, 0.54];
        const imgNorm = Math.hypot(...imgRaw);
        const imageEmbedData = new Float32Array(imgRaw.map((x) => x / imgNorm));
        const logits = new Float32Array(numLabels);
        for (let i = 0; i < numLabels; i++) {
          let dot = 0;
          for (let d = 0; d < dim; d++) dot += imageEmbedData[d]! * textEmbedData[i * dim + d]!;
          logits[i] = dot * scaleTrue + biasTrue;
        }
        return {
          text_embeds: { dims: [numLabels, dim], data: textEmbedData, dispose: vi.fn() },
          image_embeds: { dims: [1, dim], data: imageEmbedData, dispose: vi.fn() },
          logits_per_image: { dims: [1, numLabels], data: logits, dispose: vi.fn() },
        };
      }),
      { config: { model_type: "siglip" } },
    );

    const bank = await buildCachedSiglipTextBank({
      model: fakeModel,
      tokenizer: fakeTokenizer,
      processor: fakeProcessor,
    } as never);
    expect(bank).not.toBeNull();
    // 1 batch call for all labels + 1 single-label call for singleTextInputs
    expect(fakeTokenizer).toHaveBeenCalledTimes(2);
    expect(fakeModel).toHaveBeenCalledTimes(1);
    expect(bank!.logitScale).toBeCloseTo(scaleTrue, 4);
    expect(bank!.logitBias).toBeCloseTo(biasTrue, 4);
    expect(bank!.embedDim).toBe(dim);
    expect(bank!.textEmbeds.length).toBe(cachedLabelsCount * dim);

    const labels = fakeTokenizer.mock.calls[0][0].map((s) => s.replace("This is a photo of ", ""));
    const scores = new Map(labels.map((label) => [label, 0.01]));
    scores.set(labels.find((label) => label.includes("losing balance"))!, 0.5);
    expect(scoreSkatingBalance(scores)!.lossOfControl).toBeGreaterThan(60);
    const hit = labels.find((label) => label.includes("hit from behind"))!;
    scores.set(hit, 0.9);
    expect(scoreSkatingBalance(scores)!.foul).toBeGreaterThan(60);
    scores.delete(hit);
    expect(scoreSkatingBalance(scores)).toBeUndefined();
  });
});

describe("In-browser VLM prompt, JSON parser, and Sno-King team/jersey guards", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("parses fenced JSON, filters invalid actions, clamps scores/confidences, and refuses obscured jersey guesses", () => {
    const rawFenced = `Here is the hockey photo analysis:
\`\`\`json
{
  "detectedPlayers": [
    {
      "team": "Sno-King Jr. Thunderbirds 14UAA",
      "jerseyNumber": "#14",
      "confidence": 1.45,
      "isPrimary": true
    },
    {
      "team": "Visitors",
      "jerseyNumber": "1?",
      "confidence": -0.2,
      "isPrimary": true
    },
    {
      "team": "Sno-King Jr. Thunderbirds 14UAA",
      "jerseyNumber": "00",
      "confidence": 0.88,
      "isPrimary": false
    }
  ],
  "actions": ["SKATING", "flying_saucer", "goalie-save", "shooting", "skating"],
  "caption": "  Thunderbirds #14 drives around the defender toward the crease.  ",
  "vlmCoolnessScore": 135,
  "vlmFaceEyesVisible": true,
  "needsJerseyReview": false,
}
\`\`\`
Hope this helps!`;

    const parsed = parseVlmJsonResponse(
      rawFenced,
      "Qwen3-VL-2B-Instruct",
      DEFAULT_PIPELINE_CONFIG.targetTeamName,
    );
    expect(parsed.vlmAnalyzed).toBe(true);
    expect(parsed.modelUsed).toBe("Qwen3-VL-2B-Instruct");
    expect(parsed.actions).toEqual(["skating", "goalie_save", "shooting"]);
    expect(parsed.vlmCoolnessScore).toBe(100);
    expect(parsed.vlmFaceEyesVisible).toBe(true);
    expect(parsed.caption).toBe(
      "Thunderbirds #14 drives around the defender toward the crease.",
    );

    expect(parsed.detectedPlayers).toHaveLength(3);
    expect(parsed.detectedPlayers[0]).toEqual({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "14",
      confidence: 1,
      isPrimary: true,
      jerseyColor: null,
    });
    // Partially obscured "1?" must NOT be guessed as "1" -> null, and duplicate primary demoted
    expect(parsed.detectedPlayers[1]).toEqual({
      team: "Visitors",
      jerseyNumber: null,
      confidence: 0,
      isPrimary: false,
      jerseyColor: null,
    });
    expect(parsed.detectedPlayers[2].jerseyNumber).toBe("00");
    expect(parsed.needsJerseyReview).toBe(true);

    // Prompt mentions mandatory black wire helmet cage, sleeve numbers, and front helmet decals
    const prompt = buildHockeyVlmPrompt(DEFAULT_PIPELINE_CONFIG, [], true);
    expect(prompt).toMatch(/black wire helmet cage/i);
    expect(prompt).toMatch(/helmet number decals/i);
    expect(prompt).toMatch(/sleeve numbers/i);
    expect(prompt).toMatch(/jerseyColors/i);
  });

  it("rejects low-confidence or cut-off single-digit '1' guesses and overrides contrasting opponent jersey colors", () => {
    const res = parseVlmJsonResponse(
      JSON.stringify({
        detectedPlayers: [
          {
            jerseyColors: "bright red and white",
            team: "target",
            jerseyNumber: "1",
            numberComplete: false,
            confidence: 0.78,
            isPrimary: true,
          },
          {
            jerseyColors: "navy and kelly green",
            team: "target",
            jerseyNumber: "1",
            numberComplete: true,
            confidence: 0.92,
            isPrimary: false,
          },
        ],
        actions: ["skating"],
        caption: "Red skater drives down the wing.",
        vlmCoolnessScore: 76,
        vlmFaceEyesVisible: false,
        needsJerseyReview: false,
      }),
      "onnx-community/Qwen3-VL-2B-Instruct-ONNX",
      "Sno-King Jr. Thunderbirds 14UAA",
    );

    // Red jersey cannot be Sno-King -> reclassified to Opponent, and cut-off "1" rejected to null
    expect(res.detectedPlayers[0]).toEqual({
      team: "Opponent",
      jerseyNumber: null,
      confidence: 0,
      isPrimary: true,
      jerseyColor: "color",
    });
    // High-confidence complete "1" in navy/green is preserved as target team
    expect(res.detectedPlayers[1]).toEqual({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "1",
      confidence: 0.92,
      isPrimary: false,
      jerseyColor: "color",
    });
    expect(res.needsJerseyReview).toBe(true);
  });

  it("detects contrasting opponent torso colors (red/orange) vs Sno-King navy/green/white from RGB crop pixels", () => {
    const makeSolidRgb = (r: number, g: number, b: number) => {
      const data = new Uint8ClampedArray(40 * 40 * 3);
      for (let i = 0; i < data.length; i += 3) {
        data[i] = r;
        data[i + 1] = g;
        data[i + 2] = b;
      }
      return data;
    };

    expect(detectOpponentTorsoFromRgb(makeSolidRgb(200, 32, 36), 40, 40)).toBe(true);
    expect(detectOpponentTorsoFromRgb(makeSolidRgb(230, 120, 20), 40, 40)).toBe(true);
    expect(detectOpponentTorsoFromRgb(makeSolidRgb(16, 36, 84), 40, 40)).toBe(false);
    expect(detectOpponentTorsoFromRgb(makeSolidRgb(24, 148, 66), 40, 40)).toBe(false);
    expect(detectOpponentTorsoFromRgb(makeSolidRgb(238, 240, 244), 40, 40)).toBe(false);
  });

  it("handles no-front-number skaters, sole/multi-goalie heuristics, opponent-goalie protection, and butterfly goalie framing", () => {
    const team = DEFAULT_PIPELINE_CONFIG.targetTeamName;
    const singleGoalieRoster = [
      { team, jerseyNumber: "1", playerName: "Chloe L.", position: "G" },
      { team, jerseyNumber: "14", playerName: "Maya R.", position: "F" },
    ];
    const dualGoalieRoster = [
      { team, jerseyNumber: "1", playerName: "Chloe L.", position: "G" },
      { team, jerseyNumber: "31", playerName: "Brooke H.", position: "G" },
      { team, jerseyNumber: "14", playerName: "Maya R.", position: "F" },
    ];

    const prompt = buildHockeyVlmPrompt(DEFAULT_PIPELINE_CONFIG, dualGoalieRoster, true);
    expect(prompt).toMatch(/DO NOT HAVE FRONT CHEST NUMBERS/i);
    expect(prompt).toMatch(/GOALIES ARE ALMOST NEVER SEEN FROM THE BACK/i);
    expect(prompt).toMatch(/ONLY for roster coverage and must NEVER raise or lower vlmCoolnessScore/i);
    expect(prompt).toMatch(/Target team roster goalies.*#1.*#31/i);

    const frontGoaliePayload = parseVlmJsonResponse(
      JSON.stringify({
        detectedPlayers: [
          {
            jerseyColors: "navy and kelly green",
            team: "target",
            jerseyNumber: null,
            confidence: 0.5,
            isPrimary: true,
            isGoalie: true,
          },
        ],
        actions: ["goalie_save"],
        caption: "Target-team goalie drops into a butterfly pad save in the crease.",
        vlmCoolnessScore: 93,
        vlmFaceEyesVisible: true,
        needsJerseyReview: true,
      }),
      "onnx-community/Qwen3-VL-2B-Instruct-ONNX",
      team,
    );

    // 1. Sole-goalie roster auto-resolves front-facing goalie
    const soleGoalie = applyHockeyIdentityHeuristics(
      frontGoaliePayload,
      DEFAULT_PIPELINE_CONFIG,
      singleGoalieRoster,
      { primaryIsGoalie: true },
    );
    expect(soleGoalie.detectedPlayers[0].jerseyNumber).toBe("1");
    expect(soleGoalie.needsJerseyReview).toBe(false);

    // 2. Dual-goalie roster stays unresolved until active goalie is known
    const dualUnresolved = applyHockeyIdentityHeuristics(
      frontGoaliePayload,
      DEFAULT_PIPELINE_CONFIG,
      dualGoalieRoster,
      { primaryIsGoalie: true },
    );
    expect(dualUnresolved.detectedPlayers[0].jerseyNumber).toBeNull();
    expect(dualUnresolved.needsJerseyReview).toBe(true);

    const dualResolved = applyHockeyIdentityHeuristics(
      frontGoaliePayload,
      DEFAULT_PIPELINE_CONFIG,
      dualGoalieRoster,
      { primaryIsGoalie: true, knownActiveGoalieNumber: "31" },
    );
    expect(dualResolved.detectedPlayers[0].jerseyNumber).toBe("31");
    expect(dualResolved.needsJerseyReview).toBe(false);

    // 3. Opponent goalie must never be mapped to target team's sole goalie
    const oppGoalie = applyHockeyIdentityHeuristics(
      parseVlmJsonResponse(
        JSON.stringify({
          detectedPlayers: [
            {
              jerseyColors: "red and white",
              team: "opponent",
              jerseyNumber: null,
              confidence: 0.6,
              isPrimary: true,
              isGoalie: true,
            },
          ],
          actions: ["goalie_save"],
          caption: "Opposing goalie makes a glove save.",
          vlmCoolnessScore: 80,
          vlmFaceEyesVisible: true,
          needsJerseyReview: true,
        }),
        "onnx-community/Qwen3-VL-2B-Instruct-ONNX",
        team,
      ),
      DEFAULT_PIPELINE_CONFIG,
      singleGoalieRoster,
      { primaryIsGoalie: true },
    );
    expect(oppGoalie.detectedPlayers[0].team).toBe("Opponent");
    expect(oppGoalie.detectedPlayers[0].jerseyNumber).toBeNull();

    // 4. Forward-facing skater inherits unanimous burst-sibling number, rejects conflicts/goalie mismatch
    const frontSkaterPayload = parseVlmJsonResponse(
      JSON.stringify({
        detectedPlayers: [
          {
            jerseyColors: "navy and kelly green",
            team: "target",
            jerseyNumber: null,
            confidence: 0.45,
            isPrimary: true,
            isGoalie: false,
          },
        ],
        actions: ["skating", "stickhandling"],
        caption: "Skater drives forward facing the camera with crest visible.",
        vlmCoolnessScore: 91,
        vlmFaceEyesVisible: true,
        needsJerseyReview: true,
      }),
      "onnx-community/Qwen3-VL-2B-Instruct-ONNX",
      team,
    );

    const propagated = applyHockeyIdentityHeuristics(
      frontSkaterPayload,
      DEFAULT_PIPELINE_CONFIG,
      dualGoalieRoster,
      {
        primaryIsGoalie: false,
        burstSiblingNumbers: [
          { jerseyNumber: "14", team, confidence: 0.9 },
          { jerseyNumber: "14", team, confidence: 0.85 },
        ],
      },
    );
    expect(propagated.detectedPlayers[0].jerseyNumber).toBe("14");
    expect(propagated.needsJerseyReview).toBe(false);

    const conflicting = applyHockeyIdentityHeuristics(
      frontSkaterPayload,
      DEFAULT_PIPELINE_CONFIG,
      dualGoalieRoster,
      {
        primaryIsGoalie: false,
        burstSiblingNumbers: [
          { jerseyNumber: "14", team, confidence: 0.9 },
          { jerseyNumber: "21", team, confidence: 0.88 },
        ],
      },
    );
    expect(conflicting.detectedPlayers[0].jerseyNumber).toBeNull();

    const goalieOnSkater = applyHockeyIdentityHeuristics(
      frontSkaterPayload,
      DEFAULT_PIPELINE_CONFIG,
      dualGoalieRoster,
      {
        primaryIsGoalie: false,
        burstSiblingNumbers: [{ jerseyNumber: "31", team, confidence: 0.92 }],
      },
    );
    expect(goalieOnSkater.detectedPlayers[0].jerseyNumber).toBeNull();

    // 5. Kneeling butterfly goalie crease stance classifies as whole_body framing
    const butterflyGoalie: PoseDetection = {
      box: { x1: 0.25, y1: 0.34, x2: 0.72, y2: 0.88 },
      score: 0.94,
      keypoints: makeKeypoints({
        0: { x: 0.48, y: 0.42, score: 0.92 },
        1: { x: 0.45, y: 0.4, score: 0.85 },
        2: { x: 0.51, y: 0.4, score: 0.86 },
        5: { x: 0.4, y: 0.51, score: 0.92 },
        6: { x: 0.57, y: 0.51, score: 0.92 },
        7: { x: 0.32, y: 0.58, score: 0.88 },
        8: { x: 0.65, y: 0.56, score: 0.88 },
        9: { x: 0.28, y: 0.54, score: 0.84 },
        10: { x: 0.69, y: 0.49, score: 0.86 },
        11: { x: 0.42, y: 0.69, score: 0.9 },
        12: { x: 0.55, y: 0.69, score: 0.9 },
        13: { x: 0.36, y: 0.84, score: 0.9 },
        14: { x: 0.6, y: 0.84, score: 0.9 },
        15: { x: 0.3, y: 0.86, score: 0.1 },
        16: { x: 0.66, y: 0.86, score: 0.1 },
      }),
    };
    const framingRes = evaluatePoseAndFraming([butterflyGoalie], 1000, 1000);
    expect(framingRes.framingType).toBe("whole_body");
    expect(framingRes.framingScore).toBeGreaterThanOrEqual(80);
    expect(framingRes.eyesVisible).toBe(true);
  });
});

describe("Inference stack environment & worker protocol", () => {
  it("caps the SigLIP tokenizer sentinel model_max_length so max_length padding does not throw", () => {
    const makeClassifier = (cfg: Record<string, unknown>) =>
      ({ tokenizer: { _tokenizerConfig: cfg } }) as unknown as Parameters<
        typeof capSiglipTokenizerLength
      >[0];
    const sentinel = { model_max_length: 1e30, max_length: 64 };
    capSiglipTokenizerLength(makeClassifier(sentinel));
    expect(sentinel.model_max_length).toBe(64);

    const missing: Record<string, unknown> = {};
    capSiglipTokenizerLength(makeClassifier(missing));
    expect(missing.model_max_length).toBe(64);

    const sane = { model_max_length: 77, max_length: 64 };
    capSiglipTokenizerLength(makeClassifier(sane));
    expect(sane.model_max_length).toBe(77);
  });

  it("configures GitHub Pages non-COOP/COEP single-threaded WASM and handles worker protocol requests", async () => {
    configureTransformersEnv();
    expect(env.allowLocalModels).toBe(false);
    if (!globalThis.crossOriginIsolated && env.backends?.onnx?.wasm) {
      expect(env.backends.onnx.wasm.numThreads).toBe(1);
    }

    const caps = await probeWebGpuCapabilities();
    expect(typeof caps.webgpuAvailable).toBe("boolean");
    expect(typeof caps.adapterDescription).toBe("string");

    const emitted: unknown[] = [];
    await handleInferenceWorkerRequest(
      { type: "check_capabilities", requestId: "req-caps" },
      (msg) => emitted.push(msg),
    );
    await handleInferenceWorkerRequest(
      {
        type: "run_layer3_vlm",
        requestId: "req-vlm",
        photoId: "photo-1",
        imageBlob: new Blob([new Uint8Array([1, 2, 3])]),
        jerseyCropBox: null,
        gameJersey: null,
        config: DEFAULT_PIPELINE_CONFIG,
        rosterHint: [],
      },
      (msg) => emitted.push(msg),
    );
    await handleInferenceWorkerRequest(
      { type: "unload_models", requestId: "req-unload" },
      (msg) => emitted.push(msg),
    );

    expect(emitted).toHaveLength(3);
    expect(emitted[0]).toMatchObject({
      type: "capabilities_result",
      requestId: "req-caps",
      ok: true,
    });
    expect(emitted[1]).toMatchObject({
      type: "layer3_vlm_result",
      requestId: "req-vlm",
      photoId: "photo-1",
      ok: true,
    });
    expect(emitted[2]).toMatchObject({
      type: "unload_result",
      requestId: "req-unload",
      ok: true,
    });

    await unloadAllModels();
  });

  it("selects central large primary skater over small high-confidence edge bystander and flags chopped heads", () => {
    const bystanderEdge: PoseDetection = {
      box: { x1: 0.9, y1: 0.35, x2: 0.98, y2: 0.55 },
      score: 0.97,
      keypoints: createFullBodySkaterKeypoints({ orientation: "away", crouch: false }),
    };
    const centralSkater: PoseDetection = {
      box: { x1: 0.28, y1: 0.14, x2: 0.72, y2: 0.88 },
      score: 0.84,
      keypoints: createFullBodySkaterKeypoints({ orientation: "frontal", crouch: true }),
    };

    const result = evaluatePoseAndFraming([bystanderEdge, centralSkater], 5472, 3648);
    expect(result.playerCount).toBe(2);
    expect(result.primarySubjectBox).toEqual(centralSkater.box);
    expect(result.faceOrientation).toBe("frontal");
    expect(result.framingType).toBe("whole_body");

    // Head chopped at top edge (box.y1 = 0.004, shoulders visible, no eyes/nose)
    const headChopped = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.32, y1: 0.004, x2: 0.68, y2: 0.84 },
          score: 0.91,
          keypoints: makeKeypoints({
            5: { x: 0.58, y: 0.08, score: 0.9 },
            6: { x: 0.42, y: 0.08, score: 0.9 },
            11: { x: 0.55, y: 0.42, score: 0.88 },
            12: { x: 0.45, y: 0.42, score: 0.88 },
            13: { x: 0.56, y: 0.62, score: 0.85 },
            14: { x: 0.44, y: 0.62, score: 0.85 },
            15: { x: 0.56, y: 0.81, score: 0.84 },
            16: { x: 0.44, y: 0.81, score: 0.84 },
          }),
        },
      ],
      5472,
      3648,
    );
    expect(headChopped.framingType).toBe("awkward_crop");
    expect(headChopped.framingScore).toBeGreaterThanOrEqual(20);
    expect(headChopped.framingScore).toBeLessThanOrEqual(42);
  });

  it("rejects ambiguous multi-number jersey guesses and never deadlocks when image decode or fetch fails offline", async () => {
    const ambiguous = parseVlmJsonResponse(
      JSON.stringify({
        detectedPlayers: [
          { team: "Home", jerseyNumber: "14 or 19", confidence: 0.6, isPrimary: true },
          { team: "Home", jerseyNumber: "123", confidence: 0.7, isPrimary: false },
          { team: "Home", jerseyNumber: "unknown", confidence: 0.5, isPrimary: false },
        ],
        actions: [],
        caption: "Tight battle along the boards.",
        vlmCoolnessScore: -15,
        vlmFaceEyesVisible: false,
      }),
    );

    expect(ambiguous.detectedPlayers.map((p) => p.jerseyNumber)).toEqual([
      null,
      null,
      null,
    ]);
    expect(ambiguous.actions).toEqual(["unknown"]);
    expect(ambiguous.vlmCoolnessScore).toBe(0);
    expect(ambiguous.needsJerseyReview).toBe(true);
    expect(() => parseVlmJsonResponse("not json at all")).toThrow(/JSON/i);

    // Non-image blob gracefully falls back without throwing or hanging
    const invalidBlob = new Blob([new Uint8Array([0, 1, 2, 3])]);
    const fallbackPose = await runPoseInference(invalidBlob, "Xenova/yolov8n-pose");
    expect(fallbackPose.framingType).toBe("no_subject");
    expect(fallbackPose.fallbackReason).toMatch(/could not be decoded/);
    const fallbackSiglip = await runSiglipZeroShot(
      invalidBlob,
      "onnx-community/siglip2-base-patch16-256-ONNX",
    );
    expect(fallbackSiglip.siglipActionScore).toBe(50);
    expect(fallbackSiglip.siglipFallbackReason).toMatch(/could not be decoded/);
  });

  it("does not mark weak/ear-dominated profile poses or blurry eye planes as Eyes visible", () => {
    // Weak noisy eye detections + dominant ear should NOT pass as three_quarter / eyesVisible
    const weakProfile = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.3, y1: 0.15, x2: 0.7, y2: 0.85 },
          score: 0.88,
          keypoints: makeKeypoints({
            0: { x: 0.5, y: 0.24, score: 0.35 },
            1: { x: 0.52, y: 0.22, score: 0.48 },
            2: { x: 0.48, y: 0.22, score: 0.2 },
            3: { x: 0.55, y: 0.23, score: 0.82 },
            5: { x: 0.58, y: 0.33, score: 0.85 },
            6: { x: 0.42, y: 0.33, score: 0.85 },
          }),
        },
      ],
      1200,
      800,
    );
    expect(weakProfile.eyesVisible).toBe(false);
    expect(weakProfile.faceOrientation).toBe("profile");

    // Strong frontal keypoints over a completely flat/blurry RGBA eye region must clear eyesVisible
    const flatGray = new Uint8ClampedArray(200 * 200 * 4).fill(140);
    const blurryFrontal = evaluatePoseAndFraming(
      [
        {
          box: { x1: 0.25, y1: 0.1, x2: 0.75, y2: 0.9 },
          score: 0.92,
          keypoints: createFullBodySkaterKeypoints({ orientation: "frontal" }),
        },
      ],
      200,
      200,
      flatGray,
    );
    expect(blurryFrontal.eyesVisible).toBe(false);
  });

  it("keeps loaded pose and VLM sessions resident across interleaved photos without reloading per picture", async () => {
    await unloadAllModels();
    vi.stubGlobal("navigator", {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 4 * 1024 ** 3 },
        }),
      },
    });
    await probeWebGpuCapabilities();

    const fakeImg = new RawImage(
      new Uint8ClampedArray(64 * 64 * 3).fill(120),
      64,
      64,
      3,
    );
    vi.spyOn(RawImage, "fromBlob").mockResolvedValue(fakeImg);

    const poseDispose = vi.fn().mockResolvedValue(undefined);
    const vlmDispose = vi.fn().mockResolvedValue(undefined);

    const fakePoseProcessor = vi.fn().mockResolvedValue({
      pixel_values: { dims: [1, 3, 640, 640] },
      reshaped_input_sizes: [[640, 640]],
      original_sizes: [[64, 64]],
    });
    const fakeVlmProcessor = Object.assign(
      vi.fn().mockResolvedValue({
        input_ids: { dims: [1, 4] },
      }),
      {
        apply_chat_template: vi.fn().mockReturnValue("<prompt>"),
        batch_decode: vi.fn().mockReturnValue([
          JSON.stringify({
            detectedPlayers: [
              { team: "target", jerseyNumber: "14", confidence: 0.9, isPrimary: true },
            ],
            actions: ["skating"],
            caption: "Skater drives forward.",
            vlmCoolnessScore: 84,
            vlmFaceEyesVisible: true,
            needsJerseyReview: false,
          }),
        ]),
      },
    );

    const procSpy = vi
      .spyOn(AutoProcessor, "from_pretrained")
      .mockImplementation(async (modelId) => {
        if (String(modelId).includes("yolo")) {
          return fakePoseProcessor as never;
        }
        return fakeVlmProcessor as never;
      });

    const fakePoseModel = Object.assign(
      vi.fn().mockResolvedValue({
        output0: { dims: [1, 56, 1], data: new Float32Array(56) },
      }),
      { dispose: poseDispose, sessions: { model: { inputNames: ["images"] } } },
    );
    const poseModelSpy = vi
      .spyOn(AutoModel, "from_pretrained")
      .mockResolvedValue(fakePoseModel as never);

    const fakeVlmModel = {
      generate: vi.fn().mockResolvedValue({
        dims: [1, 6],
        slice: vi.fn().mockReturnValue({ dims: [1, 2] }),
      }),
      dispose: vlmDispose,
    };
    const vlmModelSpy = vi
      .spyOn(AutoModelForImageTextToText, "from_pretrained")
      .mockResolvedValue(fakeVlmModel as never);

    const blob = new Blob([new Uint8Array([1, 2, 3])]);
    const vlmCfg: PipelineConfig = {
      ...DEFAULT_PIPELINE_CONFIG,
    };

    try {
      for (let i = 0; i < 3; i += 1) {
        await runPoseInference(blob, "Xenova/yolov8n-pose");
        const vlmRes = await runVlmInference(blob, null, null, vlmCfg, []);
        expect(vlmRes.vlmAnalyzed).toBe(true);
        expect(vlmRes.detectedPlayers[0]?.jerseyNumber).toBe("14");
      }

      // Each model & processor must load exactly ONCE across all 3 interleaved photos
      expect(poseModelSpy).toHaveBeenCalledTimes(1);
      expect(vlmModelSpy).toHaveBeenCalledTimes(1);
      expect(procSpy).toHaveBeenCalledTimes(2);
      expect(poseDispose).not.toHaveBeenCalled();
      expect(vlmDispose).not.toHaveBeenCalled();

      await unloadAllModels();
      expect(poseDispose).toHaveBeenCalledTimes(1);
      expect(vlmDispose).toHaveBeenCalledTimes(1);
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      await probeWebGpuCapabilities();
      await unloadAllModels();
    }
  });

  it("memoizes failed model loads so subsequent photos do not redownload on every picture, and retries after unloadAllModels", async () => {
    await unloadAllModels();
    const fakeImg = new RawImage(
      new Uint8ClampedArray(64 * 64 * 3).fill(90),
      64,
      64,
      3,
    );
    vi.spyOn(RawImage, "fromBlob").mockResolvedValue(fakeImg);

    const procSpy = vi
      .spyOn(AutoProcessor, "from_pretrained")
      .mockRejectedValue(new Error("404 Not Found"));

    const blob = new Blob([new Uint8Array([1, 2, 3])]);

    try {
      for (let i = 0; i < 4; i += 1) {
        const res = await runPoseInference(blob, "Xenova/yolov8n-pose-broken");
        // Silhouette fallback must never fabricate visible eyes
        expect(res.eyesVisible).toBe(false);
        expect(res.fallbackReason).toContain("404 Not Found");
      }
      expect(procSpy).toHaveBeenCalledTimes(1);

      await unloadAllModels();
      await runPoseInference(blob, "Xenova/yolov8n-pose-broken");
      expect(procSpy).toHaveBeenCalledTimes(2);
    } finally {
      vi.restoreAllMocks();
      await unloadAllModels();
    }
  });

  it("evicts other resident models and retries once on memory/WebGPU allocation failure", async () => {
    await unloadAllModels();
    vi.stubGlobal("navigator", {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 4 * 1024 ** 3 },
        }),
      },
    });
    await probeWebGpuCapabilities();

    const fakeImg = new RawImage(
      new Uint8ClampedArray(64 * 64 * 3).fill(100),
      64,
      64,
      3,
    );
    vi.spyOn(RawImage, "fromBlob").mockResolvedValue(fakeImg);

    const poseDispose = vi.fn().mockResolvedValue(undefined);
    const vlmDispose = vi.fn().mockResolvedValue(undefined);

    const fakePoseProcessor = vi.fn().mockResolvedValue({
      pixel_values: { dims: [1, 3, 640, 640] },
      reshaped_input_sizes: [[640, 640]],
      original_sizes: [[64, 64]],
    });
    const fakeVlmProcessor = Object.assign(
      vi.fn().mockResolvedValue({ input_ids: { dims: [1, 4] } }),
      {
        apply_chat_template: vi.fn().mockReturnValue("<prompt>"),
        batch_decode: vi.fn().mockReturnValue([
          JSON.stringify({
            detectedPlayers: [],
            actions: ["skating"],
            caption: "Recovered after OOM eviction.",
            vlmCoolnessScore: 72,
            vlmFaceEyesVisible: true,
            needsJerseyReview: true,
          }),
        ]),
      },
    );

    vi.spyOn(AutoProcessor, "from_pretrained").mockImplementation(async (id) =>
      String(id).includes("yolo")
        ? (fakePoseProcessor as never)
        : (fakeVlmProcessor as never),
    );

    vi.spyOn(AutoModel, "from_pretrained").mockResolvedValue(
      Object.assign(
        vi.fn().mockResolvedValue({
          output0: { dims: [1, 56, 1], data: new Float32Array(56) },
        }),
        { dispose: poseDispose, sessions: { model: { inputNames: ["images"] } } },
      ) as never,
    );

    let vlmAttempt = 0;
    const vlmModelSpy = vi
      .spyOn(AutoModelForImageTextToText, "from_pretrained")
      .mockImplementation(async () => {
        vlmAttempt += 1;
        if (vlmAttempt === 1) {
          throw new Error("WebGPU out of memory");
        }
        return {
          generate: vi.fn().mockResolvedValue({
            dims: [1, 6],
            slice: vi.fn().mockReturnValue({ dims: [1, 2] }),
          }),
          dispose: vlmDispose,
        } as never;
      });

    const blob = new Blob([new Uint8Array([1, 2, 3])]);
    const vlmCfg: PipelineConfig = {
      ...DEFAULT_PIPELINE_CONFIG,
    };

    try {
      await runPoseInference(blob, "Xenova/yolov8n-pose");
      const res = await runVlmInference(blob, null, null, vlmCfg, []);
      expect(res.vlmAnalyzed).toBe(true);
      expect(poseDispose).toHaveBeenCalledTimes(1);
      expect(vlmModelSpy).toHaveBeenCalledTimes(2);
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      await probeWebGpuCapabilities();
      await unloadAllModels();
    }
  });

  it("evicts resident Pose and retries WebGPU instead of silently falling back to CPU/WASM when loading Florence-2 Jersey OCR", async () => {
    await unloadAllModels();
    vi.stubGlobal("navigator", {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 4 * 1024 ** 3 },
        }),
      },
    });
    await probeWebGpuCapabilities();

    const fakeImg = new RawImage(
      new Uint8ClampedArray(64 * 64 * 3).fill(120),
      64,
      64,
      3,
    );
    vi.spyOn(RawImage, "fromBlob").mockResolvedValue(fakeImg);

    const poseDispose = vi.fn().mockResolvedValue(undefined);
    const florenceDispose = vi.fn().mockResolvedValue(undefined);
    const fakePoseProcessor = vi.fn().mockResolvedValue({
      pixel_values: { dims: [1, 3, 640, 640] },
      reshaped_input_sizes: [[640, 640]],
      original_sizes: [[64, 64]],
    });
    const fakeFlorenceProcessor = Object.assign(
      vi.fn().mockResolvedValue({ pixel_values: { dims: [1, 3, 768, 768] } }),
      {
        construct_prompts: vi.fn().mockReturnValue(["<OCR_WITH_REGION>"]),
        post_process_generation: vi.fn().mockReturnValue({
          "<OCR_WITH_REGION>": {
            labels: ["</s>14"],
            quad_boxes: [[10, 10, 30, 10, 30, 30, 10, 30]],
          },
        }),
      },
    );
    const fakeFlorenceTokenizer = Object.assign(
      vi.fn().mockReturnValue({ input_ids: { dims: [1, 4] } }),
      {
        batch_decode: vi.fn().mockReturnValue(["14"]),
      },
    );

    vi.spyOn(AutoProcessor, "from_pretrained").mockImplementation(async (id) =>
      String(id).includes("yolo")
        ? (fakePoseProcessor as never)
        : (fakeFlorenceProcessor as never),
    );
    vi.spyOn(AutoTokenizer, "from_pretrained").mockResolvedValue(
      fakeFlorenceTokenizer as never,
    );
    vi.spyOn(AutoModel, "from_pretrained").mockResolvedValue(
      Object.assign(
        vi.fn().mockResolvedValue({
          output0: { dims: [1, 56, 1], data: new Float32Array(56) },
        }),
        { dispose: poseDispose, sessions: { model: { inputNames: ["images"] } } },
      ) as never,
    );

    const requestedDevices: string[] = [];
    let florenceAttempt = 0;
    const florenceSpy = vi
      .spyOn(Florence2ForConditionalGeneration, "from_pretrained")
      .mockImplementation(async (_id, opts) => {
        florenceAttempt += 1;
        requestedDevices.push(String(opts?.device ?? "unknown"));
        if (florenceAttempt === 1) {
          throw new Error("WebGPU buffer allocation failed");
        }
        return {
          generate: vi.fn().mockResolvedValue({ dims: [1, 4] }),
          dispose: florenceDispose,
        } as never;
      });

    const blob = new Blob([new Uint8Array([1, 2, 3])]);
    try {
      await runPoseInference(blob, "Xenova/yolov8n-pose");
      const ocr = await runJerseyOcrInference(
        blob,
        { x1: 0.25, y1: 0.3, x2: 0.55, y2: 0.6 },
        null,
        { ...DEFAULT_PIPELINE_CONFIG, targetTeamName: "Northstars" },
        [{ jerseyNumber: "14", playerName: "Skater 14", team: "Northstars" }],
      );
      expect(poseDispose).toHaveBeenCalledTimes(1);
      expect(florenceSpy).toHaveBeenCalledTimes(2);
      // Both attempts must target WebGPU — never silently falling back to CPU/WASM while Pose occupied VRAM.
      expect(requestedDevices).toEqual(["webgpu", "webgpu"]);
      for (const [, options] of florenceSpy.mock.calls) {
        expect(options?.session_options?.executionProviders).toEqual(["webgpu"]);
      }
      expect(ocr.semantic.detectedPlayers.some((p) => p.jerseyNumber === "14")).toBe(true);
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      await probeWebGpuCapabilities();
      await unloadAllModels();
    }
  });

  it("preserves the WebGPU load error for Action instead of attempting a CPU model", async () => {
    await unloadAllModels();
    vi.stubGlobal("navigator", {});
    await probeWebGpuCapabilities();
    vi.spyOn(RawImage, "fromBlob").mockResolvedValue(
      new RawImage(new Uint8ClampedArray(64 * 64 * 3), 64, 64, 3),
    );
    const progress = vi.fn();
    try {
      const scores = await runSiglipZeroShot(new Blob(), DEFAULT_PIPELINE_CONFIG.siglipModelId, progress);
      expect(scores.siglipFallbackReason).toContain("Action requires WebGPU");
      expect(progress).toHaveBeenCalledWith(DEFAULT_PIPELINE_CONFIG.siglipModelId, 100, scores.siglipFallbackReason,
        expect.objectContaining({ stage: "siglip", state: "failed", attempt: 1 }));
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      await probeWebGpuCapabilities();
      await unloadAllModels();
    }
  });

  it.each([false, true])("fails Florence-2 OCR without CPU fallback (WebGPU available: %s)", async (gpuAvailable) => {
    await unloadAllModels();
    vi.stubGlobal("navigator", gpuAvailable ? {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(),
          limits: { maxBufferSize: 4 * 1024 ** 3 },
        }),
      },
    } : {});
    await probeWebGpuCapabilities();
    vi.spyOn(RawImage, "fromBlob").mockResolvedValue(
      new RawImage(new Uint8ClampedArray(64 * 64 * 3).fill(120), 64, 64, 3),
    );
    const processor = vi.spyOn(AutoProcessor, "from_pretrained").mockResolvedValue({} as never);
    vi.spyOn(AutoTokenizer, "from_pretrained").mockResolvedValue({} as never);
    const model = vi.spyOn(Florence2ForConditionalGeneration, "from_pretrained")
      .mockImplementation(async (id, options) => {
        options?.progress_callback?.({
          status: "progress", name: id, file: "encoder.onnx", progress: 90, loaded: 90, total: 100,
        });
        throw new Error("WebGPU buffer allocation failed");
      });
    const progress = vi.fn();

    try {
      await expect(runJerseyOcrInference(
        new Blob(),
        { x1: 0.25, y1: 0.3, x2: 0.55, y2: 0.6 },
        null,
        DEFAULT_PIPELINE_CONFIG,
        [],
        progress,
      )).rejects.toThrow(gpuAvailable ? "WebGPU buffer allocation failed" : "Jersey OCR requires WebGPU");
      expect(model.mock.calls.map(([, options]) => options?.device)).toEqual(gpuAvailable ? ["webgpu"] : []);
      expect(processor).toHaveBeenCalledTimes(gpuAvailable ? 1 : 0);
      if (gpuAvailable) {
        expect(progress).toHaveBeenCalledWith(model.mock.calls[0][0], 90, "Loading encoder.onnx",
          expect.objectContaining({ state: "loading" }));
      }
    } finally {
      vi.restoreAllMocks();
      vi.unstubAllGlobals();
      await probeWebGpuCapabilities();
      await unloadAllModels();
    }
  });

  it("decodes RTMO {dets, keypoints} and NMS-free YOLO26 [1, 300, 57] pose outputs accurately", () => {
    // 1) OpenMMLab RTMO outputs: dets [1, 2, 5] + keypoints [1, 2, 17, 3] in 640x640 pixels
    const dets = new Float32Array([
      160, 80, 480, 560, 0.91, // skater above threshold
      10, 10, 50, 50, 0.12, // below threshold -> filtered out
    ]);
    const kps = new Float32Array(2 * 17 * 3);
    kps[0] = 320; kps[1] = 160; kps[2] = 0.88; // nose at (0.5, 0.25)
    kps[15 * 3] = 288; kps[15 * 3 + 1] = 512; kps[15 * 3 + 2] = 0.84; // left ankle at (0.45, 0.8)

    const rtmoDirect = postProcessRtmoPoseOutput(dets, kps, 2, 640, 640, 1000, 800);
    expect(rtmoDirect).toHaveLength(1);
    expect(rtmoDirect[0].box.x1).toBeCloseTo(0.25, 4);
    expect(rtmoDirect[0].box.y1).toBeCloseTo(0.125, 4);
    expect(rtmoDirect[0].box.x2).toBeCloseTo(0.75, 4);
    expect(rtmoDirect[0].box.y2).toBeCloseTo(0.875, 4);
    expect(rtmoDirect[0].keypoints[0]).toEqual({ x: 0.5, y: 0.25, score: expect.closeTo(0.88, 4) });
    expect(rtmoDirect[0].keypoints[15]).toEqual({ x: 0.45, y: 0.8, score: expect.closeTo(0.84, 4) });

    const rtmoDispatched = decodePoseModelOutputs(
      {
        dets: { dims: [1, 2, 5], data: dets },
        keypoints: { dims: [1, 2, 17, 3], data: kps },
      },
      640,
      640,
      1000,
      800,
    );
    expect(rtmoDispatched).toEqual(rtmoDirect);

    // 2) onnx-community/yolo26*-pose-ONNX: normalized boxes [0..1] AND 1/640-scaled keypoint confidences
    const y26Scaled = new Float32Array(2 * 57);
    y26Scaled[0] = 0.2; y26Scaled[1] = 0.1; y26Scaled[2] = 0.7; y26Scaled[3] = 0.9;
    y26Scaled[4] = 0.93; y26Scaled[5] = 0; // class 0 (person)
    y26Scaled[6] = 0.45; y26Scaled[7] = 0.22; y26Scaled[8] = 0.92 / 640; // nose with 1/640 scaled conf
    // Row 1: non-person class -> ignored
    y26Scaled[57 + 0] = 0.1; y26Scaled[57 + 1] = 0.1; y26Scaled[57 + 2] = 0.4; y26Scaled[57 + 3] = 0.5;
    y26Scaled[57 + 4] = 0.95; y26Scaled[57 + 5] = 1;

    const y26Res = decodePoseModelOutputs(
      { logits: { dims: [1, 2, 57], data: y26Scaled } },
      640,
      640,
      1000,
      800,
    );
    expect(y26Res).toHaveLength(1);
    expect(y26Res[0].box).toEqual({
      x1: expect.closeTo(0.2, 4),
      y1: expect.closeTo(0.1, 4),
      x2: expect.closeTo(0.7, 4),
      y2: expect.closeTo(0.9, 4),
    });
    expect(y26Res[0].keypoints[0].x).toBeCloseTo(0.45, 4);
    expect(y26Res[0].keypoints[0].y).toBeCloseTo(0.22, 4);
    expect(y26Res[0].keypoints[0].score).toBeCloseTo(0.92, 3);

    // 3) Pixel-space YOLO26 export with unscaled [0..1] keypoint confidences
    const y26Pixels = new Float32Array(57);
    y26Pixels[0] = 128; y26Pixels[1] = 64; y26Pixels[2] = 448; y26Pixels[3] = 576;
    y26Pixels[4] = 0.89; y26Pixels[5] = 0;
    y26Pixels[6] = 320; y26Pixels[7] = 160; y26Pixels[8] = 0.85;

    const y26PixRes = postProcessYolo26End2EndPoseOutput(y26Pixels, 1, 57, 640, 640, 1000, 800);
    expect(y26PixRes).toHaveLength(1);
    expect(y26PixRes[0].box.x1).toBeCloseTo(0.2, 4);
    expect(y26PixRes[0].keypoints[0].x).toBeCloseTo(0.5, 4);
    expect(y26PixRes[0].keypoints[0].score).toBeCloseTo(0.85, 4);
  });
});
