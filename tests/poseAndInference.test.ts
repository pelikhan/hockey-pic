import { afterEach, describe, expect, it, vi } from "vitest";
import { env } from "@huggingface/transformers";

import {
  DEFAULT_PIPELINE_CONFIG,
  type Keypoint2D,
  type PipelineConfig,
  type PoseDetection,
} from "../src/types";
import {
  computeBoxIoU,
  evaluatePoseAndFraming,
  postProcessYoloPoseOutput,
  transposeYoloOutput,
} from "../src/lib/poseScoring";
import {
  analyzeWithLoopbackVlm,
  buildHockeyVlmPrompt,
  parseVlmJsonResponse,
  validateLoopbackUrl,
} from "../src/lib/loopbackVlm";
import {
  configureTransformersEnv,
  probeWebGpuCapabilities,
  runPoseInference,
  runSiglipZeroShot,
  runVlmInference,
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

describe("Pose face/eye scoring & local eye-plane focus sharpness", () => {
  const baseBox = { x1: 0.34, y1: 0.12, x2: 0.66, y2: 0.88 };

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
  });
});

describe("Loopback VLM privacy guard, JSON parser, and OCR fallback", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("enforces strict loopback-only URLs and rejects remote, LAN, or spoofed hostnames", () => {
    expect(validateLoopbackUrl("http://127.0.0.1:8000/v1/")).toBe(
      "http://127.0.0.1:8000/v1",
    );
    expect(validateLoopbackUrl("http://127.0.0.1:11434/v1")).toBe(
      "http://127.0.0.1:11434/v1",
    );
    expect(validateLoopbackUrl("http://localhost:8080/v1")).toBe(
      "http://localhost:8080/v1",
    );
    expect(validateLoopbackUrl("http://[::1]:8000/v1")).toBe(
      "http://[::1]:8000/v1",
    );

    expect(() => validateLoopbackUrl("https://api.openai.com/v1")).toThrow(
      /Privacy guard blocked/i,
    );
    expect(() => validateLoopbackUrl("http://192.168.1.25:11434/v1")).toThrow(
      /Privacy guard blocked/i,
    );
    expect(() => validateLoopbackUrl("http://0.0.0.0:8000/v1")).toThrow(
      /Privacy guard blocked/i,
    );
    expect(() => validateLoopbackUrl("http://127.evil.com:8000/v1")).toThrow(
      /Privacy guard blocked/i,
    );
    expect(() =>
      validateLoopbackUrl("http://localhost.attacker.io:8000/v1"),
    ).toThrow(/Privacy guard blocked/i);
    expect(() =>
      validateLoopbackUrl("http://user:secret@127.0.0.1:8000/v1"),
    ).toThrow(/credentials/i);
    expect(() => validateLoopbackUrl("ws://127.0.0.1:8000/v1")).toThrow(
      /Unsupported protocol/i,
    );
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

    const parsed = parseVlmJsonResponse(rawFenced, "Qwen2-VL-2B-Instruct");
    expect(parsed.vlmAnalyzed).toBe(true);
    expect(parsed.modelUsed).toBe("Qwen2-VL-2B-Instruct");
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
    });
    // Partially obscured "1?" must NOT be guessed as "1" -> null, and duplicate primary demoted
    expect(parsed.detectedPlayers[1]).toEqual({
      team: "Visitors",
      jerseyNumber: null,
      confidence: 0,
      isPrimary: false,
    });
    expect(parsed.detectedPlayers[2].jerseyNumber).toBe("00");
    expect(parsed.needsJerseyReview).toBe(true);

    // Prompt mentions mandatory black wire helmet cage, sleeve numbers, and front helmet decals
    const prompt = buildHockeyVlmPrompt(DEFAULT_PIPELINE_CONFIG, [], true);
    expect(prompt).toMatch(/black wire helmet cage/i);
    expect(prompt).toMatch(/helmet number decals/i);
    expect(prompt).toMatch(/sleeve numbers/i);
  });

  it("invokes secondary loopbackOcrModel when primary VLM leaves jersey numbers unresolved", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    detectedPlayers: [
                      {
                        team: "Sno-King Jr. Thunderbirds 14UAA",
                        jerseyNumber: null,
                        confidence: 0.3,
                        isPrimary: true,
                      },
                    ],
                    actions: ["shooting"],
                    caption: "Player releases a wrist shot from the slot.",
                    vlmCoolnessScore: 89,
                    vlmFaceEyesVisible: true,
                    needsJerseyReview: true,
                  }),
                },
              },
            ],
          }),
          { status: 200 },
        ),
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            choices: [
              {
                message: {
                  content: JSON.stringify({
                    detectedPlayers: [
                      {
                        team: "Sno-King Jr. Thunderbirds 14UAA",
                        jerseyNumber: "27",
                        confidence: 0.91,
                        isPrimary: true,
                      },
                    ],
                  }),
                },
              },
            ],
          }),
          { status: 200 },
        ),
      );

    const cfg: PipelineConfig = {
      ...DEFAULT_PIPELINE_CONFIG,
      inferenceMode: "webgpu_plus_omlx",
      loopbackBaseUrl: "http://127.0.0.1:8000/v1",
      loopbackModel: "qwen2-vl-7b",
      loopbackOcrModel: "qwen2-vl-ocr",
    };

    const dummyBlob = new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], {
      type: "image/jpeg",
    });
    const cropBlob = new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], {
      type: "image/jpeg",
    });

    const res = await analyzeWithLoopbackVlm(dummyBlob, cropBlob, cfg, []);
    expect(fetchSpy).toHaveBeenCalledTimes(2);
    expect(res.detectedPlayers[0].jerseyNumber).toBe("27");
    expect(res.detectedPlayers[0].confidence).toBeCloseTo(0.91, 2);
    expect(res.needsJerseyReview).toBe(false);
    expect(res.modelUsed).toBe("qwen2-vl-7b+qwen2-vl-ocr");
  });
});

describe("Inference stack environment & worker protocol", () => {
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
        requestId: "req-fast",
        photoId: "photo-1",
        imageBlob: new Blob([new Uint8Array([1, 2, 3])]),
        jerseyCropBox: null,
        config: { ...DEFAULT_PIPELINE_CONFIG, inferenceMode: "webgpu_fast" },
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
      requestId: "req-fast",
      photoId: "photo-1",
      ok: true,
    });
    expect(emitted[2]).toMatchObject({
      type: "unload_result",
      requestId: "req-unload",
      ok: true,
    });

    // Rejects remote VLM URL in runVlmInference via worker_error
    const errEmitted: unknown[] = [];
    await handleInferenceWorkerRequest(
      {
        type: "run_layer3_vlm",
        requestId: "req-bad-host",
        photoId: "photo-2",
        imageBlob: new Blob([new Uint8Array([1, 2, 3])]),
        jerseyCropBox: null,
        config: {
          ...DEFAULT_PIPELINE_CONFIG,
          inferenceMode: "webgpu_plus_omlx",
          loopbackBaseUrl: "https://evil.example.com/v1",
        },
        rosterHint: [],
      },
      (msg) => errEmitted.push(msg),
    );
    expect(errEmitted).toHaveLength(1);
    expect(errEmitted[0]).toMatchObject({
      type: "worker_error",
      requestId: "req-bad-host",
      photoId: "photo-2",
      ok: false,
    });

    await expect(
      runVlmInference(
        new Blob([new Uint8Array([1])]),
        null,
        {
          ...DEFAULT_PIPELINE_CONFIG,
          inferenceMode: "webgpu_plus_omlx",
          loopbackBaseUrl: "https://remote.example.org/v1",
        },
        [],
      ),
    ).rejects.toThrow(/Privacy guard blocked/i);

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
    const fallbackSiglip = await runSiglipZeroShot(
      invalidBlob,
      "onnx-community/siglip2-base-patch16-256-ONNX",
    );
    expect(fallbackSiglip.siglipActionScore).toBe(50);
  });
});
