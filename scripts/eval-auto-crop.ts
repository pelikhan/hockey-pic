#!/usr/bin/env node
/**
 * Quantitative evaluation & invariant benchmark for player-aware hockey auto-cropping
 * and upright EXIF metadata injection (`specs/enhance-auto-crop.md`).
 *
 * Run:
 *   node scripts/eval-auto-crop.ts
 *   node scripts/eval-auto-crop.ts --json
 */
import { registerSrcTsHooks } from "./eval-lib.mjs";
import type {
  BoundingBoxNormalized,
  CandidatePlayerPose,
  EnhanceCropMode,
  Keypoint2D,
  Layer2PoseAnalysis,
  SmartCropInput,
} from "../src/types.ts";

registerSrcTsHooks();
const [
  { inspectPhotoContainer },
  { injectOrientedExifApp1 },
  { evaluatePanoramicAction },
  {
    computeSmartCrop,
    formatCropAspectLabel,
    normalizedRectToPixelRect,
    resolveOrientedFullDimensions,
  },
] = await Promise.all([
  import("../src/lib/canonContainer.ts"),
  import("../src/lib/enhancePicks.ts"),
  import("../src/lib/panoramicDetection.ts"),
  import("../src/lib/smartCrop.ts"),
]);

interface EvalResult {
  id: string;
  description: string;
  mode: EnhanceCropMode;
  dimensions: string;
  applied: boolean;
  reason: string;
  profile: string;
  aspect: string;
  zoom: number;
  outputPx: string;
  passed: boolean;
  failures: string[];
}

function makeKeypoints(overrides: Partial<Record<number, [number, number, number?]>>): Keypoint2D[] {
  const kps: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: 0, y: 0, score: 0 }));
  for (const [k, tuple] of Object.entries(overrides)) {
    if (!tuple) continue;
    kps[Number(k)] = { x: tuple[0], y: tuple[1], score: tuple[2] ?? 0.92 };
  }
  return kps;
}

function makeSkaterPose(
  cx: number,
  cy: number,
  h: number,
  facing: -1 | 0 | 1 = 0,
  wRatio = 0.42,
): { box: BoundingBoxNormalized; eyeFocusBox: BoundingBoxNormalized; keypoints: Keypoint2D[] } {
  const w = h * wRatio;
  const y1 = cy - h * 0.5;
  const y2 = cy + h * 0.5;
  const headY = y1 + h * 0.14;
  const noseOffset = facing * w * 0.14;
  return {
    box: { x1: cx - w * 0.5, y1, x2: cx + w * 0.5, y2 },
    eyeFocusBox: { x1: cx - w * 0.18, y1: headY - h * 0.06, x2: cx + w * 0.18, y2: headY + h * 0.06 },
    keypoints: makeKeypoints({
      0: [cx + noseOffset, headY, 0.95],
      1: [cx + noseOffset - w * 0.05, headY - h * 0.02, 0.92],
      2: [cx + noseOffset + w * 0.05, headY - h * 0.02, 0.92],
      3: [cx - w * 0.1, headY, facing === 1 ? 0.9 : facing === -1 ? 0.1 : 0.7],
      4: [cx + w * 0.1, headY, facing === -1 ? 0.9 : facing === 1 ? 0.1 : 0.7],
      5: [cx - w * 0.24, y1 + h * 0.26, 0.94],
      6: [cx + w * 0.24, y1 + h * 0.26, 0.94],
      7: [cx - w * 0.32, y1 + h * 0.42, 0.88],
      8: [cx + w * 0.32, y1 + h * 0.42, 0.88],
      9: [cx - w * 0.36 + facing * w * 0.16, y1 + h * 0.54, 0.86],
      10: [cx + w * 0.36 + facing * w * 0.16, y1 + h * 0.54, 0.86],
      11: [cx - w * 0.16, y1 + h * 0.54, 0.92],
      12: [cx + w * 0.16, y1 + h * 0.54, 0.92],
      13: [cx - w * 0.2, y1 + h * 0.73, 0.9],
      14: [cx + w * 0.2, y1 + h * 0.73, 0.9],
      15: [cx - w * 0.22, y1 + h * 0.9, 0.88],
      16: [cx + w * 0.22, y1 + h * 0.9, 0.88],
    }),
  };
}

function makeLayer2(overrides: Partial<Layer2PoseAnalysis>): Layer2PoseAnalysis {
  const pose = makeSkaterPose(0.5, 0.56, 0.44, 0);
  return {
    playerCount: 1,
    primarySubjectBox: pose.box,
    jerseyCropBox: null,
    eyeFocusBox: pose.eyeFocusBox,
    primaryKeypoints: pose.keypoints,
    otherPlayerBoxes: [],
    faceEyeScore: 86,
    eyesVisible: true,
    faceOrientation: "three_quarter",
    poseMovementScore: 80,
    framingType: "whole_body",
    framingScore: 76,
    poseArchetype: "skating_stride",
    playerSharpnessScore: 86,
    ...overrides,
  };
}

interface BenchmarkCase {
  id: string;
  description: string;
  width: number;
  height: number;
  input: SmartCropInput;
  check: (
    result: ReturnType<typeof computeSmartCrop>,
    px: ReturnType<typeof normalizedRectToPixelRect>,
  ) => string[] | Promise<string[]>;
}

const soloCenter = makeSkaterPose(0.5, 0.56, 0.44, 0);
const skaterRight = makeSkaterPose(0.45, 0.56, 0.44, 1);
const shooterLeft = makeSkaterPose(0.56, 0.55, 0.45, -1);
const goalieSave = makeSkaterPose(0.5, 0.62, 0.36, 0, 0.92);
const battleLeft = makeSkaterPose(0.38, 0.56, 0.42, 1);
const celebration = makeSkaterPose(0.5, 0.56, 0.44, 0);
const wellFramed = makeSkaterPose(0.5, 0.52, 0.72, 0);
const threeQuarter = makeSkaterPose(0.5, 0.62, 0.54, 0);
const photobomberHero = makeSkaterPose(0.45, 0.56, 0.44, 1);

const cases: BenchmarkCase[] = [
  {
    id: "solo-original-3x2",
    description: "Distant solo skater in original 3:2 mode",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: soloCenter.box,
        eyeFocusBox: soloCenter.eyeFocusBox,
        primaryKeypoints: soloCenter.keypoints,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r, px) => {
      const errs: string[] = [];
      if (!r.applied) errs.push("expected crop to be applied");
      if (Math.abs(r.aspectRatio - 1.5) > 0.02) errs.push(`expected 3:2 aspect, got ${r.aspectRatio}`);
      if (r.rect.y1 > r.safetyHull.y1 + 1e-4) errs.push("clipped helmet top");
      if (r.rect.y2 < r.safetyHull.y2 - 1e-4) errs.push("clipped skate blades");
      if (Math.min(px.sw, px.sh) < 1200) errs.push(`short edge below 1200px (${px.sw}x${px.sh})`);
      return errs;
    },
  },
  {
    id: "solo-adaptive-ig-4x5",
    description: "Upright solo skater chooses Instagram 4:5 portrait",
    width: 6000,
    height: 4000,
    input: {
      mode: "adaptive",
      layer2: makeLayer2({
        primarySubjectBox: soloCenter.box,
        eyeFocusBox: soloCenter.eyeFocusBox,
        primaryKeypoints: soloCenter.keypoints,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r, px) => {
      const errs: string[] = [];
      if (!r.applied) errs.push("expected crop to be applied");
      if (Math.abs(r.aspectRatio - 0.8) > 0.02) errs.push(`expected 4:5 portrait (0.8), got ${r.aspectRatio}`);
      if (px.sw >= px.sh) errs.push(`expected portrait pixels, got ${px.sw}x${px.sh}`);
      if (px.sw < 1080 || px.sh < 1350) errs.push(`below IG 1080x1350 floor (${px.sw}x${px.sh})`);
      return errs;
    },
  },
  {
    id: "preview-2400-ig-4x5",
    description: "2400x1600 preview still selects Instagram 4:5 >= 1080x1350",
    width: 2400,
    height: 1600,
    input: {
      mode: "adaptive",
      layer2: makeLayer2({
        primarySubjectBox: soloCenter.box,
        eyeFocusBox: soloCenter.eyeFocusBox,
        primaryKeypoints: soloCenter.keypoints,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r, px) => {
      const errs: string[] = [];
      if (!r.applied) errs.push("expected crop to be applied");
      if (Math.abs(r.aspectRatio - 0.8) > 0.02) errs.push(`expected 0.8 aspect, got ${r.aspectRatio}`);
      if (px.sw < 1080 || px.sh < 1350) errs.push(`below IG 1080x1350 floor (${px.sw}x${px.sh})`);
      return errs;
    },
  },
  {
    id: "lead-room-right",
    description: "Skater facing right gets directional lead room on right",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: skaterRight.box,
        eyeFocusBox: skaterRight.eyeFocusBox,
        primaryKeypoints: skaterRight.keypoints,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r) => {
      const errs: string[] = [];
      const leftMargin = r.safetyHull.x1 - r.rect.x1;
      const rightMargin = r.rect.x2 - r.safetyHull.x2;
      if (r.leadDirection <= 0) errs.push(`expected positive leadDirection, got ${r.leadDirection}`);
      if (rightMargin <= leftMargin) errs.push(`expected rightMargin (${rightMargin.toFixed(3)}) > leftMargin (${leftMargin.toFixed(3)})`);
      return errs;
    },
  },
  {
    id: "shooting-lead-left",
    description: "Shooter facing left gets stick/gaze lead room on left",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: shooterLeft.box,
        eyeFocusBox: shooterLeft.eyeFocusBox,
        primaryKeypoints: shooterLeft.keypoints,
        poseArchetype: "shooting_windup",
      }),
      actions: ["shooting"],
      iso: 800,
    },
    check: (r) => {
      const errs: string[] = [];
      const leftMargin = r.safetyHull.x1 - r.rect.x1;
      const rightMargin = r.rect.x2 - r.safetyHull.x2;
      if (r.leadDirection >= 0) errs.push(`expected negative leadDirection, got ${r.leadDirection}`);
      if (leftMargin <= rightMargin) errs.push(`expected leftMargin (${leftMargin.toFixed(3)}) > rightMargin (${rightMargin.toFixed(3)})`);
      return errs;
    },
  },
  {
    id: "goalie-stays-landscape",
    description: "Goalie butterfly save stays landscape in adaptive mode",
    width: 6000,
    height: 4000,
    input: {
      mode: "adaptive",
      layer2: makeLayer2({
        primarySubjectBox: goalieSave.box,
        eyeFocusBox: goalieSave.eyeFocusBox,
        primaryKeypoints: goalieSave.keypoints,
        poseArchetype: "goalie_butterfly",
        faceOrientation: "frontal",
      }),
      actions: ["goalie_save"],
      iso: 800,
    },
    check: (r, px) => {
      const errs: string[] = [];
      if (r.aspectRatio < 1.2) errs.push(`expected landscape for goalie save, got ${r.aspectRatio}`);
      if (px.sw <= px.sh) errs.push(`expected landscape pixels, got ${px.sw}x${px.sh}`);
      return errs;
    },
  },
  {
    id: "battle-coframe-landscape",
    description: "Two-player battle co-frames both players in landscape",
    width: 6000,
    height: 4000,
    input: {
      mode: "adaptive",
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: battleLeft.box,
        eyeFocusBox: battleLeft.eyeFocusBox,
        primaryKeypoints: battleLeft.keypoints,
        otherPlayerBoxes: [{ box: { x1: 0.49, y1: 0.34, x2: 0.65, y2: 0.78 }, score: 0.91, isReferee: false }],
      }),
      actions: ["battle"],
      iso: 800,
    },
    check: (r) => {
      const errs: string[] = [];
      if (r.aspectRatio < 1.2) errs.push(`expected landscape for battle, got ${r.aspectRatio}`);
      if (r.rect.x2 < 0.65) errs.push(`partner player clipped on right (x2=${r.rect.x2.toFixed(3)})`);
      return errs;
    },
  },
  {
    id: "celebration-portrait-headroom",
    description: "Solo celebration chooses 4:5 portrait with helmet/arms clearance",
    width: 6000,
    height: 4000,
    input: {
      mode: "adaptive",
      layer2: makeLayer2({
        primarySubjectBox: celebration.box,
        eyeFocusBox: celebration.eyeFocusBox,
        primaryKeypoints: celebration.keypoints,
        poseArchetype: "celebration_arms",
        faceOrientation: "frontal",
      }),
      actions: ["celebration"],
      iso: 800,
    },
    check: (r) => {
      const errs: string[] = [];
      if (!r.applied) errs.push("expected crop applied");
      if (Math.abs(r.aspectRatio - 0.8) > 0.02) errs.push(`expected 0.8 portrait, got ${r.aspectRatio}`);
      if (r.rect.y1 > r.safetyHull.y1 + 1e-4) errs.push("clipped celebration headroom");
      return errs;
    },
  },
  {
    id: "three-quarter-no-joint-cut",
    description: "Three-quarter crop never cuts across knee or ankle joints",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: threeQuarter.box,
        eyeFocusBox: threeQuarter.eyeFocusBox,
        primaryKeypoints: threeQuarter.keypoints,
        framingType: "partial_body",
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r) => {
      const errs: string[] = [];
      const kneeY = threeQuarter.keypoints[13].y;
      const ankleY = threeQuarter.keypoints[15].y;
      if (Math.abs(r.rect.y2 - kneeY) < 0.015) errs.push(`bottom edge bisects knee (y2=${r.rect.y2.toFixed(3)}, knee=${kneeY.toFixed(3)})`);
      if (Math.abs(r.rect.y2 - ankleY) < 0.015) errs.push(`bottom edge bisects ankle (y2=${r.rect.y2.toFixed(3)}, ankle=${ankleY.toFixed(3)})`);
      return errs;
    },
  },
  {
    id: "bystander-clean-edge",
    description: "Avoids bisecting secondary bystander at frame edge",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: photobomberHero.box,
        eyeFocusBox: photobomberHero.eyeFocusBox,
        primaryKeypoints: photobomberHero.keypoints,
        otherPlayerBoxes: [{ box: { x1: 0.78, y1: 0.36, x2: 0.9, y2: 0.78 }, score: 0.88, isReferee: false }],
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r) => {
      const errs: string[] = [];
      const bystanderInsideX = r.rect.x2 > 0.805 && r.rect.x2 < 0.875;
      if (bystanderInsideX) errs.push(`right edge bisects bystander (x2=${r.rect.x2.toFixed(3)})`);
      return errs;
    },
  },
  {
    id: "high-iso-zoom-cap",
    description: "ISO 12800 enforces strict <= 1.30x linear zoom cap",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: soloCenter.box,
        eyeFocusBox: soloCenter.eyeFocusBox,
        primaryKeypoints: soloCenter.keypoints,
      }),
      actions: ["skating"],
      iso: 12800,
    },
    check: (r) => {
      const errs: string[] = [];
      if (r.zoomFactor > 1.31) errs.push(`zoomFactor ${r.zoomFactor} exceeded ISO 12800 cap (1.30x)`);
      return errs;
    },
  },
  {
    id: "already-well-framed-noop",
    description: "Well-framed full-body shot keeps original frame",
    width: 6000,
    height: 4000,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: wellFramed.box,
        eyeFocusBox: wellFramed.eyeFocusBox,
        primaryKeypoints: wellFramed.keypoints,
        framingScore: 91,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r) => (r.applied ? [`expected no-op, got applied (${r.zoomFactor}x)`] : []),
  },
  {
    id: "low-res-floor-noop",
    description: "Low-resolution 1600x1067 source safely refuses over-cropping",
    width: 1600,
    height: 1067,
    input: {
      mode: "original",
      layer2: makeLayer2({
        primarySubjectBox: soloCenter.box,
        eyeFocusBox: soloCenter.eyeFocusBox,
        primaryKeypoints: soloCenter.keypoints,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: (r) => (r.applied ? ["expected no-op below resolution floor"] : []),
  },
  {
    id: "exif-orientation-6-portrait",
    description: "EXIF Orientation 6 resolves portrait dims and writes upright Orientation=1 EXIF",
    width: 4000,
    height: 6000,
    input: {
      mode: "adaptive",
      layer2: makeLayer2({
        primarySubjectBox: makeSkaterPose(0.5, 0.56, 0.44, 0, 0.72).box,
        eyeFocusBox: makeSkaterPose(0.5, 0.56, 0.44, 0, 0.72).eyeFocusBox,
        primaryKeypoints: makeSkaterPose(0.5, 0.56, 0.44, 0, 0.72).keypoints,
      }),
      actions: ["skating"],
      iso: 800,
    },
    check: async (_r, px) => {
      const errs: string[] = [];
      const dims = resolveOrientedFullDimensions({ width: 6000, height: 4000, orientation: 6 }, null);
      if (!dims || dims.width !== 4000 || dims.height !== 6000) {
        errs.push(`expected rotated 4000x6000, got ${JSON.stringify(dims)}`);
      }
      // Round-trip synthetic JPEG header through injectOrientedExifApp1 + inspectPhotoContainer
      const minimalJpeg = new Uint8Array([
        0xff, 0xd8, // SOI
        0xff, 0xc0, 0x00, 0x11, 0x08,
        (px.sh >> 8) & 0xff, px.sh & 0xff,
        (px.sw >> 8) & 0xff, px.sw & 0xff,
        0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11, 0x01,
        0xff, 0xd9, // EOI
      ]);
      const tagged = injectOrientedExifApp1(minimalJpeg, px.sw, px.sh);
      const parsed = await inspectPhotoContainer(
        new Blob([tagged as BlobPart], { type: "image/jpeg" }),
        "portrait-eval.jpg",
      );
      if (parsed.exif.orientation !== 1) errs.push(`expected EXIF Orientation=1, got ${parsed.exif.orientation}`);
      if (parsed.exif.width !== px.sw || parsed.exif.height !== px.sh) {
        errs.push(`EXIF dims ${parsed.exif.width}x${parsed.exif.height} != ${px.sw}x${px.sh}`);
      }
      return errs;
    },
  },
  (() => {
    const shooter = makeSkaterPose(0.20, 0.56, 0.24, 1, 0.36);
    const goalie = makeSkaterPose(0.80, 0.57, 0.22, -1, 0.52);
    const candidatePoses: CandidatePlayerPose[] = [
      {
        detectionIndex: 0,
        box: shooter.box,
        score: 0.94,
        keypoints: shooter.keypoints,
        jerseyColor: "color",
        shootingReachScore: 86,
        goalieSaveScore: 18,
        facingDirX: 1,
        sharpnessPreview: 84,
      },
      {
        detectionIndex: 1,
        box: goalie.box,
        score: 0.92,
        keypoints: goalie.keypoints,
        jerseyColor: "white",
        shootingReachScore: 22,
        goalieSaveScore: 88,
        facingDirX: -1,
        sharpnessPreview: 82,
      },
    ];
    const layer2 = makeLayer2({
      playerCount: 5,
      primarySubjectBox: shooter.box,
      eyeFocusBox: shooter.eyeFocusBox,
      primaryKeypoints: shooter.keypoints,
      otherPlayerBoxes: [
        { box: goalie.box, score: 0.92, isReferee: false },
        { box: { x1: 0.45, y1: 0.48, x2: 0.52, y2: 0.68 }, score: 0.85, isReferee: false },
      ],
      candidatePoses,
      poseArchetype: "shooting_reach",
    });
    const pano = evaluatePanoramicAction({
      exif: {
        width: 6000,
        height: 4000,
        iso: 1600,
        exposureTimeSec: null,
        shutterLabel: null,
        fNumber: null,
        focalLengthMm: null,
        captureTimeMs: null,
        cameraModel: null,
        orientation: 1,
      },
      layer1: {
        width: 6000,
        height: 4000,
        opticalMotionScore: 82,
        exposureScore: 86,
        technicalQuality: 84,
        dHashHex: "0000000000000000",
        dominantSwatchHex: "#cc2222",
      },
      layer2,
      layer3: null,
      teamJersey: "color",
    });
    return {
      id: "panoramic-shot-on-goal-ultrawide",
      description: "Wide shooter+goalie shot-on-goal yields 3.56:1–5.33:1 panoramic crop enclosing both anchors",
      width: 6000,
      height: 4000,
      input: {
        mode: "adaptive",
        layer2,
        actions: ["shooting", "goalie_save"],
        iso: 1600,
        panoramicAction: pano,
      },
      check: (r, px) => {
        const errs: string[] = [];
        if (!r.applied) errs.push(`expected applied panoramic crop, got ${r.reason}`);
        if (r.profile !== "panoramic_action") errs.push(`expected panoramic_action, got ${r.profile}`);
        if (r.aspectRatio < 3.4) errs.push(`expected ultra-wide aspect >= 3.4, got ${r.aspectRatio}`);
        if (r.rect.x1 > shooter.box.x1 || r.rect.x2 < goalie.box.x2) {
          errs.push(`anchors clipped horizontally: rect=[${r.rect.x1.toFixed(3)},${r.rect.x2.toFixed(3)}]`);
        }
        if (r.rect.y1 > shooter.box.y1 || r.rect.y2 < shooter.box.y2) {
          errs.push(`shooter clipped vertically: rectY=[${r.rect.y1.toFixed(3)},${r.rect.y2.toFixed(3)}]`);
        }
        if (px.sw < 2400 || px.sh < 720) {
          errs.push(`panoramic output ${px.sw}x${px.sh} below 2400x720 floor`);
        }
        return errs;
      },
    } satisfies BenchmarkCase;
  })(),
  (() => {
    const shooter = makeSkaterPose(0.22, 0.56, 0.25, 1, 0.36);
    const goalie = makeSkaterPose(0.78, 0.56, 0.24, -1, 0.50);
    const candidatePoses: CandidatePlayerPose[] = [
      {
        detectionIndex: 0,
        box: shooter.box,
        score: 0.94,
        keypoints: shooter.keypoints,
        jerseyColor: "color",
        shootingReachScore: 84,
        goalieSaveScore: 20,
        facingDirX: 1,
        sharpnessPreview: 83,
      },
      {
        detectionIndex: 1,
        box: goalie.box,
        score: 0.91,
        keypoints: goalie.keypoints,
        jerseyColor: "white",
        shootingReachScore: 18,
        goalieSaveScore: 86,
        facingDirX: -1,
        sharpnessPreview: 80,
      },
    ];
    const layer2 = makeLayer2({
      playerCount: 2,
      primarySubjectBox: shooter.box,
      eyeFocusBox: shooter.eyeFocusBox,
      primaryKeypoints: shooter.keypoints,
      otherPlayerBoxes: [{ box: goalie.box, score: 0.91, isReferee: false }],
      candidatePoses,
    });
    const pano = evaluatePanoramicAction({
      exif: {
        width: 6000,
        height: 4000,
        iso: 10000,
        exposureTimeSec: null,
        shutterLabel: null,
        fNumber: null,
        focalLengthMm: null,
        captureTimeMs: null,
        cameraModel: null,
        orientation: 1,
      },
      layer1: {
        width: 6000,
        height: 4000,
        opticalMotionScore: 80,
        exposureScore: 84,
        technicalQuality: 80,
        dHashHex: "0000000000000000",
        dominantSwatchHex: "#cc2222",
      },
      layer2,
      layer3: null,
      teamJersey: "color",
    });
    return {
      id: "panoramic-high-iso-horizontal-cap",
      description: "High ISO 10000 caps panoramic horizontal zoom <= 1.10x and height >= 800px",
      width: 6000,
      height: 4000,
      input: {
        mode: "original",
        layer2,
        actions: ["shooting", "goalie_save"],
        iso: 10000,
        panoramicAction: pano,
      },
      check: (r, px) => {
        const errs: string[] = [];
        if (!r.applied) errs.push(`expected applied panoramic crop, got ${r.reason}`);
        if (r.zoomFactor > 1.11) errs.push(`horizontal zoom ${r.zoomFactor} exceeded ISO 10000 cap (1.10x)`);
        if (px.sh < 800) errs.push(`high-ISO height ${px.sh}px below 800px floor`);
        return errs;
      },
    } satisfies BenchmarkCase;
  })(),
];

const results: EvalResult[] = [];
for (const c of cases) {
  const decision = computeSmartCrop(c.input, c.width, c.height);
  const px = normalizedRectToPixelRect(decision.rect, c.width, c.height);
  const failures = await c.check(decision, px);
  results.push({
    id: c.id,
    description: c.description,
    mode: c.input.mode,
    dimensions: `${c.width}x${c.height}`,
    applied: decision.applied,
    reason: decision.reason,
    profile: decision.profile,
    aspect: formatCropAspectLabel(decision.aspectRatio),
    zoom: decision.zoomFactor,
    outputPx: `${px.sw}x${px.sh}`,
    passed: failures.length === 0,
    failures,
  });
}

const asJson = process.argv.includes("--json");
const passedCount = results.filter((r) => r.passed).length;

if (asJson) {
  console.log(JSON.stringify({ total: results.length, passed: passedCount, results }, null, 2));
} else {
  console.log(`Auto-Crop Evaluation Suite: ${passedCount}/${results.length} passed\n`);
  console.log("| Status | Case | Mode | Input | Output | Aspect | Zoom | Reason |");
  console.log("|---|---|---|---|---|---|---|---|");
  for (const r of results) {
    const icon = r.passed ? "PASS" : "FAIL";
    console.log(
      `| ${icon} | ${r.id} | ${r.mode} | ${r.dimensions} | ${r.outputPx} | ${r.aspect} | ${r.zoom.toFixed(2)}x | ${r.reason} |`,
    );
    for (const f of r.failures) {
      console.log(`  - FAILURE [${r.id}]: ${f}`);
    }
  }
}

if (passedCount !== results.length) {
  process.exit(1);
}
