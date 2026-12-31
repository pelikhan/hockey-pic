import type {
  BoundingBoxNormalized,
  FramingType,
  Keypoint2D,
  Layer2PoseAnalysis,
  PoseDetection,
} from "../types";
import { mapRawSharpnessToScore } from "./imageMetrics";
import { measureJerseyColor } from "./teamJersey";

const NUM_COCO_KEYPOINTS = 17;

const KP_NOSE = 0;
const KP_LEFT_EYE = 1;
const KP_RIGHT_EYE = 2;
const KP_LEFT_EAR = 3;
const KP_RIGHT_EAR = 4;
const KP_LEFT_SHOULDER = 5;
const KP_RIGHT_SHOULDER = 6;
const KP_LEFT_ELBOW = 7;
const KP_RIGHT_ELBOW = 8;
const KP_LEFT_WRIST = 9;
const KP_RIGHT_WRIST = 10;
const KP_LEFT_HIP = 11;
const KP_RIGHT_HIP = 12;
const KP_LEFT_KNEE = 13;
const KP_RIGHT_KNEE = 14;
const KP_LEFT_ANKLE = 15;
const KP_RIGHT_ANKLE = 16;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

function roundScore(value: number, min = 0, max = 100): number {
  return Math.round(clamp(value, min, max) * 10) / 10;
}

function emptyKeypoint(): Keypoint2D {
  return { x: 0, y: 0, score: 0 };
}

function getKeypoint(keypoints: Keypoint2D[], index: number): Keypoint2D {
  const kp = keypoints[index];
  if (!kp) {
    return emptyKeypoint();
  }
  return {
    x: clamp01(kp.x),
    y: clamp01(kp.y),
    score: clamp01(kp.score),
  };
}

/**
 * Transposes raw YOLOv8 channel-major output `[1, numChannels, numAnchors]`
 * into anchor-major layout `[numAnchors, numChannels]`.
 */
export function transposeYoloOutput(
  channelMajorData: Float32Array | number[],
  numChannels: number,
  numAnchors: number,
): Float32Array {
  const out = new Float32Array(numAnchors * numChannels);
  for (let c = 0; c < numChannels; c++) {
    const channelOffset = c * numAnchors;
    for (let a = 0; a < numAnchors; a++) {
      out[a * numChannels + c] = channelMajorData[channelOffset + a] ?? 0;
    }
  }
  return out;
}

/**
 * Computes intersection-over-union between two normalized bounding boxes.
 */
export function computeBoxIoU(
  a: BoundingBoxNormalized,
  b: BoundingBoxNormalized,
): number {
  const interX1 = Math.max(a.x1, b.x1);
  const interY1 = Math.max(a.y1, b.y1);
  const interX2 = Math.min(a.x2, b.x2);
  const interY2 = Math.min(a.y2, b.y2);

  const interW = Math.max(0, interX2 - interX1);
  const interH = Math.max(0, interY2 - interY1);
  const interArea = interW * interH;
  if (interArea <= 0) {
    return 0;
  }

  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - interArea;
  return union > 1e-9 ? interArea / union : 0;
}

/**
 * Post-processes `Xenova/yolov8n-pose` tensor data (`[1, 56, 8400]` transposed to `[8400, 56]`),
 * applying confidence filtering, IoU Non-Maximum Suppression, and `0..1` normalization.
 */
export function postProcessYoloPoseOutput(
  flatData: Float32Array | number[],
  numAnchors: number,
  numChannels: number,
  scaledWidth: number,
  scaledHeight: number,
  origWidth: number,
  origHeight: number,
  confThreshold = 0.25,
  iouThreshold = 0.45,
  layout: "anchor_major" | "channel_major" = "anchor_major",
): PoseDetection[] {
  if (
    numAnchors <= 0 ||
    numChannels < 5 ||
    scaledWidth <= 0 ||
    scaledHeight <= 0 ||
    flatData.length < numAnchors * numChannels
  ) {
    return [];
  }

  const safeOrigWidth = origWidth > 0 ? origWidth : scaledWidth;
  const safeOrigHeight = origHeight > 0 ? origHeight : scaledHeight;
  const scaleToOrigX = safeOrigWidth / scaledWidth;
  const scaleToOrigY = safeOrigHeight / scaledHeight;

  const readVal =
    layout === "channel_major"
      ? (anchor: number, channel: number): number =>
          flatData[channel * numAnchors + anchor] ?? 0
      : (anchor: number, channel: number): number =>
          flatData[anchor * numChannels + channel] ?? 0;

  const candidates: PoseDetection[] = [];
  const availableKeypoints = Math.min(
    NUM_COCO_KEYPOINTS,
    Math.floor((numChannels - 5) / 3),
  );

  for (let a = 0; a < numAnchors; a++) {
    const rawConf = readVal(a, 4);
    if (!Number.isFinite(rawConf) || rawConf < confThreshold) {
      continue;
    }

    const cx = readVal(a, 0);
    const cy = readVal(a, 1);
    const w = readVal(a, 2);
    const h = readVal(a, 3);
    if (w <= 0 || h <= 0 || !Number.isFinite(cx) || !Number.isFinite(cy)) {
      continue;
    }

    // Reject detections centered completely inside right/bottom letterbox padding
    if (cx > scaledWidth * 1.02 || cy > scaledHeight * 1.02) {
      continue;
    }

    const px1 = clamp((cx - w * 0.5) * scaleToOrigX, 0, safeOrigWidth);
    const py1 = clamp((cy - h * 0.5) * scaleToOrigY, 0, safeOrigHeight);
    const px2 = clamp((cx + w * 0.5) * scaleToOrigX, 0, safeOrigWidth);
    const py2 = clamp((cy + h * 0.5) * scaleToOrigY, 0, safeOrigHeight);

    const x1 = clamp01(px1 / safeOrigWidth);
    const y1 = clamp01(py1 / safeOrigHeight);
    const x2 = clamp01(px2 / safeOrigWidth);
    const y2 = clamp01(py2 / safeOrigHeight);

    if (x2 - x1 < 1e-4 || y2 - y1 < 1e-4) {
      continue;
    }

    const keypoints: Keypoint2D[] = [];
    for (let k = 0; k < NUM_COCO_KEYPOINTS; k++) {
      if (k < availableKeypoints) {
        const baseChannel = 5 + k * 3;
        const kpX = readVal(a, baseChannel);
        const kpY = readVal(a, baseChannel + 1);
        const kpScore = readVal(a, baseChannel + 2);
        const origKpX = clamp(kpX * scaleToOrigX, 0, safeOrigWidth);
        const origKpY = clamp(kpY * scaleToOrigY, 0, safeOrigHeight);
        keypoints.push({
          x: clamp01(origKpX / safeOrigWidth),
          y: clamp01(origKpY / safeOrigHeight),
          score: clamp01(kpScore),
        });
      } else {
        keypoints.push(emptyKeypoint());
      }
    }

    candidates.push({
      box: { x1, y1, x2, y2 },
      score: clamp01(rawConf),
      keypoints,
    });
  }

  candidates.sort((lhs, rhs) => rhs.score - lhs.score);

  const kept: PoseDetection[] = [];
  for (const cand of candidates) {
    let suppressed = false;
    for (const existing of kept) {
      if (computeBoxIoU(cand.box, existing.box) > iouThreshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      kept.push(cand);
    }
  }

  return kept;
}

/**
 * Computes local high-frequency edge & micro-contrast sharpness (`0..100`)
 * inside `box` (used to verify tack-sharp focus on the cage/visor eye plane).
 */
export function computeLocalEyeSharpness(
  rgba: Uint8ClampedArray,
  imageWidth: number,
  imageHeight: number,
  box: BoundingBoxNormalized,
): number {
  const w = Math.floor(imageWidth);
  const h = Math.floor(imageHeight);
  if (w < 4 || h < 4 || rgba.length < w * h * 4) {
    return 50;
  }

  const x0 = clamp(Math.floor(box.x1 * w), 0, w - 1);
  const y0 = clamp(Math.floor(box.y1 * h), 0, h - 1);
  const x1 = clamp(Math.ceil(box.x2 * w), 0, w - 1);
  const y1 = clamp(Math.ceil(box.y2 * h), 0, h - 1);

  if (x1 - x0 < 2 || y1 - y0 < 2) {
    return 50;
  }

  const lumAt = (x: number, y: number): number => {
    const idx = (y * w + x) * 4;
    return 0.299 * rgba[idx] + 0.587 * rgba[idx + 1] + 0.114 * rgba[idx + 2];
  };

  let sumLapSq = 0;
  let sumGradSq = 0;
  let sumLum = 0;
  let sumLumSq = 0;
  let samples = 0;

  const stepX = Math.max(1, Math.floor((x1 - x0) / 96));
  const stepY = Math.max(1, Math.floor((y1 - y0) / 96));

  for (let y = y0 + 1; y < y1; y += stepY) {
    for (let x = x0 + 1; x < x1; x += stepX) {
      const c = lumAt(x, y);
      const l = lumAt(x - 1, y);
      const r = lumAt(x + 1, y);
      const u = lumAt(x, y - 1);
      const d = lumAt(x, y + 1);

      const gx = 0.5 * (r - l);
      const gy = 0.5 * (d - u);
      const lap = 4 * c - l - r - u - d;

      sumGradSq += gx * gx + gy * gy;
      sumLapSq += lap * lap;
      sumLum += c;
      sumLumSq += c * c;
      samples++;
    }
  }

  if (samples === 0) {
    return 50;
  }

  const rmsGrad = Math.sqrt(sumGradSq / samples);
  const rmsLap = Math.sqrt(sumLapSq / samples);
  const meanLum = sumLum / samples;
  const stdLum = Math.sqrt(Math.max(0, sumLumSq / samples - meanLum * meanLum));

  // Combine high-frequency Laplacian micro-focus, Sobel/central gradient, and local contrast
  const rawSignal = 0.52 * rmsLap + 0.36 * rmsGrad + 0.12 * Math.min(stdLum, 60);
  return roundScore((rawSignal / 42) * 100, 0, 100);
}

function selectPrimarySubject(detections: PoseDetection[]): PoseDetection {
  let best = detections[0];
  let bestSaliency = -1;

  for (const det of detections) {
    const boxW = Math.max(1e-4, det.box.x2 - det.box.x1);
    const boxH = Math.max(1e-4, det.box.y2 - det.box.y1);
    const area = boxW * boxH;

    const cx = 0.5 * (det.box.x1 + det.box.x2);
    const cy = 0.5 * (det.box.y1 + det.box.y2);
    const centerDist = Math.hypot(cx - 0.5, (cy - 0.5) * 0.85);
    const centrality = Math.max(0.35, 1.0 - 0.72 * centerDist);

    const confWeight = 0.45 + 0.55 * clamp01(det.score);

    // Mild preference for detections with articulated upper-body keypoints
    let visibleTorsoPts = 0;
    for (const idx of [
      KP_NOSE,
      KP_LEFT_EYE,
      KP_RIGHT_EYE,
      KP_LEFT_SHOULDER,
      KP_RIGHT_SHOULDER,
      KP_LEFT_HIP,
      KP_RIGHT_HIP,
    ]) {
      if ((det.keypoints[idx]?.score ?? 0) >= 0.3) {
        visibleTorsoPts++;
      }
    }
    const kpWeight = 0.88 + 0.03 * visibleTorsoPts;

    const saliency = Math.pow(area, 0.65) * centrality * confWeight * kpWeight;
    if (saliency > bestSaliency) {
      bestSaliency = saliency;
      best = det;
    }
  }

  return best;
}

function computeEyeFocusBox(
  box: BoundingBoxNormalized,
  keypoints: Keypoint2D[],
): BoundingBoxNormalized | null {
  const headIndices = [
    KP_NOSE,
    KP_LEFT_EYE,
    KP_RIGHT_EYE,
    KP_LEFT_EAR,
    KP_RIGHT_EAR,
  ];
  const coreFace = [KP_NOSE, KP_LEFT_EYE, KP_RIGHT_EYE]
    .map((idx) => getKeypoint(keypoints, idx))
    .filter((kp) => kp.score >= 0.25);

  const visibleHead = headIndices
    .map((idx) => getKeypoint(keypoints, idx))
    .filter((kp) => kp.score >= 0.18);

  const pts = coreFace.length >= 2 ? coreFace : visibleHead;
  if (pts.length === 0) {
    return null;
  }

  const boxW = Math.max(0.02, box.x2 - box.x1);
  const boxH = Math.max(0.02, box.y2 - box.y1);

  const lShoulder = getKeypoint(keypoints, KP_LEFT_SHOULDER);
  const rShoulder = getKeypoint(keypoints, KP_RIGHT_SHOULDER);
  const shoulderSpan =
    lShoulder.score >= 0.25 && rShoulder.score >= 0.25
      ? Math.hypot(lShoulder.x - rShoulder.x, lShoulder.y - rShoulder.y)
      : boxW * 0.45;

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }

  const spanX = Math.max(0.01, maxX - minX);
  const spanY = Math.max(0.01, maxY - minY);
  const refPad = clamp(
    Math.max(spanX * 0.85, shoulderSpan * 0.24, boxW * 0.12),
    0.02,
    0.22,
  );
  const refPadY = clamp(
    Math.max(spanY * 1.1, refPad * 0.8, boxH * 0.06),
    0.02,
    0.2,
  );

  const x1 = clamp01(minX - refPad);
  const y1 = clamp01(minY - refPadY);
  const x2 = clamp01(maxX + refPad);
  const y2 = clamp01(maxY + refPadY);

  if (x2 - x1 < 1e-3 || y2 - y1 < 1e-3) {
    return null;
  }

  return { x1, y1, x2, y2 };
}

function computeJerseyCropBox(
  box: BoundingBoxNormalized,
  keypoints: Keypoint2D[],
): BoundingBoxNormalized {
  const boxW = Math.max(0.02, box.x2 - box.x1);
  const boxH = Math.max(0.02, box.y2 - box.y1);

  const upperIndices = [
    KP_NOSE,
    KP_LEFT_EYE,
    KP_RIGHT_EYE,
    KP_LEFT_EAR,
    KP_RIGHT_EAR,
    KP_LEFT_SHOULDER,
    KP_RIGHT_SHOULDER,
    KP_LEFT_ELBOW,
    KP_RIGHT_ELBOW,
    KP_LEFT_HIP,
    KP_RIGHT_HIP,
  ];

  const visible = upperIndices
    .map((idx) => getKeypoint(keypoints, idx))
    .filter((kp) => kp.score >= 0.25);

  if (visible.length < 2) {
    const padX = boxW * 0.12;
    const padTop = boxH * 0.05;
    return {
      x1: clamp01(box.x1 - padX),
      y1: clamp01(box.y1 - padTop),
      x2: clamp01(box.x2 + padX),
      y2: clamp01(box.y1 + boxH * 0.74),
    };
  }

  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of visible) {
    minX = Math.min(minX, p.x);
    maxX = Math.max(maxX, p.x);
    minY = Math.min(minY, p.y);
    maxY = Math.max(maxY, p.y);
  }

  const lHip = getKeypoint(keypoints, KP_LEFT_HIP);
  const rHip = getKeypoint(keypoints, KP_RIGHT_HIP);
  const hipsVisible = lHip.score >= 0.25 || rHip.score >= 0.25;
  if (!hipsVisible) {
    maxY = Math.max(maxY, box.y1 + boxH * 0.68);
  }

  const spanX = Math.max(boxW * 0.45, maxX - minX);
  const spanY = Math.max(boxH * 0.35, maxY - minY);
  // Generous horizontal pad preserves sleeve and shoulder numbers
  const padX = Math.max(spanX * 0.28, boxW * 0.14);
  // Extra headroom above helmet crown ensures front helmet number decals are captured
  const padTop = Math.max(spanY * 0.24, boxH * 0.1);
  const padBottom = Math.max(spanY * 0.14, boxH * 0.06);

  const x1 = clamp01(Math.min(box.x1 - boxW * 0.04, minX - padX * 0.5));
  const x2 = clamp01(Math.max(box.x2 + boxW * 0.04, maxX + padX * 0.5));
  const y1 = clamp01(Math.min(box.y1 - boxH * 0.06, minY - padTop));
  const y2 = clamp01(maxY + padBottom);

  if (x2 - x1 < 0.02 || y2 - y1 < 0.02) {
    return {
      x1: clamp01(box.x1),
      y1: clamp01(box.y1),
      x2: clamp01(box.x2),
      y2: clamp01(box.y2),
    };
  }

  return { x1, y1, x2, y2 };
}

function evaluateFaceAndEyes(
  keypoints: Keypoint2D[],
  eyeFocusBox: BoundingBoxNormalized | null,
  imageWidth: number,
  imageHeight: number,
  rgbaOptional?: Uint8ClampedArray,
): {
  faceEyeScore: number;
  eyesVisible: boolean;
  faceOrientation: Layer2PoseAnalysis["faceOrientation"];
} {
  const nose = getKeypoint(keypoints, KP_NOSE);
  const leftEye = getKeypoint(keypoints, KP_LEFT_EYE);
  const rightEye = getKeypoint(keypoints, KP_RIGHT_EYE);
  const leftEar = getKeypoint(keypoints, KP_LEFT_EAR);
  const rightEar = getKeypoint(keypoints, KP_RIGHT_EAR);
  const leftShoulder = getKeypoint(keypoints, KP_LEFT_SHOULDER);
  const rightShoulder = getKeypoint(keypoints, KP_RIGHT_SHOULDER);

  const eyeSpanX = Math.abs(leftEye.x - rightEye.x);
  const bothEyesStrong =
    leftEye.score >= 0.55 && rightEye.score >= 0.55 && eyeSpanX >= 0.004;
  const maxEyeScore = Math.max(leftEye.score, rightEye.score);
  const minEyeScore = Math.min(leftEye.score, rightEye.score);
  const maxEarScore = Math.max(leftEar.score, rightEar.score);
  const maxShoulderScore = Math.max(leftShoulder.score, rightShoulder.score);

  const eyeMidX = 0.5 * (leftEye.x + rightEye.x);
  const noseOffsetRatio =
    eyeSpanX > 1e-4 ? Math.abs(nose.x - eyeMidX) / (0.5 * eyeSpanX) : 2.0;
  // On 14UAA/18UC skaters wearing black wire helmet cages, center cage bars can attenuate
  // nose confidence even when both eyes are clearly detected symmetrically.
  const noseBelowEyes = nose.y >= Math.min(leftEye.y, rightEye.y) - 0.015;
  const noseSymmetric =
    nose.score >= 0.3
      ? noseOffsetRatio <= 0.85 && eyeSpanX >= 0.004 && noseBelowEyes
      : leftEye.score >= 0.65 &&
        rightEye.score >= 0.65 &&
        eyeSpanX >= 0.005 &&
        Math.abs(leftEar.score - rightEar.score) <= 0.35;

  let faceOrientation: Layer2PoseAnalysis["faceOrientation"];
  let eyesVisible: boolean;
  let score: number;

  if (bothEyesStrong && noseSymmetric) {
    faceOrientation = "frontal";
    eyesVisible = true;
    const confNorm = clamp01((0.5 * (leftEye.score + rightEye.score) - 0.55) / 0.45);
    const symNorm = nose.score >= 0.3 ? clamp01(1 - noseOffsetRatio / 0.85) : 0.65;
    const eyeTiltNorm =
      eyeSpanX > 1e-4
        ? clamp01(1 - Math.abs(leftEye.y - rightEye.y) / (eyeSpanX * 1.25))
        : 0.7;
    score = 80 + 10.5 * confNorm + 4.0 * symNorm + 1.5 * eyeTiltNorm;
  } else if (
    (maxEyeScore >= 0.62 &&
      nose.score >= 0.42 &&
      maxEyeScore >= maxEarScore - 0.12) ||
    (bothEyesStrong && nose.score >= 0.3)
  ) {
    faceOrientation = "three_quarter";
    eyesVisible = true;
    const primaryEyeNorm = clamp01((maxEyeScore - 0.55) / 0.45);
    const noseNorm = clamp01((nose.score - 0.3) / 0.7);
    const secondaryEyeNorm = clamp01(minEyeScore / 0.55);
    score = 55 + 15 * primaryEyeNorm + 7 * noseNorm + 5 * secondaryEyeNorm;
    score = clamp(score, 55, 82);
  } else if (
    leftEye.score < 0.28 &&
    rightEye.score < 0.28 &&
    nose.score < 0.28 &&
    (maxShoulderScore >= 0.22 || maxEarScore >= 0.22)
  ) {
    faceOrientation = "away";
    eyesVisible = false;
    score = clamp(maxEyeScore * 40 + nose.score * 25, 0, 18);
  } else if (
    maxEyeScore < 0.62 &&
    (maxEarScore >= 0.22 || nose.score >= 0.2)
  ) {
    faceOrientation = "profile";
    eyesVisible = false;
    const earNorm = clamp01((maxEarScore - 0.2) / 0.8);
    const noseNorm = clamp01((nose.score - 0.15) / 0.65);
    const eyeHintNorm = clamp01(maxEyeScore / 0.5);
    score = clamp(25 + 11 * earNorm + 9 * noseNorm + 5 * eyeHintNorm, 25, 50);
  } else {
    faceOrientation = "unknown";
    eyesVisible = false;
    score = clamp(10 + maxEyeScore * 30 + nose.score * 20, 0, 24);
  }

  // Optional pixel-level eye-plane sharpness boost/penalty
  if (
    rgbaOptional &&
    eyeFocusBox &&
    (eyesVisible || nose.score >= 0.3)
  ) {
    const localSharpness = computeLocalEyeSharpness(
      rgbaOptional,
      imageWidth,
      imageHeight,
      eyeFocusBox,
    );
    if (localSharpness >= 55) {
      // Boost tack-sharp cage/visor eye plane
      const boost = ((localSharpness - 55) / 45) * 12;
      score = clamp(score + boost, 0, 100);
    } else if (localSharpness < 38) {
      // Penalize back-focused or motion-blurred faces
      const penalty = ((38 - localSharpness) / 38) * 28;
      score = clamp(score - penalty, 0, 100);
      if (localSharpness < 26) {
        eyesVisible = false;
      }
    }
  }

  return {
    faceEyeScore: roundScore(score, 0, 100),
    eyesVisible,
    faceOrientation,
  };
}

function jointAngleDegrees(
  a: { x: number; y: number },
  vertex: { x: number; y: number },
  c: { x: number; y: number },
): number {
  const v1x = a.x - vertex.x;
  const v1y = a.y - vertex.y;
  const v2x = c.x - vertex.x;
  const v2y = c.y - vertex.y;
  const mag1 = Math.hypot(v1x, v1y);
  const mag2 = Math.hypot(v2x, v2y);
  if (mag1 < 1e-6 || mag2 < 1e-6) {
    return 180;
  }
  const cosTheta = clamp((v1x * v2x + v1y * v2y) / (mag1 * mag2), -1, 1);
  return (Math.acos(cosTheta) * 180) / Math.PI;
}

function evaluateMovementKinematics(
  box: BoundingBoxNormalized,
  keypoints: Keypoint2D[],
  imageWidth: number,
  imageHeight: number,
): number {
  const safeW = imageWidth > 0 ? imageWidth : 1000;
  const safeH = imageHeight > 0 ? imageHeight : 1000;

  const toPx = (kp: Keypoint2D) => ({
    x: kp.x * safeW,
    y: kp.y * safeH,
    score: kp.score,
  });

  const lShoulder = toPx(getKeypoint(keypoints, KP_LEFT_SHOULDER));
  const rShoulder = toPx(getKeypoint(keypoints, KP_RIGHT_SHOULDER));
  const lElbow = toPx(getKeypoint(keypoints, KP_LEFT_ELBOW));
  const rElbow = toPx(getKeypoint(keypoints, KP_RIGHT_ELBOW));
  const lWrist = toPx(getKeypoint(keypoints, KP_LEFT_WRIST));
  const rWrist = toPx(getKeypoint(keypoints, KP_RIGHT_WRIST));
  const lHip = toPx(getKeypoint(keypoints, KP_LEFT_HIP));
  const rHip = toPx(getKeypoint(keypoints, KP_RIGHT_HIP));
  const lKnee = toPx(getKeypoint(keypoints, KP_LEFT_KNEE));
  const rKnee = toPx(getKeypoint(keypoints, KP_RIGHT_KNEE));
  const lAnkle = toPx(getKeypoint(keypoints, KP_LEFT_ANKLE));
  const rAnkle = toPx(getKeypoint(keypoints, KP_RIGHT_ANKLE));

  const boxWidthPx = Math.max(1, (box.x2 - box.x1) * safeW);
  const boxHeightPx = Math.max(1, (box.y2 - box.y1) * safeH);

  const bothShoulders = lShoulder.score >= 0.25 && rShoulder.score >= 0.25;
  const bothHips = lHip.score >= 0.25 && rHip.score >= 0.25;
  const bothKnees = lKnee.score >= 0.25 && rKnee.score >= 0.25;
  const bothAnkles = lAnkle.score >= 0.25 && rAnkle.score >= 0.25;
  const shoulderSpan = bothShoulders
    ? Math.hypot(lShoulder.x - rShoulder.x, lShoulder.y - rShoulder.y)
    : boxWidthPx * 0.42;
  const hipSpan = bothHips
    ? Math.hypot(lHip.x - rHip.x, lHip.y - rHip.y)
    : Math.max(shoulderSpan * 0.78, boxWidthPx * 0.3);
  const refPelvisWidth = Math.max(hipSpan, shoulderSpan * 0.65, boxWidthPx * 0.18);

  // 1. Skating crouch / knee flexion (0..35 pts)
  const kneeAngles: number[] = [];
  if (lHip.score >= 0.25 && lKnee.score >= 0.25 && lAnkle.score >= 0.25) {
    kneeAngles.push(jointAngleDegrees(lHip, lKnee, lAnkle));
  }
  if (rHip.score >= 0.25 && rKnee.score >= 0.25 && rAnkle.score >= 0.25) {
    kneeAngles.push(jointAngleDegrees(rHip, rKnee, rAnkle));
  }

  let kneeScore = 0;
  if (kneeAngles.length > 0) {
    const minKnee = Math.min(...kneeAngles);
    if (minKnee < 155) {
      kneeScore = 12 + 20 * clamp01((155 - minKnee) / 55);
    } else if (minKnee < 168) {
      kneeScore = 10 * clamp01((168 - minKnee) / 13);
    }
    if (kneeAngles.length === 2) {
      const strideDiff = Math.abs(kneeAngles[0] - kneeAngles[1]);
      kneeScore += 5 * clamp01(strideDiff / 22);
    }
  }
  // Frontal skating crouch toward the lens foreshortens thigh+shin vertical span
  if (bothHips && bothAnkles && shoulderSpan > 1e-3) {
    const hipMidY = 0.5 * (lHip.y + rHip.y);
    const minAnkleY = Math.min(lAnkle.y, rAnkle.y);
    const legSpanRatio = Math.max(0, minAnkleY - hipMidY) / shoulderSpan;
    if (legSpanRatio > 0.45 && legSpanRatio < 1.55) {
      const frontalCrouch = 18 * clamp01((1.55 - legSpanRatio) / 0.65);
      kneeScore = Math.max(kneeScore, frontalCrouch);
    }
  }
  kneeScore = clamp(kneeScore, 0, 35);

  // 2. Stride spread & skate recovery lift (0..25 pts)
  let strideScore = 0;
  if (bothAnkles) {
    const ankleDist = Math.hypot(lAnkle.x - rAnkle.x, lAnkle.y - rAnkle.y);
    const spreadRatio = ankleDist / Math.max(1e-3, refPelvisWidth);
    const verticalLiftRatio =
      Math.abs(lAnkle.y - rAnkle.y) / Math.max(1e-3, boxHeightPx * 0.35);
    strideScore =
      20 * clamp01((spreadRatio - 1.15) / 1.65) +
      5 * clamp01((verticalLiftRatio - 0.12) / 0.45);
  } else if (bothKnees) {
    const kneeDist = Math.hypot(lKnee.x - rKnee.x, lKnee.y - rKnee.y);
    const spreadRatio = kneeDist / Math.max(1e-3, refPelvisWidth);
    strideScore = 16 * clamp01((spreadRatio - 1.1) / 1.35);
  }
  strideScore = clamp(strideScore, 0, 25);

  // 3. Dynamic forward/lateral torso lean (0..22 pts)
  let torsoLeanScore = 0;
  let torsoAnchor: { sx: number; sy: number; hx: number; hy: number } | null = null;
  if (bothShoulders && bothHips) {
    torsoAnchor = {
      sx: 0.5 * (lShoulder.x + rShoulder.x),
      sy: 0.5 * (lShoulder.y + rShoulder.y),
      hx: 0.5 * (lHip.x + rHip.x),
      hy: 0.5 * (lHip.y + rHip.y),
    };
  } else if (lShoulder.score >= 0.25 && lHip.score >= 0.25) {
    torsoAnchor = { sx: lShoulder.x, sy: lShoulder.y, hx: lHip.x, hy: lHip.y };
  } else if (rShoulder.score >= 0.25 && rHip.score >= 0.25) {
    torsoAnchor = { sx: rShoulder.x, sy: rShoulder.y, hx: rHip.x, hy: rHip.y };
  }

  let torsoLen = boxHeightPx * 0.35;
  if (torsoAnchor) {
    const dx = torsoAnchor.sx - torsoAnchor.hx;
    const dy = torsoAnchor.hy - torsoAnchor.sy;
    torsoLen = Math.max(1, Math.hypot(dx, dy));
    const leanDeg = (Math.atan2(Math.abs(dx), Math.max(1e-3, dy)) * 180) / Math.PI;

    if (leanDeg > 10) {
      torsoLeanScore = 7 + 15 * clamp01((leanDeg - 10) / 26);
    } else {
      torsoLeanScore = 4 * clamp01(leanDeg / 10);
    }

    // Forward crouch toward lens foreshortens vertical torso relative to shoulder width
    if (bothShoulders && shoulderSpan > 1e-3) {
      const foreshortening = Math.max(0, dy) / shoulderSpan;
      if (foreshortening < 1.3) {
        torsoLeanScore = Math.max(
          torsoLeanScore,
          8 + 10 * clamp01((1.3 - foreshortening) / 0.55),
        );
      }
    }
  } else if (bothShoulders && shoulderSpan > 1e-3) {
    // Upper-body portrait fallback: dynamic shoulder tilt
    const shoulderTiltDeg =
      (Math.atan2(
        Math.abs(lShoulder.y - rShoulder.y),
        Math.max(1e-3, Math.abs(lShoulder.x - rShoulder.x)),
      ) *
        180) /
      Math.PI;
    torsoLeanScore = 14 * clamp01((shoulderTiltDeg - 4) / 20);
  }
  torsoLeanScore = clamp(torsoLeanScore, 0, 22);

  // 4. Active shooting / stickhandling / celebration arm extension (0..22 pts)
  const evalArm = (
    shoulder: { x: number; y: number; score: number },
    elbow: { x: number; y: number; score: number },
    wrist: { x: number; y: number; score: number },
  ): number => {
    if (shoulder.score < 0.25 || wrist.score < 0.25) {
      return 0;
    }
    const lateralReach = Math.abs(wrist.x - shoulder.x) / Math.max(1, refPelvisWidth);
    const wristRaised = (shoulder.y + 0.72 * torsoLen - wrist.y) / Math.max(1, torsoLen);
    let sub = 0;
    // Lateral reach away from body (stickhandling, passing, follow-through)
    sub += 11 * clamp01((lateralReach - 0.42) / 1.15);
    // Raised hands (stick grip, shot release, or goal celebration)
    sub += 8 * clamp01(wristRaised / 0.85);
    if (elbow.score >= 0.25) {
      const elbowAngle = jointAngleDegrees(shoulder, elbow, wrist);
      if (elbowAngle >= 55 && elbowAngle <= 148) {
        sub += 4 * clamp01(1 - Math.abs(elbowAngle - 102) / 50);
      }
    }
    return clamp(sub, 0, 18);
  };

  const leftArmScore = evalArm(lShoulder, lElbow, lWrist);
  const rightArmScore = evalArm(rShoulder, rElbow, rWrist);
  const armScore = clamp(
    Math.max(leftArmScore, rightArmScore) +
      0.35 * Math.min(leftArmScore, rightArmScore),
    0,
    22,
  );

  const lowerBodyVisible =
    kneeAngles.length > 0 || bothAnkles || bothKnees || bothHips;
  if (!lowerBodyVisible) {
    // Tight upper-body crop: scale upper-body cues cleanly without penalizing missing legs to 0
    const upperDynamic = 18 + (torsoLeanScore + armScore) * 1.1;
    return roundScore(upperDynamic, 0, 72);
  }

  const total = kneeScore + strideScore + torsoLeanScore + armScore;
  return roundScore(total, 0, 100);
}

function evaluateFraming(
  box: BoundingBoxNormalized,
  keypoints: Keypoint2D[],
  faceOrientation: Layer2PoseAnalysis["faceOrientation"],
): { framingType: FramingType; framingScore: number } {
  const boxW = Math.max(0, box.x2 - box.x1);
  const boxH = Math.max(0, box.y2 - box.y1);
  const boxArea = boxW * boxH;

  const nose = getKeypoint(keypoints, KP_NOSE);
  const lEye = getKeypoint(keypoints, KP_LEFT_EYE);
  const rEye = getKeypoint(keypoints, KP_RIGHT_EYE);
  const lEar = getKeypoint(keypoints, KP_LEFT_EAR);
  const rEar = getKeypoint(keypoints, KP_RIGHT_EAR);
  const lShoulder = getKeypoint(keypoints, KP_LEFT_SHOULDER);
  const rShoulder = getKeypoint(keypoints, KP_RIGHT_SHOULDER);
  const lHip = getKeypoint(keypoints, KP_LEFT_HIP);
  const rHip = getKeypoint(keypoints, KP_RIGHT_HIP);
  const lKnee = getKeypoint(keypoints, KP_LEFT_KNEE);
  const rKnee = getKeypoint(keypoints, KP_RIGHT_KNEE);
  const lAnkle = getKeypoint(keypoints, KP_LEFT_ANKLE);
  const rAnkle = getKeypoint(keypoints, KP_RIGHT_ANKLE);

  const headPts = [nose, lEye, rEye, lEar, rEar].filter((kp) => kp.score >= 0.25);
  const shoulderPts = [lShoulder, rShoulder].filter((kp) => kp.score >= 0.3);
  const kneePts = [lKnee, rKnee].filter((kp) => kp.score >= 0.35);
  const anklePts = [lAnkle, rAnkle].filter((kp) => kp.score >= 0.35);
  const unclippedAnkles = anklePts.filter((kp) => kp.y < 0.985);

  const headSpanX =
    headPts.length >= 2
      ? Math.max(...headPts.map((p) => p.x)) - Math.min(...headPts.map((p) => p.x))
      : 0;

  // 1. Distant wide shot (tiny subject)
  if (boxH < 0.18 && headSpanX < 0.08) {
    const score = 15 + 20 * clamp01(boxH / 0.18);
    return {
      framingType: "distant_wide",
      framingScore: roundScore(score, 15, 35),
    };
  }

  // 2. Check awkward top head chop OR bottom below-knee shin/ankle chop
  const minHeadY =
    headPts.length > 0 ? Math.min(...headPts.map((p) => p.y)) : null;
  const minShoulderY =
    shoulderPts.length > 0 ? Math.min(...shoulderPts.map((p) => p.y)) : null;

  const headChoppedAtTop =
    (minHeadY !== null && minHeadY <= 0.015 && box.y1 <= 0.008) ||
    (headPts.length === 0 &&
      minShoulderY !== null &&
      minShoulderY <= 0.14 &&
      box.y1 <= 0.012);

  const maxKneeY =
    kneePts.length > 0 ? Math.max(...kneePts.map((p) => p.y)) : null;
  const anklesClippedAtBottom =
    anklePts.length > 0 && unclippedAnkles.length === 0;
  const legsChoppedBelowKnees =
    maxKneeY !== null &&
    maxKneeY >= 0.74 &&
    unclippedAnkles.length === 0 &&
    (anklesClippedAtBottom || box.y2 >= 0.975);

  if (headChoppedAtTop || legsChoppedBelowKnees) {
    const centerPenalty = Math.abs(0.5 * (box.x1 + box.x2) - 0.5) * 14;
    const base = headChoppedAtTop && legsChoppedBelowKnees ? 22 : 34;
    return {
      framingType: "awkward_crop",
      framingScore: roundScore(base - centerPenalty, 20, 42),
    };
  }

  const cx = 0.5 * (box.x1 + box.x2);
  const horizontalBalance = clamp01(1 - Math.abs(cx - 0.5) / 0.42);

  // 3. Whole-body framing: head/shoulders + unclipped ankle (or kneeling goalie butterfly stance on ice) + box height 0.34..0.92
  const hasUpperAnchor = headPts.length > 0 || shoulderPts.length > 0;
  const bothKneesVisible = lKnee.score >= 0.35 && rKnee.score >= 0.35;
  const kneeSpanX = bothKneesVisible ? Math.abs(lKnee.x - rKnee.x) : 0;
  const isGoalieButterflyWholeBody =
    bothKneesVisible &&
    unclippedAnkles.length === 0 &&
    box.y2 <= 0.965 &&
    boxW / Math.max(0.01, boxH) >= 0.68 &&
    kneeSpanX >= 0.16 &&
    maxKneeY !== null &&
    maxKneeY >= box.y1 + boxH * 0.72;

  if (
    hasUpperAnchor &&
    (unclippedAnkles.length >= 1 || isGoalieButterflyWholeBody) &&
    boxH >= 0.34 &&
    boxH <= 0.92
  ) {
    // Sweet spot around 0.52..0.82 frame height with comfortable headroom/footroom
    const sizeOptimality = clamp01(1 - Math.abs(boxH - 0.68) / 0.38);
    const marginCleanliness =
      box.y1 >= 0.025 && box.y2 <= 0.965 ? 1.0 : 0.55;
    const bothAnklesBonus =
      unclippedAnkles.length >= 2 || isGoalieButterflyWholeBody ? 2.5 : 0;
    const score =
      80 +
      10 * sizeOptimality +
      5.5 * horizontalBalance +
      2.0 * marginCleanliness +
      bothAnklesBonus;
    return {
      framingType: "whole_body",
      framingScore: roundScore(score, 80, 100),
    };
  }

  // 4. Cinematographic portrait close-up: tight upper-body / head-and-shoulders + frontal/three_quarter
  const shoulderSpan =
    lShoulder.score >= 0.3 && rShoulder.score >= 0.3
      ? Math.hypot(lShoulder.x - rShoulder.x, lShoulder.y - rShoulder.y)
      : 0;
  const hipPts = [lHip, rHip].filter((kp) => kp.score >= 0.35);
  const hipsOffOrLow =
    hipPts.length === 0 ||
    Math.min(...hipPts.map((p) => p.y)) >= 0.74;

  const fillsPortraitFrame =
    shoulderSpan >= 0.2 ||
    headSpanX >= 0.055 ||
    (boxArea >= 0.2 && boxH >= 0.42);

  if (
    anklePts.length === 0 &&
    kneePts.length === 0 &&
    hipsOffOrLow &&
    fillsPortraitFrame &&
    (faceOrientation === "frontal" || faceOrientation === "three_quarter")
  ) {
    const fillStrength = clamp01(
      Math.max(
        (shoulderSpan - 0.18) / 0.28,
        (headSpanX - 0.045) / 0.1,
        (boxArea - 0.18) / 0.36,
      ),
    );
    const frontalBonus = faceOrientation === "frontal" ? 4.0 : 1.5;
    const eyeLineScore =
      minHeadY !== null && minHeadY >= 0.06 && minHeadY <= 0.45 ? 3.0 : 1.0;
    const score =
      82 + 8.5 * fillStrength + 3.5 * horizontalBalance + frontalBonus + eyeLineScore;
    return {
      framingType: "portrait_closeup",
      framingScore: roundScore(score, 82, 100),
    };
  }

  // 5. Clean three-quarter / waist-up / knee-up action shot
  const heightNorm = clamp01((boxH - 0.22) / 0.55);
  const faceBonus =
    faceOrientation === "frontal"
      ? 4
      : faceOrientation === "three_quarter"
        ? 2.5
        : 0;
  const threeQuarterScore =
    62 + 9.5 * heightNorm + 4.5 * horizontalBalance + faceBonus;

  return {
    framingType: "three_quarter",
    framingScore: roundScore(threeQuarterScore, 62, 80),
  };
}

const POSE_SKELETON_EDGES: ReadonlyArray<readonly [number, number]> = [
  [KP_NOSE, KP_LEFT_EYE],
  [KP_NOSE, KP_RIGHT_EYE],
  [KP_LEFT_EYE, KP_LEFT_EAR],
  [KP_RIGHT_EYE, KP_RIGHT_EAR],
  [KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER],
  [KP_LEFT_HIP, KP_RIGHT_HIP],
  [KP_LEFT_SHOULDER, KP_LEFT_HIP],
  [KP_RIGHT_SHOULDER, KP_RIGHT_HIP],
  [KP_LEFT_SHOULDER, KP_LEFT_ELBOW],
  [KP_LEFT_ELBOW, KP_LEFT_WRIST],
  [KP_RIGHT_SHOULDER, KP_RIGHT_ELBOW],
  [KP_RIGHT_ELBOW, KP_RIGHT_WRIST],
  [KP_LEFT_HIP, KP_LEFT_KNEE],
  [KP_LEFT_KNEE, KP_LEFT_ANKLE],
  [KP_RIGHT_HIP, KP_RIGHT_KNEE],
  [KP_RIGHT_KNEE, KP_RIGHT_ANKLE],
];

function pointToSegmentDistPx(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const vx = bx - ax;
  const vy = by - ay;
  const lenSq = vx * vx + vy * vy;
  if (lenSq <= 1e-6) {
    return Math.hypot(px - ax, py - ay);
  }
  const t = clamp(((px - ax) * vx + (py - ay) * vy) / lenSq, 0, 1);
  return Math.hypot(px - (ax + t * vx), py - (ay + t * vy));
}

function percentileSorted(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = clamp((sorted.length - 1) * p, 0, sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo]!;
  const frac = idx - lo;
  return sorted[lo]! * (1 - frac) + sorted[hi]! * frac;
}

interface RegionSharpnessMeasurement {
  lapRms: number;
  tenRms: number;
  rawSharp: number;
  isIceLike: boolean;
  gradCount: number;
}

function measureRectSharpness(
  rgba: Uint8ClampedArray,
  luma: Float32Array,
  width: number,
  height: number,
  x0: number,
  y0: number,
  x1: number,
  y1: number,
): RegionSharpnessMeasurement {
  let sumL = 0;
  let sumL2 = 0;
  let sumChroma = 0;
  let sumSat = 0;
  let darkCount = 0;
  let pixCount = 0;

  for (let y = y0; y < y1; y++) {
    const rowOff = y * width;
    for (let x = x0; x < x1; x++) {
      const i = rowOff + x;
      const p = i * 4;
      const r = rgba[p]!;
      const g = rgba[p + 1]!;
      const b = rgba[p + 2]!;
      const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
      const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
      const chroma = maxC - minC;
      const sat = maxC > 0 ? chroma / maxC : 0;
      const l = luma[i]!;
      sumL += l;
      sumL2 += l * l;
      sumChroma += chroma;
      sumSat += sat;
      if (l < 140) darkCount++;
      pixCount++;
    }
  }

  const safePix = Math.max(1, pixCount);
  const meanL = sumL / safePix;
  const stdL = Math.sqrt(Math.max(0, sumL2 / safePix - meanL * meanL));
  const meanChroma = sumChroma / safePix;
  const meanSat = sumSat / safePix;
  const darkRatio = darkCount / safePix;

  const isIceLike =
    meanL > 168 &&
    meanSat < 0.3 &&
    meanChroma < 64 &&
    stdL < 24 &&
    darkRatio < 0.07;

  const iy0 = Math.max(1, y0);
  const iy1 = Math.min(height - 1, y1);
  const ix0 = Math.max(1, x0);
  const ix1 = Math.min(width - 1, x1);

  let sumGx2 = 0;
  let sumGy2 = 0;
  let sumLap = 0;
  let sumLap2 = 0;
  let gradCount = 0;

  for (let y = iy0; y < iy1; y++) {
    const prevRow = (y - 1) * width;
    const currRow = y * width;
    const nextRow = (y + 1) * width;
    for (let x = ix0; x < ix1; x++) {
      const tl = luma[prevRow + x - 1]!;
      const tc = luma[prevRow + x]!;
      const tr = luma[prevRow + x + 1]!;
      const ml = luma[currRow + x - 1]!;
      const mc = luma[currRow + x]!;
      const mr = luma[currRow + x + 1]!;
      const bl = luma[nextRow + x - 1]!;
      const bc = luma[nextRow + x]!;
      const br = luma[nextRow + x + 1]!;

      const gx = (-tl + tr - 2 * ml + 2 * mr - bl + br) * 0.25;
      const gy = (-tl - 2 * tc - tr + bl + 2 * bc + br) * 0.25;
      const lap = 4 * mc - tc - bc - ml - mr;

      sumGx2 += gx * gx;
      sumGy2 += gy * gy;
      sumLap += lap;
      sumLap2 += lap * lap;
      gradCount++;
    }
  }

  if (gradCount <= 0) {
    return { lapRms: 0, tenRms: 0, rawSharp: 0, isIceLike, gradCount: 0 };
  }

  const tenRms = Math.sqrt((sumGx2 + sumGy2) / gradCount);
  const meanLap = sumLap / gradCount;
  const lapRms = Math.sqrt(Math.max(0, sumLap2 / gradCount - meanLap * meanLap));
  const rawSharp = 0.55 * lapRms + 0.45 * tenRms;

  return { lapRms, tenRms, rawSharp, isIceLike, gradCount };
}

/**
 * Measures sharpness directly on the detected player pose region (using the same
 * Sobel + Laplacian scale as Layer 1 so `minSharpnessGate` applies apples-to-apples)
 * while masking out empty bounding-box corners where sharp rink boards or spectators
 * can leak in. Also computes the player-to-background sharpness ratio.
 */
export function computePoseSubjectSharpness(
  rgba: Uint8ClampedArray,
  imageWidth: number,
  imageHeight: number,
  primaryBox: BoundingBoxNormalized,
  keypoints: Keypoint2D[],
  eyeFocusBox: BoundingBoxNormalized | null,
): {
  subjectSharpnessScore: number | null;
  subjectBackgroundBlurRatio: number | null;
} {
  const w = Math.floor(imageWidth);
  const h = Math.floor(imageHeight);
  if (w < 8 || h < 8 || rgba.length < w * h * 4) {
    return { subjectSharpnessScore: null, subjectBackgroundBlurRatio: null };
  }

  const bx0 = clamp(Math.floor(primaryBox.x1 * w), 0, w - 1);
  const by0 = clamp(Math.floor(primaryBox.y1 * h), 0, h - 1);
  const bx1 = clamp(Math.ceil(primaryBox.x2 * w), 0, w);
  const by1 = clamp(Math.ceil(primaryBox.y2 * h), 0, h);
  const boxW = bx1 - bx0;
  const boxH = by1 - by0;
  if (boxW < 8 || boxH < 8) {
    return { subjectSharpnessScore: null, subjectBackgroundBlurRatio: null };
  }

  const totalPixels = w * h;
  const luma = new Float32Array(totalPixels);
  for (let i = 0; i < totalPixels; i++) {
    const p = i * 4;
    luma[i] = 0.299 * rgba[p]! + 0.587 * rgba[p + 1]! + 0.114 * rgba[p + 2]!;
  }

  // Visible keypoints and skeleton bones in pixel coordinates
  const visiblePts: Array<{ index: number; x: number; y: number; score: number }> = [];
  const ptByIndex = new Map<number, { x: number; y: number; score: number }>();
  for (let i = 0; i < NUM_COCO_KEYPOINTS; i++) {
    const kp = getKeypoint(keypoints, i);
    if (kp.score >= 0.25) {
      const pt = { index: i, x: kp.x * w, y: kp.y * h, score: kp.score };
      visiblePts.push(pt);
      ptByIndex.set(i, pt);
    }
  }

  const bones: Array<{ ax: number; ay: number; bx: number; by: number }> = [];
  for (const [aIdx, bIdx] of POSE_SKELETON_EDGES) {
    const a = ptByIndex.get(aIdx);
    const b = ptByIndex.get(bIdx);
    if (a && b) {
      bones.push({ ax: a.x, ay: a.y, bx: b.x, by: b.y });
    }
  }

  const torsoAnchors = [
    KP_LEFT_SHOULDER,
    KP_RIGHT_SHOULDER,
    KP_LEFT_HIP,
    KP_RIGHT_HIP,
  ]
    .map((idx) => ptByIndex.get(idx))
    .filter((pt): pt is { x: number; y: number; score: number } => pt !== undefined);

  let torsoBoxPx: { x1: number; y1: number; x2: number; y2: number } | null = null;
  if (torsoAnchors.length >= 2) {
    let tx1 = Infinity;
    let ty1 = Infinity;
    let tx2 = -Infinity;
    let ty2 = -Infinity;
    for (const pt of torsoAnchors) {
      tx1 = Math.min(tx1, pt.x);
      ty1 = Math.min(ty1, pt.y);
      tx2 = Math.max(tx2, pt.x);
      ty2 = Math.max(ty2, pt.y);
    }
    const padX = boxW * 0.1;
    const padY = boxH * 0.06;
    torsoBoxPx = {
      x1: tx1 - padX,
      y1: ty1 - padY,
      x2: tx2 + padX,
      y2: ty2 + padY,
    };
  }

  const eyeBoxPx = eyeFocusBox
    ? {
        x1: eyeFocusBox.x1 * w,
        y1: eyeFocusBox.y1 * h,
        x2: eyeFocusBox.x2 * w,
        y2: eyeFocusBox.y2 * h,
      }
    : null;

  const lSh = ptByIndex.get(KP_LEFT_SHOULDER);
  const rSh = ptByIndex.get(KP_RIGHT_SHOULDER);
  const shoulderSpanPx =
    lSh && rSh ? Math.hypot(lSh.x - rSh.x, lSh.y - rSh.y) : 0;
  const bodyRadiusPx = Math.max(
    shoulderSpanPx * 0.42,
    boxW * 0.18,
    Math.min(boxW, boxH) * 0.16,
  );

  const cols = clamp(Math.floor(boxW / 14), 2, 6);
  const rows = clamp(Math.floor(boxH / 14), 2, 6);

  interface PoseSubTile {
    lapRms: number;
    tenRms: number;
    rawSharp: number;
    isIceLike: boolean;
    poseWeight: number;
    inHeadOrTorso: boolean;
  }

  const subTiles: PoseSubTile[] = [];
  for (let ry = 0; ry < rows; ry++) {
    const ty0 = by0 + Math.floor((ry * boxH) / rows);
    const ty1 = by0 + Math.floor(((ry + 1) * boxH) / rows);
    const tcy = 0.5 * (ty0 + ty1);

    for (let cx = 0; cx < cols; cx++) {
      const tx0 = bx0 + Math.floor((cx * boxW) / cols);
      const tx1 = bx0 + Math.floor(((cx + 1) * boxW) / cols);
      const tcx = 0.5 * (tx0 + tx1);

      const m = measureRectSharpness(rgba, luma, w, h, tx0, ty0, tx1, ty1);
      if (m.gradCount <= 0) continue;

      const inTorso =
        torsoBoxPx !== null &&
        tcx >= torsoBoxPx.x1 &&
        tcx <= torsoBoxPx.x2 &&
        tcy >= torsoBoxPx.y1 &&
        tcy <= torsoBoxPx.y2;
      const inHead =
        eyeBoxPx !== null &&
        tcx >= eyeBoxPx.x1 &&
        tcx <= eyeBoxPx.x2 &&
        tcy >= eyeBoxPx.y1 &&
        tcy <= eyeBoxPx.y2;
      const inHeadOrTorso = inTorso || inHead;

      let poseWeight: number;
      if (visiblePts.length >= 3) {
        let minDist = Infinity;
        for (const bone of bones) {
          const d = pointToSegmentDistPx(tcx, tcy, bone.ax, bone.ay, bone.bx, bone.by);
          if (d < minDist) minDist = d;
        }
        for (const pt of visiblePts) {
          const d = Math.hypot(tcx - pt.x, tcy - pt.y);
          if (d < minDist) minDist = d;
        }

        if (inHeadOrTorso) {
          poseWeight = 1.35;
        } else if (minDist <= bodyRadiusPx) {
          poseWeight = 1.0;
        } else if (minDist <= bodyRadiusPx * 1.35) {
          poseWeight = 0.35 * (1 - (minDist - bodyRadiusPx) / (bodyRadiusPx * 0.35));
        } else {
          poseWeight = 0;
        }
      } else {
        const nx = (tcx - bx0) / Math.max(1, boxW);
        const ny = (tcy - by0) / Math.max(1, boxH);
        const radial = Math.hypot((nx - 0.5) / 0.42, (ny - 0.48) / 0.46);
        poseWeight =
          radial <= 1.0 ? 1.0 : Math.max(0, 1.0 - (radial - 1.0) / 0.35);
      }

      subTiles.push({
        lapRms: m.lapRms,
        tenRms: m.tenRms,
        rawSharp: m.rawSharp,
        isIceLike: m.isIceLike,
        poseWeight,
        inHeadOrTorso,
      });
    }
  }

  if (subTiles.length === 0) {
    return { subjectSharpnessScore: null, subjectBackgroundBlurRatio: null };
  }

  const onPose = subTiles.filter((t) => t.poseWeight > 0.25);
  const nonIceOnPose = onPose.filter((t) => !t.isIceLike);
  const pool =
    nonIceOnPose.length >= 2
      ? nonIceOnPose
      : onPose.length >= 2
        ? onPose
        : subTiles.filter((t) => !t.isIceLike).length > 0
          ? subTiles.filter((t) => !t.isIceLike)
          : subTiles;

  const sortedLap = pool.map((t) => t.lapRms).sort((a, b) => a - b);
  const sortedTen = pool.map((t) => t.tenRms).sort((a, b) => a - b);
  const lapP50 = percentileSorted(sortedLap, 0.5);
  const lapP75 = percentileSorted(sortedLap, 0.75);
  const tenP50 = percentileSorted(sortedTen, 0.5);
  const tenP75 = percentileSorted(sortedTen, 0.75);

  // Pure order-statistic blend (median + p75) so 1-3 tiles overlapping sharp rink boards
  // behind a skater's helmet or shoulders cannot skew the score upward.
  const poseLapRaw = 0.5 * lapP50 + 0.5 * lapP75;
  const poseTenRaw = 0.5 * tenP50 + 0.5 * tenP75;
  const poseRawBalanced = 0.55 * poseLapRaw + 0.45 * poseTenRaw;

  // Measure background sharpness outside the player's bounding box on an 8x8 frame grid
  const BG_GRID = 8;
  const padX = Math.max(0.02, (primaryBox.x2 - primaryBox.x1) * 0.05);
  const padY = Math.max(0.02, (primaryBox.y2 - primaryBox.y1) * 0.05);
  const exclX1 = primaryBox.x1 - padX;
  const exclY1 = primaryBox.y1 - padY;
  const exclX2 = primaryBox.x2 + padX;
  const exclY2 = primaryBox.y2 + padY;

  const outsideAll: RegionSharpnessMeasurement[] = [];
  const outsideNonIce: RegionSharpnessMeasurement[] = [];
  for (let gy = 0; gy < BG_GRID; gy++) {
    const y0 = Math.floor((gy * h) / BG_GRID);
    const y1 = Math.floor(((gy + 1) * h) / BG_GRID);
    const ny = (gy + 0.5) / BG_GRID;
    for (let gx = 0; gx < BG_GRID; gx++) {
      const nx = (gx + 0.5) / BG_GRID;
      if (nx >= exclX1 && nx <= exclX2 && ny >= exclY1 && ny <= exclY2) {
        continue;
      }
      const x0 = Math.floor((gx * w) / BG_GRID);
      const x1 = Math.floor(((gx + 1) * w) / BG_GRID);
      const m = measureRectSharpness(rgba, luma, w, h, x0, y0, x1, y1);
      if (m.gradCount <= 0) continue;
      outsideAll.push(m);
      if (!m.isIceLike) {
        outsideNonIce.push(m);
      }
    }
  }

  const bgPool = outsideNonIce.length >= 3 ? outsideNonIce : outsideAll;
  const bgRawMean =
    bgPool.length > 0
      ? bgPool.reduce((acc, m) => acc + m.rawSharp, 0) / bgPool.length
      : null;
  const bgLapMean =
    bgPool.length > 0
      ? bgPool.reduce((acc, m) => acc + m.lapRms, 0) / bgPool.length
      : null;

  // High-frequency edge acutance: defocused jersey edges retain low-frequency Sobel gradient
  // while second-derivative Laplacian collapses, lowering lap/ten below ~0.85.
  const hfRatio = poseLapRaw / Math.max(2.0, poseTenRaw);
  const acutanceFactor = hfRatio >= 0.85 ? 1.0 : clamp(hfRatio / 0.85, 0.45, 1.0);

  // Back-focus damping: when the camera locked onto sharp boards/crowd behind a soft player
  // (background Laplacian notably higher than the player while player is not crisp deep-DOF).
  const bgLapRatio =
    bgLapMean !== null ? poseLapRaw / Math.max(1.5, bgLapMean) : null;
  const backFocusFactor =
    bgLapRatio !== null && bgLapRatio < 0.8 && poseLapRaw < 22
      ? clamp(0.55 + 0.45 * (bgLapRatio / 0.8), 0.55, 1.0)
      : 1.0;

  const baseRaw = 0.7 * poseLapRaw + 0.3 * poseTenRaw;
  const effectivePoseRaw = baseRaw * acutanceFactor * backFocusFactor;

  const subjectSharpnessScore = roundScore(
    mapRawSharpnessToScore(effectivePoseRaw),
    0,
    100,
  );
  const subjectBackgroundBlurRatio =
    bgRawMean !== null
      ? Math.round(clamp(poseRawBalanced / Math.max(1.5, bgRawMean), 0.1, 12.0) * 100) / 100
      : null;

  return {
    subjectSharpnessScore,
    subjectBackgroundBlurRatio,
  };
}

/**
 * Pure geometric, kinematic, and local focus evaluator for Layer 2 pose detections.
 */
export function evaluatePoseAndFraming(
  detections: PoseDetection[],
  imageWidth: number,
  imageHeight: number,
  rgbaOptional?: Uint8ClampedArray,
): Layer2PoseAnalysis {
  const validDetections = detections.filter(
    (d) =>
      d &&
      d.box &&
      d.box.x2 - d.box.x1 > 1e-4 &&
      d.box.y2 - d.box.y1 > 1e-4,
  );

  if (validDetections.length === 0) {
    return {
      playerCount: 0,
      primarySubjectBox: null,
      jerseyCropBox: null,
      eyeFocusBox: null,
      primaryKeypoints: null,
      subjectSharpnessScore: null,
      subjectBackgroundBlurRatio: null,
      faceEyeScore: 0,
      eyesVisible: false,
      faceOrientation: "unknown",
      poseMovementScore: 0,
      framingType: "no_subject",
      framingScore: 0,
    };
  }

  const primary = selectPrimarySubject(validDetections);
  const normalizedKeypoints: Keypoint2D[] = Array.from(
    { length: NUM_COCO_KEYPOINTS },
    (_, i) => getKeypoint(primary.keypoints, i),
  );
  const primaryBox: BoundingBoxNormalized = {
    x1: clamp01(primary.box.x1),
    y1: clamp01(primary.box.y1),
    x2: clamp01(primary.box.x2),
    y2: clamp01(primary.box.y2),
  };

  const eyeFocusBox = computeEyeFocusBox(primaryBox, normalizedKeypoints);
  const jerseyCropBox = computeJerseyCropBox(primaryBox, normalizedKeypoints);

  const { subjectSharpnessScore, subjectBackgroundBlurRatio } = rgbaOptional
    ? computePoseSubjectSharpness(
        rgbaOptional,
        imageWidth,
        imageHeight,
        primaryBox,
        normalizedKeypoints,
        eyeFocusBox,
      )
    : { subjectSharpnessScore: null, subjectBackgroundBlurRatio: null };

  const { faceEyeScore, eyesVisible, faceOrientation } = evaluateFaceAndEyes(
    normalizedKeypoints,
    eyeFocusBox,
    imageWidth,
    imageHeight,
    rgbaOptional,
  );

  const jerseyColor = rgbaOptional
    ? measureJerseyColor(rgbaOptional, imageWidth, imageHeight, normalizedKeypoints)
    : null;

  const poseMovementScore = evaluateMovementKinematics(
    primaryBox,
    normalizedKeypoints,
    imageWidth,
    imageHeight,
  );

  const { framingType, framingScore } = evaluateFraming(
    primaryBox,
    normalizedKeypoints,
    faceOrientation,
  );

  return {
    playerCount: validDetections.length,
    primarySubjectBox: primaryBox,
    jerseyCropBox,
    eyeFocusBox,
    primaryKeypoints: normalizedKeypoints,
    subjectSharpnessScore,
    subjectBackgroundBlurRatio,
    faceEyeScore,
    eyesVisible,
    faceOrientation,
    poseMovementScore,
    framingType,
    framingScore,
    jerseyColor,
  };
}
