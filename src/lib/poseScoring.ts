import type {
  BoundingBoxNormalized,
  CandidatePlayerPose,
  FramingType,
  HockeyPoseArchetype,
  Keypoint2D,
  Layer2PoseAnalysis,
  OffBalanceCue,
  PlayerFocusQuality,
  PoseArchetypeScores,
  PoseDetection,
  SecondaryPlayerBox,
  SubjectSharpnessMetrics,
} from "../types";
import { analyzeGroupInteraction, type GroupCandidateInput } from "./groupInteraction";
import { computeFacingDirectionX } from "./panoramicDetection";
import { measurePlayerExposure } from "./playerExposure";
import { hasRefereeStripes, measureJerseyColor } from "./teamJersey";

const NUM_COCO_KEYPOINTS = 17;
const MAX_CANDIDATE_POSES = 8;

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
 * Post-processes NMS-free end-to-end YOLO26 pose tensors (`[1, 300, 57]` or `[300, 57]`)
 * with row layout `[x1, y1, x2, y2, score, class_id, 17*(kx, ky, kc)]`.
 * Automatically handles both already-normalized `[0..1]` exports (`onnx-community/yolo26*-pose-ONNX`)
 * and input-pixel (`0..scaledWidth/Height`) exports.
 */
export function postProcessYolo26End2EndPoseOutput(
  flatData: Float32Array | number[],
  numDetections: number,
  numChannels: number,
  scaledWidth: number,
  scaledHeight: number,
  origWidth: number,
  origHeight: number,
  confThreshold = 0.25,
): PoseDetection[] {
  if (
    numDetections <= 0 ||
    numChannels < 6 ||
    scaledWidth <= 0 ||
    scaledHeight <= 0 ||
    flatData.length < numDetections * numChannels
  ) {
    return [];
  }

  // Detect whether coordinates are already normalized in [0..1] vs in scaled input pixel space.
  // Also detect the onnx-community/yolo26*-pose-ONNX export quirk where the entire keypoint
  // subtensor (kx, ky, kc) was divided by the input resolution (so kc <= 1/640 = 0.0015625).
  let maxCoord = 0;
  let maxKpConf = 0;
  for (let i = 0; i < numDetections; i++) {
    const base = i * numChannels;
    const score = flatData[base + 4] ?? 0;
    if (!Number.isFinite(score) || score < confThreshold) continue;
    for (let j = 0; j < 4; j++) {
      const v = Math.abs(flatData[base + j] ?? 0);
      if (Number.isFinite(v) && v > maxCoord) maxCoord = v;
    }
    const availKps = Math.min(NUM_COCO_KEYPOINTS, Math.floor((numChannels - 6) / 3));
    for (let k = 0; k < availKps; k++) {
      const kc = flatData[base + 6 + k * 3 + 2] ?? 0;
      if (Number.isFinite(kc) && kc > maxKpConf) maxKpConf = kc;
    }
  }
  const alreadyNormalized = maxCoord <= 1.5;
  const kpConfScale =
    alreadyNormalized && maxKpConf > 0 && maxKpConf <= 0.01
      ? Math.max(scaledWidth, scaledHeight)
      : 1;
  const safeOrigWidth = origWidth > 0 ? origWidth : scaledWidth;
  const safeOrigHeight = origHeight > 0 ? origHeight : scaledHeight;
  const normW = alreadyNormalized ? 1 : scaledWidth;
  const normH = alreadyNormalized ? 1 : scaledHeight;
  const availableKeypoints = Math.min(
    NUM_COCO_KEYPOINTS,
    Math.floor((numChannels - 6) / 3),
  );

  const detections: PoseDetection[] = [];
  for (let i = 0; i < numDetections; i++) {
    const base = i * numChannels;
    const rawConf = flatData[base + 4] ?? 0;
    if (!Number.isFinite(rawConf) || rawConf < confThreshold) {
      continue;
    }
    const classId = flatData[base + 5] ?? 0;
    if (Number.isFinite(classId) && Math.round(classId) !== 0) {
      continue;
    }

    const rawX1 = flatData[base] ?? 0;
    const rawY1 = flatData[base + 1] ?? 0;
    const rawX2 = flatData[base + 2] ?? 0;
    const rawY2 = flatData[base + 3] ?? 0;
    if (
      !Number.isFinite(rawX1) ||
      !Number.isFinite(rawY1) ||
      !Number.isFinite(rawX2) ||
      !Number.isFinite(rawY2)
    ) {
      continue;
    }

    const cx = (rawX1 + rawX2) * 0.5;
    const cy = (rawY1 + rawY2) * 0.5;
    if (!alreadyNormalized && (cx > scaledWidth * 1.02 || cy > scaledHeight * 1.02)) {
      continue;
    }

    const nx1 = clamp01(Math.min(rawX1, rawX2) / normW);
    const ny1 = clamp01(Math.min(rawY1, rawY2) / normH);
    const nx2 = clamp01(Math.max(rawX1, rawX2) / normW);
    const ny2 = clamp01(Math.max(rawY1, rawY2) / normH);
    if (
      nx2 - nx1 < 1e-4 ||
      ny2 - ny1 < 1e-4 ||
      (nx2 - nx1) * safeOrigWidth < 1 ||
      (ny2 - ny1) * safeOrigHeight < 1
    ) {
      continue;
    }

    const keypoints: Keypoint2D[] = [];
    for (let k = 0; k < NUM_COCO_KEYPOINTS; k++) {
      if (k < availableKeypoints) {
        const kpBase = base + 6 + k * 3;
        const kpX = flatData[kpBase] ?? 0;
        const kpY = flatData[kpBase + 1] ?? 0;
        const kpScore = (flatData[kpBase + 2] ?? 0) * kpConfScale;
        keypoints.push({
          x: clamp01(kpX / normW),
          y: clamp01(kpY / normH),
          score: clamp01(kpScore),
        });
      } else {
        keypoints.push(emptyKeypoint());
      }
    }

    detections.push({
      box: { x1: nx1, y1: ny1, x2: nx2, y2: ny2 },
      score: clamp01(rawConf),
      keypoints,
    });
  }

  detections.sort((lhs, rhs) => rhs.score - lhs.score);
  return detections;
}

/**
 * Post-processes OpenMMLab RTMO (`Xenova/RTMO-{s,m,l}`) two-tensor outputs:
 * `dets` (`[B, N, 5]` -> `[x1, y1, x2, y2, score]`) and `keypoints` (`[B, N, K, 3]` -> `[x, y, score]`).
 */
export function postProcessRtmoPoseOutput(
  detsData: Float32Array | number[],
  keypointsData: Float32Array | number[],
  numDetections: number,
  scaledWidth: number,
  scaledHeight: number,
  origWidth: number,
  origHeight: number,
  confThreshold = 0.25,
  numKeypoints = NUM_COCO_KEYPOINTS,
): PoseDetection[] {
  if (
    numDetections <= 0 ||
    numKeypoints <= 0 ||
    scaledWidth <= 0 ||
    scaledHeight <= 0 ||
    detsData.length < numDetections * 5 ||
    keypointsData.length < numDetections * numKeypoints * 3
  ) {
    return [];
  }

  let maxCoord = 0;
  for (let i = 0; i < numDetections; i++) {
    const base = i * 5;
    const score = detsData[base + 4] ?? 0;
    if (!Number.isFinite(score) || score < confThreshold) continue;
    for (let j = 0; j < 4; j++) {
      const v = Math.abs(detsData[base + j] ?? 0);
      if (Number.isFinite(v) && v > maxCoord) maxCoord = v;
    }
  }
  const alreadyNormalized = maxCoord <= 1.5;
  const safeOrigWidth = origWidth > 0 ? origWidth : scaledWidth;
  const safeOrigHeight = origHeight > 0 ? origHeight : scaledHeight;
  const normW = alreadyNormalized ? 1 : scaledWidth;
  const normH = alreadyNormalized ? 1 : scaledHeight;
  const availableKeypoints = Math.min(NUM_COCO_KEYPOINTS, numKeypoints);

  const detections: PoseDetection[] = [];
  for (let i = 0; i < numDetections; i++) {
    const detBase = i * 5;
    const rawConf = detsData[detBase + 4] ?? 0;
    if (!Number.isFinite(rawConf) || rawConf < confThreshold) {
      continue;
    }

    const rawX1 = detsData[detBase] ?? 0;
    const rawY1 = detsData[detBase + 1] ?? 0;
    const rawX2 = detsData[detBase + 2] ?? 0;
    const rawY2 = detsData[detBase + 3] ?? 0;
    if (
      !Number.isFinite(rawX1) ||
      !Number.isFinite(rawY1) ||
      !Number.isFinite(rawX2) ||
      !Number.isFinite(rawY2)
    ) {
      continue;
    }

    const cx = (rawX1 + rawX2) * 0.5;
    const cy = (rawY1 + rawY2) * 0.5;
    if (!alreadyNormalized && (cx > scaledWidth * 1.02 || cy > scaledHeight * 1.02)) {
      continue;
    }

    const nx1 = clamp01(Math.min(rawX1, rawX2) / normW);
    const ny1 = clamp01(Math.min(rawY1, rawY2) / normH);
    const nx2 = clamp01(Math.max(rawX1, rawX2) / normW);
    const ny2 = clamp01(Math.max(rawY1, rawY2) / normH);
    if (
      nx2 - nx1 < 1e-4 ||
      ny2 - ny1 < 1e-4 ||
      (nx2 - nx1) * safeOrigWidth < 1 ||
      (ny2 - ny1) * safeOrigHeight < 1
    ) {
      continue;
    }

    const keypoints: Keypoint2D[] = [];
    const kpRowOffset = i * numKeypoints * 3;
    for (let k = 0; k < NUM_COCO_KEYPOINTS; k++) {
      if (k < availableKeypoints) {
        const kpBase = kpRowOffset + k * 3;
        const kpX = keypointsData[kpBase] ?? 0;
        const kpY = keypointsData[kpBase + 1] ?? 0;
        const kpScore = keypointsData[kpBase + 2] ?? 0;
        keypoints.push({
          x: clamp01(kpX / normW),
          y: clamp01(kpY / normH),
          score: clamp01(kpScore),
        });
      } else {
        keypoints.push(emptyKeypoint());
      }
    }

    detections.push({
      box: { x1: nx1, y1: ny1, x2: nx2, y2: ny2 },
      score: clamp01(rawConf),
      keypoints,
    });
  }

  detections.sort((lhs, rhs) => rhs.score - lhs.score);
  return detections;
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

interface RegionSharpnessMetrics {
  score: number;       // 0..100 noise-resistant optical edge sharpness
  snrHf: number;       // noise-suppressed high-frequency edge steepness (MTF proxy)
  acuity: number;      // 1px vs 2px gradient steepness ratio
  edgeStrength: number; // RMS 1px Sobel magnitude on strong edges
  noiseFloor: number;  // flat-area Laplacian grain estimate
  areaPx: number;
}

// Reusable synchronous scratch buffers to avoid per-region array allocations & full O(N log N) sorts.
let sharpLumaScratch = new Float32Array(0);
let sharpG1Scratch = new Float64Array(0);
let sharpG2Scratch = new Float64Array(0);
let sharpLapScratch = new Float64Array(0);
let sharpPeakScratch = new Float64Array(0);
let sharpSelectScratch = new Float64Array(0);

function ensureFloat32Scratch(
  buf: Float32Array<ArrayBuffer>,
  minLen: number,
): Float32Array<ArrayBuffer> {
  return buf.length >= minLen ? buf : new Float32Array(Math.max(minLen, buf.length * 2, 1024));
}

function ensureFloat64Scratch(
  buf: Float64Array<ArrayBuffer>,
  minLen: number,
): Float64Array<ArrayBuffer> {
  return buf.length >= minLen ? buf : new Float64Array(Math.max(minLen, buf.length * 2, 1024));
}

/**
 * Exact O(N) quickselect returning the k-th smallest value (0 <= k < n),
 * bit-identical to `[...arr.subarray(0, n)].sort((a, b) => a - b)[k]`.
 */
function selectKthFloat64(src: Float64Array, n: number, k: number): number {
  sharpSelectScratch = ensureFloat64Scratch(sharpSelectScratch, n);
  const work = sharpSelectScratch;
  work.set(src.subarray(0, n));

  let left = 0;
  let right = n - 1;
  while (left < right) {
    const mid = (left + right) >>> 1;
    // Median-of-three pivot selection to prevent O(N^2) worst case on monotonic ramps
    if (work[mid]! < work[left]!) {
      const t = work[left]!;
      work[left] = work[mid]!;
      work[mid] = t;
    }
    if (work[right]! < work[left]!) {
      const t = work[left]!;
      work[left] = work[right]!;
      work[right] = t;
    }
    if (work[mid]! < work[right]!) {
      const t = work[mid]!;
      work[mid] = work[right]!;
      work[right] = t;
    }
    const pivot = work[right]!;
    let i = left;
    let j = right - 1;
    for (;;) {
      while (work[i]! < pivot) i++;
      while (j > left && work[j]! > pivot) j--;
      if (i >= j) break;
      const tmp = work[i]!;
      work[i] = work[j]!;
      work[j] = tmp;
      i++;
      j--;
    }
    const tmp = work[i]!;
    work[i] = work[right]!;
    work[right] = tmp;

    if (i === k) return work[i]!;
    if (k < i) right = i - 1;
    else left = i + 1;
  }
  return work[left]!;
}

/**
 * Measures noise-resistant optical edge sharpness inside an image rectangle.
 * Compares 1px fine gradients/Laplacian against 2px coarse gradients on the
 * strongest 15% of structural edges while subtracting flat-area ISO noise.
 * This stays invariant to jersey brightness/color and rejects high-ISO grain on soft frames.
 */
function measureRegionSharpness(
  rgba: Uint8ClampedArray,
  imageWidth: number,
  imageHeight: number,
  rx0: number,
  ry0: number,
  rx1: number,
  ry1: number,
): RegionSharpnessMetrics | null {
  if (
    imageWidth < 10 ||
    imageHeight < 10 ||
    rgba.length < imageWidth * imageHeight * 4
  ) {
    return null;
  }

  const x0 = clamp(Math.floor(rx0), 2, imageWidth - 3);
  const y0 = clamp(Math.floor(ry0), 2, imageHeight - 3);
  const x1 = clamp(Math.ceil(rx1), x0, imageWidth - 2);
  const y1 = clamp(Math.ceil(ry1), y0, imageHeight - 2);
  const rw = x1 - x0;
  const rh = y1 - y0;
  if (rw < 6 || rh < 6) {
    return null;
  }

  // Extract local luminance patch with 2px border so exact 1px and 2px stencils are fast
  const patchX0 = x0 - 2;
  const patchY0 = y0 - 2;
  const patchW = rw + 4;
  const patchH = rh + 4;
  sharpLumaScratch = ensureFloat32Scratch(sharpLumaScratch, patchW * patchH);
  const luma = sharpLumaScratch;
  for (let py = 0; py < patchH; py++) {
    const srcRow = (patchY0 + py) * imageWidth + patchX0;
    const dstRow = py * patchW;
    for (let px = 0; px < patchW; px++) {
      const idx = (srcRow + px) * 4;
      luma[dstRow + px] =
        0.299 * rgba[idx]! + 0.587 * rgba[idx + 1]! + 0.114 * rgba[idx + 2]!;
    }
  }

  // Subsample interior grid positions on very large boxes while preserving exact 1px/2px stencils
  const stepX = Math.max(1, Math.floor(rw / 180));
  const stepY = Math.max(1, Math.floor(rh / 180));
  const maxSamples = Math.ceil(rw / stepX) * Math.ceil(rh / stepY);
  sharpG1Scratch = ensureFloat64Scratch(sharpG1Scratch, maxSamples);
  sharpG2Scratch = ensureFloat64Scratch(sharpG2Scratch, maxSamples);
  sharpLapScratch = ensureFloat64Scratch(sharpLapScratch, maxSamples);
  sharpPeakScratch = ensureFloat64Scratch(sharpPeakScratch, maxSamples);
  const g1s = sharpG1Scratch;
  const g2s = sharpG2Scratch;
  const laps = sharpLapScratch;
  const peakMetric = sharpPeakScratch;

  let n = 0;
  let fineX = 0;
  let coarseX = 0;
  let fineY = 0;
  let coarseY = 0;
  let edgesX = 0;
  let edgesY = 0;

  for (let ly = 2; ly < rh + 2; ly += stepY) {
    const rm2 = (ly - 2) * patchW;
    const rm1 = (ly - 1) * patchW;
    const r0 = ly * patchW;
    const rp1 = (ly + 1) * patchW;
    const rp2 = (ly + 2) * patchW;

    for (let lx = 2; lx < rw + 2; lx += stepX) {
      const c = luma[r0 + lx]!;
      const gx =
        (-luma[rm1 + lx - 1]! +
          luma[rm1 + lx + 1]! -
          2 * luma[r0 + lx - 1]! +
          2 * luma[r0 + lx + 1]! -
          luma[rp1 + lx - 1]! +
          luma[rp1 + lx + 1]!) *
        0.25;
      const gy =
        (-luma[rm1 + lx - 1]! -
          2 * luma[rm1 + lx]! -
          luma[rm1 + lx + 1]! +
          luma[rp1 + lx - 1]! +
          2 * luma[rp1 + lx]! +
          luma[rp1 + lx + 1]!) *
        0.25;
      const g1 = Math.hypot(gx, gy);
      const lap = Math.abs(
        4 * c -
          luma[rm1 + lx]! -
          luma[rp1 + lx]! -
          luma[r0 + lx - 1]! -
          luma[r0 + lx + 1]!,
      );
      const gx2 = (luma[r0 + lx + 2]! - luma[r0 + lx - 2]!) * 0.5;
      const gy2 = (luma[rp2 + lx]! - luma[rm2 + lx]!) * 0.5;
      const g2 = Math.hypot(gx2, gy2);

      // Motion can leave one family of edges (e.g. cage wires) perfectly crisp.
      // Include the shoulders of each edge, not just its sharpest central pixel.
      if (Math.abs(gx2) > Math.max(8, 2 * Math.abs(gy2))) {
        fineX += gx * gx;
        coarseX += gx2 * gx2;
        edgesX++;
      } else if (Math.abs(gy2) > Math.max(8, 2 * Math.abs(gx2))) {
        fineY += gy * gy;
        coarseY += gy2 * gy2;
        edgesY++;
      }

      g1s[n] = g1;
      g2s[n] = g2;
      laps[n] = lap;
      peakMetric[n] = g1 + 0.5 * g2;
      n++;
    }
  }

  if (n < 16) {
    return null;
  }

  // Select structural edge peaks using g1 + 0.5*g2 (avoiding 1px outer halo pixels
  // around crisp step edges), and estimate ISO grain only on genuinely flat pixels
  // (low in both g1 and g2, so periodic textures like helmet cages or jersey stripes
  // do not inflate the noise floor).
  const peakP85 = Math.max(10, selectKthFloat64(peakMetric, n, Math.floor((n - 1) * 0.85)));
  const g1P50 = selectKthFloat64(g1s, n, Math.floor((n - 1) * 0.5));
  const g2P35 = selectKthFloat64(g2s, n, Math.floor((n - 1) * 0.35));

  let edgeG1Sq = 0;
  let edgeG1 = 0;
  let edgeG2 = 0;
  let edgeLap = 0;
  let edgeN = 0;
  let flatLap = 0;
  let flatN = 0;

  for (let i = 0; i < n; i++) {
    const g1 = g1s[i]!;
    const g2 = g2s[i]!;
    if (peakMetric[i]! >= peakP85 && g2 >= 6) {
      edgeG1Sq += g1 * g1;
      edgeG1 += g1;
      edgeG2 += g2;
      edgeLap += laps[i]!;
      edgeN++;
    } else if (g2 <= g2P35 && g1 <= g1P50) {
      flatLap += laps[i]!;
      flatN++;
    }
  }

  if (edgeN < 12) {
    edgeG1Sq = 0;
    edgeG1 = 0;
    edgeG2 = 0;
    edgeLap = 0;
    for (let i = 0; i < n; i++) {
      const g1 = g1s[i]!;
      edgeG1Sq += g1 * g1;
      edgeG1 += g1;
      edgeG2 += g2s[i]!;
      edgeLap += laps[i]!;
    }
    edgeN = n;
  }

  const noiseFloor = flatN >= 10 ? flatLap / flatN : 0;
  const meanEdgeG1 = edgeG1 / edgeN;
  const meanEdgeG2 = edgeG2 / edgeN;
  const meanEdgeLap = edgeLap / edgeN;
  const edgeStrength = Math.sqrt(edgeG1Sq / edgeN);

  const cleanEdgeLap = Math.max(0, meanEdgeLap - 1.15 * noiseFloor);
  const snrHf = cleanEdgeLap / (meanEdgeG2 + 2.0);
  const acuity = meanEdgeG1 / (meanEdgeG2 + 1.5);

  // Calibrated on real 768px Canon EOS 7D Mark II hockey frames & controlled optical blur tests:
  // tack-sharp player edges -> snrHf ~0.70..1.10, mild defocus (sigma=1.2) -> ~0.25, blur -> <0.14
  const hfScore = clamp(((snrHf - 0.14) / 0.86) * 100, 0, 100);
  const acScore = clamp(((acuity - 0.98) / 0.28) * 100, 0, 100);
  const strengthGate = clamp((edgeStrength - 4) / 26, 0.12, 1.0);
  // A clean step gives roughly 1.41 on both axes. A 3-5 px smear can
  // separate them by 0.3. Don't infer motion from a lone stripe or grain.
  const axisGap = edgesX >= 12 && edgesY >= 12
    ? Math.abs(Math.sqrt(fineX / coarseX) - Math.sqrt(fineY / coarseY))
    : 0;
  const motionPenalty = clamp((axisGap - 0.15) * 4, 0, 0.55);
  const score = (0.72 * hfScore + 0.28 * acScore) * strengthGate * (1 - motionPenalty);

  return {
    score: roundScore(score, 0, 100),
    snrHf,
    acuity,
    edgeStrength,
    noiseFloor,
    areaPx: rw * rh,
  };
}

export interface FramedPlayerSharpnessResult {
  playerSharpnessScore: number;
  headSharpnessScore: number;
  eyeDetailScore?: number;
  torsoSharpnessScore?: number;
  subjectFocusRatio: number;
  playerFocusQuality: PlayerFocusQuality;
}

/**
 * Evaluates true focus sharpness specifically on the framed primary player
 * (head/helmet/eye plane + keypoint-guided torso/jersey core + full body),
 * and compares it against the outside-player background to detect AF back-focus.
 */
export function evaluateFramedPlayerSharpness(
  rgba: Uint8ClampedArray,
  imageWidth: number,
  imageHeight: number,
  primaryBox: BoundingBoxNormalized,
  eyeFocusBox: BoundingBoxNormalized | null,
  keypoints: Keypoint2D[],
  eyesVisible: boolean,
  framingType: FramingType,
): FramedPlayerSharpnessResult | null {
  if (
    imageWidth < 16 ||
    imageHeight < 16 ||
    rgba.length < imageWidth * imageHeight * 4
  ) {
    return null;
  }

  const bx0 = primaryBox.x1 * imageWidth;
  const by0 = primaryBox.y1 * imageHeight;
  const bx1 = primaryBox.x2 * imageWidth;
  const by1 = primaryBox.y2 * imageHeight;
  const bw = bx1 - bx0;
  const bh = by1 - by0;
  if (bw < 10 || bh < 10) {
    return null;
  }

  // 1. Keypoint-guided upper-body / jersey core avoids background rink boards in bbox corners
  const shoulders = [KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER]
    .map((idx) => getKeypoint(keypoints, idx))
    .filter((kp) => kp.score >= 0.25);
  const torsoPts = shoulders.concat(
    [KP_LEFT_HIP, KP_RIGHT_HIP]
      .map((idx) => getKeypoint(keypoints, idx))
      .filter((kp) => kp.score >= 0.25),
  );

  let ux0 = bx0 + 0.12 * bw;
  let ux1 = bx1 - 0.12 * bw;
  let uy0 = by0 + 0.25 * bh;
  let uy1 = by0 + 0.65 * bh;

  if (shoulders.length === 2 || torsoPts.length >= 3) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of torsoPts) {
      minX = Math.min(minX, p.x * imageWidth);
      maxX = Math.max(maxX, p.x * imageWidth);
      minY = Math.min(minY, p.y * imageHeight);
      maxY = Math.max(maxY, p.y * imageHeight);
    }
    const spanX = Math.max(bw * 0.28, maxX - minX);
    const padX = Math.max(4, spanX * 0.25);
    const candX0 = clamp(minX - padX, bx0, bx1);
    const candX1 = clamp(maxX + padX, bx0, bx1);
    // Start at the shoulders, so a sharp cage cannot also count as sharp jersey detail.
    const candY0 = clamp(minY, by0, by1);
    const candY1 = torsoPts.length === shoulders.length
      ? by1 - 0.08 * bh
      : clamp(Math.max(maxY + 0.06 * bh, by0 + 0.45 * bh), by0, by1);
    if (candX1 - candX0 >= 10 && candY1 - candY0 >= 10) {
      ux0 = candX0;
      ux1 = candX1;
      uy0 = candY0;
      uy1 = candY1;
    }
  }
  if (eyeFocusBox) {
    uy0 = Math.max(uy0, eyeFocusBox.y2 * imageHeight);
  }

  const upperMetrics = measureRegionSharpness(
    rgba,
    imageWidth,
    imageHeight,
    ux0,
    uy0,
    ux1,
    uy1,
  );
  const coreMetrics = measureRegionSharpness(
    rgba,
    imageWidth,
    imageHeight,
    bx0 + 0.12 * bw,
    by0 + 0.06 * bh,
    bx1 - 0.12 * bw,
    by1 - 0.08 * bh,
  );

  // 2. Head / helmet / eye focus plane
  let headMetrics: RegionSharpnessMetrics | null = null;
  let eyeDetailScore: number | undefined;
  let resolvedHead = false;
  if (eyeFocusBox) {
    let hx0 = eyeFocusBox.x1 * imageWidth;
    let hy0 = eyeFocusBox.y1 * imageHeight;
    let hx1 = eyeFocusBox.x2 * imageWidth;
    let hy1 = eyeFocusBox.y2 * imageHeight;
    const shortSide = Math.min(hx1 - hx0, hy1 - hy0);
    resolvedHead = shortSide >= 16;
    // On close-ups inspect the eye neighborhoods separately: the helmet rim
    // and outer cage can be crisp even when detail behind the wires is lost.
    // On medium/full-body action shots at 768px preview scale, shortSide is
    // ~24-46px while individual eyes behind 2px cage wires are sub-pixel and
    // shadowed; gating non-portraits to >= 56px prevents refined ViTPose eye
    // keypoints from falsely capping sharp skaters at 50.0.
    const minEyePatchHeadSide = framingType === "portrait_closeup" ? 24 : 56;
    if (eyesVisible && shortSide >= minEyePatchHeadSide) {
      const radius = Math.max(8, shortSide * 0.2);
      const eyeScores: number[] = [];
      for (const index of [KP_LEFT_EYE, KP_RIGHT_EYE]) {
        const eye = getKeypoint(keypoints, index);
        if (eye.score < 0.55) continue;
        const x = eye.x * imageWidth;
        const y = eye.y * imageHeight;
        const patch = measureRegionSharpness(
          rgba, imageWidth, imageHeight,
          Math.max(hx0, x - radius), Math.max(hy0, y - radius),
          Math.min(hx1, x + radius), Math.min(hy1, y + radius),
        );
        if (patch) eyeScores.push(patch.score);
      }
      if (eyeScores.length) {
        eyeDetailScore = roundScore(eyeScores.reduce((a, b) => a + b, 0) / eyeScores.length);
      }
    }
    // Pad very small head crops slightly so 2px stencils have enough structural pixels
    if (hx1 - hx0 < 16) {
      const cx = 0.5 * (hx0 + hx1);
      hx0 = cx - 8;
      hx1 = cx + 8;
    }
    if (hy1 - hy0 < 16) {
      const cy = 0.5 * (hy0 + hy1);
      hy0 = cy - 8;
      hy1 = cy + 8;
    }
    headMetrics = measureRegionSharpness(rgba, imageWidth, imageHeight, hx0, hy0, hx1, hy1);
  }
  if (!headMetrics) {
    headMetrics = measureRegionSharpness(
      rgba,
      imageWidth,
      imageHeight,
      bx0 + 0.2 * bw,
      by0 + 0.02 * bh,
      bx1 - 0.2 * bw,
      by0 + 0.28 * bh,
    );
  }

  const primaryRegion = upperMetrics ?? coreMetrics ?? headMetrics;
  if (!primaryRegion) {
    return null;
  }

  const torsoScore = upperMetrics ? upperMetrics.score : primaryRegion.score;
  const coreScore = coreMetrics ? coreMetrics.score : torsoScore;
  const cageScore = headMetrics ? headMetrics.score : torsoScore;
  const headScore = eyeDetailScore === undefined
    ? cageScore
    : Math.min(cageScore, (cageScore + 2 * eyeDetailScore) / 3);

  // Shot-type-aware focus weighting:
  // - In close-up face portraits, the head/eye plane IS the subject (shallow DOF often softens the torso).
  // - In full/three-quarter poses, the whole body (jersey/torso + head) shares the focal plane.
  const isPortraitShot = framingType === "portrait_closeup";
  const headAreaNorm = headMetrics ? clamp01((Math.sqrt(headMetrics.areaPx) - 10) / 30) : 0;
  const wHead = headMetrics
    ? isPortraitShot
      ? 0.56 + 0.08 * headAreaNorm
      : 0.18 + 0.22 * headAreaNorm
    : 0;
  const wCore = coreMetrics ? (isPortraitShot ? 0.14 : 0.18) : 0;
  const wTorso = Math.max(0.2, 1 - wHead - wCore);

  let playerSharpness = wTorso * torsoScore + wHead * headScore + wCore * coreScore;

  // In close-up portraits or frontal eye shots, a soft head/helmet drags down perceived sharpness
  if (
    headMetrics &&
    headAreaNorm >= 0.35 &&
    (isPortraitShot || eyesVisible) &&
    torsoScore - headScore >= 18 &&
    headScore < 48
  ) {
    const headLagPenalty = Math.min(14, (torsoScore - headScore - 16) * 0.45);
    playerSharpness = Math.max(0, playerSharpness - headLagPenalty);
  }

  // Shot-type-aware consistency ceiling:
  // - Portraits: a blurry face/eyes (< 48) cannot hide behind a sharp jersey; a tack-sharp face
  //   with normal shallow-DOF shoulder falloff (torso >= 30) gets generous headroom, while
  //   completely lost jersey detail (< 30) still guards against wire-cage-only false sharpness.
  // - Full/action poses: a high grade needs independent head and jersey detail, with latitude for plain jerseys.
  if (isPortraitShot && resolvedHead && upperMetrics && headMetrics) {
    if (headScore < 48) {
      playerSharpness = Math.min(playerSharpness, headScore + 5);
    } else if (torsoScore < 30) {
      const supported = Math.min(headScore + 4, torsoScore + 8);
      playerSharpness = Math.min(playerSharpness, Math.max(50, supported));
    } else {
      const supported = Math.min(headScore + 6, torsoScore + 28);
      playerSharpness = Math.min(playerSharpness, Math.max(50, supported));
    }
  } else if (resolvedHead && upperMetrics && headMetrics) {
    const supported = Math.min(headScore + 4, torsoScore + 8);
    playerSharpness = Math.min(playerSharpness, Math.max(50, supported));
  } else {
    // A padded or guessed head is not evidence of ultra-sharp detail.
    playerSharpness = Math.min(playerSharpness, 75);
  }

  const playerSnrHf =
    headMetrics && headAreaNorm >= 0.35
      ? 0.65 * primaryRegion.snrHf + 0.35 * headMetrics.snrHf
      : primaryRegion.snrHf;

  // 3. Outside-player background bands (left, right, above) to detect AF back-focus on boards/glass
  const marginX = Math.max(8, 0.05 * imageWidth);
  const marginY = Math.max(8, 0.05 * imageHeight);
  const bgCandidates: Array<[number, number, number, number]> = [
    [0, 0, bx0 - marginX, imageHeight],
    [bx1 + marginX, 0, imageWidth, imageHeight],
    [bx0, 0, bx1, by0 - marginY],
  ];

  const bgMetrics: RegionSharpnessMetrics[] = [];
  for (const [rx0, ry0, rx1, ry1] of bgCandidates) {
    if (rx1 - rx0 >= 24 && ry1 - ry0 >= 24) {
      const m = measureRegionSharpness(rgba, imageWidth, imageHeight, rx0, ry0, rx1, ry1);
      if (m) {
        bgMetrics.push(m);
      }
    }
  }

  let subjectFocusRatio = 1.0;
  let isBackFocused = false;
  if (bgMetrics.length > 0) {
    const bgSnrHf =
      bgMetrics.reduce((acc, m) => acc + m.snrHf, 0) / bgMetrics.length;
    const maxBgScore = Math.max(...bgMetrics.map((m) => m.score));
    const maxBgEdge = Math.max(...bgMetrics.map((m) => m.edgeStrength));
    subjectFocusRatio = clamp(playerSnrHf / Math.max(0.12, bgSnrHf), 0.1, 6.0);

    // Classic hockey AF miss: rink boards / glass / spectators are crisp while framed player is soft
    if (
      maxBgScore >= 52 &&
      maxBgEdge >= 10 &&
      subjectFocusRatio < 0.82 &&
      maxBgScore - playerSharpness >= 14 &&
      playerSharpness < 64
    ) {
      isBackFocused = true;
    }
  }

  const roundedPlayer = roundScore(playerSharpness, 0, 100);
  const roundedHead = roundScore(headScore, 0, 100);
  const roundedRatio = Math.round(subjectFocusRatio * 100) / 100;

  let playerFocusQuality: PlayerFocusQuality;
  if (roundedPlayer < 38) {
    playerFocusQuality = "blurry";
  } else if (isBackFocused) {
    playerFocusQuality = "back_focused";
  } else if (roundedPlayer < 56) {
    playerFocusQuality = "soft";
  } else if (roundedPlayer >= 80) {
    playerFocusQuality = "tack_sharp";
  } else {
    playerFocusQuality = "sharp";
  }

  return {
    playerSharpnessScore: roundedPlayer,
    headSharpnessScore: roundedHead,
    eyeDetailScore,
    torsoSharpnessScore: upperMetrics?.score,
    subjectFocusRatio: roundedRatio,
    playerFocusQuality,
  };
}

function estimateCandidateFocusScore(
  det: PoseDetection,
  rgba: Uint8ClampedArray,
  imageWidth: number,
  imageHeight: number,
): number | null {
  const bx0 = clamp01(det.box.x1) * imageWidth;
  const by0 = clamp01(det.box.y1) * imageHeight;
  const bx1 = clamp01(det.box.x2) * imageWidth;
  const by1 = clamp01(det.box.y2) * imageHeight;
  const bw = bx1 - bx0;
  const bh = by1 - by0;
  if (bw < 10 || bh < 14) return null;

  const shoulders = [KP_LEFT_SHOULDER, KP_RIGHT_SHOULDER]
    .map((idx) => getKeypoint(det.keypoints, idx))
    .filter((kp) => kp.score >= 0.25);
  const torsoPts = shoulders.concat(
    [KP_LEFT_HIP, KP_RIGHT_HIP]
      .map((idx) => getKeypoint(det.keypoints, idx))
      .filter((kp) => kp.score >= 0.25),
  );

  let ux0 = bx0 + 0.14 * bw;
  let ux1 = bx1 - 0.14 * bw;
  let uy0 = by0 + 0.12 * bh;
  let uy1 = by0 + 0.62 * bh;

  if (shoulders.length === 2 || torsoPts.length >= 3) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const p of torsoPts) {
      minX = Math.min(minX, p.x * imageWidth);
      maxX = Math.max(maxX, p.x * imageWidth);
      minY = Math.min(minY, p.y * imageHeight);
      maxY = Math.max(maxY, p.y * imageHeight);
    }
    const spanX = Math.max(bw * 0.28, maxX - minX);
    const padX = Math.max(4, spanX * 0.22);
    const cx0 = clamp(minX - padX, bx0, bx1);
    const cx1 = clamp(maxX + padX, bx0, bx1);
    const cy0 = clamp(minY, by0, by1);
    const cy1 = torsoPts.length === shoulders.length
      ? by1 - 0.1 * bh
      : clamp(Math.max(maxY + 0.05 * bh, by0 + 0.45 * bh), by0, by1);
    if (cx1 - cx0 >= 10 && cy1 - cy0 >= 10) {
      ux0 = cx0;
      ux1 = cx1;
      uy0 = cy0;
      uy1 = cy1;
    }
  }

  const torso = measureRegionSharpness(rgba, imageWidth, imageHeight, ux0, uy0, ux1, uy1);
  const fullBox = measureRegionSharpness(
    rgba,
    imageWidth,
    imageHeight,
    bx0,
    by0,
    bx1,
    by1,
  );
  const headBox = computeEyeFocusBox(
    {
      x1: clamp01(det.box.x1),
      y1: clamp01(det.box.y1),
      x2: clamp01(det.box.x2),
      y2: clamp01(det.box.y2),
    },
    det.keypoints,
  );
  const head = headBox
    ? measureRegionSharpness(
        rgba,
        imageWidth,
        imageHeight,
        headBox.x1 * imageWidth,
        headBox.y1 * imageHeight,
        headBox.x2 * imageWidth,
        headBox.y2 * imageHeight,
      )
    : null;

  const interiorScore =
    torso && head ? 0.6 * torso.score + 0.4 * head.score : (torso?.score ?? head?.score ?? null);
  // Plain solid-color jerseys can have low interior texture while still having crisp
  // silhouette/trim/helmet edges across the full player box; truly blurry foreground
  // passers-by are soft across both interior and full box.
  if (interiorScore === null) return fullBox?.score ?? null;
  if (!fullBox) return interiorScore;
  return Math.max(interiorScore, fullBox.score * 0.92);
}

function selectPrimarySubject(
  detections: PoseDetection[],
  rgbaOptional?: Uint8ClampedArray,
  imageWidth = 0,
  imageHeight = 0,
): PoseDetection {
  const scored = detections.map((det) => {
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

    return {
      det,
      boxH,
      geoSaliency: Math.pow(area, 0.65) * centrality * confWeight * kpWeight,
    };
  });

  scored.sort((a, b) => b.geoSaliency - a.geoSaliency);

  if (
    scored.length <= 1 ||
    !rgbaOptional ||
    imageWidth < 16 ||
    imageHeight < 16
  ) {
    return scored[0].det;
  }

  // Prevent out-of-focus foreground passers-by from hijacking primary subject selection
  // from a tack-sharp skater or goalie in the actual focal plane.
  const topGeo = scored[0].geoSaliency;
  const shortlist = scored.slice(0, 6).filter(
    (item, idx) => idx === 0 || (item.boxH >= 0.2 && item.geoSaliency >= topGeo * 0.22),
  );

  let best = scored[0].det;
  let bestScore = -1;
  for (const item of shortlist) {
    const focus = estimateCandidateFocusScore(
      item.det,
      rgbaOptional,
      imageWidth,
      imageHeight,
    );
    // Saturates at 1.0 for sharp players (>= 60), preserving pure geometric saliency
    // whenever multiple prominent subjects are already sharp.
    const focusWeight =
      focus === null ? 0.85 : 0.22 + 0.78 * clamp01((focus - 15) / 45);
    const effective = item.geoSaliency * focusWeight;
    if (effective > bestScore) {
      bestScore = effective;
      best = item.det;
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

export const POSE_SKELETON_EDGES: ReadonlyArray<readonly [number, number]> = [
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

export function pointToSegmentDistPx(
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

function mapRawSharpnessToScore(rawSharp: number): number {
  if (rawSharp <= 0) return 0;
  const num = Math.pow(rawSharp, 1.65);
  const den = num + Math.pow(17.5, 1.65);
  return clamp(106 * (num / den), 0, 100);
}

/**
 * Measures Sobel + Laplacian sharpness directly on the detected player pose region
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
  excludeBoxes?: BoundingBoxNormalized[],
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

  // Measure background sharpness outside the player's (and any interacting peers') bounding box on an 8x8 frame grid
  const BG_GRID = 8;
  const boxesToExclude = excludeBoxes && excludeBoxes.length > 0 ? [primaryBox, ...excludeBoxes] : [primaryBox];
  const exclRegions = boxesToExclude.map((b) => {
    const px = Math.max(0.02, (b.x2 - b.x1) * 0.05);
    const py = Math.max(0.02, (b.y2 - b.y1) * 0.05);
    return { x1: b.x1 - px, y1: b.y1 - py, x2: b.x2 + px, y2: b.y2 + py };
  });

  const outsideAll: RegionSharpnessMeasurement[] = [];
  const outsideNonIce: RegionSharpnessMeasurement[] = [];
  for (let gy = 0; gy < BG_GRID; gy++) {
    const y0 = Math.floor((gy * h) / BG_GRID);
    const y1 = Math.floor(((gy + 1) * h) / BG_GRID);
    const ny = (gy + 0.5) / BG_GRID;
    for (let gx = 0; gx < BG_GRID; gx++) {
      const nx = (gx + 0.5) / BG_GRID;
      if (exclRegions.some((r) => nx >= r.x1 && nx <= r.x2 && ny >= r.y1 && ny <= r.y2)) {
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

function emptyPoseScores(): PoseArchetypeScores {
  return {
    onSkates: 0,
    skatingStride: 0,
    shootingReach: 0,
    collision: 0,
    falling: 0,
    flying: 0,
    goalieSave: 0,
    celebration: 0,
  };
}

/**
 * Classifies hockey pose archetypes (on skates, skating stride, shooting/stick reach,
 * multi-player collision/scrum, falling on ice, flying/airborne dive, goalie butterfly save,
 * goal celebration, upper-body portrait) and computes distinct hockey-photojournalism
 * aesthetic scores per pose type.
 */
export function evaluateHockeyPoseArchetypes(
  primaryBox: BoundingBoxNormalized,
  primaryKeypoints: Keypoint2D[],
  allDetections: PoseDetection[],
  imageWidth: number,
  imageHeight: number,
  rawKinematics: number,
): {
  poseArchetype: HockeyPoseArchetype;
  poseScores: PoseArchetypeScores;
  poseAestheticScore: number;
  offBalance?: OffBalanceCue;
} {
  const safeW = imageWidth > 0 ? imageWidth : 1000;
  const safeH = imageHeight > 0 ? imageHeight : 1000;

  const kpPx = (index: number) => {
    const kp = getKeypoint(primaryKeypoints, index);
    return { x: kp.x * safeW, y: kp.y * safeH, score: kp.score };
  };

  const nose = kpPx(KP_NOSE);
  const lShoulder = kpPx(KP_LEFT_SHOULDER);
  const rShoulder = kpPx(KP_RIGHT_SHOULDER);
  const lWrist = kpPx(KP_LEFT_WRIST);
  const rWrist = kpPx(KP_RIGHT_WRIST);
  const lHip = kpPx(KP_LEFT_HIP);
  const rHip = kpPx(KP_RIGHT_HIP);
  const lKnee = kpPx(KP_LEFT_KNEE);
  const rKnee = kpPx(KP_RIGHT_KNEE);
  const lAnkle = kpPx(KP_LEFT_ANKLE);
  const rAnkle = kpPx(KP_RIGHT_ANKLE);

  const boxW = Math.max(1e-4, primaryBox.x2 - primaryBox.x1);
  const boxH = Math.max(1e-4, primaryBox.y2 - primaryBox.y1);
  const boxWidthPx = Math.max(1, boxW * safeW);
  const boxHeightPx = Math.max(1, boxH * safeH);
  const boxAspect = boxWidthPx / boxHeightPx;

  const ok = (pt: { score: number }, thresh = 0.25) => pt.score >= thresh;
  const bothShoulders = ok(lShoulder) && ok(rShoulder);
  const bothHips = ok(lHip) && ok(rHip);
  const bothKnees = ok(lKnee) && ok(rKnee);
  const bothAnkles = ok(lAnkle) && ok(rAnkle);

  const ankles = [lAnkle, rAnkle].filter((p) => ok(p));
  const knees = [lKnee, rKnee].filter((p) => ok(p));
  const hasLegs = knees.length > 0 || ankles.length > 0;

  const shoulderMid = bothShoulders
    ? { x: 0.5 * (lShoulder.x + rShoulder.x), y: 0.5 * (lShoulder.y + rShoulder.y) }
    : ok(lShoulder)
      ? { x: lShoulder.x, y: lShoulder.y }
      : ok(rShoulder)
        ? { x: rShoulder.x, y: rShoulder.y }
        : null;

  const hipMid = bothHips
    ? { x: 0.5 * (lHip.x + rHip.x), y: 0.5 * (lHip.y + rHip.y) }
    : ok(lHip)
      ? { x: lHip.x, y: lHip.y }
      : ok(rHip)
        ? { x: rHip.x, y: rHip.y }
        : null;

  const torsoLen =
    shoulderMid && hipMid
      ? Math.max(8, Math.hypot(shoulderMid.x - hipMid.x, shoulderMid.y - hipMid.y))
      : Math.max(8, boxHeightPx * 0.35);

  // Full 0..180 deg torso angle from vertical upright (0 = upright, 90 = horizontal, >90 = inverted)
  const torsoAngleDeg =
    shoulderMid && hipMid
      ? (Math.atan2(
          Math.abs(shoulderMid.x - hipMid.x),
          hipMid.y - shoulderMid.y,
        ) *
          180) /
        Math.PI
      : 12;

  const kneeAngles: number[] = [];
  if (ok(lHip) && ok(lKnee) && ok(lAnkle)) {
    kneeAngles.push(jointAngleDegrees(lHip, lKnee, lAnkle));
  }
  if (ok(rHip) && ok(rKnee) && ok(rAnkle)) {
    kneeAngles.push(jointAngleDegrees(rHip, rKnee, rAnkle));
  }
  const minKneeDeg = kneeAngles.length > 0 ? Math.min(...kneeAngles) : 170;

  // Vertical leg support separates deep bent-over skaters on skates from collapsed falls on the ice
  const maxAnkleY = ankles.length > 0 ? Math.max(...ankles.map((p) => p.y)) : null;
  const minAnkleY = ankles.length > 0 ? Math.min(...ankles.map((p) => p.y)) : null;
  const maxKneeY = knees.length > 0 ? Math.max(...knees.map((p) => p.y)) : null;
  const hipToAnkleDy =
    hipMid && maxAnkleY !== null ? (maxAnkleY - hipMid.y) / torsoLen : null;
  const hipToKneeDy =
    hipMid && maxKneeY !== null ? (maxKneeY - hipMid.y) / torsoLen : null;
  const kneeToAnkleDy =
    maxAnkleY !== null && maxKneeY !== null
      ? (maxAnkleY - maxKneeY) / torsoLen
      : null;

  // Multi-player proximity for physical collisions AND same-depth peer ice-plane reference
  const primaryArea = boxW * boxH;
  const primaryCx = 0.5 * (primaryBox.x1 + primaryBox.x2);
  let maxPeerIoU = 0;
  let closePeers = 0;
  const sameDepthPeerY2s: number[] = [];

  for (const det of allDetections) {
    if (!det?.box) {
      continue;
    }
    const ov = computeBoxIoU(primaryBox, det.box);
    if (ov > 0.9) {
      continue; // Primary player's own detection
    }
    const peerW = Math.max(1e-4, det.box.x2 - det.box.x1);
    const peerH = Math.max(1e-4, det.box.y2 - det.box.y1);
    const peerArea = peerW * peerH;
    const areaRatio =
      Math.min(primaryArea, peerArea) / Math.max(1e-6, Math.max(primaryArea, peerArea));
    if (areaRatio < 0.25) {
      continue; // Ignore distant background players/spectators
    }

    const yOverlap =
      Math.max(0, Math.min(primaryBox.y2, det.box.y2) - Math.max(primaryBox.y1, det.box.y1)) /
      Math.max(1e-4, Math.min(boxH, peerH));
    const peerCx = 0.5 * (det.box.x1 + det.box.x2);
    const horizProx = Math.abs(primaryCx - peerCx) / Math.max(1e-4, 0.5 * (boxW + peerW));

    if (ov > maxPeerIoU) {
      maxPeerIoU = ov;
    }
    if (ov >= 0.12 || (horizProx <= 0.95 && yOverlap >= 0.58)) {
      closePeers += 1;
    }

    // Same-depth peers share comparable apparent height so perspective depth doesn't fake elevation
    const heightRatio = peerH / boxH;
    if (heightRatio >= 0.72 && heightRatio <= 1.38 && horizProx <= 3.0) {
      sameDepthPeerY2s.push(det.box.y2);
    }
  }

  // 1. Multi-player collision / board check / crease scrum (0..100)
  let collision = 0;
  if (closePeers >= 1 || maxPeerIoU >= 0.1) {
    const iouSignal = clamp01((maxPeerIoU - 0.06) / 0.28);
    const crowdSignal = clamp01(closePeers / 2.2);
    const dynamicSignal = clamp01((torsoAngleDeg - 8) / 30);
    collision = 100 * clamp01(0.55 * iouSignal + 0.3 * crowdSignal + 0.15 * dynamicSignal);
  }

  // 2. Goalie butterfly / pad split / crease save (0..100)
  // Requires knees dropped onto the ice (near bottom of box or level with tucked ankles),
  // separating true crease butterfly saves from crouched skaters on their blades.
  let goalieSave = 0;
  if (bothKnees && hipMid) {
    const kneeSpan = Math.hypot(lKnee.x - rKnee.x, lKnee.y - rKnee.y);
    const kneeMidY = 0.5 * (lKnee.y + rKnee.y);
    const h2kMid = (kneeMidY - hipMid.y) / torsoLen;
    const minKneeRelY = (Math.min(lKnee.y, rKnee.y) - primaryBox.y1 * safeH) / boxHeightPx;
    const kneesNearIce =
      minKneeRelY >= 0.72 || (kneeToAnkleDy !== null && kneeToAnkleDy < 0.35);
    if (
      kneesNearIce &&
      boxAspect >= 0.72 &&
      kneeSpan / torsoLen >= 0.9 &&
      h2kMid < 0.72 &&
      torsoAngleDeg < 42
    ) {
      goalieSave =
        55 +
        45 *
          clamp01(
            0.45 * clamp01((kneeSpan / torsoLen - 0.85) / 0.75) +
              0.35 * clamp01((0.72 - h2kMid) / 0.5) +
              0.2 * clamp01((boxAspect - 0.72) / 0.55),
          );
    }
  }

  // 3. Goal celebration: wrists raised clearly above shoulders/head & separated (0..100)
  let celebration = 0;
  if (shoulderMid && torsoAngleDeg < 38) {
    const shoulderW = bothShoulders
      ? Math.hypot(lShoulder.x - rShoulder.x, lShoulder.y - rShoulder.y)
      : boxWidthPx * 0.42;
    const lWristConf = ok(lWrist, 0.45);
    const rWristConf = ok(rWrist, 0.45);
    const lUp = lWristConf ? (shoulderMid.y - lWrist.y) / torsoLen : -1;
    const rUp = rWristConf ? (shoulderMid.y - rWrist.y) / torsoLen : -1;
    const wristSep =
      lWristConf && rWristConf
        ? Math.hypot(lWrist.x - rWrist.x, lWrist.y - rWrist.y) / Math.max(1, shoulderW)
        : 0;
    const headRefY = ok(nose, 0.35) ? nose.y : shoulderMid.y - 0.35 * torsoLen;
    const highestWristY = Math.min(
      lWristConf ? lWrist.y : Infinity,
      rWristConf ? rWrist.y : Infinity,
    );

    if (lUp > 0.14 && rUp > 0.14 && wristSep >= 0.55) {
      celebration = 65 + 35 * clamp01((0.5 * (lUp + rUp) - 0.14) / 0.5);
    } else if (
      Math.max(lUp, rUp) > 0.45 &&
      highestWristY < headRefY - 0.1 * torsoLen
    ) {
      celebration = 60 + 32 * clamp01((Math.max(lUp, rUp) - 0.45) / 0.45);
    }
  }

  // 4. Flying / airborne leap / horizontal superman dive (0..100; requires visible legs)
  let flying = 0;
  if (hasLegs && shoulderMid && hipMid) {
    const sameDepthElev =
      sameDepthPeerY2s.length > 0
        ? Math.max(...sameDepthPeerY2s) - primaryBox.y2
        : 0;
    const feetAboveHips =
      minAnkleY !== null && (minAnkleY - hipMid.y) / torsoLen <= 0.08;
    const bothFeetHigh =
      maxAnkleY !== null && (maxAnkleY - hipMid.y) / torsoLen <= 0.55;

    const horizontalFlyingDive =
      torsoAngleDeg >= 58 &&
      boxAspect >= 1.2 &&
      (feetAboveHips || sameDepthElev >= 0.08);
    const verticalAirborneLeap =
      sameDepthElev >= 0.16 &&
      primaryBox.y2 < 0.76 &&
      (bothFeetHigh || minKneeDeg < 118);

    if (horizontalFlyingDive) {
      flying =
        72 +
        28 *
          clamp01(
            0.4 * clamp01((torsoAngleDeg - 58) / 35) +
              0.3 * clamp01((boxAspect - 1.2) / 0.6) +
              0.3 * Math.max(feetAboveHips ? 0.9 : 0, clamp01(sameDepthElev / 0.18)),
          );
    } else if (verticalAirborneLeap) {
      flying =
        68 +
        28 *
          clamp01(
            0.6 * clamp01((sameDepthElev - 0.16) / 0.16) +
              0.4 * (bothFeetHigh ? 1 : clamp01((118 - minKneeDeg) / 45)),
          );
    }
  }

  // 5. Falling / down on the ice / ice pileup (0..100; requires legs & collapsed vertical support)
  let falling = 0;
  if (hasLegs && shoulderMid && hipMid && goalieSave < 55) {
    const noVerticalLegSupport =
      (hipToAnkleDy !== null && hipToAnkleDy < 0.85) ||
      (kneeToAnkleDy !== null &&
        kneeToAnkleDy < 0.3 &&
        hipToKneeDy !== null &&
        hipToKneeDy < 0.48);
    const inverted = torsoAngleDeg >= 85;
    const sprawledLow =
      torsoAngleDeg >= 50 && boxAspect >= 1.12 && noVerticalLegSupport;
    const collapsedIce =
      noVerticalLegSupport &&
      (torsoAngleDeg >= 40 || (hipToKneeDy !== null && hipToKneeDy < 0.22));

    if (inverted || sprawledLow || collapsedIce) {
      const tiltSignal = clamp01((torsoAngleDeg - 38) / 50);
      const collapseRef = hipToAnkleDy ?? (hipToKneeDy !== null ? hipToKneeDy * 1.6 : 0.45);
      const collapseSignal = 1 - clamp01(collapseRef / 0.95);
      const aspectSignal = clamp01((boxAspect - 0.92) / 0.65);
      falling =
        52 + 48 * clamp01(0.45 * tiltSignal + 0.35 * collapseSignal + 0.2 * aspectSignal);
      if (flying >= 68) {
        falling *= 0.72;
      }
    }
  }

  // 6. On skates: vertical skate support under hips (0..100)
  let onSkates = 0;
  if (hasLegs && hipMid) {
    const effectiveLegDrop =
      hipToAnkleDy ?? (hipToKneeDy !== null ? hipToKneeDy * 1.8 : 1.0);
    const legSupport = clamp01((effectiveLegDrop - 0.45) / 0.95);
    const notDownOrAirborne = clamp01(1 - Math.max(falling, flying, goalieSave) / 85);
    onSkates = 100 * clamp01(legSupport * notDownOrAirborne);
  }

  // 7. Skating stride & 8. Shooting / stick reach (0..100)
  const shoulderSpan = bothShoulders
    ? Math.hypot(lShoulder.x - rShoulder.x, lShoulder.y - rShoulder.y)
    : boxWidthPx * 0.42;
  const hipSpan = bothHips
    ? Math.hypot(lHip.x - rHip.x, lHip.y - rHip.y)
    : Math.max(shoulderSpan * 0.78, boxWidthPx * 0.3);
  const refPelvis = Math.max(hipSpan, shoulderSpan * 0.65, boxWidthPx * 0.18);

  const ankleSpread = bothAnkles
    ? Math.hypot(lAnkle.x - rAnkle.x, lAnkle.y - rAnkle.y) / Math.max(1, refPelvis)
    : 0;

  let armExt = 0;
  if (ok(lShoulder) && ok(lWrist)) {
    armExt = Math.max(armExt, Math.abs(lWrist.x - lShoulder.x) / Math.max(1, refPelvis));
  }
  if (ok(rShoulder) && ok(rWrist)) {
    armExt = Math.max(armExt, Math.abs(rWrist.x - rShoulder.x) / Math.max(1, refPelvis));
  }

  let skatingStride = 0;
  let shootingReach = 0;
  if (onSkates >= 30) {
    const kneeSignal = clamp01((162 - minKneeDeg) / 55);
    const spreadSignal = clamp01((ankleSpread - 1.05) / 1.55);
    const leanSignal = clamp01((torsoAngleDeg - 9) / 30);
    skatingStride =
      100 * clamp01(0.38 * kneeSignal + 0.34 * spreadSignal + 0.28 * leanSignal);

    const reachSignal = clamp01((armExt - 0.72) / 1.15);
    shootingReach = 100 * clamp01(0.68 * reachSignal + 0.32 * leanSignal);
  }

  const poseScores: PoseArchetypeScores = {
    onSkates: roundScore(onSkates),
    skatingStride: roundScore(skatingStride),
    shootingReach: roundScore(shootingReach),
    collision: roundScore(collision),
    falling: roundScore(falling),
    flying: roundScore(flying),
    goalieSave: roundScore(goalieSave),
    celebration: roundScore(celebration),
  };

  let poseArchetype: HockeyPoseArchetype;
  if (!hasLegs) {
    poseArchetype = "portrait_upper";
  } else if (poseScores.flying >= 65) {
    poseArchetype = "flying";
  } else if (poseScores.celebration >= 60) {
    poseArchetype = "celebration";
  } else if (poseScores.goalieSave >= 58) {
    poseArchetype = "goalie_save";
  } else if (poseScores.falling >= 50) {
    poseArchetype = "falling";
  } else if (poseScores.collision >= 50) {
    poseArchetype = "collision";
  } else if (
    poseScores.shootingReach >= 55 &&
    poseScores.shootingReach >= poseScores.skatingStride + 5
  ) {
    poseArchetype = "shooting_reach";
  } else if (poseScores.skatingStride >= 38) {
    poseArchetype = "skating_stride";
  } else {
    poseArchetype = "gliding_upright";
  }

  // A deep skating lean alone is normal. Look for a glove catching the fall or
  // arms flung apart with one skate high even before vertical support collapses.
  let offBalance: OffBalanceCue | undefined;
  if (
    shoulderMid && hipMid && bothAnkles &&
    Math.max(lShoulder.score, rShoulder.score) >= 0.5 &&
    Math.max(lHip.score, rHip.score) >= 0.5 &&
    Math.min(lAnkle.score, rAnkle.score) >= 0.4 &&
    goalieSave < 55 && celebration < 60
  ) {
    const possibleContact = collision >= 45;
    const bracing = [lWrist, rWrist].some(
      (w) => ok(w, 0.5) && w.y >= Math.max(lAnkle.y, rAnkle.y) - torsoLen * 0.25,
    );
    const armsApart =
      ok(lWrist, 0.5) && ok(rWrist, 0.5) &&
      Math.abs(lWrist.x - rWrist.x) > 1.6 * torsoLen &&
      Math.min(lWrist.y, rWrist.y) < shoulderMid.y;
    if (poseScores.flying >= 65) {
      offBalance = { kind: "airborne", score: poseScores.flying, possibleContact };
    } else if (poseScores.falling >= 50) {
      offBalance = { kind: "fall", score: poseScores.falling, possibleContact };
    } else if (torsoAngleDeg >= 45 && bracing) {
      offBalance = { kind: "bracing", score: roundScore(torsoAngleDeg), possibleContact };
    } else if (
      torsoAngleDeg >= 32 && armsApart &&
      Math.abs(lAnkle.y - rAnkle.y) >= 0.8 * torsoLen
    ) {
      offBalance = { kind: "stumble", score: roundScore(30 + torsoAngleDeg), possibleContact };
    }
  }

  // Distinct hockey-photojournalism aesthetic tiers per pose archetype
  let aestheticRaw: number;
  switch (poseArchetype) {
    case "flying":
      aestheticRaw = 84 + 14 * (poseScores.flying / 100);
      break;
    case "celebration":
      aestheticRaw = 82 + 14 * (poseScores.celebration / 100);
      break;
    case "goalie_save":
      aestheticRaw = 80 + 15 * (poseScores.goalieSave / 100);
      break;
    case "collision":
      aestheticRaw =
        74 +
        16 * (poseScores.collision / 100) +
        4 * (Math.max(poseScores.falling, poseScores.skatingStride) / 100);
      break;
    case "shooting_reach":
      aestheticRaw = 70 + 20 * (poseScores.shootingReach / 100);
      break;
    case "falling":
      aestheticRaw =
        68 +
        18 * (poseScores.falling / 100) +
        4 * (poseScores.collision / 100);
      break;
    case "skating_stride":
      aestheticRaw = 54 + 30 * (poseScores.skatingStride / 100);
      break;
    case "portrait_upper":
      aestheticRaw = 34 + 34 * clamp01(rawKinematics / 72);
      break;
    case "gliding_upright":
    default:
      aestheticRaw = 14 + 30 * clamp01(rawKinematics / 60);
      break;
  }

  return {
    poseArchetype,
    poseScores,
    ...(offBalance ? { offBalance } : {}),
    poseAestheticScore: roundScore(aestheticRaw, 0, 100),
  };
}

export interface PlayerSharpnessEvaluation extends Partial<FramedPlayerSharpnessResult> {
  subjectSharpnessScore: number | null;
  subjectBackgroundBlurRatio: number | null;
}

/**
 * Secondary pose-guided Player Sharp evaluator: measures sharpness directly on
 * the detected player (head/helmet/eyes + keypoint-guided torso/jersey + pose
 * skeleton silhouette) and compares against outside-player background regions
 * so cameras back-focused on rink boards or spectators are caught reliably.
 */
export function evaluatePlayerSharpnessOnRgba(
  rgba: Uint8ClampedArray,
  imageWidth: number,
  imageHeight: number,
  primaryBox: BoundingBoxNormalized,
  eyeFocusBox: BoundingBoxNormalized | null,
  keypoints: Keypoint2D[],
  eyesVisible: boolean,
  framingType: FramingType,
  excludeBoxes?: BoundingBoxNormalized[],
): PlayerSharpnessEvaluation {
  const { subjectSharpnessScore, subjectBackgroundBlurRatio } =
    computePoseSubjectSharpness(
      rgba,
      imageWidth,
      imageHeight,
      primaryBox,
      keypoints,
      eyeFocusBox,
      excludeBoxes,
    );

  const framed = evaluateFramedPlayerSharpness(
    rgba,
    imageWidth,
    imageHeight,
    primaryBox,
    eyeFocusBox,
    keypoints,
    eyesVisible,
    framingType,
  );

  return {
    subjectSharpnessScore,
    subjectBackgroundBlurRatio,
    ...(framed ?? {}),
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
  options?: { includePlayerSharpness?: boolean },
): Layer2PoseAnalysis {
  const includePlayerSharpness = options?.includePlayerSharpness ?? true;
  const validDetections = detections.filter(
    (d) =>
      d &&
      d.box &&
      d.box.x2 - d.box.x1 > 1e-4 &&
      d.box.y2 - d.box.y1 > 1e-4,
  );
  const referees = new Set<PoseDetection>();
  const players: PoseDetection[] = [];
  for (const d of validDetections) {
    if (rgbaOptional && hasRefereeStripes(rgbaOptional, imageWidth, imageHeight, d.keypoints)) {
      referees.add(d);
    } else {
      players.push(d);
    }
  }

  if (players.length === 0) {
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
      poseArchetype: "unknown",
      poseScores: emptyPoseScores(),
      poseAestheticScore: 0,
    };
  }

  const primary = selectPrimarySubject(players, rgbaOptional, imageWidth, imageHeight);
  const otherPlayerBoxes: SecondaryPlayerBox[] = [
    ...players
      .filter((d) => d !== primary)
      .map((d) => ({
        box: {
          x1: clamp01(d.box.x1),
          y1: clamp01(d.box.y1),
          x2: clamp01(d.box.x2),
          y2: clamp01(d.box.y2),
        },
        score: d.score,
      })),
    ...[...referees].map((d) => ({
      box: {
        x1: clamp01(d.box.x1),
        y1: clamp01(d.box.y1),
        x2: clamp01(d.box.x2),
        y2: clamp01(d.box.y2),
      },
      score: d.score,
      isReferee: true,
    })),
  ]
    .sort((a, b) => {
      const areaA = (a.box.x2 - a.box.x1) * (a.box.y2 - a.box.y1);
      const areaB = (b.box.x2 - b.box.x1) * (b.box.y2 - b.box.y1);
      return b.score * areaB - a.score * areaA;
    })
    .slice(0, 6);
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
  const playerExposureScore = rgbaOptional
    ? measurePlayerExposure(
        rgbaOptional,
        imageWidth,
        imageHeight,
        normalizedKeypoints,
        faceOrientation === "away" ? null : eyeFocusBox,
      )
    : null;

  const rawKinematics = evaluateMovementKinematics(
    primaryBox,
    normalizedKeypoints,
    imageWidth,
    imageHeight,
  );

  const { poseArchetype, poseScores, poseAestheticScore, offBalance } =
    evaluateHockeyPoseArchetypes(
      primaryBox,
      normalizedKeypoints,
      players,
      imageWidth,
      imageHeight,
      rawKinematics,
    );

  // Blend classic joint kinematics with archetype-aware hockey photojournalism aesthetics
  const poseMovementScore = roundScore(
    0.55 * poseAestheticScore + 0.45 * rawKinematics,
    0,
    100,
  );

  const { framingType, framingScore } = evaluateFraming(
    primaryBox,
    normalizedKeypoints,
    faceOrientation,
  );

  const sharpnessEval: PlayerSharpnessEvaluation =
    rgbaOptional && includePlayerSharpness
      ? evaluatePlayerSharpnessOnRgba(
          rgbaOptional,
          imageWidth,
          imageHeight,
          primaryBox,
          eyeFocusBox,
          normalizedKeypoints,
          eyesVisible,
          framingType,
        )
      : { subjectSharpnessScore: null, subjectBackgroundBlurRatio: null };

  // Multi-subject group interaction analysis when 2+ non-referee players are present
  let groupInteraction = null;
  if (players.length >= 2) {
    const allPlayerBoxes = players.map((d) => ({
      x1: clamp01(d.box.x1),
      y1: clamp01(d.box.y1),
      x2: clamp01(d.box.x2),
      y2: clamp01(d.box.y2),
    }));
    const toSubjectSharpness = (ev: PlayerSharpnessEvaluation, checked: boolean): SubjectSharpnessMetrics => ({
      playerSharpnessScore: ev.playerSharpnessScore ?? null,
      headSharpnessScore: ev.headSharpnessScore ?? null,
      eyeDetailScore: ev.eyeDetailScore ?? null,
      torsoSharpnessScore: ev.torsoSharpnessScore ?? null,
      subjectSharpnessScore: ev.subjectSharpnessScore ?? null,
      subjectFocusRatio: ev.subjectFocusRatio ?? null,
      subjectBackgroundBlurRatio: ev.subjectBackgroundBlurRatio ?? null,
      playerFocusQuality: ev.playerFocusQuality ?? null,
      sharpnessChecked: checked,
    });

    const candidates: GroupCandidateInput[] = players.map((det, detIdx) => {
      if (det === primary) {
        return {
          detectionIndex: detIdx,
          box: primaryBox,
          score: det.score,
          keypoints: normalizedKeypoints,
          eyeFocusBox,
          jerseyCropBox,
          faceEyeScore,
          eyesVisible,
          faceOrientation,
          framingType,
          poseArchetype,
          poseMovementScore,
          poseAestheticScore,
          jerseyColor,
          playerExposureScore,
          sharpness: toSubjectSharpness(sharpnessEval, Boolean(rgbaOptional && includePlayerSharpness)),
          isPrimary: true,
        };
      }
      const box: BoundingBoxNormalized = {
        x1: clamp01(det.box.x1),
        y1: clamp01(det.box.y1),
        x2: clamp01(det.box.x2),
        y2: clamp01(det.box.y2),
      };
      const kps: Keypoint2D[] = Array.from(
        { length: NUM_COCO_KEYPOINTS },
        (_, i) => getKeypoint(det.keypoints, i),
      );
      const eyeBox = computeEyeFocusBox(box, kps);
      const jBox = computeJerseyCropBox(box, kps);
      const face = evaluateFaceAndEyes(kps, eyeBox, imageWidth, imageHeight, rgbaOptional);
      const jColor = rgbaOptional ? measureJerseyColor(rgbaOptional, imageWidth, imageHeight, kps) : null;
      const pExp = rgbaOptional
        ? measurePlayerExposure(
            rgbaOptional,
            imageWidth,
            imageHeight,
            kps,
            face.faceOrientation === "away" ? null : eyeBox,
          )
        : null;
      const kin = evaluateMovementKinematics(box, kps, imageWidth, imageHeight);
      const arch = evaluateHockeyPoseArchetypes(box, kps, players, imageWidth, imageHeight, kin);
      const mov = roundScore(0.55 * arch.poseAestheticScore + 0.45 * kin, 0, 100);
      const fr = evaluateFraming(box, kps, face.faceOrientation);
      const subSharpEval: PlayerSharpnessEvaluation =
        rgbaOptional && includePlayerSharpness
          ? evaluatePlayerSharpnessOnRgba(
              rgbaOptional,
              imageWidth,
              imageHeight,
              box,
              eyeBox,
              kps,
              face.eyesVisible,
              fr.framingType,
              allPlayerBoxes,
            )
          : { subjectSharpnessScore: null, subjectBackgroundBlurRatio: null };

      return {
        detectionIndex: detIdx,
        box,
        score: det.score,
        keypoints: kps,
        eyeFocusBox: eyeBox,
        jerseyCropBox: jBox,
        faceEyeScore: face.faceEyeScore,
        eyesVisible: face.eyesVisible,
        faceOrientation: face.faceOrientation,
        framingType: fr.framingType,
        poseArchetype: arch.poseArchetype,
        poseMovementScore: mov,
        poseAestheticScore: arch.poseAestheticScore,
        jerseyColor: jColor,
        playerExposureScore: pExp,
        sharpness: toSubjectSharpness(subSharpEval, Boolean(rgbaOptional && includePlayerSharpness)),
        isPrimary: false,
      };
    });

    groupInteraction = analyzeGroupInteraction({
      candidates,
      refereeCount: referees.size,
      imageWidth,
      imageHeight,
    });
  }

  // Retain up to MAX_CANDIDATE_POSES non-referee candidate poses (primary at index 0,
  // secondary players sorted by score * area) so Panoramic Action and Group Interaction
  // share RTMO-l skeletons without re-running pose inference.
  const imgAspect = imageWidth > 0 && imageHeight > 0 ? imageWidth / imageHeight : 1.5;
  const secondarySorted = players
    .filter((d) => d !== primary)
    .sort((a, b) => {
      const areaA = Math.max(0, a.box.x2 - a.box.x1) * Math.max(0, a.box.y2 - a.box.y1);
      const areaB = Math.max(0, b.box.x2 - b.box.x1) * Math.max(0, b.box.y2 - b.box.y1);
      return b.score * areaB - a.score * areaA;
    })
    .slice(0, MAX_CANDIDATE_POSES - 1);

  const candidatePoses: CandidatePlayerPose[] = [
    {
      detectionIndex: 0,
      box: primaryBox,
      score: primary.score,
      keypoints: normalizedKeypoints,
      jerseyColor,
      shootingReachScore: poseScores.shootingReach,
      goalieSaveScore: poseScores.goalieSave,
      ...(offBalance ? { offBalance } : {}),
      facingDirX: computeFacingDirectionX(normalizedKeypoints, primaryBox, imgAspect),
      sharpnessPreview:
        sharpnessEval.playerSharpnessScore ?? sharpnessEval.subjectSharpnessScore ?? null,
    },
    ...secondarySorted.map((det, idx): CandidatePlayerPose => {
      const box: BoundingBoxNormalized = {
        x1: clamp01(det.box.x1),
        y1: clamp01(det.box.y1),
        x2: clamp01(det.box.x2),
        y2: clamp01(det.box.y2),
      };
      const kps: Keypoint2D[] = Array.from(
        { length: NUM_COCO_KEYPOINTS },
        (_, i) => getKeypoint(det.keypoints, i),
      );
      const secKinematics = evaluateMovementKinematics(box, kps, imageWidth, imageHeight);
      const secArchetypes = evaluateHockeyPoseArchetypes(
        box,
        kps,
        players,
        imageWidth,
        imageHeight,
        secKinematics,
      );
      const secJersey = rgbaOptional
        ? measureJerseyColor(rgbaOptional, imageWidth, imageHeight, kps)
        : null;
      return {
        detectionIndex: idx + 1,
        box,
        score: det.score,
        keypoints: kps,
        jerseyColor: secJersey,
        shootingReachScore: secArchetypes.poseScores.shootingReach,
        goalieSaveScore: secArchetypes.poseScores.goalieSave,
        ...(secArchetypes.offBalance ? { offBalance: secArchetypes.offBalance } : {}),
        facingDirX: computeFacingDirectionX(kps, box, imgAspect),
      };
    }),
  ];

  return {
    playerCount: players.length,
    primarySubjectBox: primaryBox,
    jerseyCropBox,
    eyeFocusBox,
    primaryKeypoints: normalizedKeypoints,
    ...(otherPlayerBoxes.length > 0 ? { otherPlayerBoxes } : {}),
    ...(groupInteraction ? { groupInteraction } : {}),
    ...(candidatePoses.length > 0 ? { candidatePoses } : {}),
    ...sharpnessEval,
    faceEyeScore,
    eyesVisible,
    faceOrientation,
    poseMovementScore,
    framingType,
    framingScore,
    jerseyColor,
    playerExposureScore,
    poseArchetype,
    poseScores,
    poseAestheticScore,
  };
}
