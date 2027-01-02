import type {
  HockeyDetection,
  HockeyDetectionShadow,
  HockeyDetectorId,
  HockeyDetectorModel,
} from "../types";

/** Bump when preprocessing, decoding or stored fields change so cached results rerun. */
export const HOCKEY_DETECTION_VERSION = 1;
export const HOCKEY_DETECTOR_INPUT_SIZE = 640;
export const HOCKEY_DETECTOR_SCORE_THRESHOLD = 0.25;
const DEFAULT_MAX_DETECTIONS = 300;
const LETTERBOX_PAD = 114 / 255;

const digits = Array.from({ length: 10 }, (_, digit) => String(digit));

/**
 * Class order of the Hockey-Vision exports in `evaluation/hockey-models.json`. The rink
 * model's seven class names were not verified, so they stay numbered.
 */
export const HOCKEY_DETECTOR_CLASSES: Record<HockeyDetectorId, readonly string[]> = {
  "hockey-vision-puck": ["puck"],
  "hockey-vision-player": ["goalie_a", "goalie_b", "puck", "referee", "team_a_player", "team_b_player"],
  "hockey-vision-jersey-digits": digits,
  "hockey-vision-rink": Array.from({ length: 7 }, (_, i) => `rink_${i}`),
  "hockey-vision-faceoff-dots": ["faceoff_dot"],
};

export interface LetterboxedInput {
  /** RGB planes, 0..1, `[3, size, size]`. */
  data: Float32Array;
  size: number;
  scale: number;
  padX: number;
  padY: number;
}

/**
 * Matches Ultralytics' centered `LetterBox`: bilinear resize to fit, gray (114) padding,
 * and the same rounding of the offsets so boxes map back exactly.
 */
export function letterboxRgba(
  rgba: ArrayLike<number>,
  width: number,
  height: number,
  size = HOCKEY_DETECTOR_INPUT_SIZE,
): LetterboxedInput {
  if (!Number.isSafeInteger(width) || width <= 0 || !Number.isSafeInteger(height) || height <= 0) {
    throw new Error("Image dimensions must be positive integers.");
  }
  if (rgba.length < width * height * 4) throw new Error("RGBA data is smaller than the image.");
  const scale = Math.min(size / width, size / height);
  const scaledWidth = Math.max(1, Math.round(width * scale));
  const scaledHeight = Math.max(1, Math.round(height * scale));
  const padX = Math.max(0, Math.round((size - scaledWidth) / 2 - 0.1));
  const padY = Math.max(0, Math.round((size - scaledHeight) / 2 - 0.1));
  const plane = size * size;
  const data = new Float32Array(3 * plane).fill(LETTERBOX_PAD);
  const xRatio = width / scaledWidth;
  const yRatio = height / scaledHeight;

  for (let y = 0; y < scaledHeight; y++) {
    const sy = Math.min(height - 1, Math.max(0, (y + 0.5) * yRatio - 0.5));
    const y0 = Math.floor(sy);
    const y1 = Math.min(height - 1, y0 + 1);
    const fy = sy - y0;
    const row = (padY + y) * size + padX;
    for (let x = 0; x < scaledWidth; x++) {
      const sx = Math.min(width - 1, Math.max(0, (x + 0.5) * xRatio - 0.5));
      const x0 = Math.floor(sx);
      const x1 = Math.min(width - 1, x0 + 1);
      const fx = sx - x0;
      const i00 = (y0 * width + x0) * 4;
      const i01 = (y0 * width + x1) * 4;
      const i10 = (y1 * width + x0) * 4;
      const i11 = (y1 * width + x1) * 4;
      for (let c = 0; c < 3; c++) {
        const top = rgba[i00 + c]! + (rgba[i01 + c]! - rgba[i00 + c]!) * fx;
        const bottom = rgba[i10 + c]! + (rgba[i11 + c]! - rgba[i10 + c]!) * fx;
        data[c * plane + row + x] = (top + (bottom - top) * fy) / 255;
      }
    }
  }
  return { data, size, scale, padX, padY };
}

export interface YoloOutputTensor {
  dims: readonly number[];
  data: ArrayLike<number>;
}

export interface Yolo26DecodeOptions {
  sourceWidth: number;
  sourceHeight: number;
  scale: number;
  padX: number;
  padY: number;
  maxDet?: number;
  batchIndex?: number;
  scoreThreshold?: number;
}

export interface Yolo26Candidate {
  anchorIndex: number;
  classIndex: number;
  score: number;
  /** xyxy in source pixels. */
  box: [number, number, number, number];
}

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

/**
 * Decodes the raw one-to-one YOLO26 head exported before TopK: xyxy boxes in letterbox
 * pixels followed by sigmoid class probabilities. Reproduces Ultralytics' two-step TopK
 * (best anchors, then anchor-class pairs), so no NMS is applied.
 */
export function decodeYolo26Detections(
  output: YoloOutputTensor,
  options: Yolo26DecodeOptions,
): Yolo26Candidate[] {
  assert(output && Array.isArray(output.dims) && output.dims.length === 3,
    "Expected a YOLO26 output tensor with [batch, anchors, 4 + classes] dimensions.");
  const [batchSize, anchorCount, columns] = output.dims as [number, number, number];
  assert(output.data && Number.isSafeInteger(batchSize) && batchSize > 0 &&
    Number.isSafeInteger(anchorCount) && anchorCount > 0 &&
    Number.isSafeInteger(columns) && columns > 4,
  "YOLO26 output dimensions must contain a batch, anchors, and at least one class.");
  assert(output.data.length === batchSize * anchorCount * columns,
    "YOLO26 output data length does not match its dimensions.");

  const {
    sourceWidth, sourceHeight, scale, padX, padY,
    maxDet = DEFAULT_MAX_DETECTIONS, batchIndex = 0, scoreThreshold = 0,
  } = options;
  assert(Number.isSafeInteger(sourceWidth) && sourceWidth > 0 &&
    Number.isSafeInteger(sourceHeight) && sourceHeight > 0,
  "sourceWidth and sourceHeight must be positive integers.");
  assert(Number.isFinite(scale) && scale > 0 && Number.isFinite(padX) && padX >= 0 &&
    Number.isFinite(padY) && padY >= 0,
  "Letterbox scale must be positive and padding must be non-negative.");
  assert(Number.isSafeInteger(maxDet) && maxDet > 0, "maxDet must be a positive integer.");
  assert(Number.isSafeInteger(batchIndex) && batchIndex >= 0 && batchIndex < batchSize,
    "batchIndex is outside the output tensor.");
  assert(Number.isFinite(scoreThreshold) && scoreThreshold >= 0 && scoreThreshold <= 1,
    "scoreThreshold must be between 0 and 1.");

  const { data } = output;
  const classCount = columns - 4;
  const batchOffset = batchIndex * anchorCount * columns;
  const anchors: Array<{ anchorIndex: number; maxScore: number }> = [];
  for (let anchorIndex = 0; anchorIndex < anchorCount; anchorIndex++) {
    const offset = batchOffset + anchorIndex * columns;
    let maxScore = -Infinity;
    let valid = true;
    for (let classIndex = 0; classIndex < classCount; classIndex++) {
      const score = data[offset + 4 + classIndex]!;
      if (!Number.isFinite(score)) {
        valid = false;
        break;
      }
      maxScore = Math.max(maxScore, score);
    }
    if (valid) anchors.push({ anchorIndex, maxScore });
  }
  anchors.sort((a, b) => b.maxScore - a.maxScore || a.anchorIndex - b.anchorIndex);

  const clampTo = (value: number, max: number) => Math.max(0, Math.min(max, value));
  const candidates: Yolo26Candidate[] = [];
  for (const { anchorIndex } of anchors.slice(0, maxDet)) {
    const offset = batchOffset + anchorIndex * columns;
    const raw = [data[offset]!, data[offset + 1]!, data[offset + 2]!, data[offset + 3]!];
    if (!raw.every(Number.isFinite)) continue;
    const box: Yolo26Candidate["box"] = [
      clampTo((raw[0]! - padX) / scale, sourceWidth),
      clampTo((raw[1]! - padY) / scale, sourceHeight),
      clampTo((raw[2]! - padX) / scale, sourceWidth),
      clampTo((raw[3]! - padY) / scale, sourceHeight),
    ];
    if (box[2] <= box[0] || box[3] <= box[1]) continue;
    for (let classIndex = 0; classIndex < classCount; classIndex++) {
      candidates.push({ anchorIndex, classIndex, score: data[offset + 4 + classIndex]!, box });
    }
  }
  candidates.sort((a, b) =>
    b.score - a.score || a.anchorIndex - b.anchorIndex || a.classIndex - b.classIndex);
  return candidates
    .slice(0, maxDet)
    .filter((candidate) => candidate.score >= scoreThreshold)
    .map((candidate) => ({ ...candidate, box: [...candidate.box] }));
}

const round4 = (value: number) => Math.round(value * 10_000) / 10_000;

/** Decodes one detector's output into compact, normalized detections on the source image. */
export function decodeHockeyDetections(
  detectorId: HockeyDetectorId,
  output: YoloOutputTensor,
  options: Yolo26DecodeOptions,
): HockeyDetection[] {
  const labels = HOCKEY_DETECTOR_CLASSES[detectorId];
  const columns = output.dims[2];
  if (columns !== labels.length + 4) {
    throw new Error(`${detectorId} returned ${columns} columns; expected ${labels.length + 4}.`);
  }
  const { sourceWidth, sourceHeight } = options;
  return decodeYolo26Detections(output, {
    scoreThreshold: HOCKEY_DETECTOR_SCORE_THRESHOLD,
    ...options,
  }).map(({ classIndex, score, box }) => ({
    label: labels[classIndex]!,
    score: round4(score),
    box: {
      x1: round4(box[0] / sourceWidth),
      y1: round4(box[1] / sourceHeight),
      x2: round4(box[2] / sourceWidth),
      y2: round4(box[3] / sourceHeight),
    },
  }));
}

/** True when this photo already holds current results from the same detector graph. */
export function hasHockeyDetections(
  shadow: HockeyDetectionShadow | undefined,
  model: HockeyDetectorModel,
): boolean {
  return shadow?.version === HOCKEY_DETECTION_VERSION &&
    shadow.models.some((entry) => entry.detectorId === model.id && entry.url === model.url);
}

export function withHockeyDetections(
  shadow: HockeyDetectionShadow | undefined,
  model: HockeyDetectorModel,
  detections: HockeyDetection[],
): HockeyDetectionShadow {
  const kept = shadow?.version === HOCKEY_DETECTION_VERSION
    ? shadow.models.filter((entry) => entry.detectorId !== model.id)
    : [];
  return {
    version: HOCKEY_DETECTION_VERSION,
    models: [...kept, { detectorId: model.id, url: model.url, detections }],
  };
}
