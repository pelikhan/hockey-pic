import {
  AutoModel,
  AutoProcessor,
  RawImage,
  type PreTrainedModel,
  type Processor,
  type ProgressCallback,
  type ProgressInfo,
} from "@huggingface/transformers";

import type {
  BoundingBoxNormalized,
  Keypoint2D,
  PoseDetection,
} from "../types";
import { configureTransformersEnv, probeWebGpuCapabilities, type ModelProgressCallback } from "./inferenceStack";

const NUM_COCO_KEYPOINTS = 17;
const VITPOSE_TARGET_ASPECT = 192 / 256; // 3:4 width:height for 256x192 input

export const VITPOSE_REFINEMENT_MODELS = {
  basePlus: "onnx-community/vitpose-plus-base-ONNX",
  baseSimple: "onnx-community/vitpose-base-simple",
  smallPlus: "onnx-community/vitpose-plus-small-ONNX",
} as const;

export const DEFAULT_VITPOSE_REFINEMENT_MODEL_ID = VITPOSE_REFINEMENT_MODELS.basePlus;

export interface VitPoseCropResult {
  /** Exact pixel-aligned normalized box `[0, 1]` corresponding to the cropped image. */
  cropBox: BoundingBoxNormalized;
  /** Integer pixel coordinates inside the source image `[x0, y0, x1, y1)`. */
  pixelRect: { x0: number; y0: number; x1: number; y1: number };
}

export interface VitPoseRefinementOptions {
  modelId?: string;
  /** Maximum number of prominent skaters to refine per photo (default 3). */
  maxDetections?: number;
  /** Optional prioritized detection indices (e.g., panoramic shooter + goalie) refined first. */
  priorityIndices?: number[];
  /** Expansion factor around each Stage-1 person box before fitting 3:4 aspect (default 1.25). */
  paddingScale?: number;
  /** Minimum refined keypoint confidence required to overwrite a Stage-1 keypoint (default 0.15). */
  minRefinedScore?: number;
  /** When true, only load ViTPose on WebGPU (skipping slow CPU/WASM fallback). */
  gpuOnly?: boolean;
  onProgress?: ModelProgressCallback;
}

const FRONT_FACE_VISIBILITY_FLOOR = 0.12;

export type VitPoseRuntimeDevice = "webgpu" | "wasm" | "cpu";

interface VitPoseSession {
  modelId: string;
  device: VitPoseRuntimeDevice;
  dtype: "fp16" | "fp32" | "q8" | "q4f16";
  model: PreTrainedModel;
  processor: Processor;
  supportsBatch?: boolean;
}

function defaultCpuFallbackDevice(): "wasm" | "cpu" {
  const proc = (globalThis as { process?: { release?: { name?: string } } }).process;
  return proc?.release?.name === "node" ? "cpu" : "wasm";
}

let activeVitPoseSession: VitPoseSession | null = null;
const failedVitPoseLoads = new Map<string, string>();

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

function disposeTensorBag(bag: Record<string, unknown> | null | undefined): void {
  if (!bag) return;
  for (const val of Object.values(bag)) {
    const disposable = val as { dispose?: () => void } | null;
    if (disposable && typeof disposable.dispose === "function") {
      try {
        disposable.dispose();
      } catch {
        // Ignore double-dispose
      }
    }
  }
}

function createVitPoseProgressBridge(
  modelId: string,
  onProgress?: ModelProgressCallback,
): ProgressCallback | undefined {
  if (!onProgress) return undefined;
  return (info: ProgressInfo) => {
    if (info.status === "download") {
      onProgress(modelId, 0, `Loading ${info.file ?? modelId}...`, undefined,
        info.file ? { file: info.file, status: "start", percent: null } : undefined);
    } else if (info.status === "progress") {
      const pct = info.total > 0 && Number.isFinite(info.progress) ? Math.max(0, Math.min(100, Math.round(info.progress))) : null;
      onProgress(modelId, pct ?? 0, `Loading ${info.file ?? modelId}`, undefined,
        info.file ? { file: info.file, status: "progress", percent: pct } : undefined);
    } else if (info.status === "done" && info.file) {
      onProgress(modelId, 100, `Loading ${info.file}`, undefined,
        { file: info.file, status: "done", percent: 100 });
    } else if (info.status === "ready") {
      onProgress(modelId, 100, `${modelId} ready`, undefined, { status: "reset" });
    }
  };
}

/**
 * Selects the ordered dtype fallback list for loading a ViTPose ONNX model.
 * Guards against `onnx-community/vitpose-plus-huge-ONNX`, whose `model_fp16.onnx`
 * upload on Hugging Face is 0 bytes and whose fp32 weights exceed 3.5 GB.
 */
export function selectVitPoseLoadCandidates(
  modelId: string,
  webgpuAvailable: boolean,
  fp16Supported: boolean,
  gpuOnly = false,
  cpuDevice: "wasm" | "cpu" = "wasm",
): Array<{ device: VitPoseRuntimeDevice; dtype: "fp16" | "fp32" | "q8" | "q4f16" }> {
  const isBrokenHugeFp16 = /vitpose-plus-huge/i.test(modelId);
  const candidates: Array<{
    device: VitPoseRuntimeDevice;
    dtype: "fp16" | "fp32" | "q8" | "q4f16";
  }> = [];

  if (webgpuAvailable) {
    if (isBrokenHugeFp16) {
      candidates.push({ device: "webgpu", dtype: "q4f16" });
    } else {
      if (fp16Supported) {
        candidates.push({ device: "webgpu", dtype: "fp16" });
      }
      candidates.push({ device: "webgpu", dtype: "fp32" });
    }
  }

  if (!gpuOnly) {
    if (isBrokenHugeFp16) {
      candidates.push({ device: cpuDevice, dtype: "q8" });
    } else {
      candidates.push({ device: cpuDevice, dtype: "q8" });
      candidates.push({ device: cpuDevice, dtype: "fp32" });
    }
  }

  return candidates;
}

/**
 * Expands a normalized Stage-1 person box by `paddingScale` and adjusts its pixel aspect
 * ratio to `3:4` (`192:256`) centered on the player. Snaps to exact integer pixel bounds
 * so heatmap coordinates map back without aspect distortion even near frame borders.
 */
export function computeVitPoseCropBox(
  box: BoundingBoxNormalized,
  imageWidth: number,
  imageHeight: number,
  paddingScale = 1.25,
): VitPoseCropResult | null {
  const w = Math.floor(imageWidth);
  const h = Math.floor(imageHeight);
  if (w < 4 || h < 4) return null;

  const bx1 = clamp01(box.x1) * w;
  const by1 = clamp01(box.y1) * h;
  const bx2 = clamp01(box.x2) * w;
  const by2 = clamp01(box.y2) * h;
  const bw = bx2 - bx1;
  const bh = by2 - by1;
  if (bw < 2 || bh < 2) return null;

  const cx = (bx1 + bx2) * 0.5;
  const cy = (by1 + by2) * 0.5;
  const scale = Number.isFinite(paddingScale) && paddingScale > 0 ? paddingScale : 1.25;

  let cropW = bw * scale;
  let cropH = bh * scale;
  if (cropW / cropH > VITPOSE_TARGET_ASPECT) {
    cropH = cropW / VITPOSE_TARGET_ASPECT;
  } else {
    cropW = cropH * VITPOSE_TARGET_ASPECT;
  }

  const x0 = clamp(Math.floor(cx - cropW * 0.5), 0, w - 2);
  const y0 = clamp(Math.floor(cy - cropH * 0.5), 0, h - 2);
  const x1 = clamp(Math.ceil(cx + cropW * 0.5), x0 + 2, w);
  const y1 = clamp(Math.ceil(cy + cropH * 0.5), y0 + 2, h);

  return {
    cropBox: {
      x1: x0 / w,
      y1: y0 / h,
      x2: x1 / w,
      y2: y1 / h,
    },
    pixelRect: { x0, y0, x1, y1 },
  };
}

/**
 * Pure TypedArray sub-rectangle crop on a `RawImage` using exact integer pixel bounds.
 */
export function cropRawImagePixelRect(
  image: RawImage,
  rect: { x0: number; y0: number; x1: number; y1: number },
): RawImage | null {
  const w = image.width;
  const h = image.height;
  const c = image.channels;
  const x0 = clamp(Math.floor(rect.x0), 0, w - 1);
  const y0 = clamp(Math.floor(rect.y0), 0, h - 1);
  const x1 = clamp(Math.ceil(rect.x1), x0 + 1, w);
  const y1 = clamp(Math.ceil(rect.y1), y0 + 1, h);
  const cropW = x1 - x0;
  const cropH = y1 - y0;
  if (cropW < 2 || cropH < 2) return null;

  const src = image.data;
  const dst = new Uint8ClampedArray(cropW * cropH * c);
  for (let row = 0; row < cropH; row++) {
    const srcStart = ((y0 + row) * w + x0) * c;
    dst.set(src.subarray(srcStart, srcStart + cropW * c), row * cropW * c);
  }
  return new RawImage(dst, cropW, cropH, c);
}

/**
 * Decodes ViTPose `[batch, 17, 64, 48]` heatmaps into full-image normalized COCO-17 keypoints.
 *
 * Bypasses `@huggingface/transformers@4.3.2`'s `VitPoseImageProcessor.post_process_pose_estimation`,
 * which uses a global weighted center-of-mass and omits crop box origin offsets.
 * Uses per-keypoint argmax + standard quarter-pixel neighbor refinement mapped through `cropBox`.
 */
export function decodeVitPoseHeatmaps(
  heatmaps: Float32Array | number[],
  numKeypoints: number,
  heatmapHeight: number,
  heatmapWidth: number,
  cropBox: BoundingBoxNormalized,
  batchIndex = 0,
): Keypoint2D[] {
  const kpCount = Math.min(NUM_COCO_KEYPOINTS, Math.max(0, Math.floor(numKeypoints)));
  const hh = Math.floor(heatmapHeight);
  const hw = Math.floor(heatmapWidth);
  const planeSize = hh * hw;
  const batchStride = Math.max(0, Math.floor(numKeypoints)) * planeSize;
  const batchOffset = batchIndex * batchStride;

  if (
    kpCount === 0 ||
    hh <= 0 ||
    hw <= 0 ||
    batchIndex < 0 ||
    heatmaps.length < batchOffset + kpCount * planeSize
  ) {
    return Array.from({ length: NUM_COCO_KEYPOINTS }, () => ({ x: 0, y: 0, score: 0 }));
  }

  const boxW = Math.max(0, cropBox.x2 - cropBox.x1);
  const boxH = Math.max(0, cropBox.y2 - cropBox.y1);
  const keypoints: Keypoint2D[] = [];

  for (let k = 0; k < NUM_COCO_KEYPOINTS; k++) {
    if (k >= kpCount) {
      keypoints.push({ x: 0, y: 0, score: 0 });
      continue;
    }

    const base = batchOffset + k * planeSize;
    let bestIdx = 0;
    let bestVal = -Infinity;

    for (let i = 0; i < planeSize; i++) {
      const v = heatmaps[base + i] ?? -Infinity;
      if (Number.isFinite(v) && v > bestVal) {
        bestVal = v;
        bestIdx = i;
      }
    }

    if (!Number.isFinite(bestVal) || bestVal <= 0) {
      keypoints.push({ x: 0, y: 0, score: 0 });
      continue;
    }

    const py = Math.floor(bestIdx / hw);
    const px = bestIdx - py * hw;

    // Quarter-pixel local peak refinement toward stronger adjacent neighbor (ViTPose/MMPose standard)
    let subX = px;
    let subY = py;
    if (px > 0 && px < hw - 1) {
      const left = heatmaps[base + py * hw + (px - 1)] ?? 0;
      const right = heatmaps[base + py * hw + (px + 1)] ?? 0;
      if (right > left) subX += 0.25;
      else if (left > right) subX -= 0.25;
    }
    if (py > 0 && py < hh - 1) {
      const up = heatmaps[base + (py - 1) * hw + px] ?? 0;
      const down = heatmaps[base + (py + 1) * hw + px] ?? 0;
      if (down > up) subY += 0.25;
      else if (up > down) subY -= 0.25;
    }

    const normX = (subX + 0.5) / hw;
    const normY = (subY + 0.5) / hh;

    keypoints.push({
      x: clamp01(cropBox.x1 + normX * boxW),
      y: clamp01(cropBox.y1 + normY * boxH),
      score: clamp01(bestVal),
    });
  }

  return keypoints;
}

/**
 * Picks up to `maxDetections` indices of the most prominent skaters to refine with ViTPose,
 * prioritizing large, central, high-confidence subjects over distant bench/crowd figures.
 */
export function selectDetectionsForVitPoseRefinement(
  detections: PoseDetection[],
  maxDetections = 3,
  priorityIndices?: number[],
): number[] {
  const limit = Math.max(0, Math.floor(maxDetections));
  if (limit === 0 || detections.length === 0) return [];

  const selected: number[] = [];
  const seen = new Set<number>();
  if (Array.isArray(priorityIndices)) {
    for (const rawIdx of priorityIndices) {
      const idx = Math.floor(rawIdx);
      if (idx >= 0 && idx < detections.length && !seen.has(idx)) {
        seen.add(idx);
        selected.push(idx);
        if (selected.length >= limit) return selected;
      }
    }
  }

  const ranked = detections.map((det, idx) => {
    const bw = Math.max(0, det.box.x2 - det.box.x1);
    const bh = Math.max(0, det.box.y2 - det.box.y1);
    const area = bw * bh;
    const cx = (det.box.x1 + det.box.x2) * 0.5;
    const cy = (det.box.y1 + det.box.y2) * 0.5;
    const centerDist = Math.hypot(cx - 0.5, cy - 0.5);
    const centerWeight = Math.max(0.35, 1 - centerDist * 0.85);
    const prominence = area * centerWeight * Math.max(0.1, det.score);
    return { idx, prominence };
  });

  ranked.sort((a, b) => b.prominence - a.prominence);
  for (const item of ranked) {
    if (seen.has(item.idx)) continue;
    seen.add(item.idx);
    selected.push(item.idx);
    if (selected.length >= limit) break;
  }
  return selected;
}

/**
 * Merges ViTPose-refined keypoints into a Stage-1 `PoseDetection`, keeping Stage-1's
 * bounding box and score while falling back per-keypoint when ViTPose is unconfident.
 *
 * For front-face keypoints (nose, left/right eye: indices 0..2), ViTPose's Gaussian heatmaps
 * can remain elevated (0.45–0.90) even on backs of helmets; preserve Stage-1's calibrated
 * occlusion score whenever Stage-1 indicates that facial point is hidden (`< 0.12`).
 */
export function mergeRefinedKeypoints(
  original: PoseDetection,
  refined: Keypoint2D[],
  minRefinedScore = 0.15,
): PoseDetection {
  const keypoints: Keypoint2D[] = Array.from({ length: NUM_COCO_KEYPOINTS }, (_, k) => {
    const orig = original.keypoints[k] ?? { x: 0, y: 0, score: 0 };
    const next = refined[k];
    if (
      next &&
      Number.isFinite(next.x) &&
      Number.isFinite(next.y) &&
      Number.isFinite(next.score) &&
      next.score >= minRefinedScore
    ) {
      if (k <= 2 && orig.score < FRONT_FACE_VISIBILITY_FLOOR) {
        return orig;
      }
      return {
        x: clamp01(next.x),
        y: clamp01(next.y),
        score: clamp01(next.score),
      };
    }
    return orig;
  });

  return {
    box: original.box,
    score: original.score,
    keypoints,
  };
}

export function hasActiveVitPoseRefinementSession(): boolean {
  return activeVitPoseSession !== null;
}

export async function unloadVitPoseRefinementSession(): Promise<void> {
  failedVitPoseLoads.clear();
  if (!activeVitPoseSession) return;
  const session = activeVitPoseSession;
  activeVitPoseSession = null;
  const disposable = session.model as unknown as { dispose?: () => Promise<void> | void };
  if (typeof disposable.dispose === "function") {
    try {
      await disposable.dispose();
    } catch {
      // Ignore dispose errors
    }
  }
}

async function ensureVitPoseSession(
  modelId: string,
  gpuOnly: boolean,
  onProgress?: ModelProgressCallback,
): Promise<VitPoseSession> {
  if (
    activeVitPoseSession?.modelId === modelId &&
    (!gpuOnly || activeVitPoseSession.device === "webgpu")
  ) {
    return activeVitPoseSession;
  }

  const failureKey = gpuOnly ? `${modelId}:gpu` : modelId;
  const priorError = failedVitPoseLoads.get(failureKey);
  if (priorError !== undefined) {
    throw new Error(priorError);
  }

  await unloadVitPoseRefinementSession();

  const caps = await probeWebGpuCapabilities();
  const candidates = selectVitPoseLoadCandidates(
    modelId,
    caps.webgpuAvailable,
    caps.fp16Supported,
    gpuOnly,
    defaultCpuFallbackDevice(),
  );
  if (candidates.length === 0) {
    const msg = "ViTPose GPU refinement skipped (WebGPU unavailable)";
    failedVitPoseLoads.set(failureKey, msg);
    throw new Error(msg);
  }

  const progress_callback = createVitPoseProgressBridge(modelId, onProgress);

  try {
    const processor = await AutoProcessor.from_pretrained(modelId, {
      progress_callback,
    });

    let lastErr: unknown = null;
    for (const candidate of candidates) {
      onProgress?.(modelId, 0, "Starting ViTPose refinement load", undefined, { status: "reset" });
      try {
        const model = await AutoModel.from_pretrained(modelId, {
          device: candidate.device,
          dtype: candidate.dtype,
          progress_callback,
        });
        activeVitPoseSession = {
          modelId,
          device: candidate.device,
          dtype: candidate.dtype,
          model,
          processor,
        };
        onProgress?.(modelId, 100, `${modelId} ready`, undefined, { status: "reset" });
        return activeVitPoseSession;
      } catch (err) {
        lastErr = err;
      }
    }

    throw lastErr ?? new Error(`Failed to load ViTPose model ${modelId}`);
  } catch (err) {
    const msg = err instanceof Error ? err.message : String(err);
    failedVitPoseLoads.set(failureKey, msg);
    onProgress?.(modelId, 100, "ViTPose refinement unavailable", undefined, { status: "reset" });
    throw err;
  }
}

/**
 * Runs optional Stage-2 ViTPose top-down keypoint refinement on the top-K most prominent
 * skaters from Stage-1 detections. Returns Stage-1 detections unchanged if refinement fails.
 */
export async function refineDetectionsWithVitPose(
  rawImage: RawImage,
  detections: PoseDetection[],
  options: VitPoseRefinementOptions = {},
): Promise<{ detections: PoseDetection[]; refinedCount: number; error: string | null }> {
  const modelId = options.modelId ?? DEFAULT_VITPOSE_REFINEMENT_MODEL_ID;
  const maxDetections = options.maxDetections ?? 3;
  const paddingScale = options.paddingScale ?? 1.25;
  const minRefinedScore = options.minRefinedScore ?? 0.15;
  const gpuOnly = options.gpuOnly ?? false;

  const targetIndices = selectDetectionsForVitPoseRefinement(
    detections,
    maxDetections,
    options.priorityIndices,
  );
  if (targetIndices.length === 0) {
    return { detections, refinedCount: 0, error: null };
  }

  configureTransformersEnv();

  try {
    const session = await ensureVitPoseSession(modelId, gpuOnly, options.onProgress);
    const updated = detections.slice();
    let refinedCount = 0;

    const validCrops: Array<{
      detIndex: number;
      det: PoseDetection;
      cropInfo: VitPoseCropResult;
      cropImage: RawImage;
    }> = [];

    for (const detIndex of targetIndices) {
      const det = detections[detIndex];
      if (!det) continue;

      const cropInfo = computeVitPoseCropBox(
        det.box,
        rawImage.width,
        rawImage.height,
        paddingScale,
      );
      if (!cropInfo) continue;

      const cropImage = cropRawImagePixelRect(rawImage, cropInfo.pixelRect);
      if (!cropImage) continue;

      validCrops.push({ detIndex, det, cropInfo, cropImage });
    }

    if (validCrops.length === 0) {
      return { detections: updated, refinedCount: 0, error: null };
    }

    let batchedSucceeded = false;
    if (validCrops.length > 1 && session.supportsBatch !== false) {
      let batchInputs: Record<string, unknown> | null = null;
      let batchOutputs: Record<string, unknown> | null = null;
      try {
        batchInputs = (await session.processor(
          validCrops.map((item) => item.cropImage),
        )) as Record<string, unknown>;
        batchOutputs = (await session.model({
          pixel_values: batchInputs.pixel_values,
        })) as Record<string, unknown>;

        const heatmaps = (batchOutputs.heatmaps ?? Object.values(batchOutputs)[0]) as
          | { dims?: number[]; data?: Float32Array | number[] }
          | undefined;

        if (
          heatmaps?.dims &&
          heatmaps.dims.length === 4 &&
          heatmaps.dims[0] === validCrops.length &&
          heatmaps.data
        ) {
          const [, numKps, hh, hw] = heatmaps.dims;
          for (let b = 0; b < validCrops.length; b += 1) {
            const item = validCrops[b]!;
            const refinedKps = decodeVitPoseHeatmaps(
              heatmaps.data,
              numKps,
              hh,
              hw,
              item.cropInfo.cropBox,
              b,
            );
            updated[item.detIndex] = mergeRefinedKeypoints(
              item.det,
              refinedKps,
              minRefinedScore,
            );
            refinedCount += 1;
          }
          session.supportsBatch = true;
          batchedSucceeded = true;
        } else {
          session.supportsBatch = false;
        }
      } catch {
        // Remember static-batch-1 models so subsequent photos skip the wasted batched attempt.
        session.supportsBatch = false;
      } finally {
        disposeTensorBag(batchInputs);
        disposeTensorBag(batchOutputs);
      }
    }

    if (!batchedSucceeded) {
      for (const { detIndex, det, cropInfo, cropImage } of validCrops) {
        let inputs: Record<string, unknown> | null = null;
        let outputs: Record<string, unknown> | null = null;
        try {
          inputs = (await session.processor(cropImage)) as Record<string, unknown>;
          // onnx-community/vitpose-plus-*-ONNX bakes dataset_index=0 into the graph; only pixel_values is passed
          outputs = (await session.model({
            pixel_values: inputs.pixel_values,
          })) as Record<string, unknown>;

          const heatmaps = (outputs.heatmaps ?? Object.values(outputs)[0]) as
            | { dims?: number[]; data?: Float32Array | number[] }
            | undefined;

          if (!heatmaps?.dims || heatmaps.dims.length !== 4 || !heatmaps.data) {
            continue;
          }

          const [, numKps, hh, hw] = heatmaps.dims;
          const refinedKps = decodeVitPoseHeatmaps(
            heatmaps.data,
            numKps,
            hh,
            hw,
            cropInfo.cropBox,
            0,
          );
          updated[detIndex] = mergeRefinedKeypoints(det, refinedKps, minRefinedScore);
          refinedCount += 1;
        } finally {
          disposeTensorBag(inputs);
          disposeTensorBag(outputs);
        }
      }
    }

    return { detections: updated, refinedCount, error: null };
  } catch (err) {
    return {
      detections,
      refinedCount: 0,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
