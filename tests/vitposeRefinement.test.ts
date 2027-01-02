import { afterEach, describe, expect, it, vi } from "vitest";
import { AutoModel, AutoProcessor, RawImage } from "@huggingface/transformers";

import type { Keypoint2D, PoseDetection } from "../src/types";
import { probeWebGpuCapabilities } from "../src/lib/inferenceStack";
import {
  DEFAULT_VITPOSE_REFINEMENT_MODEL_ID,
  computeVitPoseCropBox,
  cropRawImagePixelRect,
  decodeVitPoseHeatmaps,
  mergeRefinedKeypoints,
  refineDetectionsWithVitPose,
  selectDetectionsForVitPoseRefinement,
  selectVitPoseLoadCandidates,
  unloadVitPoseRefinementSession,
} from "../src/lib/vitposeRefinement";

function makeKeypoints(overrides: Partial<Record<number, Keypoint2D>> = {}): Keypoint2D[] {
  return Array.from({ length: 17 }, (_, idx) => overrides[idx] ?? { x: 0.5, y: 0.5, score: 0 });
}

describe("ViTPose Stage-2 crop, heatmap decoding, and selection helpers", () => {
  it("expands Stage-1 boxes by 1.25x to a 3:4 aspect ratio and snaps border crops to integer pixels", () => {
    // Centered square box (200x200 px in 1000x800 image): 1.25x -> 250x250, widened height to 333.33px (3:4)
    const centered = computeVitPoseCropBox(
      { x1: 0.4, y1: 0.375, x2: 0.6, y2: 0.625 },
      1000,
      800,
      1.25,
    )!;
    const cropW = centered.pixelRect.x1 - centered.pixelRect.x0;
    const cropH = centered.pixelRect.y1 - centered.pixelRect.y0;
    expect(cropW / cropH).toBeCloseTo(192 / 256, 2);
    expect(centered.cropBox.x1).toBeCloseTo(centered.pixelRect.x0 / 1000, 6);
    expect(centered.cropBox.y2).toBeCloseTo(centered.pixelRect.y1 / 800, 6);

    // Corner box near top-left edge clamps cleanly to 0 without negative coords
    const corner = computeVitPoseCropBox(
      { x1: 0.01, y1: 0.02, x2: 0.15, y2: 0.3 },
      1000,
      800,
      1.25,
    )!;
    expect(corner.pixelRect.x0).toBe(0);
    expect(corner.pixelRect.y0).toBe(0);
    expect(corner.cropBox.x1).toBe(0);
    expect(corner.cropBox.y1).toBe(0);
  });

  it("decodes [1, 17, 64, 48] heatmaps using argmax + quarter-pixel shift and preserves crop origin offset", () => {
    const H = 64;
    const W = 48;
    const heatmaps = new Float32Array(17 * H * W);

    // Add low-amplitude uniform noise across heatmap 0 (nose) that would bias a global center-of-mass
    for (let i = 0; i < H * W; i++) {
      heatmaps[i] = 0.02;
    }

    // Place sharp nose peak at (px=24, py=16) with stronger right & down neighbors -> (+0.25, +0.25)
    const setHm = (kp: number, x: number, y: number, val: number) => {
      heatmaps[kp * H * W + y * W + x] = val;
    };
    setHm(0, 24, 16, 0.94);
    setHm(0, 23, 16, 0.40);
    setHm(0, 25, 16, 0.72); // right > left -> +0.25
    setHm(0, 24, 15, 0.30);
    setHm(0, 24, 17, 0.65); // down > up -> +0.25

    // Place left eye peak (kp=1) at (px=30, py=12) with stronger left & up neighbors -> (-0.25, -0.25)
    setHm(1, 30, 12, 0.88);
    setHm(1, 29, 12, 0.60);
    setHm(1, 31, 12, 0.20);
    setHm(1, 30, 11, 0.55);
    setHm(1, 30, 13, 0.10);

    const cropBox = { x1: 0.5, y1: 0.2, x2: 0.9, y2: 0.8 };
    const decoded = decodeVitPoseHeatmaps(heatmaps, 17, H, W, cropBox);

    expect(decoded).toHaveLength(17);
    // Exact expected full-image coords including cropBox origin offset
    const expectedNoseX = cropBox.x1 + ((24.25 + 0.5) / W) * (cropBox.x2 - cropBox.x1);
    const expectedNoseY = cropBox.y1 + ((16.25 + 0.5) / H) * (cropBox.y2 - cropBox.y1);
    expect(decoded[0].x).toBeCloseTo(expectedNoseX, 5);
    expect(decoded[0].y).toBeCloseTo(expectedNoseY, 5);
    expect(decoded[0].score).toBeCloseTo(0.94, 4);

    const expectedEyeX = cropBox.x1 + ((29.75 + 0.5) / W) * (cropBox.x2 - cropBox.x1);
    const expectedEyeY = cropBox.y1 + ((11.75 + 0.5) / H) * (cropBox.y2 - cropBox.y1);
    expect(decoded[1].x).toBeCloseTo(expectedEyeX, 5);
    expect(decoded[1].y).toBeCloseTo(expectedEyeY, 5);
    expect(decoded[1].score).toBeCloseTo(0.88, 4);

    // Unpopulated keypoint stays zero
    expect(decoded[16]).toEqual({ x: 0, y: 0, score: 0 });
  });

  it("selects top-K prominent skaters for refinement and merges confident keypoints safely", () => {
    const detections: PoseDetection[] = [
      { box: { x1: 0.01, y1: 0.4, x2: 0.06, y2: 0.55 }, score: 0.95, keypoints: makeKeypoints() }, // tiny edge bystander
      { box: { x1: 0.35, y1: 0.15, x2: 0.65, y2: 0.85 }, score: 0.92, keypoints: makeKeypoints({ 0: { x: 0.5, y: 0.22, score: 0.6 } }) }, // main center skater
      { box: { x1: 0.68, y1: 0.2, x2: 0.88, y2: 0.8 }, score: 0.88, keypoints: makeKeypoints() }, // secondary skater
      { box: { x1: 0.12, y1: 0.25, x2: 0.28, y2: 0.72 }, score: 0.84, keypoints: makeKeypoints() }, // third skater
    ];

    expect(selectDetectionsForVitPoseRefinement(detections, 2)).toEqual([1, 2]);

    const refined = makeKeypoints({
      0: { x: 0.51, y: 0.21, score: 0.93 }, // confident -> overwrites Stage-1
      1: { x: 0.52, y: 0.2, score: 0.05 }, // below threshold -> preserves Stage-1
    });
    const merged = mergeRefinedKeypoints(detections[1], refined, 0.15);
    expect(merged.box).toEqual(detections[1].box);
    expect(merged.keypoints[0]).toEqual({ x: 0.51, y: 0.21, score: 0.93 });
    expect(merged.keypoints[1]).toEqual(detections[1].keypoints[1]);
  });

  it("orders WebGPU fp16 -> fp32 before WASM and guards against vitpose-plus-huge broken fp16 weights", () => {
    expect(
      selectVitPoseLoadCandidates(DEFAULT_VITPOSE_REFINEMENT_MODEL_ID, true, true),
    ).toEqual([
      { device: "webgpu", dtype: "fp16" },
      { device: "webgpu", dtype: "fp32" },
      { device: "wasm", dtype: "q8" },
      { device: "wasm", dtype: "fp32" },
    ]);

    expect(
      selectVitPoseLoadCandidates("onnx-community/vitpose-plus-huge-ONNX", true, true),
    ).toEqual([
      { device: "webgpu", dtype: "q4f16" },
      { device: "wasm", dtype: "q8" },
    ]);

    // gpuOnly skips slow WASM fallback when WebGPU is unavailable or fails
    expect(
      selectVitPoseLoadCandidates(DEFAULT_VITPOSE_REFINEMENT_MODEL_ID, true, true, true),
    ).toEqual([
      { device: "webgpu", dtype: "fp16" },
      { device: "webgpu", dtype: "fp32" },
    ]);
    expect(
      selectVitPoseLoadCandidates(DEFAULT_VITPOSE_REFINEMENT_MODEL_ID, false, false, true),
    ).toEqual([]);
  });

  it("preserves Stage-1 calibrated back-of-helmet occlusion on front-face keypoints while still refining body joints", () => {
    const backOfHelmet: PoseDetection = {
      box: { x1: 0.3, y1: 0.15, x2: 0.65, y2: 0.85 },
      score: 0.94,
      keypoints: makeKeypoints({
        0: { x: 0.48, y: 0.22, score: 0.01 }, // nose hidden
        1: { x: 0.46, y: 0.21, score: 0.01 }, // left eye hidden
        2: { x: 0.50, y: 0.21, score: 0.00 }, // right eye hidden
        3: { x: 0.43, y: 0.22, score: 0.78 }, // left ear visible
        4: { x: 0.53, y: 0.22, score: 0.81 }, // right ear visible
        9: { x: 0.38, y: 0.48, score: 0.20 }, // occluded stick wrist
      }),
    };

    const vitposeHallucinatedFace = makeKeypoints({
      0: { x: 0.48, y: 0.22, score: 0.82 },
      1: { x: 0.46, y: 0.21, score: 0.85 },
      2: { x: 0.50, y: 0.21, score: 0.79 },
      3: { x: 0.42, y: 0.22, score: 0.92 },
      4: { x: 0.54, y: 0.22, score: 0.93 },
      9: { x: 0.36, y: 0.46, score: 0.89 },
    });

    const merged = mergeRefinedKeypoints(backOfHelmet, vitposeHallucinatedFace, 0.15);
    // Front-face occlusion preserved -> never hallucinates eyes on back of helmet
    expect(merged.keypoints[0].score).toBe(0.01);
    expect(merged.keypoints[1].score).toBe(0.01);
    expect(merged.keypoints[2].score).toBe(0.00);
    // Ears and occluded body joints still benefit from ViTPose refinement
    expect(merged.keypoints[3]).toEqual({ x: 0.42, y: 0.22, score: 0.92 });
    expect(merged.keypoints[9]).toEqual({ x: 0.36, y: 0.46, score: 0.89 });
  });

  it("crops RawImage pixel rectangles accurately", () => {
    const img = new RawImage(new Uint8ClampedArray(20 * 10 * 3).fill(77), 20, 10, 3);
    const crop = cropRawImagePixelRect(img, { x0: 4, y0: 2, x1: 12, y1: 8 })!;
    expect(crop.width).toBe(8);
    expect(crop.height).toBe(6);
    expect(crop.channels).toBe(3);
    expect(crop.data[0]).toBe(77);
  });
});

describe("ViTPose Stage-2 session lifecycle and refinement runner", () => {
  afterEach(async () => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
    await unloadVitPoseRefinementSession();
    await probeWebGpuCapabilities();
  });

  it("falls back from WebGPU fp16 to WebGPU fp32 (not straight to WASM), passes only pixel_values, and keeps session resident", async () => {
    vi.stubGlobal("navigator", {
      gpu: {
        requestAdapter: vi.fn().mockResolvedValue({
          features: new Set(["shader-f16"]),
          limits: { maxBufferSize: 4 * 1024 ** 3 },
        }),
      },
    });
    await probeWebGpuCapabilities();

    const fakeProcessor = vi.fn().mockResolvedValue({
      pixel_values: { dims: [1, 3, 256, 192] },
    });
    vi.spyOn(AutoProcessor, "from_pretrained").mockResolvedValue(fakeProcessor as never);

    const heatmapData = new Float32Array(17 * 64 * 48);
    heatmapData[0 * 64 * 48 + 16 * 48 + 24] = 0.96; // Nose near crop center-upper

    const modelCallSpy = vi.fn().mockResolvedValue({
      heatmaps: { dims: [1, 17, 64, 48], data: heatmapData },
    });
    const disposeSpy = vi.fn().mockResolvedValue(undefined);
    const fakeModel = Object.assign(modelCallSpy, { dispose: disposeSpy });

    const loadAttempts: Array<{ device?: string; dtype?: unknown }> = [];
    vi.spyOn(AutoModel, "from_pretrained").mockImplementation(async (id, opts) => {
      loadAttempts.push({ device: opts?.device as string | undefined, dtype: opts?.dtype });
      if (opts?.device === "webgpu" && opts?.dtype === "fp16") {
        throw new Error("fp16 shader failed");
      }
      opts?.progress_callback?.({
        status: "progress", name: id, file: "model.onnx", progress: 90, loaded: 90, total: 100,
      });
      return fakeModel as never;
    });

    const img = new RawImage(new Uint8ClampedArray(100 * 100 * 3).fill(128), 100, 100, 3);
    const stage1: PoseDetection[] = [
      {
        box: { x1: 0.3, y1: 0.1, x2: 0.7, y2: 0.9 },
        score: 0.91,
        keypoints: makeKeypoints({ 0: { x: 0.45, y: 0.25, score: 0.4 } }),
      },
    ];

    const onProgress = vi.fn();
    const first = await refineDetectionsWithVitPose(img, stage1, { onProgress });
    expect(onProgress).toHaveBeenCalledWith(DEFAULT_VITPOSE_REFINEMENT_MODEL_ID, 90, "Loading model.onnx", undefined,
      { file: "model.onnx", status: "progress", percent: 90 });
    expect(first.error).toBeNull();
    expect(first.refinedCount).toBe(1);
    expect(first.detections[0].keypoints[0].score).toBeCloseTo(0.96, 2);
    expect(loadAttempts).toEqual([
      { device: "webgpu", dtype: "fp16" },
      { device: "webgpu", dtype: "fp32" },
    ]);
    // Verify dataset_index is not passed (baked into ONNX)
    expect(modelCallSpy).toHaveBeenCalledWith({
      pixel_values: { dims: [1, 3, 256, 192] },
    });

    // Second invocation reuses cached session without reloading
    const second = await refineDetectionsWithVitPose(img, stage1);
    expect(second.refinedCount).toBe(1);
    expect(loadAttempts).toHaveLength(2);

    await unloadVitPoseRefinementSession();
    expect(disposeSpy).toHaveBeenCalledTimes(1);
  });

  it("returns Stage-1 detections unchanged and memoizes failures when ViTPose fails to load", async () => {
    const procSpy = vi
      .spyOn(AutoProcessor, "from_pretrained")
      .mockRejectedValue(new Error("offline"));

    const img = new RawImage(new Uint8ClampedArray(64 * 64 * 3).fill(100), 64, 64, 3);
    const stage1: PoseDetection[] = [
      {
        box: { x1: 0.2, y1: 0.2, x2: 0.8, y2: 0.8 },
        score: 0.89,
        keypoints: makeKeypoints({ 0: { x: 0.5, y: 0.3, score: 0.8 } }),
      },
    ];

    const r1 = await refineDetectionsWithVitPose(img, stage1, {
      modelId: "onnx-community/vitpose-missing-test",
    });
    const r2 = await refineDetectionsWithVitPose(img, stage1, {
      modelId: "onnx-community/vitpose-missing-test",
    });

    expect(r1.refinedCount).toBe(0);
    expect(r1.error).toContain("offline");
    expect(r1.detections).toEqual(stage1);
    expect(r2.refinedCount).toBe(0);
    expect(procSpy).toHaveBeenCalledTimes(1);
  });

  it("supports Node cpuDevice selection, batches multi-crop ViTPose calls, and falls back to batch-1 when needed", async () => {
    await unloadVitPoseRefinementSession();
    expect(
      selectVitPoseLoadCandidates(DEFAULT_VITPOSE_REFINEMENT_MODEL_ID, false, false, false, "cpu"),
    ).toEqual([
      { device: "cpu", dtype: "q8" },
      { device: "cpu", dtype: "fp32" },
    ]);
    expect(
      selectVitPoseLoadCandidates(DEFAULT_VITPOSE_REFINEMENT_MODEL_ID, false, false, false, "wasm"),
    ).toEqual([
      { device: "wasm", dtype: "q8" },
      { device: "wasm", dtype: "fp32" },
    ]);

    vi.stubGlobal("navigator", {});
    await probeWebGpuCapabilities();

    const procSpy = vi.fn(async (crops: unknown) => {
      const b = Array.isArray(crops) ? crops.length : 1;
      return { pixel_values: { dims: [b, 3, 256, 192], dispose: vi.fn() } };
    });
    vi.spyOn(AutoProcessor, "from_pretrained").mockResolvedValue(procSpy as never);

    const hmPlane = 17 * 64 * 48;
    const makeBatchHeatmaps = (batch: number, noseY: number[]) => {
      const data = new Float32Array(batch * hmPlane);
      for (let b = 0; b < batch; b++) {
        data[b * hmPlane + 0 * 64 * 48 + noseY[b]! * 48 + 24] = 0.93;
      }
      return { dims: [batch, 17, 64, 48], data, dispose: vi.fn() };
    };

    let rejectBatchAboveOne = false;
    const modelSpy = vi.fn(async ({ pixel_values }: { pixel_values: { dims: number[] } }) => {
      const b = pixel_values.dims[0]!;
      if (rejectBatchAboveOne && b > 1) {
        throw new Error("Got invalid dimensions for input: batch must be 1");
      }
      return { heatmaps: makeBatchHeatmaps(b, b === 2 ? [14, 22] : [18]) };
    });
    vi.spyOn(AutoModel, "from_pretrained").mockResolvedValue(
      Object.assign(modelSpy, { dispose: vi.fn() }) as never,
    );

    const img = new RawImage(new Uint8ClampedArray(120 * 100 * 3).fill(128), 120, 100, 3);
    const twoPlayers: PoseDetection[] = [
      {
        box: { x1: 0.08, y1: 0.15, x2: 0.42, y2: 0.85 },
        score: 0.94,
        keypoints: makeKeypoints({ 0: { x: 0.25, y: 0.28, score: 0.5 } }),
      },
      {
        box: { x1: 0.58, y1: 0.18, x2: 0.92, y2: 0.86 },
        score: 0.91,
        keypoints: makeKeypoints({ 0: { x: 0.75, y: 0.30, score: 0.5 } }),
      },
    ];

    // 1. Batched [2, 3, 256, 192] single model call refines both crops
    const batched = await refineDetectionsWithVitPose(img, twoPlayers, {
      modelId: DEFAULT_VITPOSE_REFINEMENT_MODEL_ID,
      maxDetections: 2,
    });
    expect(batched.error).toBeNull();
    expect(batched.refinedCount).toBe(2);
    expect(modelSpy).toHaveBeenCalledTimes(1);
    expect(batched.detections[0].keypoints[0].score).toBeCloseTo(0.93, 2);
    expect(batched.detections[1].keypoints[0].score).toBeCloseTo(0.93, 2);

    // 2. Static-batch-1 ONNX graph falls back cleanly to sequential [1, 3, 256, 192] calls
    modelSpy.mockClear();
    rejectBatchAboveOne = true;
    const sequential = await refineDetectionsWithVitPose(img, twoPlayers, {
      modelId: DEFAULT_VITPOSE_REFINEMENT_MODEL_ID,
      maxDetections: 2,
    });
    expect(sequential.error).toBeNull();
    expect(sequential.refinedCount).toBe(2);
    // 1 failed batch-2 attempt + 2 sequential batch-1 calls = 3 invocations
    expect(modelSpy).toHaveBeenCalledTimes(3);

    // 3. Subsequent photos reuse the memoized static-batch-1 flag and skip the wasted batch-2 call
    modelSpy.mockClear();
    procSpy.mockClear();
    const sequentialCached = await refineDetectionsWithVitPose(img, twoPlayers, {
      modelId: DEFAULT_VITPOSE_REFINEMENT_MODEL_ID,
      maxDetections: 2,
    });
    expect(sequentialCached.error).toBeNull();
    expect(sequentialCached.refinedCount).toBe(2);
    expect(modelSpy).toHaveBeenCalledTimes(2);
    expect(procSpy.mock.calls.every(([arg]) => !Array.isArray(arg))).toBe(true);

    await unloadVitPoseRefinementSession();
    vi.unstubAllGlobals();
  });
});
