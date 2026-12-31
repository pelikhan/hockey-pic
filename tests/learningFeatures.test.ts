import {
  AutoModel, AutoProcessor, RawImage, SiglipImageProcessor, SiglipVisionModel,
} from "@huggingface/transformers";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  FeatureExtractor, NUMERICAL_FEATURE_NAMES, numericalFeatures,
} from "../src/learning/features";
import { computeLayer1MetricsFromRgba } from "../src/lib/imageMetrics";
import { unloadAllModels } from "../src/lib/inferenceStack";
import { evaluatePoseAndFraming } from "../src/lib/poseScoring";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import type { WorkerLike } from "../src/pipeline/workerClient";
import { DEFAULT_PIPELINE_CONFIG, type InferenceWorkerRequest } from "../src/types";
import { handleInferenceWorkerRequest } from "../src/workers/inferenceWorker";

const pixels = new Uint8ClampedArray(100 * 80 * 4).fill(120);
const preview = new Blob(["preview"]);
const index = (name: string) => NUMERICAL_FEATURE_NAMES.indexOf(name);

function photo() {
  const record = buildInitialPhotoRecord({
    id: "frame", fileName: "frame.jpg", stemKey: "frame", relativePath: "frame.jpg",
    lastModified: 10, fileSize: 50,
  }, "game");
  record.layer1 = computeLayer1MetricsFromRgba(pixels, 100, 80, record.exif);
  record.layer2 = evaluatePoseAndFraming([{
    box: { x1: 0, y1: 0.25, x2: 0.5, y2: 0.75 }, score: 0.9, keypoints: [],
  }], 100, 80);
  return record;
}

function setup(padding?: number) {
  const worker: WorkerLike = {
    onerror: null, onmessage: null, terminate: vi.fn(),
    postMessage(request) {
      void handleInferenceWorkerRequest(request as InferenceWorkerRequest, data => worker.onmessage?.({ data }));
    },
  };
  vi.spyOn(RawImage, "fromBlob").mockImplementation(async () => new RawImage(pixels, 100, 80, 4));
  const processor = new SiglipImageProcessor({
    do_resize: true, size: { width: 256, height: 256 }, do_rescale: true,
    do_normalize: true, image_mean: [0.5, 0.5, 0.5], image_std: [0.5, 0.5, 0.5],
  });
  const sizes: number[][] = [];
  const processImage = (image: RawImage) => {
    sizes.push([image.width, image.height, image.channels]);
    return processor(image);
  };
  vi.spyOn(AutoProcessor, "from_pretrained").mockImplementation(async id =>
    (id === DEFAULT_PIPELINE_CONFIG.poseModelId || id.includes("yolo")
      ? () => ({ pixel_values: { dims: [1, 3, 80, 100] } })
      : processImage) as never);
  const data = new Float32Array(768);
  data.set([3, -4]);
  const pooled = { dims: [1, 768], data, dispose: vi.fn() };
  const model = Object.assign(vi.fn().mockResolvedValue({ pooler_output: pooled }), { dispose: vi.fn() });
  const load = vi.spyOn(SiglipVisionModel, "from_pretrained").mockResolvedValue(model as never);
  const extractor = new FeatureExtractor({ padding, createWorker: () => worker });
  return { worker, extractor, sizes, model, pooled, load };
}

afterEach(async () => {
  await unloadAllModels();
  vi.restoreAllMocks();
});

describe("learning feature extraction", () => {
  it("distinguishes observed zeros, missing data and pixel fallbacks without encoding labels", () => {
    const p = photo();
    p.burstSize = 5;
    p.burstIndex = 1;
    p.exif.iso = 1600;
    p.exif.exposureTimeSec = 1 / 1000;
    p.layer1!.opticalMotionScore = 0;
    p.layer1!.exposureScore = NaN;
    p.layer2!.fallbackReason = "offline";
    p.layer3 = {
      siglipFallbackReason: "offline", siglipActionScore: 70, siglipFramingScore: 60,
      siglipPortraitScore: 50, vlmAnalyzed: false, vlmCoolnessScore: null,
      vlmFaceEyesVisible: null, detectedPlayers: [], caption: "", actions: [],
      needsJerseyReview: false, modelUsed: null,
    };
    const features = numericalFeatures(p);
    expect(features.numericalFeatures[index("burstPosition")]).toBe(0.25);
    expect(features.numericalFeatures[index("opticalMotion")]).toBe(0);
    for (const key of ["opticalMotion", "iso", "shutterSpeed"]) {
      expect(features.missingFeatures[index(key)]).toBe(0);
    }
    for (const key of ["exposure", "poseMovement", "subjectArea", "siglipAction", "aperture"]) {
      expect(features.missingFeatures[index(key)]).toBe(1);
    }
    expect(features.numericalFeatures.every(Number.isFinite)).toBe(true);
    expect(features.provenance).toMatchObject({ poseAvailable: false, semanticModelAvailable: false });
    expect(numericalFeatures({
      ...p, operatorDecision: "pick", starRating: 5, globalRank: 1, selectedForGame: true, finalScore: 90,
    })).toEqual(features);
  });

  it("uses one vision session and matching live feature space; clips padded crops to the image", async () => {
    const { extractor, sizes, model, pooled, worker, load } = setup();
    const p = photo();
    const live = numericalFeatures(p);
    const encoded = await extractor.extract(preview, p);
    expect(encoded).toMatchObject({
      ...live, provenance: { ...live.provenance, playerCropAvailable: true },
    });
    expect(sizes).toEqual([[100, 80, 3], [60, 56, 3]]);
    expect(encoded.fullFrameEmbedding?.[0]).toBeCloseTo(0.6);
    expect(encoded.playerEmbedding?.[1]).toBeCloseTo(-0.8);
    expect(pooled.dispose).toHaveBeenCalledTimes(2);
    p.layer2!.fallbackReason = "offline";
    const fallback = await extractor.extract(preview, p);
    expect(fallback.playerEmbedding).toBeUndefined();
    expect(fallback.provenance.playerCropAvailable).toBe(false);
    expect(sizes).toHaveLength(3);
    expect(load).toHaveBeenCalledTimes(1);
    await unloadAllModels();
    expect(model.dispose).toHaveBeenCalledOnce();
    extractor.terminate();
    expect(worker.terminate).toHaveBeenCalledOnce();
    await expect(extractor.extract(preview, p)).rejects.toThrow(/terminated/);
  });

  it("measures historical previews and uses the pose detector without inventing EXIF or burst data", async () => {
    const { extractor, sizes } = setup(0);
    const data = new Float32Array(56);
    data.set([50, 40, 50, 40, 0.95]);
    vi.spyOn(AutoModel, "from_pretrained").mockResolvedValue(Object.assign(
      vi.fn().mockResolvedValue({ output0: { dims: [1, 56], data } }), { dispose: vi.fn() },
    ) as never);
    const historical = await extractor.extract(preview, undefined, true);
    expect(historical.provenance).toMatchObject({
      poseAvailable: true, playerCropAvailable: true, editedDerivative: true,
    });
    expect(sizes).toEqual([[100, 80, 3], [50, 40, 3]]);
    expect(historical.missingFeatures[index("exposure")]).toBe(0);
    for (const key of ["iso", "shutterSpeed", "burstPosition", "siglipAction"]) {
      expect(historical.missingFeatures[index(key)]).toBe(1);
    }
  });

  it("rejects incompatible or invalid graph output rather than using logits or fake vectors", async () => {
    const { extractor, model, pooled } = setup();
    model.mockResolvedValueOnce({ logits_per_image: pooled });
    await expect(extractor.extract(preview, photo())).rejects.toThrow(/pooler_output/);
    pooled.data.fill(0);
    await expect(extractor.extract(preview, photo())).rejects.toThrow(/invalid image embedding/);
    expect(pooled.dispose).toHaveBeenCalledTimes(2);
  });
});
