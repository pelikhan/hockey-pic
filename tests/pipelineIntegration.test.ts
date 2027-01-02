import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type HockeyDetectorModel,
  type InferenceWorkerRequest,
  type InferenceWorkerResponse,
  type Keypoint2D,
  type Layer2PoseAnalysis,
  type MetricsWorkerRequest,
  type PhotoRecord,
  type PipelineProgress,
} from "../src/types";
import { droppedAt } from "../src/components/filterFunnel";
import { countByFilter } from "../src/components/photoPresentation";
import { ComputeWorkerClient } from "../src/lib/computeWorkerClient";
import { exportPhotosToFinder } from "../src/lib/exporter";
import { withSavedFile } from "../src/lib/photoAnalysis";
import { evaluatePoseAndFraming } from "../src/lib/poseScoring";
import { assignBursts } from "../src/lib/sdScanner";
import { loadSessionMeta, loadSessionPhotos } from "../src/lib/storage";
import { parseRosterCsv } from "../src/lib/roster";
import { DEFAULT_14UAA_ROSTER_CSV } from "./fixtures/syntheticRoster";
import {
  createPauseController,
  discoverAssetsFromFiles as discoverUnconfiguredAssets,
  formatModelProgressLabel,
  runLayeredPipeline,
  type RunPipelineParams,
} from "../src/pipeline/pipelineController";
import type { WorkerLike } from "../src/pipeline/workerClient";

async function discoverAssetsFromFiles(...args: Parameters<typeof discoverUnconfiguredAssets>) {
  const result = await discoverUnconfiguredAssets(...args);
  for (const photo of result.initialPhotos) photo.teamJersey = "white";
  return result;
}

it("rejects a run with an unset jersey before starting any stages", async () => {
  const params = await syntheticRun(3);
  params.photos[1].teamJersey = "color";
  params.photos[2].teamJersey = undefined;
  const onProgress = vi.fn();
  await expect(runLayeredPipeline({ ...params, onProgress })).rejects.toThrow("Choose our jersey color");
  expect(onProgress).not.toHaveBeenCalled();
});

function buildMinimalJpeg(seed: number): Uint8Array<ArrayBuffer> {
  // Minimal valid JPEG SOI + APP0 + DQT/SOF/SOS stub + EOI (> 8 KB so real-card filter keeps it)
  const payload = new Uint8Array(new ArrayBuffer(10_240));
  payload[0] = 0xff;
  payload[1] = 0xd8;
  payload[2] = 0xff;
  payload[3] = 0xda;
  payload[4] = 0x00;
  payload[5] = 0x08;
  for (let i = 10; i < payload.length - 2; i += 1) {
    payload[i] = (seed * 31 + i) & 0xfe; // Avoid spurious 0xFF markers inside entropy scan
  }
  payload[payload.length - 2] = 0xff;
  payload[payload.length - 1] = 0xd9;
  return payload;
}

class InMemoryWritable {
  private readonly chunks: Uint8Array[] = [];
  constructor(private readonly onClose: (bytes: Uint8Array<ArrayBuffer>) => void) {}
  async write(data: BufferSource | Blob | string): Promise<void> {
    if (typeof data === "string") {
      this.chunks.push(new TextEncoder().encode(data));
    } else if (data instanceof Blob) {
      this.chunks.push(new Uint8Array(await data.arrayBuffer()));
    } else if (ArrayBuffer.isView(data)) {
      this.chunks.push(
        new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      );
    } else {
      this.chunks.push(new Uint8Array(data));
    }
  }
  async close(): Promise<void> {
    const total = this.chunks.reduce((sum, c) => sum + c.length, 0);
    const merged = new Uint8Array(new ArrayBuffer(total));
    let offset = 0;
    for (const chunk of this.chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.onClose(merged);
  }
}

class MockDirectoryHandle {
  readonly kind = "directory" as const;
  readonly files = new Map<string, Uint8Array<ArrayBuffer>>();
  readonly dirs = new Map<string, MockDirectoryHandle>();

  constructor(readonly name: string) {}

  async getDirectoryHandle(
    name: string,
    opts?: { create?: boolean },
  ): Promise<MockDirectoryHandle> {
    const existing = this.dirs.get(name);
    if (existing) return existing;
    if (!opts?.create) throw new DOMException("Not found", "NotFoundError");
    const created = new MockDirectoryHandle(name);
    this.dirs.set(name, created);
    return created;
  }

  async getFileHandle(
    name: string,
    opts?: { create?: boolean },
  ): Promise<{
    kind: "file";
    name: string;
    createWritable: () => Promise<InMemoryWritable>;
    getFile: () => Promise<File>;
  }> {
    if (!this.files.has(name) && !opts?.create) {
      throw new DOMException("Not found", "NotFoundError");
    }
    return {
      kind: "file",
      name,
      createWritable: async () =>
        new InMemoryWritable((bytes) => {
          this.files.set(name, bytes);
        }),
      getFile: async () =>
        new File([this.files.get(name) ?? new Uint8Array()], name),
    };
  }
}

function createFakeMetricsWorker(): WorkerLike {
  const worker: WorkerLike = {
    onmessage: null,
    onerror: null,
    terminate: () => {},
    postMessage: (raw) => {
      const req = raw as MetricsWorkerRequest;
      if (req.type === "measure_player_sharpness") {
        const idx = Number(req.photoId.replace(/\D+/g, "")) || 1;
        queueMicrotask(() => {
          worker.onmessage?.({
            data: {
              type: "player_sharpness_result",
              requestId: req.requestId,
              photoId: req.photoId,
              ok: true,
              subjectSharpnessScore: 76 + (idx % 20),
              subjectBackgroundBlurRatio: 1.5,
              playerSharpnessScore: 78 + (idx % 18),
              headSharpnessScore: 80,
              subjectFocusRatio: 1.35,
              playerFocusQuality: "tack_sharp",
            },
          });
        });
        return;
      }
      if (req.type === "verify_panoramic_focus") {
        queueMicrotask(() => {
          worker.onmessage?.({
            data: {
              type: "panoramic_focus_result",
              requestId: req.requestId,
              photoId: req.photoId,
              ok: true,
              shooterSharpnessHiRes: 84,
              goalieSharpnessHiRes: 82,
              goalStructure: null,
              measuredWidth: 2048,
              measuredHeight: 1365,
            },
          });
        });
        return;
      }
      const idx = Number(req.fileName.replace(/\D+/g, "")) || 1;
      const blob = new Blob([buildMinimalJpeg(idx)], { type: "image/jpeg" });
      queueMicrotask(() => {
        worker.onmessage?.({
          data: {
            type: "analyze_result",
            requestId: req.requestId,
            ok: true,
            fingerprint: `fp_${idx}`,
            exif: {
              captureTimeMs: req.lastModified,
              exposureTimeSec: 0.001,
              shutterLabel: "1/1000",
              fNumber: 2.8,
              iso: 3200,
              focalLengthMm: 200,
              orientation: 1,
              cameraModel: "Canon EOS 7D Mark II",
              width: 5472,
              height: 3648,
            },
            layer1: {
              width: 768,
              height: 512,
              opticalMotionScore: 62 + (idx % 30),
              exposureScore: 84,
              technicalQuality: 68 + (idx % 28),
              dHashHex: idx.toString(16).padStart(16, "0"),
              dominantSwatchHex: "#1c3d72",
            },
            thumbnailBlob: blob,
            analysisBlob: blob,
          },
        });
      });
    },
  };
  return worker;
}

const coverageRoster = [
  { team: DEFAULT_PIPELINE_CONFIG.targetTeamName, jerseyNumber: "14", playerName: "Casey" },
  { team: DEFAULT_PIPELINE_CONFIG.targetTeamName, jerseyNumber: "88", playerName: "Robin" },
];

function createFakeInferenceWorker(
  keypoints: Keypoint2D[] | null = null,
  pose?: Layer2PoseAnalysis,
): WorkerLike {
  const worker: WorkerLike = {
    onmessage: null,
    onerror: null,
    terminate: () => {},
    postMessage: (raw) => {
      const req = raw as InferenceWorkerRequest;
      queueMicrotask(() => {
        if (req.type === "unload_models") {
          worker.onmessage?.({
            data: { type: "unload_result", requestId: req.requestId, ok: true },
          });
          return;
        }
        if (req.type === "run_layer2_pose") {
          const idx = Number(req.photoId.replace(/\D+/g, "")) || 1;
          worker.onmessage?.({
            data: {
              type: "layer2_pose_result",
              requestId: req.requestId,
              ok: true,
              photoId: req.photoId,
              analysis: pose ?? {
                playerCount: 1,
                primarySubjectBox: { x1: 0.2, y1: 0.12, x2: 0.72, y2: 0.9 },
                jerseyCropBox: { x1: 0.28, y1: 0.2, x2: 0.65, y2: 0.58 },
                eyeFocusBox: { x1: 0.4, y1: 0.16, x2: 0.54, y2: 0.26 },
                primaryKeypoints: keypoints,
                faceEyeScore: 76 + (idx % 20),
                eyesVisible: true,
                faceOrientation: idx % 3 === 0 ? "three_quarter" : "frontal",
                poseMovementScore: 72 + (idx % 25),
                framingType: idx % 4 === 0 ? "portrait_closeup" : "whole_body",
                framingScore: 86,
              },
            },
          });
          return;
        }
        if (req.type === "run_layer3_siglip") {
          worker.onmessage?.({
            data: {
              type: "layer3_siglip_result",
              requestId: req.requestId,
              ok: true,
              photoId: req.photoId,
              siglipActionScore: 84,
              siglipPortraitScore: 79,
              siglipFramingScore: 88,
            },
          });
          return;
        }
      });
    },
  };
  return worker;
}

async function syntheticRun(count: number) {
  const files = Array.from({ length: count }, (_, i) =>
    new File([buildMinimalJpeg(i)], `IMG_${String(i + 1).padStart(4, "0")}.JPG`, {
      type: "image/jpeg",
      lastModified: Date.UTC(2026, 2, 14, 18) + Math.floor(i / 3) * 2000 + (i % 3) * 100,
    }),
  );
  const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "stream");
  return {
    sessionId: "stream",
    sourceName: "synthetic",
    photos: initialPhotos,
    assetMap,
    roster: [],
    pipelineConfig: { ...DEFAULT_PIPELINE_CONFIG, maxActionCandidates: 16 },
    scoringWeights: DEFAULT_SCORING_WEIGHTS,
    portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 8 },
    signal: new AbortController().signal,
    pauseController: createPauseController().controller,
    onProgress: () => {},
    onRankedSnapshot: () => {},
    hooks: {
      createMetricsWorker: createFakeMetricsWorker,
      createInferenceWorker: () => createFakeInferenceWorker([{ x: 0.4, y: 0.2, score: 0.9 }]),
      persistToIndexedDb: false,
      memoryBlobs: { thumbnails: new Map(), previews: new Map() },
    },
  } satisfies RunPipelineParams;
}

function intercept(
  worker: WorkerLike,
  handle: (request: MetricsWorkerRequest | InferenceWorkerRequest, send: () => void) => void,
): WorkerLike {
  const send = worker.postMessage.bind(worker);
  worker.postMessage = (raw) =>
    handle(raw as MetricsWorkerRequest | InferenceWorkerRequest, () => send(raw));
  return worker;
}

describe("Full 5-layer hockey photo pipeline integration", () => {
  it("uses short, human-readable model download labels", () => {
    const loading = {
      stage: "jersey_reader", state: "loading", precision: "fp16", attempt: 1,
      elapsedMs: 4, filesLoaded: 0, filesStarted: 1,
    } as const;
    const ready = { ...loading, state: "ready" } as const;

    expect(formatModelProgressLabel("Xenova/trocr-small-printed", "Loading model.onnx", loading))
      .toBe("Loading jersey reader");
    expect(formatModelProgressLabel("Xenova/trocr-small-printed", "Jersey reader WebGPU session ready", ready))
      .toBe("Jersey reader ready");
    expect(formatModelProgressLabel("Xenova/yolov8n-pose", "Loading config.json"))
      .toBe("Loading model");
  });

  it("ranks rostered games without generating player identities and retains manual and saved tags", async () => {
    const params = await syntheticRun(6);
    const [manual, saved, unassigned] = params.photos;
    manual.manualJerseyNumber = "14";
    saved.layer3 = {
      siglipActionScore: null,
      siglipPortraitScore: null,
      siglipFramingScore: null,
      vlmAnalyzed: true,
      detectedPlayers: [{
        team: coverageRoster[1]!.team,
        jerseyNumber: "88",
        confidence: 0.95,
        isPrimary: true,
        source: "jersey_ocr",
      }],
      actions: [],
      caption: "",
      vlmCoolnessScore: null,
      vlmFaceEyesVisible: null,
      needsJerseyReview: false,
      modelUsed: "saved-reader",
    };
    const requests = new Set<string>();
    const ranked = await runLayeredPipeline({
      ...params,
      roster: coverageRoster,
      hooks: {
        ...params.hooks,
        createInferenceWorker: () => intercept(params.hooks.createInferenceWorker(), (req, send) => {
          if (req.type.startsWith("run_")) requests.add(req.type);
          send();
        }),
      },
    });
    expect(requests).toEqual(new Set(["run_layer2_pose", "run_layer3_siglip"]));
    const byId = new Map(ranked.photos.map((photo) => [photo.id, photo]));
    expect(byId.get(manual.id)?.matchedPlayers[0]).toMatchObject({ jerseyNumber: "14", source: "manual" });
    expect(byId.get(saved.id)?.matchedPlayers[0]).toMatchObject({ jerseyNumber: "88", source: "jersey_ocr" });
    expect(byId.get(unassigned.id)).toMatchObject({ layer2: { playerCount: 1 }, matchedPlayers: [] });
    expect(ranked.photos.filter((photo) => photo.matchedPlayers.length > 0).map((photo) => photo.id).sort())
      .toEqual([manual.id, saved.id].sort());
    expect(ranked.selectedPhotos.some((photo) => photo.matchedPlayers.length === 0)).toBe(true);
  });

  it("runs Burst Player Identification by default alone on the GPU between Player Sharp and Action without changing the ranking", async () => {
    const box = { x1: 0.2, y1: 0.12, x2: 0.72, y2: 0.9 };
    const at = (fx: number, fy: number, score: number) => ({
      x: box.x1 + (box.x2 - box.x1) * fx,
      y: box.y1 + (box.y2 - box.y1) * fy,
      score,
    });
    const awayPose: Layer2PoseAnalysis = {
      playerCount: 1,
      primarySubjectBox: box,
      jerseyCropBox: { x1: 0.28, y1: 0.2, x2: 0.65, y2: 0.58 },
      eyeFocusBox: null,
      primaryKeypoints: [
        at(0.5, 0.08, 0.05), at(0.45, 0.06, 0.05), at(0.55, 0.06, 0.05), at(0.4, 0.08, 0.2), at(0.6, 0.08, 0.2),
        at(0.3, 0.22, 0.92), at(0.7, 0.22, 0.92), at(0.22, 0.4, 0.85), at(0.78, 0.4, 0.85),
        at(0.2, 0.55, 0.8), at(0.8, 0.55, 0.8), at(0.36, 0.58, 0.9), at(0.64, 0.58, 0.9),
        at(0.34, 0.78, 0.85), at(0.66, 0.78, 0.85), at(0.33, 0.97, 0.8), at(0.67, 0.97, 0.8),
      ],
      jerseyColor: "white",
      faceEyeScore: 20,
      eyesVisible: false,
      faceOrientation: "away",
      poseMovementScore: 70,
      framingType: "whole_body",
      framingScore: 80,
    };
    const runWith = async (reader: "off" | "on" | "missing") => {
      const params = await syntheticRun(6);
      const gpuOrder: string[] = [];
      const jerseyWorkers: number[] = [];
      const actionWorkers = new Set<number>();
      let workerCount = 0;
      let lastProgress: PipelineProgress | null = null;
      const readerProgress: NonNullable<PipelineProgress["jerseyReader"]>[] = [];
      let failedLoadProgress: PipelineProgress | null = null;
      const ranked = await runLayeredPipeline({
        ...params,
        pipelineConfig: reader === "off" ? { ...params.pipelineConfig, burstIdentityEnabled: false } : params.pipelineConfig,
        onProgress: (progress) => {
          lastProgress = progress;
          if (progress.jerseyReader) readerProgress.push(progress.jerseyReader);
          if (progress.phase === "burst_identity" && progress.modelLoads?.jersey_reader?.state === "failed") {
            failedLoadProgress ??= progress;
          }
        },
        hooks: {
          ...params.hooks,
          createInferenceWorker: () => {
            const workerId = ++workerCount;
            const worker = createFakeInferenceWorker(null, awayPose);
            return intercept(worker, (req, send) => {
              const type = req.type as InferenceWorkerRequest["type"];
              if (gpuOrder.at(-1) !== type) gpuOrder.push(type);
              if (req.type === "run_layer3_siglip") actionWorkers.add(workerId);
              if (req.type !== "run_jersey_reads") return send();
              jerseyWorkers.push(workerId);
              if (reader === "missing") {
                queueMicrotask(() => {
                  worker.onmessage?.({ data: {
                    type: "model_progress",
                    modelId: req.modelId,
                    percent: 100,
                    statusText: "404 Not Found",
                    load: {
                      stage: "jersey_reader", state: "failed", precision: "fp16", attempt: 1,
                      elapsedMs: 4, filesLoaded: 0, filesStarted: 1,
                    },
                  } satisfies InferenceWorkerResponse });
                  worker.onmessage?.({ data: {
                    type: "worker_error",
                    requestId: req.requestId,
                    photoId: req.photoId,
                    ok: false,
                    error: "404 Not Found",
                    jerseyReaderFailure: "model_load_failed",
                  } satisfies InferenceWorkerResponse });
                });
                return;
              }
              queueMicrotask(() => worker.onmessage?.({
                data: {
                  type: "jersey_reads_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  reads: req.targets.map((target) => ({
                    observationKey: target.observationKey,
                    reads: [{ cacheKey: target.cacheKey, kind: "back_number", text: "14", confidence: 0.95, roiConfidence: 0.9 }],
                  })),
                },
              }));
            });
          },
        },
      });
      return {
        ranked, gpuOrder, jerseyWorkers, actionWorkers,
        lastProgress: lastProgress as PipelineProgress | null,
        failedLoadProgress, readerProgress,
      };
    };

    const off = await runWith("off");
    const on = await runWith("on");

    expect(off.gpuOrder).not.toContain("run_jersey_reads");
    expect(off.ranked.photos.every((photo) => photo.burstIdentity === undefined)).toBe(true);
    expect(off.lastProgress?.burstIdentity).toBeUndefined();
    expect(off.lastProgress?.jerseyReader?.status).toBe("skipped");

    // Pose drains first, the jersey reader runs alone, its model is released, then Action loads.
    const reads = on.gpuOrder.indexOf("run_jersey_reads");
    expect(reads).toBeGreaterThan(on.gpuOrder.lastIndexOf("run_layer2_pose"));
    expect(on.gpuOrder[reads + 1]).toBe("unload_models");
    expect(on.gpuOrder.indexOf("run_layer3_siglip")).toBeGreaterThan(reads + 1);
    expect(on.gpuOrder.slice(reads + 2)).not.toContain("run_layer2_pose");

    const shadowed = on.ranked.photos.filter((photo) => photo.burstIdentity);
    expect(shadowed.length).toBeGreaterThan(0);
    expect(shadowed.flatMap((photo) => photo.burstIdentity!.observations).some((o) => o.suggestedNumber === "14"))
      .toBe(true);
    expect(on.lastProgress?.burstIdentity?.roster).toEqual([{ team: "white", jerseyNumbers: ["14"] }]);
    expect(on.readerProgress).toContainEqual(expect.objectContaining({ status: "running", done: 0 }));
    expect(on.lastProgress?.jerseyReader).toEqual(expect.objectContaining({ status: "complete", done: expect.any(Number), total: expect.any(Number) }));

    // Shadow suggestions never reach tags, ranking or the portfolio.
    const summary = (ranked: typeof on.ranked) => ranked.photos
      .map((p) => [p.id, p.finalScore, p.globalRank, p.selectedForGame, p.stageStatus, p.matchedPlayers.length])
      .sort();
    expect(summary(on.ranked)).toEqual(summary(off.ranked));

    const missing = await runWith("missing");
    expect(missing.jerseyWorkers).toHaveLength(1);
    expect([...missing.actionWorkers]).toHaveLength(1);
    expect(missing.actionWorkers.has(missing.jerseyWorkers[0]!)).toBe(false);
    expect(missing.failedLoadProgress).toMatchObject({ modelDownloadPercent: null, activeModelLabel: null });
    expect(missing.lastProgress).toMatchObject({
      phase: "complete",
      jerseyReader: { status: "failed", done: 1 },
      burstIdentity: { photosRead: 0, failedPhotos: 1, suggested: 0, stoppedReason: "The WebGPU jersey model could not load." },
    });
    expect(summary(missing.ranked)).toEqual(summary(off.ranked));
  });

  it("runs optional hockey detectors alone between Pose and jersey reads and bounds their ranking effect", async () => {
    const puck: HockeyDetectorModel = { id: "hockey-vision-puck", url: "/models/puck.onnx" };
    const player: HockeyDetectorModel = { id: "hockey-vision-player", url: "/models/player.onnx" };
    const runWith = async (hockeyDetectors: HockeyDetectorModel[]) => {
      const params = await syntheticRun(6);
      const gpuOrder: string[] = [];
      const phases: PipelineProgress["phase"][] = [];
      let playerRequests = 0;
      let lastProgress: PipelineProgress | null = null;
      const ranked = await runLayeredPipeline({
        ...params,
        pipelineConfig: { ...params.pipelineConfig, hockeyDetectors },
        onProgress: (progress) => {
          lastProgress = progress;
          if (phases.at(-1) !== progress.phase) phases.push(progress.phase);
        },
        hooks: {
          ...params.hooks,
          createInferenceWorker: () => {
            const worker = createFakeInferenceWorker([{ x: 0.4, y: 0.2, score: 0.9 }]);
            return intercept(worker, (req, send) => {
              const label = req.type === "run_hockey_detect" ? `${req.type}:${req.model.id}` : req.type;
              if (gpuOrder.at(-1) !== label) gpuOrder.push(label);
              if (req.type !== "run_hockey_detect") return send();
              if (req.model.id === player.id) playerRequests += 1;
              queueMicrotask(() => worker.onmessage?.({
                data: req.model.id === player.id
                  ? { type: "worker_error", requestId: req.requestId, photoId: req.photoId, ok: false,
                      error: "Graph needs CPU placement" }
                  : { type: "hockey_detect_result", requestId: req.requestId, photoId: req.photoId, ok: true,
                      detections: [{ label: "puck", score: 0.8, box: { x1: 0.4, y1: 0.4, x2: 0.42, y2: 0.42 } }] },
              }));
            });
          },
        },
      });
      return { ranked, gpuOrder, phases, playerRequests, lastProgress: lastProgress as PipelineProgress | null };
    };

    const off = await runWith([]);
    const on = await runWith([puck, player]);

    expect(off.gpuOrder.some((type) => type.startsWith("run_hockey_detect"))).toBe(false);
    expect(off.ranked.photos.every((photo) => photo.hockeyDetections === undefined)).toBe(true);

    // Pose drains and is released, each detector runs alone and is released, then the jersey reader and SigLIP.
    const puckAt = on.gpuOrder.indexOf(`run_hockey_detect:${puck.id}`);
    const playerAt = on.gpuOrder.indexOf(`run_hockey_detect:${player.id}`);
    expect(puckAt).toBeGreaterThan(on.gpuOrder.lastIndexOf("run_layer2_pose"));
    expect(on.gpuOrder.slice(puckAt - 1, playerAt + 1)).toEqual([
      "unload_models", `run_hockey_detect:${puck.id}`, "unload_models", `run_hockey_detect:${player.id}`,
    ]);
    const later = on.gpuOrder.slice(playerAt + 1);
    expect(later).toContain("run_layer3_siglip");
    expect(later.some((type) => type.startsWith("run_hockey_detect") || type === "run_layer2_pose")).toBe(false);
    expect(on.phases.indexOf("hockey_detect")).toBeGreaterThan(on.phases.indexOf("layer2_player_sharp"));
    expect(on.phases.indexOf("hockey_detect")).toBeLessThan(on.phases.indexOf("layer3_siglip"));

    // A failing detector stops after one photo, reports the failure and never blocks the run.
    expect(on.playerRequests).toBe(1);
    expect(on.lastProgress).toMatchObject({
      phase: "complete",
      hockeyDetectError: `The ${player.id} detector could not finish. Ranking continues without it.`,
      hockeyDetect: { modelCount: 2, modelIndex: 2, modelId: player.id, finished: true },
    });
    expect(off.lastProgress?.hockeyDetect).toBeUndefined();
    const detected = on.ranked.photos.filter((photo) => photo.hockeyDetections);
    expect(detected.length).toBeGreaterThan(0);
    for (const photo of detected) {
      expect(photo.hockeyDetections!.models.map((entry) => entry.detectorId)).toEqual([puck.id]);
    }

    // Detections feed ranking only through the bounded puck/goalie bonus on detected photos.
    const offScores = new Map(off.ranked.photos.map((photo) => [photo.id, photo.finalScore]));
    for (const photo of on.ranked.photos) {
      const delta = photo.finalScore - offScores.get(photo.id)!;
      if (!photo.hockeyDetections) expect(delta).toBe(0);
      expect(delta).toBeGreaterThanOrEqual(0);
      expect(delta).toBeLessThanOrEqual(5);
    }
  });

  it.runIf(process.env.HOCKEY_PIC_BENCH)("benchmarks synthetic worker scheduling", async () => {
    const delayed = (worker: WorkerLike) => intercept(worker, (req, send) => {
      const ms = req.type === "analyze_file"
        ? (Number(req.fileName.slice(4, 8)) % 12 === 0 ? 14 : 3)
        : {
            measure_player_sharpness: 7,
            verify_panoramic_focus: 5,
            run_layer2_pose: 4,
            run_layer3_siglip: 3,
            run_siglip_embeddings: 3,
            run_jersey_reads: 3,
            run_hockey_detect: 3,
            check_capabilities: 0,
            unload_models: 0,
          }[req.type];
      setTimeout(send, ms);
    });
    for (let i = 0; i < 3; i++) {
      const params = await syntheticRun(96);
      const start = performance.now();
      const times = new Map<string, number>();
      const result = await runLayeredPipeline({
        ...params,
        hooks: {
          ...params.hooks,
          createMetricsWorker: () => delayed(params.hooks.createMetricsWorker()),
          createInferenceWorker: () => delayed(params.hooks.createInferenceWorker()),
        },
        onProgress: ({ phase }) => {
          if (!times.has(phase)) times.set(phase, Math.round(performance.now() - start));
        },
      });
      console.log(
        "Synthetic 96 frames, elapsed ms:", Object.fromEntries(times),
        result.selectedPhotos.map((p) => p.fileName),
      );
      expect(result.photos.filter((p) => p.layer2?.playerSharpnessChecked)).toHaveLength(48);
    }
  }, 15_000);

  it("refills metrics lanes and decouples ordered poses from Player Sharp via separate queues without changing ranks", async () => {
    const params = await syntheticRun(96);
    const reference = await runLayeredPipeline(await syntheticRun(96));
    let workers = 0;
    let metricsStarted = 0;
    let metricsAtFirstReturn = 0;
    let poses = 0;
    let focusDone = 0;
    let maxPendingFocus = 0;
    let activeGpu = 0;
    let peakGpu = 0;
    let focusAtSiglip = 0;
    const focusProgress: number[] = [];
    const ranked = await runLayeredPipeline({
      ...params,
      hooks: {
        ...params.hooks,
        createMetricsWorker: () => {
          workers++;
          return intercept(createFakeMetricsWorker(), (req, send) => {
            if (req.type === "measure_player_sharpness") {
              setImmediate(send);
            } else if (++metricsStarted === 1) {
              setImmediate(() => {
                metricsAtFirstReturn = metricsStarted;
                send();
              });
            } else send();
          });
        },
        createInferenceWorker: () => intercept(params.hooks.createInferenceWorker(), (req, send) => {
          if (req.type === "run_layer2_pose") {
            poses++;
            peakGpu = Math.max(peakGpu, ++activeGpu);
            maxPendingFocus = Math.max(maxPendingFocus, poses - focusDone);
          }
          send();
        }),
      },
      onPhotoProcessed: (photo) => {
        if (photo.layer3 || !photo.layer2) return;
        if (photo.layer2.playerSharpnessChecked) focusDone++;
        else activeGpu--;
      },
      onProgress: (p) => {
        if (p.phase === "layer2_player_sharp") {
          focusProgress.push(p.playerSharpCompleted);
        }
        if (p.phase === "layer3_siglip" && p.layer3Completed === 0) {
          focusAtSiglip = focusDone;
        }
      },
    });
    expect(metricsAtFirstReturn).toBeGreaterThan(12);
    expect(poses).toBe(params.photos.length);
    expect(peakGpu).toBe(1);
    // Pose queues into Player Sharp's dedicated PhaseQueue without stalling on slower focus workers.
    expect(maxPendingFocus).toBeGreaterThan(workers);
    expect(focusProgress.at(-1)).toBe(poses);
    expect(focusProgress).toEqual([...focusProgress].sort((a, b) => a - b));
    expect(focusAtSiglip).toBe(poses);
    expect(ranked).toEqual(reference);
  });

  it("streams Capture, Pose, and Player Sharp before Action and Distinct", async () => {
    const params = await syntheticRun(36);
    const computeClient = new ComputeWorkerClient();
    const latePick = params.photos[34]!;
    latePick.operatorDecision = "pick";

    let captureCompleted = 0;
    let poseCompleted = 0;
    let focusCompleted = 0;
    let captureAtFirstPose = -1;
    let captureAtFirstFocus = -1;
    const distinctProgress: PipelineProgress[] = [];
    let activeGpu = 0;
    let peakGpu = 0;
    const modelOrder: string[] = [];

    const ranked = await runLayeredPipeline({
      ...params,
      hooks: {
        ...params.hooks,
        computeClient,
        createMetricsWorker: () =>
          intercept(createFakeMetricsWorker(), (req, send) => {
            // Delay later Capture windows so earlier chunks clearly overlap with Pose & Player Sharp.
            if (req.type === "analyze_file") {
              const num = Number(req.fileName.slice(4, 8));
              if (num > 12) {
                setTimeout(send, 8);
                return;
              }
            }
            send();
          }),
        createInferenceWorker: () =>
          intercept(params.hooks.createInferenceWorker(), (req, send) => {
            if (
              req.type === "run_layer2_pose" ||
              req.type === "run_layer3_siglip"
            ) {
              if (modelOrder.at(-1) !== req.type) modelOrder.push(req.type);
              peakGpu = Math.max(peakGpu, ++activeGpu);
              if (req.type === "run_layer2_pose" && captureAtFirstPose < 0) {
                captureAtFirstPose = captureCompleted;
              }
            }
            send();
          }),
      },
      onPhotoProcessed: (photo) => {
        if (photo.stageStatus === "layer1_passed") {
          captureCompleted += 1;
        } else if (photo.layer2 && !photo.layer3) {
          if (photo.layer2.playerSharpnessChecked) {
            focusCompleted += 1;
            if (captureAtFirstFocus < 0) captureAtFirstFocus = captureCompleted;
          } else {
            poseCompleted += 1;
            activeGpu -= 1;
          }
        } else if (photo.layer3) {
          activeGpu -= 1;
        }
      },
      onProgress: (p) => {
        if (p.distinctCompleted > (distinctProgress.at(-1)?.distinctCompleted ?? 0)) {
          distinctProgress.push(p);
        }
      },
    });

    // Pose and Player Sharp both started while Capture still had photos remaining.
    expect(captureAtFirstPose).toBeGreaterThanOrEqual(12);
    expect(captureAtFirstPose).toBeLessThan(36);
    expect(captureAtFirstFocus).toBeGreaterThanOrEqual(12);
    expect(captureAtFirstFocus).toBeLessThan(36);

    // Distinct processes all 36 frames but no longer keeps two from every burst.
    expect(distinctProgress.at(-1)).toMatchObject({
      distinctCompleted: 36,
      distinctSurvivors: 19,
      distinctDuplicates: 17,
    });
    expect(focusCompleted).toBe(poseCompleted);
    expect(new Set(ranked.photos.map((p) => p.burstId)).size).toBe(12);

    // GPU stays strictly serialized and model phases never interleave.
    expect(peakGpu).toBe(1);
    expect(modelOrder.slice(0, 2)).toEqual(["run_layer2_pose", "run_layer3_siglip"]);

    // Operator pick in a later Capture window still advanced through Pose & Player Sharp.
    const latePickFinal = ranked.photos.find((p) => p.id === latePick.id)!;
    expect(latePickFinal.layer2?.playerSharpnessChecked).toBe(true);
  });

  it("keeps Pose & Eyes isolated from Action scoring on the GPU without interleaving models", async () => {
    const params = await syntheticRun(36);
    const maxActionBudget = 12;
    const sceneHashes = [
      "0000000000000000",
      "ffffffffffffffff",
      "0000ffff0000ffff",
    ];
    const sceneSwatches = ["#102448", "#e8d2b4", "#1b5e20"];

    let captureCompleted = 0;
    let lastDistinctCompleted = 0;
    let distinctCompletedAtFirstSiglip = -1;
    let captureCompletedAtFirstSiglip = -1;
    let activeGpu = 0;
    let peakGpu = 0;
    let siglipCalls = 0;
    let poseCompleted = 0;
    let poseCompletedAtFirstSiglip = -1;
    const gpuModelRuns: string[] = [];

    const ranked = await runLayeredPipeline({
      ...params,
      roster: coverageRoster,
      pipelineConfig: {
        ...params.pipelineConfig,
        maxActionCandidates: maxActionBudget,
      },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () => {
          const base = createFakeMetricsWorker();
          const wrapped: WorkerLike = {
            onmessage: null,
            onerror: null,
            terminate: () => base.terminate(),
            postMessage(raw) {
              const req = raw as MetricsWorkerRequest;
              base.onmessage = (event) => {
                const msg = (event as MessageEvent).data as Record<string, unknown>;
                if (msg.type === "analyze_result" && req.type === "analyze_file") {
                  const num = Number(req.fileName.slice(4, 8));
                  const sceneIdx = Math.min(2, Math.floor((num - 1) / 12));
                  const l1 = msg.layer1 as Record<string, unknown>;
                  msg.layer1 = {
                    ...l1,
                    dHashHex: sceneHashes[sceneIdx],
                    dominantSwatchHex: sceneSwatches[sceneIdx],
                  };
                }
                wrapped.onmessage?.({ data: msg } as MessageEvent);
              };
              if (req.type === "analyze_file") {
                const num = Number(req.fileName.slice(4, 8));
                if (num > 24) {
                  setTimeout(() => base.postMessage(raw), 15);
                  return;
                }
              }
              base.postMessage(raw);
            },
          };
          return wrapped;
        },
        createInferenceWorker: () => {
          const base = params.hooks.createInferenceWorker();
          const wrapped: WorkerLike = {
            onmessage: null,
            onerror: null,
            terminate: () => base.terminate(),
            postMessage(raw) {
              const req = raw as InferenceWorkerRequest;
              base.onmessage = (event) => {
                const msg = (event as MessageEvent).data as Record<string, unknown>;
                if (
                  msg.type === "layer2_pose_result" ||
                  msg.type === "layer3_siglip_result"
                ) {
                  activeGpu -= 1;
                }
                wrapped.onmessage?.(event);
              };
              if (
                req.type === "run_layer2_pose" ||
                req.type === "run_layer3_siglip"
              ) {
                if (gpuModelRuns.at(-1) !== req.type) gpuModelRuns.push(req.type);
                peakGpu = Math.max(peakGpu, ++activeGpu);
                if (req.type === "run_layer3_siglip") {
                  siglipCalls += 1;
                  if (captureCompletedAtFirstSiglip < 0) {
                    captureCompletedAtFirstSiglip = captureCompleted;
                    poseCompletedAtFirstSiglip = poseCompleted;
                    distinctCompletedAtFirstSiglip = lastDistinctCompleted;
                  }
                }
              }
              base.postMessage(raw);
            },
          };
          return wrapped;
        },
      },
      onPhotoProcessed: (photo) => {
        if (photo.stageStatus === "layer1_passed") {
          captureCompleted += 1;
        } else if (photo.layer2 && !photo.layer3 && !photo.layer2.playerSharpnessChecked) {
          poseCompleted += 1;
        }
      },
      onProgress: (p) => {
        lastDistinctCompleted = p.distinctCompleted;
      },
    });

    // Action scoring waits until Pose & Eyes finishes and runs before Distinct so GPU models never interleave.
    expect(captureCompletedAtFirstSiglip).toBe(36);
    expect(distinctCompletedAtFirstSiglip).toBe(0);
    expect(poseCompletedAtFirstSiglip).toBe(36);
    expect(gpuModelRuns).toEqual(["run_layer2_pose", "run_layer3_siglip"]);

    expect(peakGpu).toBe(1);
    expect(siglipCalls).toBe(maxActionBudget);
    expect(ranked.selectedPhotos.length).toBeGreaterThan(0);
  });

  it("keeps Capture, Pose & Eyes, Player Sharp, and Distinct moving past the first batch even when streamed SigLIP is slow", async () => {
    const params = await syntheticRun(48);
    // 4 distinct scenes (12 photos each) so Distinct emits 3+ Action chunks mid-run,
    // which previously filled distinctToActionChannel(2) + focusToDistinctChannel(2)
    // and froze Pose & Eyes after the first batch while SigLIP was slow.
    const sceneHashes = [
      "0000000000000000",
      "ffffffffffffffff",
      "0000ffff0000ffff",
      "ffff0000ffff0000",
    ];
    const sceneSwatches = ["#102448", "#e8d2b4", "#1b5e20", "#8b0000"];

    let poseCompleted = 0;
    let firstSiglipDelayed = false;
    let releaseSlowSiglip: (() => void) | null = null;
    let poseCompletedBeforeFirstSiglipFinished = 0;

    const ranked = await runLayeredPipeline({
      ...params,
      pipelineConfig: {
        ...params.pipelineConfig,
        maxActionCandidates: 16,
      },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () => {
          const base = createFakeMetricsWorker();
          const wrapped: WorkerLike = {
            onmessage: null,
            onerror: null,
            terminate: () => base.terminate(),
            postMessage(raw) {
              const req = raw as MetricsWorkerRequest;
              base.onmessage = (event) => {
                const msg = (event as MessageEvent).data as Record<string, unknown>;
                if (msg.type === "analyze_result" && req.type === "analyze_file") {
                  const num = Number(req.fileName.slice(4, 8));
                  const sceneIdx = Math.min(3, Math.floor((num - 1) / 12));
                  const l1 = msg.layer1 as Record<string, unknown>;
                  msg.layer1 = {
                    ...l1,
                    dHashHex: sceneHashes[sceneIdx],
                    dominantSwatchHex: sceneSwatches[sceneIdx],
                  };
                }
                wrapped.onmessage?.({ data: msg } as MessageEvent);
              };
              base.postMessage(raw);
            },
          };
          return wrapped;
        },
        createInferenceWorker: () => {
          const base = params.hooks.createInferenceWorker();
          const wrapped: WorkerLike = {
            onmessage: null,
            onerror: null,
            terminate: () => base.terminate(),
            postMessage(raw) {
              const req = raw as InferenceWorkerRequest;
              base.onmessage = (event) => wrapped.onmessage?.(event);
              if (req.type === "run_layer3_siglip" && !firstSiglipDelayed) {
                firstSiglipDelayed = true;
                // Hold the first SigLIP call slightly to simulate slow SigLIP model load/score.
                setTimeout(() => base.postMessage(raw), 40);
                return;
              }
              if (req.type === "run_layer3_siglip" && firstSiglipDelayed && !releaseSlowSiglip) {
                releaseSlowSiglip = () => base.postMessage(raw);
                setTimeout(() => releaseSlowSiglip?.(), 30);
                return;
              }
              base.postMessage(raw);
            },
          };
          return wrapped;
        },
      },
      onPhotoProcessed: (photo) => {
        if (photo.layer2 && !photo.layer3 && !photo.layer2.playerSharpnessChecked) {
          poseCompleted += 1;
          if (!firstSiglipDelayed) {
            poseCompletedBeforeFirstSiglipFinished = poseCompleted;
          }
        }
      },
    });

    // All 48 poses completed (never stuck after the first 12-photo batch), and all 48 photos
    // flowed cleanly through Capture, Pose, Player Sharp, Distinct, and Action.
    expect(poseCompleted).toBe(48);
    expect(poseCompletedBeforeFirstSiglipFinished).toBeGreaterThanOrEqual(12);
    expect(ranked.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
    expect(ranked.photos.filter((p) => p.layer3?.siglipActionScore != null).length).toBe(16);
  });

  it("streams out-of-order relativePath vs lastModified folders (Canon rollover) without stalling Distinct", async () => {
    const params = await syntheticRun(36);
    // Simulate Canon folder rollover where 101CANON sorts alphabetically after 100CANON
    // even though 101CANON photos were shot earlier (earlier lastModified timestamps).
    for (let i = 0; i < 36; i += 1) {
      const photo = params.photos[i]!;
      const asset = params.assetMap.get(photo.id)!;
      const isSecondHalf = i >= 18;
      const shiftedTime = isSecondHalf
        ? 1_700_000_000_000 + (i - 18) * 3_000
        : 1_700_000_100_000 + i * 3_000;
      photo.lastModified = shiftedTime;
      photo.relativePath = isSecondHalf
        ? `DCIM/101CANON/${photo.fileName}`
        : `DCIM/100CANON/${photo.fileName}`;
      asset.lastModified = shiftedTime;
      asset.relativePath = photo.relativePath;
    }

    let playerSharpDuringCapture = 0;
    const ranked = await runLayeredPipeline({
      ...params,
      hooks: {
        ...params.hooks,
        createMetricsWorker: () => {
          const base = createFakeMetricsWorker();
          const wrapped: WorkerLike = {
            onmessage: null,
            onerror: null,
            terminate: () => base.terminate(),
            postMessage(raw) {
              const req = raw as MetricsWorkerRequest;
              base.onmessage = (event) => wrapped.onmessage?.(event);
              if (req.type === "analyze_file" && req.relativePath.includes("100CANON")) {
                setTimeout(() => base.postMessage(raw), 15);
                return;
              }
              base.postMessage(raw);
            },
          };
          return wrapped;
        },
      },
      onProgress: (p) => {
        if (p.phase === "scanning" && p.layer1Completed < 36) {
          playerSharpDuringCapture = Math.max(playerSharpDuringCapture, p.playerSharpCompleted);
        }
      },
    });

    // Capture aligned to chronological order so Pose & Player Sharp streamed
    // before Capture finished instead of stalling at cursor 0.
    expect(playerSharpDuringCapture).toBeGreaterThan(0);
    expect(ranked.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
    expect(ranked.selectedPhotos.length).toBeGreaterThan(0);
  });

  it("reconciles late EXIF and operator changes against whole-game burst selection", async () => {
    const params = await syntheticRun(36);
    const first = params.photos[0]!;
    const late = params.photos[32]!;
    params.assetMap.get(late.id)!.lastModified = first.lastModified + 50;
    let pinned = false;
    const result = await runLayeredPipeline({
      ...params,
      onProgress: (p) => {
        if (p.playerSharpCompleted > 0 && p.playerSharpCompleted < p.playerSharpTotal) pinned = true;
      },
      getOperatorFields: (id) => id === params.photos[3]!.id && pinned
        ? { ...params.photos[3]!, operatorDecision: "pick" }
        : undefined,
    });
    expect(pinned).toBe(true);
    expect(result.photos.find((p) => p.id === late.id)?.burstSize).toBe(4);
    const expected = assignBursts(result.photos);
    const metadata = (photos: PhotoRecord[]) => photos.map((p) => [
      p.id, p.burstId, p.burstIndex, p.burstSize, p.isBurstLeader, p.stageStatus === "burst_duplicate",
    ]).sort();
    expect(metadata(result.photos)).toEqual(metadata(expected));
  });

  it("reselects an earlier burst when a panoramic confirmation changes its saved shot", async () => {
    const params = await syntheticRun(18);
    const cached = await runLayeredPipeline(params);
    const photos = cached.photos.map((p) => ({ ...p, layer3: null }));
    const [first, confirmed, leader] = params.photos.slice(0, 3)
      .map((p) => photos.find((photo) => photo.id === p.id)!);
    leader.layer2 = { ...leader.layer2!, playerSharpnessScore: 99 };
    for (const shot of [first, confirmed]) {
      shot.panoramicAction = {
        version: 1, isCandidate: true, type: "shot_on_goal", confidence: 0.3,
        phase: "release", phaseConfidence: 0.8, perspective: "offensive",
        geomScore: shot === first ? 0.7 : 0.65, hiResVerified: false,
        shooter: null, goalie: null, goalStructure: null, puck: null, corridor: null,
      };
    }
    let edited = false;
    const result = await runLayeredPipeline({
      ...params, photos,
      pipelineConfig: { ...params.pipelineConfig, maxSurvivorsPerSubBurst: 1 },
      onProgress: (p) => {
        if (p.distinctCompleted > 0 && p.distinctCompleted < photos.length) edited = true;
      },
      getOperatorFields: (id) => id === confirmed.id && edited
        ? { ...confirmed, panoramicOverride: { status: "confirmed" } }
        : undefined,
    });
    expect(result.photos.find((p) => p.id === confirmed.id)?.layer3?.siglipActionScore).toBeDefined();
    expect(result.photos.find((p) => p.id === first.id)?.stageStatus).toBe("burst_duplicate");
  });

  it("pauses only Capture, ranks a partial window and resumes unread files from the saved session", async () => {
    const params = await syntheticRun(36);
    const sessionId = "partial-capture";
    const pause = createPauseController();
    const progress: PipelineProgress[] = [];
    const reads: string[] = [];
    const photos = params.photos.map((photo) => ({ ...photo, sessionId }));
    const latePick = photos.at(-1)!;
    latePick.operatorDecision = "pick";
    const hooks = {
      ...params.hooks,
      persistToIndexedDb: true,
      createMetricsWorker: () => intercept(createFakeMetricsWorker(), (req, send) => {
        if (req.type === "analyze_file") reads.push(req.fileName);
        send();
      }),
    };
    const subset = await runLayeredPipeline({
      ...params, sessionId, photos, hooks,
      pauseController: pause.controller,
      onProgress: (p) => {
        progress.push(p);
        if (p.layer1Completed === 1) pause.pauseCapture();
      },
    });
    const count = reads.length;
    expect(count).toBeGreaterThan(0);
    expect(count).toBeLessThan(12);
    expect(subset.photos).toHaveLength(count);
    expect(subset.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
    expect(subset.selectedPhotos.length).toBeGreaterThan(0);
    expect(subset.photos.some((p) => p.layer3)).toBe(true);
    expect(progress.some((p) => p.phase === "paused")).toBe(false);
    expect(progress.at(-1)).toMatchObject({
      phase: "complete", capturePaused: true, totalDiscovered: 36, layer1Completed: count,
      layer2Completed: count, layer2Total: count, playerSharpCompleted: count, playerSharpTotal: count,
      distinctCompleted: count,
    });

    const saved = await loadSessionPhotos(sessionId);
    expect(await loadSessionMeta(sessionId)).toMatchObject({ totalPhotos: 36, capturePaused: true });
    expect(saved.filter((p) => p.stageStatus === "discovered")).toHaveLength(36 - count);
    const resumed = await runLayeredPipeline({ ...params, sessionId, photos: saved, hooks });
    expect(reads.sort()).toEqual(photos.map((p) => p.fileName).sort());
    expect(resumed.photos).toHaveLength(36);
    expect(resumed.selectedPhotos.map((p) => p.id)).toContain(latePick.id);
    expect((await loadSessionMeta(sessionId))?.capturePaused).toBeFalsy();
  });

  it("limits total captures exactly, keeps cached photos and resumes the remainder", async () => {
    const params = await syntheticRun(18);
    const cached = await runLayeredPipeline({ ...params, photos: [params.photos[17]!] });
    const photos = params.photos.map((photo) => photo.id === cached.photos[0]!.id
      ? cached.photos[0]! : photo);
    const reads: string[] = [];
    const hooks = {
      ...params.hooks,
      createMetricsWorker: () => intercept(createFakeMetricsWorker(), (req, send) => {
        if (req.type === "analyze_file") reads.push(req.fileName);
        send();
      }),
    };
    const progress: PipelineProgress[] = [];
    const limited = await runLayeredPipeline({
      ...params, photos, hooks, captureLimit: 5, onProgress: (p) => progress.push(p),
    });
    expect(reads).toHaveLength(4);
    expect(limited.photos).toHaveLength(5);
    expect(limited.photos.map((p) => p.id)).toContain(cached.photos[0]!.id);
    expect(progress.at(-1)).toMatchObject({
      phase: "complete", capturePaused: true, totalDiscovered: 18, layer1Completed: 5,
    });
    const byId = new Map(limited.photos.map((photo) => [photo.id, photo]));
    const resumed = await runLayeredPipeline({
      ...params, hooks, photos: photos.map((photo) => byId.get(photo.id) ?? photo),
    });
    expect(resumed.photos).toHaveLength(18);
    expect(reads).toHaveLength(17);
    await expect(runLayeredPipeline({ ...params, photos, captureLimit: 0 }))
      .rejects.toThrow(RangeError);
  });

  it("keeps later cached previews in a capture subset and drains them through focus", async () => {
    const params = await syntheticRun(36);
    const last = params.photos.at(-1)!;
    const cached = await runLayeredPipeline({ ...params, photos: [last] });
    last.layer1 = cached.photos[0]!.layer1;
    last.stageStatus = "layer1_passed";
    const pause = createPauseController();
    const ranked = await runLayeredPipeline({
      ...params,
      pauseController: pause.controller,
      onProgress: (p) => {
        if (p.layer1Completed === 14) pause.pauseCapture();
      },
    });
    expect(ranked.photos.length).toBeLessThan(36);
    expect(ranked.photos.find((p) => p.id === last.id)?.layer2?.playerSharpnessChecked).toBe(true);
    expect(ranked.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
  });

  it("drains all captured photos through Pose & Eyes when Capture pauses", async () => {
    const params = await syntheticRun(48);
    const sessionId = "pause-capture-full-pose";
    const pause = createPauseController();
    const progress: PipelineProgress[] = [];
    const photos = params.photos.map((photo) => ({ ...photo, sessionId }));
    const ranked = await runLayeredPipeline({
      ...params,
      sessionId,
      photos,
      pipelineConfig: { ...params.pipelineConfig, maxActionCandidates: 6 },
      portfolioConfig: { ...params.portfolioConfig, targetCount: 3 },
      pauseController: pause.controller,
      onProgress: (p) => {
        progress.push(p);
        if (p.layer1Completed >= 24) pause.pauseCapture();
      },
    });

    const capturedCount = ranked.photos.length;
    expect(capturedCount).toBeGreaterThanOrEqual(24);
    expect(capturedCount).toBeLessThan(48);
    const posedPhotos = ranked.photos.filter((p) => p.layer2 !== null);
    expect(posedPhotos).toHaveLength(capturedCount);
    expect(posedPhotos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);

    const finalProgress = progress.at(-1)!;
    expect(finalProgress).toMatchObject({
      phase: "complete",
      capturePaused: true,
      totalDiscovered: 48,
      layer1Completed: capturedCount,
      layer2Completed: capturedCount,
      layer2Total: capturedCount,
      poseSurvivors: capturedCount,
      poseSkipped: 0,
      playerSharpCompleted: capturedCount,
      playerSharpTotal: capturedCount,
    });
    // Burst metadata stays consistent with whole-subset burst assignment.
    const expected = assignBursts(ranked.photos);
    const metadata = (list: PhotoRecord[]) => list.map((p) => [
      p.id, p.burstId, p.burstIndex, p.burstSize, p.isBurstLeader, p.stageStatus === "burst_duplicate",
    ]).sort();
    expect(metadata(ranked.photos)).toEqual(metadata(expected));
  });

  it("checks every player in a burst before advancing only the sharpest to action scoring", async () => {
    const params = await syntheticRun(3);
    const [first, second, third] = params.photos;
    const focus = new Map([[first.id, 94], [second.id, 75], [third.id, 15]]);
    const result = await runLayeredPipeline({
      ...params,
      pipelineConfig: { ...params.pipelineConfig, maxSurvivorsPerSubBurst: 1 },
      portfolioConfig: { ...params.portfolioConfig, targetCount: 1 },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () => {
          const worker = createFakeMetricsWorker();
          return intercept(worker, (request, send) => {
            if (request.type !== "measure_player_sharpness") return send();
            queueMicrotask(() => worker.onmessage?.({ data: {
              type: "player_sharpness_result", requestId: request.requestId, photoId: request.photoId,
              ok: true, playerSharpnessScore: focus.get(request.photoId), subjectSharpnessScore: null,
            } }));
          });
        },
      },
    });
    expect(result.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
    expect(result.photos.filter((p) => p.isBurstLeader).map((p) => p.id)).toEqual([first.id]);
    // Both sharp frames in the burst are evaluated by Action before Distinct deduplicates them;
    // the blurry frame is rejected at Player Sharp and never reaches Action.
    expect(result.photos.filter((p) => p.layer3).map((p) => p.id)).toEqual([first.id, second.id]);
    expect(result.photos.find((p) => p.id === second.id)?.stageStatus).toBe("burst_duplicate");
    expect(result.photos.find((p) => p.id === third.id)?.stageStatus).toBe("rejected_blur");
  });

  it("rechecks cached focus before grouping and keeps favorites when the gate changes", async () => {
    const params = await syntheticRun(3);
    const first = await runLayeredPipeline(params);
    const photos = first.photos.map((p) => ({ ...p, layer3: null }));
    const favorite = photos.find((p) => p.stageStatus === "burst_duplicate")!;
    favorite.operatorDecision = "pick";
    const resumed = await runLayeredPipeline({
      ...params,
      photos,
      portfolioConfig: { ...params.portfolioConfig, minSharpnessGate: 95 },
    });
    expect(resumed.photos.every((p) => !p.isBurstLeader)).toBe(true);
    expect(resumed.photos.filter((p) => p.layer3).map((p) => p.id)).toEqual([favorite.id]);
    expect(resumed.selectedPhotos.map((p) => p.id)).toEqual([favorite.id]);
    const restored = await runLayeredPipeline({ ...params, photos: resumed.photos });
    expect(restored.photos.find((p) => p.isBurstLeader)?.id).toBe(first.photos.find((p) => p.isBurstLeader)?.id);
    expect(restored.photos.every((p) => p.stageStatus !== "rejected_blur")).toBe(true);
  });

  it("pauses prefetched poses, cancels both stages and resumes unfinished focus without repeating pose", async () => {
    const params = await syntheticRun(12);
    const abort = new AbortController();
    const pause = createPauseController();
    const posed: string[] = [];
    const focus: string[] = [];
    let partial: PhotoRecord[] = [];
    const pausedSnapshots: PhotoRecord[][] = [];
    let pauses = 0;
    let dispatchedDuringPause = false;
    const run = runLayeredPipeline({
      ...params,
      signal: abort.signal,
      pauseController: pause.controller,
      onPausePhotos: (photos) => { pausedSnapshots.push(photos); },
      onCancelPhotos: (photos) => { partial = photos; },
      onProgress: (p) => {
        if (p.phase === "layer2_pose" && p.layer2Completed === 1 && !pauses) pause.pause();
        if (p.phase === "paused") {
          pauses++;
          setImmediate(pause.resume);
        }
      },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () => intercept(createFakeMetricsWorker(), (req, send) => {
          if (req.type !== "measure_player_sharpness") return send();
          dispatchedDuringPause ||= pause.controller.isPaused();
          focus.push(req.photoId); // Keep focus in flight until cancellation.
        }),
        createInferenceWorker: () => intercept(params.hooks.createInferenceWorker(), (req, send) => {
          if (req.type !== "run_layer2_pose") return send();
          dispatchedDuringPause ||= pause.controller.isPaused();
          posed.push(req.photoId);
          if (posed.length === 2) setImmediate(() => abort.abort());
          else send();
        }),
      },
    });
    await expect(run).rejects.toMatchObject({ name: "AbortError" });
    expect(pauses).toBe(1);
    expect(pausedSnapshots).toHaveLength(1);
    expect(pausedSnapshots[0]!.filter((p) => p.layer2).map((p) => p.id)).toEqual([posed[0]]);
    expect(dispatchedDuringPause).toBe(false);
    expect(focus).toEqual([posed[0]]);
    expect(partial.filter((p) => p.layer2).map((p) => p.id)).toEqual([posed[0]]);
    const retried: string[] = [];
    const ranked = await runLayeredPipeline({
      ...params,
      photos: partial,
      hooks: {
        ...params.hooks,
        createInferenceWorker: () => intercept(params.hooks.createInferenceWorker(), (req, send) => {
          if (req.type === "run_layer2_pose") retried.push(req.photoId);
          send();
        }),
      },
    });
    expect(retried).not.toContain(posed[0]);
    expect(retried).toContain(posed[1]);
    expect(ranked).toEqual(await runLayeredPipeline(await syntheticRun(12)));
  });

  it("runs discovery -> Layer 1 -> Layer 2 -> Layer 3 -> Layer 4 quotas -> lossless Finder write-back", async () => {
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV);
    const baseTime = Date.UTC(2026, 2, 14, 18, 0, 0);

    // 48 Canon EOS 7D Mark II photos across 16 rostered players (~3 shots per player)
    const files: File[] = [];
    for (let i = 1; i <= 48; i += 1) {
      const name = `0Q2A${String(i).padStart(4, "0")}.JPG`;
      const f = new File([buildMinimalJpeg(i)], name, {
        type: "image/jpeg",
        lastModified: baseTime + i * 2_000,
      });
      Object.defineProperty(f, "webkitRelativePath", {
        value: `DCIM/100EOS7D/${name}`,
      });
      files.push(f);
    }

    const discovered = await discoverAssetsFromFiles(files, "integration-session");
    expect(discovered.initialPhotos).toHaveLength(48);
    expect(discovered.games).toHaveLength(1);
    for (const [index, photo] of discovered.initialPhotos.entries()) {
      photo.manualJerseyNumber = roster[index % roster.length]!.jerseyNumber;
    }

    const abortController = new AbortController();
    const { controller: pauseController } = createPauseController();
    const memoryBlobs = {
      thumbnails: new Map<string, Blob>(),
      previews: new Map<string, Blob>(),
    };
    const phasesSeen = new Set<string>();
    const snapshots: PhotoRecord[][] = [];

    const ranked = await runLayeredPipeline({
      sessionId: "integration-session",
      sourceName: "EOS_DIGITAL",
      photos: discovered.initialPhotos,
      assetMap: discovered.assetMap,
      roster,
      pipelineConfig: {
        ...DEFAULT_PIPELINE_CONFIG,
        maxActionCandidates: 48,
      },
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: {
        ...DEFAULT_PORTFOLIO_CONFIG,
        targetCount: 32,
      },
      signal: abortController.signal,
      pauseController,
      onProgress: (p) => phasesSeen.add(p.phase),
      onRankedSnapshot: (snap) => snapshots.push(snap.photos),
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => createFakeInferenceWorker(),
        persistToIndexedDb: false,
        memoryBlobs,
      },
    });

    expect(phasesSeen.has("scanning")).toBe(true);
    expect(phasesSeen.has("layer2_pose")).toBe(true);
    expect(phasesSeen.has("layer3_siglip")).toBe(true);
    expect(phasesSeen.has("complete")).toBe(true);
    expect(snapshots).toHaveLength(1);
    expect(snapshots[0]?.some((p) => p.layer3?.siglipActionScore != null)).toBe(true);

    expect(ranked.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
    expect(ranked.selectedPhotos).toHaveLength(32);

    // Stop at representation, then honor the preferred second photo wherever identified.
    expect(ranked.rosterCoverage.every((c) => c.selectedCount >= 1)).toBe(true);
    for (const entry of ranked.rosterCoverage) {
      expect(entry.selectedCount).toBeGreaterThanOrEqual(Math.min(2, entry.candidateCount));
    }

    // Layer 5: Write Finder-sortable files + embedded XMP + By-Player folders + CSV manifest
    const outDir = new MockDirectoryHandle("Game1_Selected_200");
    const exportSummary = await exportPhotosToFinder({
      targetDirHandle: outDir as unknown as FileSystemDirectoryHandle,
      photos: ranked.photos,
      assetMap: discovered.assetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "organized_folder",
        exportScope: "selected_only",
        embedXmpInJpeg: true,
        createByPlayerFolders: true,
        writeXmpSidecars: true,
        writeCsvManifest: true,
      },
    });

    expect(exportSummary.exportedPhotos).toBe(32);
    expect(exportSummary.modifiedJpegs).toBe(32);
    expect(exportSummary.manifestWritten).toBe(true);
    expect(outDir.files.has("ranked-manifest.csv")).toBe(true);

    const rankedDir = outDir.dirs.get("01_Top-200_Ranked");
    expect(rankedDir).toBeDefined();
    const jpgNames = [...(rankedDir?.files.keys() ?? [])].filter((k) =>
      k.endsWith(".jpg"),
    );
    expect(jpgNames).toHaveLength(32);
    expect(jpgNames[0]).toMatch(/^R0001_S\d+_#/);

    // Verify embedded Adobe XMP header is present inside the written JPEG bytes
    const firstBytes = rankedDir!.files.get(jpgNames[0])!;
    const ascii = Buffer.from(firstBytes.subarray(0, 4096)).toString("latin1");
    expect(ascii).toContain("http://ns.adobe.com/xap/1.0/");
    expect(ascii).toContain("Rank-0001");
    expect(ascii).not.toContain("Selected-Top-200");
    expect(ascii).toContain('xmp:Rating="5"');
  });

  it("keeps decisions and saved JPEG details through later rankings and checkpoints", async () => {
    const files = Array.from(
      { length: 8 },
      (_, i) =>
        new File([buildMinimalJpeg(i + 1)], `0Q2A000${i + 1}.JPG`, {
          type: "image/jpeg",
          lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
        }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "edit-session");
    const rejectedId = initialPhotos[0]!.id;
    const pinnedId = initialPhotos[6]!.id;
    const live = new Map(initialPhotos.map((p) => [p.id, { ...p }]));
    const modelOrder: string[] = [];
    const original = initialPhotos[1]!;
    const file = {
      photoId: original.id,
      fileSize: original.fileSize + 4096,
      lastModified: original.lastModified + 86_400_000,
    };

    const ranked = await runLayeredPipeline({
      sessionId: "edit-session",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: coverageRoster,
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 8 },
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      onProgress: (progress) => {
        if (progress.phase === "layer4_ranking") {
          live.set(original.id, withSavedFile(original, file));
        }
      },
      onRankedSnapshot: () => {},
      onPhotoProcessed: () => {
        live.get(rejectedId)!.operatorDecision = "reject";
        live.get(pinnedId)!.operatorDecision = "pick";
      },
      getOperatorFields: (id) => live.get(id),
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => {
          const worker = createFakeInferenceWorker();
          return {
            ...worker,
            postMessage(raw) {
              const { type } = raw as InferenceWorkerRequest;
              if (type.startsWith("run_") && modelOrder.at(-1) !== type) modelOrder.push(type);
              worker.onmessage = this.onmessage;
              worker.postMessage(raw);
            },
          };
        },
        persistToIndexedDb: true,
        memoryBlobs: { thumbnails: new Map(), previews: new Map() },
      },
    });

    expect(modelOrder).toEqual([
      "run_layer2_pose",
      "run_layer3_siglip",
    ]);

    const result = new Map(ranked.photos.map((p) => [p.id, p]));
    expect(result.get(rejectedId)).toMatchObject({
      operatorDecision: "reject",
      selectedForGame: false,
    });
    expect(result.get(pinnedId)).toMatchObject({ operatorDecision: "pick", selectedForGame: true });
    const identity = {
      cameraLastModified: original.lastModified,
      fileSize: file.fileSize,
      lastModified: file.lastModified,
    };
    expect(result.get(original.id)).toMatchObject(identity);
    const stored = await loadSessionPhotos("edit-session");
    expect(stored.find((p) => p.id === original.id)).toMatchObject(identity);
  });

  it("skips no-player frames in Action without undoing manual picks or tags", async () => {
    const files = Array.from({ length: 6 }, (_, i) =>
      new File([buildMinimalJpeg(i + 1)], `IMG_000${i + 1}.JPG`, {
        type: "image/jpeg",
        lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
      }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "officials");
    const picked = initialPhotos[0];
    picked.operatorDecision = "pick";
    picked.manualJerseyNumber = "19";
    const ranked = await runLayeredPipeline({
      sessionId: "officials",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV),
      pipelineConfig: { ...DEFAULT_PIPELINE_CONFIG, maxActionCandidates: files.length },
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      onProgress: () => {},
      onRankedSnapshot: () => {},
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () =>
          createFakeInferenceWorker(null, evaluatePoseAndFraming([], 768, 512)),
        persistToIndexedDb: false,
        memoryBlobs: { thumbnails: new Map(), previews: new Map() },
      },
    });

    const noPlayers = ranked.photos.filter((p) => p.layer2?.playerCount === 0);
    expect(noPlayers).toHaveLength(files.length);
    expect(noPlayers.filter((p) => p.layer3).map((p) => p.id)).toEqual([picked.id]);
    expect(ranked.selectedPhotos).toMatchObject([
      { id: picked.id, operatorDecision: "pick", manualJerseyNumber: "19" },
    ]);
  });

  it("reports pose and action models that fell back to pixel estimates", async () => {
    const files = Array.from(
      { length: 4 },
      (_, i) =>
        new File([buildMinimalJpeg(i + 1)], `0Q2A000${i + 1}.JPG`, {
          type: "image/jpeg",
          lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
        }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "fallback-session");
    const messages: string[] = [];
    await runLayeredPipeline({
      sessionId: "fallback-session",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: [],
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 4 },
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      onProgress: (progress) => {
        messages.push(progress.message);
      },
      onRankedSnapshot: () => {},
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => {
          const worker = createFakeInferenceWorker();
          const fake: WorkerLike = {
            ...worker,
            postMessage(raw) {
              worker.onmessage = (event) => {
                const data = (event as MessageEvent).data as Record<string, unknown>;
                if (data.type === "layer2_pose_result") {
                  const analysis = data.analysis as Record<string, unknown>;
                  data.analysis = { ...analysis, fallbackReason: "pose weights 404" };
                }
                if (data.type === "layer3_siglip_result") {
                  data.siglipFallbackReason = "Invalid array length";
                }
                fake.onmessage?.({ data } as MessageEvent);
              };
              worker.postMessage(raw);
            },
          };
          return fake;
        },
        persistToIndexedDb: false,
        memoryBlobs: { thumbnails: new Map(), previews: new Map() },
      },
    });
    const last = messages[messages.length - 1];
    expect(last).toMatch(/Pose model failed on \d+ photos? \(pixel estimate used\): pose weights 404/);
    expect(last).toMatch(
      /Action scoring model failed on \d+ photos? \(pixel estimate used\): Invalid array length/,
    );
    expect(
      messages.some((message) => /(?:Read|Pose|Player sharp)(?::|\s)\s*\d[\d,]*\s*\//.test(message)),
    ).toBe(false);
    expect(messages.some((m) => m.startsWith("Scoring action and portraits") && m.includes("Invalid array length"))).toBe(true);
  });

  it("cancels immediately while paused during Action without waiting for unload_models", async () => {
    const files = Array.from(
      { length: 6 },
      (_, i) =>
        new File([buildMinimalJpeg(i + 1)], `0Q2A000${i + 1}.JPG`, {
          type: "image/jpeg",
          lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
        }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "pause-cancel-session");
    const abortController = new AbortController();
    const pauseCtrl = createPauseController();

    let actionCompletedBeforePause = 0;
    let inferenceTerminated = false;
    let unloadRequested = false;
    let cancelPhotosSynchronouslyReceived: PhotoRecord[] | null = null;
    let progressAfterAbort = 0;

    let resolvePaused!: () => void;
    const pausedPromise = new Promise<void>((resolve) => {
      resolvePaused = resolve;
    });

    const runPromise = runLayeredPipeline({
      sessionId: "pause-cancel-session",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: coverageRoster,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 6 },
      signal: abortController.signal,
      pauseController: pauseCtrl.controller,
      onProgress: (p) => {
        if (abortController.signal.aborted) {
          progressAfterAbort += 1;
          return;
        }
        if (p.phase === "layer3_siglip" && p.layer3Completed >= 2 && !pauseCtrl.controller.isPaused()) {
          actionCompletedBeforePause = p.layer3Completed;
          pauseCtrl.pause();
        } else if (p.phase === "paused") {
          resolvePaused();
        }
      },
      onRankedSnapshot: () => {},
      onCancelPhotos: (photos) => {
        cancelPhotosSynchronouslyReceived = photos;
      },
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => {
          const worker = createFakeInferenceWorker();
          return {
            onmessage: null,
            onerror: null,
            terminate() {
              inferenceTerminated = true;
              worker.terminate();
            },
            postMessage(raw) {
              const req = raw as InferenceWorkerRequest;
              if (req.type === "unload_models") {
                unloadRequested = true;
                // Deliberately hang unload_models — cancel must NOT wait on it!
                return;
              }
              worker.onmessage = this.onmessage;
              worker.postMessage(raw);
            },
          };
        },
        persistToIndexedDb: false,
        memoryBlobs: { thumbnails: new Map(), previews: new Map() },
      },
    });

    await pausedPromise;
    expect(actionCompletedBeforePause).toBeGreaterThanOrEqual(2);

    // Clicking cancel while paused must synchronously terminate workers and flush partial photos
    abortController.abort();
    expect(inferenceTerminated).toBe(true);
    expect(cancelPhotosSynchronouslyReceived).not.toBeNull();
    const actionSavedCount = (cancelPhotosSynchronouslyReceived as PhotoRecord[] | null)!.filter(
      (p) => p.layer3?.siglipActionScore != null,
    ).length;
    expect(actionSavedCount).toBeGreaterThanOrEqual(2);

    await expect(runPromise).rejects.toMatchObject({ name: "AbortError" });
    expect(unloadRequested).toBe(false);
    expect(progressAfterAbort).toBe(0);
  });

  it("cancels immediately during a slow in-flight Action frame and preserves partial progress on immediate re-run", async () => {
    const files = Array.from(
      { length: 4 },
      (_, i) =>
        new File([buildMinimalJpeg(i + 1)], `0Q2A000${i + 1}.JPG`, {
          type: "image/jpeg",
          lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
        }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "inflight-cancel-session");
    const abortController = new AbortController();
    const memoryBlobs = {
      thumbnails: new Map<string, Blob>(),
      previews: new Map<string, Blob>(),
    };

    let actionCallsRun1 = 0;
    let hangingPhotoId: string | null = null;
    let inferenceTerminated = false;
    let partialPhotos: PhotoRecord[] = [];
    let progressAfterAbort = 0;

    let resolveSecondActionStarted!: () => void;
    const secondActionStarted = new Promise<void>((resolve) => {
      resolveSecondActionStarted = resolve;
    });

    const firstRun = runLayeredPipeline({
      sessionId: "inflight-cancel-session",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: coverageRoster,
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 4 },
      signal: abortController.signal,
      pauseController: createPauseController().controller,
      onProgress: () => {
        if (abortController.signal.aborted) progressAfterAbort += 1;
      },
      onRankedSnapshot: () => {},
      onCancelPhotos: (photos) => {
        partialPhotos = photos;
      },
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => {
          const worker = createFakeInferenceWorker();
          return {
            onmessage: null,
            onerror: null,
            terminate() {
              inferenceTerminated = true;
              worker.terminate();
            },
            postMessage(raw) {
              const req = raw as InferenceWorkerRequest;
              if (req.type === "run_layer3_siglip") {
                actionCallsRun1 += 1;
                if (actionCallsRun1 === 2) {
                  hangingPhotoId = req.photoId;
                  resolveSecondActionStarted();
                  // Hang indefinitely to simulate a multi-second WebGPU Action frame
                  return;
                }
              }
              worker.onmessage = this.onmessage;
              worker.postMessage(raw);
            },
          };
        },
        persistToIndexedDb: false,
        memoryBlobs,
      },
    });

    await secondActionStarted;

    // Abort mid-Action frame: must terminate worker synchronously and not corrupt the aborted frame
    abortController.abort();
    expect(inferenceTerminated).toBe(true);
    expect(partialPhotos).toHaveLength(4);
    expect(partialPhotos.filter((p) => p.layer3?.siglipActionScore != null)).toHaveLength(1);
    const hangingRecord = partialPhotos.find((p) => p.id === hangingPhotoId)!;
    expect(hangingRecord.layer3?.siglipActionScore).toBeUndefined();
    expect(hangingRecord.stageStatus).not.toBe("error");

    await expect(firstRun).rejects.toMatchObject({ name: "AbortError" });
    expect(progressAfterAbort).toBe(0);

    // Immediate Re-Run with partialPhotos skips cached Capture, Pose and the completed Action photo
    let actionCallsRun2 = 0;
    const secondRun = await runLayeredPipeline({
      sessionId: "inflight-cancel-session",
      sourceName: "EOS_DIGITAL",
      photos: partialPhotos,
      assetMap,
      roster: coverageRoster,
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 4 },
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      onProgress: () => {},
      onRankedSnapshot: () => {},
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => {
          const worker = createFakeInferenceWorker();
          return {
            ...worker,
            postMessage(raw) {
              const req = raw as InferenceWorkerRequest;
              if (req.type === "run_layer3_siglip") actionCallsRun2 += 1;
              worker.onmessage = this.onmessage;
              worker.postMessage(raw);
            },
          };
        },
        persistToIndexedDb: false,
        memoryBlobs,
      },
    });

    expect(actionCallsRun2).toBe(3); // Only the 3 remaining frames, not the already-completed frame
    expect(secondRun.photos.every((p) => p.layer3?.siglipActionScore != null)).toBe(true);
  });

  it("cancels immediately during an in-flight Layer 1 batch without marking aborted frames as error", async () => {
    const files = Array.from(
      { length: 4 },
      (_, i) =>
        new File([buildMinimalJpeg(i + 1)], `0Q2A000${i + 1}.JPG`, {
          type: "image/jpeg",
          lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
        }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "l1-cancel-session");
    const abortController = new AbortController();
    let terminatedWorkers = 0;
    let partialPhotos: PhotoRecord[] = [];
    let analyzedCount = 0;

    let resolveHangingStarted!: () => void;
    const hangingStarted = new Promise<void>((resolve) => {
      resolveHangingStarted = resolve;
    });

    const runPromise = runLayeredPipeline({
      sessionId: "l1-cancel-session",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: [],
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 4 },
      signal: abortController.signal,
      pauseController: createPauseController().controller,
      onProgress: () => {},
      onRankedSnapshot: () => {},
      onCancelPhotos: (photos) => {
        partialPhotos = photos;
      },
      hooks: {
        createMetricsWorker: () => {
          const delegate = createFakeMetricsWorker();
          return {
            onmessage: null,
            onerror: null,
            terminate() {
              terminatedWorkers += 1;
              delegate.terminate();
            },
            postMessage(raw) {
              analyzedCount += 1;
              if (analyzedCount === 1) {
                delegate.onmessage = this.onmessage;
                delegate.postMessage(raw);
              } else {
                // Hang remaining frames in the batch
                resolveHangingStarted();
              }
            },
          };
        },
        createInferenceWorker: () => createFakeInferenceWorker(),
        persistToIndexedDb: false,
        memoryBlobs: { thumbnails: new Map(), previews: new Map() },
      },
    });

    await hangingStarted;
    // Wait a tick for the first frame to resolve
    await new Promise((r) => setTimeout(r, 15));

    abortController.abort();
    expect(terminatedWorkers).toBeGreaterThanOrEqual(1);
    await expect(runPromise).rejects.toMatchObject({ name: "AbortError" });

    // The 1 completed frame has layer1 metrics, and none of the aborted frames are marked "error"
    expect(partialPhotos.filter((p) => p.layer1 !== null)).toHaveLength(1);
    expect(partialPhotos.some((p) => p.stageStatus === "error")).toBe(false);
  });

  it("runs a secondary Player Sharp phase after Pose to reject back-focused players before Layer 3", async () => {
    const files = Array.from(
      { length: 4 },
      (_, i) =>
        new File([buildMinimalJpeg(i + 1)], `0Q2A000${i + 1}.JPG`, {
          type: "image/jpeg",
          lastModified: Date.UTC(2026, 2, 14, 18) + i * 60_000,
        }),
    );
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, "player-sharp-session");
    const phasesSeen: string[] = [];
    const playerSharpRequestedIds: string[] = [];
    const layer3RequestedIds: string[] = [];

    const stubKeypoints: Keypoint2D[] = Array.from({ length: 17 }, (_, i) => ({
      x: 0.4 + (i % 3) * 0.05,
      y: 0.2 + Math.floor(i / 3) * 0.1,
      score: 0.9,
    }));

    // Photo #2 has a sharp rink background but a back-focused soft player.
    const backFocusedPhotoId = initialPhotos[1]!.id;
    let heldFocus = false;
    let releaseFocus: () => void = () => {};
    const focusGate = new Promise<void>((resolve) => { releaseFocus = resolve; });
    const liveBatches: PhotoRecord[][] = [];
    const rankedSnapshot = vi.fn();

    const run = runLayeredPipeline({
      sessionId: "player-sharp-session",
      sourceName: "EOS_DIGITAL",
      photos: initialPhotos,
      assetMap,
      roster: coverageRoster,
      pipelineConfig: DEFAULT_PIPELINE_CONFIG,
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 4 },
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      onProgress: (p) => {
        if (phasesSeen.at(-1) !== p.phase) phasesSeen.push(p.phase);
      },
      onRankedSnapshot: rankedSnapshot,
      onLivePhotos: (photos) => liveBatches.push(photos),
      hooks: {
        createMetricsWorker: () => {
          const base = createFakeMetricsWorker();
          const worker: WorkerLike = {
            onmessage: null,
            onerror: null,
            terminate: () => base.terminate(),
            postMessage(raw) {
              const req = raw as MetricsWorkerRequest;
              if (req.type === "measure_player_sharpness") {
                playerSharpRequestedIds.push(req.photoId);
                const isBackFocused = req.photoId === backFocusedPhotoId;
                const respond = () => {
                  worker.onmessage?.({
                    data: {
                      type: "player_sharpness_result",
                      requestId: req.requestId,
                      photoId: req.photoId,
                      ok: true,
                      subjectSharpnessScore: isBackFocused ? 31 : 84,
                      subjectBackgroundBlurRatio: isBackFocused ? 0.45 : 1.75,
                      playerSharpnessScore: isBackFocused ? 34 : 86,
                      headSharpnessScore: isBackFocused ? 29 : 88,
                      eyeDetailScore: isBackFocused ? 23 : 85,
                      torsoSharpnessScore: isBackFocused ? 36 : 83,
                      subjectFocusRatio: isBackFocused ? 0.52 : 1.65,
                      playerFocusQuality: isBackFocused ? "back_focused" : "tack_sharp",
                    },
                  });
                };
                if (!isBackFocused && !heldFocus && playerSharpRequestedIds.includes(backFocusedPhotoId)) {
                  heldFocus = true;
                  void focusGate.then(respond);
                } else queueMicrotask(respond);
                return;
              }
              base.onmessage = worker.onmessage;
              base.postMessage(raw);
            },
          };
          return worker;
        },
        createInferenceWorker: () => {
          const worker = createFakeInferenceWorker();
          return {
            ...worker,
            postMessage(raw) {
              const req = raw as InferenceWorkerRequest;
              if (req.type === "run_layer2_pose") {
                queueMicrotask(() => {
                  this.onmessage?.({
                    data: {
                      type: "layer2_pose_result",
                      requestId: req.requestId,
                      ok: true,
                      photoId: req.photoId,
                      analysis: {
                        playerCount: 1,
                        primarySubjectBox: { x1: 0.2, y1: 0.12, x2: 0.72, y2: 0.9 },
                        jerseyCropBox: { x1: 0.28, y1: 0.2, x2: 0.65, y2: 0.58 },
                        eyeFocusBox: { x1: 0.4, y1: 0.16, x2: 0.54, y2: 0.26 },
                        primaryKeypoints: stubKeypoints,
                        faceEyeScore: 84,
                        eyesVisible: true,
                        faceOrientation: "frontal",
                        poseMovementScore: 78,
                        framingType: "whole_body",
                        framingScore: 88,
                      },
                    },
                  });
                });
                return;
              }
              if (req.type === "run_layer3_siglip") {
                layer3RequestedIds.push(req.photoId);
              }
              worker.onmessage = this.onmessage;
              worker.postMessage(raw);
            },
          };
        },
        persistToIndexedDb: false,
        memoryBlobs: { thumbnails: new Map(), previews: new Map() },
      },
    });

    try {
      await vi.waitFor(() => {
        expect(heldFocus).toBe(true);
        expect(liveBatches.map((batch) => countByFilter(batch).rejected)).toContain(1);
      }, { timeout: 3000 });
      expect(rankedSnapshot).not.toHaveBeenCalled();
      for (const batch of liveBatches) {
        expect(new Set(batch.map((photo) => photo.id)).size).toBe(batch.length);
      }
      expect(liveBatches.flat().find((photo) => photo.id === backFocusedPhotoId &&
        photo.stageStatus === "rejected_blur")?.layer2?.playerFocusQuality).toBe("back_focused");
    } finally {
      releaseFocus();
      await run;
    }
    const ranked = await run;

    expect(phasesSeen.slice(0, 7)).toEqual([
      "scanning",
      "layer2_pose",
      "layer2_player_sharp",
      "burst_identity",
      "layer3_siglip",
      "grouping_bursts",
      "layer4_ranking",
    ]);

    // Every posed photo was measured by the Player Sharp worker using pose keypoints
    expect(playerSharpRequestedIds.sort()).toEqual(initialPhotos.map((p) => p.id).sort());

    // The back-focused player was rejected at Player Sharp, never reached Layer 3, and shows in dropped:player_sharp
    expect(layer3RequestedIds).not.toContain(backFocusedPhotoId);
    const backFocused = ranked.photos.find((p) => p.id === backFocusedPhotoId)!;
    expect(backFocused.layer2?.playerSharpnessChecked).toBe(true);
    expect(backFocused.layer2?.playerFocusQuality).toBe("back_focused");
    expect(backFocused.layer2).toMatchObject({ eyeDetailScore: 23, torsoSharpnessScore: 36 });
    expect(backFocused.stageStatus).toBe("rejected_blur");
    expect(backFocused.selectedForGame).toBe(false);
    expect(droppedAt(backFocused, "player_sharp")).toBe(true);
    expect(droppedAt(backFocused, "distinct")).toBe(false);

    // The remaining 3 tack-sharp players survived Player Sharp and ran Layer 3
    const sharpSurvivors = ranked.photos.filter((p) => p.id !== backFocusedPhotoId);
    expect(sharpSurvivors.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
    expect(sharpSurvivors.every((p) => p.layer3?.siglipActionScore != null)).toBe(true);
  });

  it("aborts and awaits sibling pre-Distinct stages cleanly on a non-abort Capture error", async () => {
    const params = await syntheticRun(24);
    let settledRejection = false;
    let progressAfterReject = 0;
    let focusStartedOnPhoto: string | null = null;
    let triggerFailure = false;
    const processedById = new Map<string, PhotoRecord>();

    const runPromise = runLayeredPipeline({
      ...params,
      onPhotoProcessed: (photo) => {
        processedById.set(photo.id, photo);
      },
      onProgress: (p) => {
        if (settledRejection) progressAfterReject += 1;
        // Once Pose & Focus have started on Window 0 while Capture is in Window 1, throw a non-abort error.
        if (!triggerFailure && focusStartedOnPhoto && p.layer1Completed >= 14) {
          triggerFailure = true;
          throw new Error("storage quota exceeded");
        }
      },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () =>
          intercept(createFakeMetricsWorker(), (req, send) => {
            if (req.type !== "measure_player_sharpness") return send();
            if (!focusStartedOnPhoto) {
              focusStartedOnPhoto = req.photoId;
              // Hold the first Focus measurement open so it is in-flight when Capture fails.
              return;
            }
            send();
          }),
      },
    });

    await expect(runPromise).rejects.toThrow("storage quota exceeded");
    settledRejection = true;
    await new Promise((r) => setTimeout(r, 20));

    expect(focusStartedOnPhoto).not.toBeNull();
    expect(progressAfterReject).toBe(0);
    // The in-flight Focus frame must NOT have been silently marked checked after termination.
    const focusPhoto = processedById.get(focusStartedOnPhoto!);
    expect(focusPhoto?.layer2).not.toBeNull();
    expect(focusPhoto?.layer2?.playerSharpnessChecked).not.toBe(true);
  });

  it("resumes cached-pose focus directly in layer2_player_sharp without stalling in layer2_pose", async () => {
    const params = await syntheticRun(4);
    const first = await runLayeredPipeline(params);
    // Simulate a run where Capture and Pose completed for all 4 photos, but Player Sharp has not run yet.
    const unCheckedFocus = first.photos.map((p) => ({
      ...p,
      layer2: p.layer2 ? { ...p.layer2, playerSharpnessChecked: false } : null,
      layer3: null,
      stageStatus: "layer2_scored" as const,
      isBurstLeader: false,
      selectedForGame: false,
    }));

    const phases: string[] = [];
    const resumed = await runLayeredPipeline({
      ...params,
      photos: unCheckedFocus,
      onProgress: (p) => {
        if (phases.at(-1) !== p.phase) phases.push(p.phase);
      },
    });

    expect(phases).toContain("layer2_player_sharp");
    expect(phases).not.toContain("layer2_pose");
    expect(resumed.photos.every((p) => p.layer2?.playerSharpnessChecked)).toBe(true);
  });

  it("drains all queued items across Pose, Player Sharp, Distinct, and Action after Capture finishes", async () => {
    const params = await syntheticRun(20);
    let captureFinishedAtPoseDone = -1;
    let captureFinishedAtFocusDone = -1;
    let captureFinishedAtActionDone = -1;

    const ranked = await runLayeredPipeline({
      ...params,
      pipelineConfig: { ...params.pipelineConfig, maxActionCandidates: 20 },
      portfolioConfig: { ...params.portfolioConfig, targetCount: 20 },
      onProgress: (p) => {
        if (captureFinishedAtPoseDone < 0 && p.phase === "layer2_pose") {
          captureFinishedAtPoseDone = p.layer2Completed;
          captureFinishedAtFocusDone = p.playerSharpCompleted;
          captureFinishedAtActionDone = p.layer3Completed;
        }
      },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () =>
          intercept(createFakeMetricsWorker(), (req, send) => {
            if (req.type === "measure_player_sharpness") {
              setTimeout(send, 8);
              return;
            }
            send();
          }),
        createInferenceWorker: () =>
          intercept(createFakeInferenceWorker(), (req, send) => {
            if (req.type === "run_layer2_pose" || req.type === "run_layer3_siglip") {
              setTimeout(send, 10);
              return;
            }
            send();
          }),
      },
    });

    // Capture finished while downstream stages still had queued work to drain.
    expect(captureFinishedAtPoseDone).toBeGreaterThanOrEqual(0);
    expect(captureFinishedAtPoseDone).toBeLessThan(20);
    expect(captureFinishedAtFocusDone).toBeLessThan(20);
    expect(captureFinishedAtActionDone).toBeLessThan(20);

    // Every single photo's queued work was completely consumed by each downstream stage.
    expect(ranked.photos).toHaveLength(20);
    expect(ranked.photos.every((p) => p.layer1 !== null)).toBe(true);
    expect(ranked.photos.every((p) => p.layer2 !== null)).toBe(true);
    expect(ranked.photos.every((p) => p.layer2?.playerSharpnessChecked === true)).toBe(true);
    expect(ranked.photos.every((p) => p.burstId !== null)).toBe(true);
    const distinctSurvivors = ranked.photos.filter((p) => p.stageStatus !== "burst_duplicate");
    expect(distinctSurvivors.length).toBeGreaterThan(0);
    expect(distinctSurvivors.every((p) => p.layer3?.siglipActionScore != null)).toBe(true);
    expect(ranked.selectedPhotos.length).toBeGreaterThan(0);
  });

  it("drains all separate downstream queues when Capture pauses mid-run with multiple windows queued", async () => {
    const params = await syntheticRun(48);
    const pause = createPauseController();
    let capturePausedAtLayer1 = -1;
    let poseDoneAtPause = -1;

    const ranked = await runLayeredPipeline({
      ...params,
      pauseController: pause.controller,
      pipelineConfig: { ...params.pipelineConfig, maxActionCandidates: 48 },
      portfolioConfig: { ...params.portfolioConfig, targetCount: 16 },
      onProgress: (p) => {
        if (capturePausedAtLayer1 < 0 && p.layer1Completed >= 24) {
          capturePausedAtLayer1 = p.layer1Completed;
          poseDoneAtPause = p.layer2Completed;
          pause.pauseCapture();
        }
      },
      hooks: {
        ...params.hooks,
        createMetricsWorker: () =>
          intercept(createFakeMetricsWorker(), (req, send) => {
            if (req.type === "measure_player_sharpness") {
              setTimeout(send, 6);
              return;
            }
            send();
          }),
        createInferenceWorker: () =>
          intercept(createFakeInferenceWorker(), (req, send) => {
            if (req.type === "run_layer2_pose" || req.type === "run_layer3_siglip") {
              setTimeout(send, 8);
              return;
            }
            send();
          }),
      },
    });

    expect(capturePausedAtLayer1).toBeGreaterThanOrEqual(24);
    expect(capturePausedAtLayer1).toBeLessThan(48);
    expect(poseDoneAtPause).toBeLessThan(capturePausedAtLayer1);

    // Every captured photo drained cleanly through Pose, Player Sharp, Distinct, and Action.
    expect(ranked.photos.length).toBeGreaterThanOrEqual(24);
    expect(ranked.photos.length).toBeLessThan(48);
    expect(ranked.photos.every((p) => p.layer1 !== null)).toBe(true);
    const posed = ranked.photos.filter((p) => p.layer2 !== null);
    expect(posed.length).toBeGreaterThan(0);
    expect(posed.every((p) => p.layer2?.playerSharpnessChecked === true)).toBe(true);
    expect(ranked.photos.every((p) => p.burstId !== null)).toBe(true);
    const distinctSurvivors = posed.filter(
      (p) => p.stageStatus !== "burst_duplicate" && p.stageStatus !== "rejected_blur",
    );
    expect(distinctSurvivors.length).toBeGreaterThan(0);
    expect(distinctSurvivors.every((p) => p.layer3?.siglipActionScore != null)).toBe(true);
    expect(ranked.selectedPhotos.length).toBeGreaterThan(0);
  });
});
