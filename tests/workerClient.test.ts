import { describe, expect, it, vi } from "vitest";
import {
  createCancelledProgress,
  createInitialProgress,
  createPauseController,
} from "../src/pipeline/pipelineController";
import {
  InferenceWorkerClient,
  MetricsWorkerPool,
  type WorkerLike,
} from "../src/pipeline/workerClient";
import {
  type InferenceWorkerRequest,
  type MetricsWorkerRequest,
} from "../src/types";

describe("MetricsWorkerPool & InferenceWorkerClient", () => {
  it("holds queued work while paused and replaces a timed-out decoder before resuming", async () => {
    const workers: WorkerLike[] = [];
    const dispatched: WorkerLike[] = [];
    const pool = new MetricsWorkerPool(() => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: vi.fn(),
        postMessage: () => dispatched.push(worker),
      };
      workers.push(worker);
      return worker;
    }, 1, 100);
    const analyze = (fileName: string) => pool.analyzeFile({
      file: new Blob(["image"]), fileName, relativePath: fileName, lastModified: 1,
    });
    vi.useFakeTimers();
    try {
      const first = analyze("slow.JPG");
      const queued = analyze("next.JPG");
      pool.setPaused(true);
      vi.advanceTimersByTime(100);
      await expect(first).rejects.toThrow("timed out on slow.JPG");
      expect(workers[0].terminate).toHaveBeenCalledOnce();
      expect(dispatched).toEqual([workers[0]]);
      pool.setPaused(false);
      expect(dispatched).toEqual([workers[0], workers[1]]);
      pool.terminate();
      await expect(queued).rejects.toThrow("terminated");
    } finally {
      pool.terminate();
      vi.useRealTimers();
    }
  });

  it("reports a stalled jersey reader as unavailable and lets Action start on a fresh worker", async () => {
    const workers: WorkerLike[] = [];
    const client = new InferenceWorkerClient(() => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: vi.fn(),
        postMessage(raw) {
          const req = raw as InferenceWorkerRequest;
          if (req.type !== "run_layer3_siglip") return;
          worker.onmessage?.({ data: {
            type: "layer3_siglip_result", requestId: req.requestId, photoId: req.photoId, ok: true,
            siglipActionScore: 71, siglipPortraitScore: 0, siglipFramingScore: 50,
          } });
        },
      };
      workers.push(worker);
      return worker;
    }, undefined, 100);
    vi.useFakeTimers();
    try {
      const pending = client.runJerseyReads("p1", new Blob(), null, "jerseys", []);
      vi.advanceTimersByTime(100);
      await expect(pending).rejects.toMatchObject({ kind: "timed_out" });
      expect(workers[0].terminate).toHaveBeenCalledOnce();
      await expect(client.runLayer3Siglip("p1", new Blob(), "action"))
        .resolves.toMatchObject({ siglipActionScore: 71 });
      expect(workers).toHaveLength(2);
    } finally {
      client.terminate();
      vi.useRealTimers();
    }
  });

  it("throttles concurrent file reads across the worker pool and resolves all jobs", async () => {
    let activeCount = 0;
    let maxObservedConcurrency = 0;

    const createMockMetricsWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: () => {},
        postMessage(raw) {
          const req = raw as MetricsWorkerRequest;
          activeCount += 1;
          maxObservedConcurrency = Math.max(maxObservedConcurrency, activeCount);
          setTimeout(() => {
            activeCount -= 1;
            if (req.type === "measure_player_sharpness") {
              worker.onmessage?.({
                data: {
                  type: "player_sharpness_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  subjectSharpnessScore: 80,
                  subjectBackgroundBlurRatio: 1.5,
                  playerSharpnessScore: 82,
                  headSharpnessScore: 84,
                  subjectFocusRatio: 1.4,
                  playerFocusQuality: "tack_sharp",
                },
              });
              return;
            }
            worker.onmessage?.({
              data: {
                type: "analyze_result",
                requestId: req.requestId,
                ok: true,
                fingerprint: `fp_${req.fileName}`,
                containerKind: "jpeg",
                exif: {
                  captureTimeMs: 1000,
                  exposureTimeSec: 0.001,
                  shutterLabel: "1/1000",
                  fNumber: 2.8,
                  iso: 3200,
                  focalLengthMm: 200,
                  orientation: 1,
                  cameraModel: "Canon EOS R7",
                  width: 1600,
                  height: 1067,
                },
                layer1: {
                  width: 1600,
                  height: 1067,
                  opticalMotionScore: 68,
                  exposureScore: 88,
                  technicalQuality: 84,
                  dHashHex: "0123456789abcdef",
                  dominantSwatchHex: "#1e3a8a",
                },
                thumbnailBlob: new Blob(["thumb"], { type: "image/jpeg" }),
                analysisBlob: new Blob(["analysis"], { type: "image/jpeg" }),
              },
            });
          }, 10);
        },
      };
      return worker;
    };

    const pool = new MetricsWorkerPool(createMockMetricsWorker, 2);
    const jobs = Array.from({ length: 7 }, (_, idx) =>
      pool.analyzeFile({
        file: new Blob(["img"]),
        fileName: `IMG_000${idx}.CR3`,
        relativePath: `100CANON/IMG_000${idx}.CR3`,
        lastModified: 1700000000000 + idx * 100,
      }),
    );

    const results = await Promise.all(jobs);
    expect(results).toHaveLength(7);
    expect(maxObservedConcurrency).toBeLessThanOrEqual(2);
    expect(results[3].fingerprint).toBe("fp_IMG_0003.CR3");
    pool.terminate();
  });

  it("prioritizes Player Sharp requests ahead of queued Capture reads while keeping FIFO per type", async () => {
    const dispatched: string[] = [];
    const pendingResponders: Array<() => void> = [];

    const createControlledWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: () => {},
        postMessage(raw) {
          const req = raw as MetricsWorkerRequest;
          if (req.type === "analyze_file") {
            dispatched.push(`analyze:${req.fileName}`);
            pendingResponders.push(() => {
              worker.onmessage?.({
                data: {
                  type: "analyze_result",
                  requestId: req.requestId,
                  ok: true,
                  fingerprint: `fp_${req.fileName}`,
                  exif: {
                    captureTimeMs: req.lastModified,
                    exposureTimeSec: 1 / 1000,
                    shutterLabel: "1/1000",
                    iso: 800,
                    fNumber: 2.8,
                    focalLengthMm: 200,
                    cameraModel: "Canon EOS R6",
                    width: 2400,
                    height: 1600,
                    orientation: 1,
                  },
                  layer1: {
                    width: 2400,
                    height: 1600,
                    exposureScore: 80,
                    opticalMotionScore: 50,
                    dHashHex: "0123456789abcdef",
                    dominantSwatchHex: "#1d4ed8",
                    technicalQuality: 82,
                  },
                  thumbnailBlob: new Blob(["t"]),
                  analysisBlob: new Blob(["a"]),
                },
              });
            });
          } else if (req.type === "measure_player_sharpness") {
            dispatched.push(`focus:${req.photoId}`);
            pendingResponders.push(() => {
              worker.onmessage?.({
                data: {
                  type: "player_sharpness_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  subjectSharpnessScore: 88,
                  subjectBackgroundBlurRatio: 1.8,
                  playerSharpnessScore: 89,
                  headSharpnessScore: 90,
                  eyeDetailScore: 88,
                  torsoSharpnessScore: 84,
                  subjectFocusRatio: 1.9,
                  playerFocusQuality: "sharp",
                },
              });
            });
          }
        },
      };
      return worker;
    };

    const pool = new MetricsWorkerPool(createControlledWorker, 1);
    const a1 = pool.analyzeFile({
      file: new Blob(["1"]),
      fileName: "A1.JPG",
      relativePath: "A1.JPG",
      lastModified: 1,
    });
    const a2 = pool.analyzeFile({
      file: new Blob(["2"]),
      fileName: "A2.JPG",
      relativePath: "A2.JPG",
      lastModified: 2,
    });
    const f1 = pool.measurePlayerSharpness({
      photoId: "F1",
      imageBlob: new Blob(["f1"]),
      primarySubjectBox: { x1: 0.2, y1: 0.2, x2: 0.6, y2: 0.8 },
      eyeFocusBox: null,
      primaryKeypoints: [{ x: 0.4, y: 0.3, score: 0.9 }],
      eyesVisible: true,
      framingType: "whole_body",
    });
    const f2 = pool.measurePlayerSharpness({
      photoId: "F2",
      imageBlob: new Blob(["f2"]),
      primarySubjectBox: { x1: 0.2, y1: 0.2, x2: 0.6, y2: 0.8 },
      eyeFocusBox: null,
      primaryKeypoints: [{ x: 0.4, y: 0.3, score: 0.9 }],
      eyesVisible: true,
      framingType: "whole_body",
    });

    while (pendingResponders.length > 0) {
      pendingResponders.shift()!();
    }
    await Promise.all([a1, a2, f1, f2]);
    // A1 was already running; F1 and F2 jump ahead of queued A2 in FIFO order.
    expect(dispatched).toEqual(["analyze:A1.JPG", "focus:F1", "focus:F2", "analyze:A2.JPG"]);
    pool.terminate();
  });

  it("routes WebGPU model download progress and resolves pose calls", async () => {
    const progressEvents: Array<{ modelId: string; percent: number; file: string | undefined }> = [];

    const createMockInferenceWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: () => {},
        postMessage(raw) {
          const req = raw as InferenceWorkerRequest;
          if (req.type === "check_capabilities") {
            worker.onmessage?.({
              data: {
                type: "capabilities_result",
                requestId: req.requestId,
                ok: true,
                capabilities: {
                  webgpuAvailable: true,
                  fp16Supported: true,
                  adapterDescription: "Apple M5 GPU",
                  maxBufferSizeMb: 4096,
                },
              },
            });
          } else if (req.type === "run_layer2_pose") {
            worker.onmessage?.({
              data: {
                type: "model_progress",
                modelId: req.poseModelId,
                percent: 55,
                statusText: "Downloading YOLOv8n-pose...",
                fileProgress: { file: "model.onnx", status: "progress", percent: 55 },
              },
            });
            worker.onmessage?.({
              data: {
                type: "layer2_pose_result",
                requestId: req.requestId,
                photoId: req.photoId,
                ok: true,
                analysis: {
                  playerCount: 1,
                  primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.7, y2: 0.9 },
                  jerseyCropBox: { x1: 0.22, y1: 0.15, x2: 0.68, y2: 0.65 },
                  eyeFocusBox: { x1: 0.38, y1: 0.12, x2: 0.52, y2: 0.24 },
                  primaryKeypoints: [],
                  faceEyeScore: 91,
                  eyesVisible: true,
                  faceOrientation: "frontal",
                  poseMovementScore: 84,
                  framingType: "whole_body",
                  framingScore: 92,
                },
              },
            });
          }
        },
      };
      return worker;
    };

    const client = new InferenceWorkerClient(
      createMockInferenceWorker,
      (modelId, percent, _text, _load, fileProgress) => progressEvents.push({
        modelId, percent, file: fileProgress && fileProgress.status !== "reset" ? fileProgress.file : undefined,
      }),
    );
    const caps = await client.checkCapabilities();
    expect(caps.webgpuAvailable).toBe(true);
    expect(caps.adapterDescription).toBe("Apple M5 GPU");

    const pose = await client.runLayer2Pose(
      "p1",
      new Blob(["jpg"]),
      "Xenova/yolov8n-pose",
    );
    expect(pose.faceEyeScore).toBe(91);
    expect(pose.framingType).toBe("whole_body");
    expect(progressEvents).toEqual([
      { modelId: "Xenova/yolov8n-pose", percent: 55, file: "model.onnx" },
    ]);
    client.terminate();
  });

  it("immediately rejects and terminates an in-flight Action call on abort without stale callbacks or unload delay", async () => {
    const progressEvents: number[] = [];
    let terminatedCount = 0;
    let unloadCalled = false;
    let capturedOnMessage: WorkerLike["onmessage"] = null;

    const createHangingInferenceWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate() {
          terminatedCount += 1;
        },
        postMessage(raw) {
          const req = raw as InferenceWorkerRequest;
          capturedOnMessage = worker.onmessage;
          if (req.type === "unload_models") {
            unloadCalled = true;
          }
          // Deliberately leave Action in flight to simulate a slow GPU frame.
        },
      };
      return worker;
    };

    const client = new InferenceWorkerClient(
      createHangingInferenceWorker,
      (_modelId, percent) => progressEvents.push(percent),
    );
    const abortController = new AbortController();

    const pendingAction = client.runLayer3Siglip(
      "p1",
      new Blob(["jpg"]),
      "siglip",
      abortController.signal,
    );

    abortController.abort();

    await expect(pendingAction).rejects.toMatchObject({ name: "AbortError" });
    expect(terminatedCount).toBe(1);

    // Late worker message arriving after termination must not fire progress callbacks
    const staleHandler = capturedOnMessage as WorkerLike["onmessage"];
    staleHandler?.({
      data: {
        type: "model_progress",
        modelId: "siglip",
        percent: 99,
        statusText: "late",
      },
    });
    expect(progressEvents).toEqual([]);

    // unloadModels after termination must resolve immediately without sending to worker
    await client.unloadModels();
    expect(unloadCalled).toBe(false);
  });

  it("serializes concurrent Pose and SigLIP requests single-flight and aborts queued calls without killing the active worker", async () => {
    let terminatedCount = 0;
    const dispatched: string[] = [];
    const responders: Array<() => void> = [];

    const createControlledInferenceWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate() {
          terminatedCount += 1;
        },
        postMessage(raw) {
          const req = raw as InferenceWorkerRequest;
          if (req.type === "run_layer2_pose") {
            dispatched.push(`pose:${req.photoId}`);
            responders.push(() => {
              worker.onmessage?.({
                data: {
                  type: "layer2_pose_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  analysis: {
                    playerCount: 1,
                    primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.7, y2: 0.9 },
                    jerseyCropBox: { x1: 0.22, y1: 0.15, x2: 0.68, y2: 0.65 },
                    eyeFocusBox: { x1: 0.38, y1: 0.12, x2: 0.52, y2: 0.24 },
                    primaryKeypoints: [],
                    faceEyeScore: 88,
                    eyesVisible: true,
                    faceOrientation: "frontal",
                    poseMovementScore: 80,
                    framingType: "whole_body",
                    framingScore: 85,
                  },
                },
              });
            });
          } else if (req.type === "run_layer3_siglip") {
            dispatched.push(`siglip:${req.photoId}`);
            responders.push(() => {
              worker.onmessage?.({
                data: {
                  type: "layer3_siglip_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  siglipActionScore: 84,
                  siglipPortraitScore: 76,
                  siglipFramingScore: 82,
                },
              });
            });
          }
        },
      };
      return worker;
    };

    const client = new InferenceWorkerClient(createControlledInferenceWorker);
    const queuedAbort = new AbortController();

    const p1 = client.runLayer2Pose("p1", new Blob(["1"]), "Xenova/RTMO-l");
    const sQueuedCancelled = client.runLayer3Siglip("s_cancel", new Blob(["c"]), "siglip", queuedAbort.signal);
    const s2 = client.runLayer3Siglip("s2", new Blob(["2"]), "siglip");

    // Only p1 is dispatched to the worker; s_cancel and s2 wait in the client queue.
    expect(dispatched).toEqual(["pose:p1"]);

    // Aborting a queued job rejects it cleanly without terminating the active worker.
    queuedAbort.abort();
    await expect(sQueuedCancelled).rejects.toMatchObject({ name: "AbortError" });
    expect(terminatedCount).toBe(0);

    // Resolving p1 dispatches s2 next (skipping cancelled s_cancel).
    responders.shift()!();
    const poseRes = await p1;
    expect(poseRes.faceEyeScore).toBe(88);
    expect(dispatched).toEqual(["pose:p1", "siglip:s2"]);

    responders.shift()!();
    const siglipRes = await s2;
    expect(siglipRes.siglipActionScore).toBe(84);
    client.terminate();
  });

  it("prioritizes queued Pose work ahead of queued SigLIP scoring on the single GPU worker", async () => {
    const dispatched: string[] = [];
    const responders: Array<() => void> = [];

    const createControlledInferenceWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate: () => {},
        postMessage(raw) {
          const req = raw as InferenceWorkerRequest;
          if (req.type === "run_layer2_pose") {
            dispatched.push(`pose:${req.photoId}`);
            responders.push(() => {
              worker.onmessage?.({
                data: {
                  type: "layer2_pose_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  analysis: {
                    playerCount: 1,
                    primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.7, y2: 0.9 },
                    jerseyCropBox: { x1: 0.22, y1: 0.15, x2: 0.68, y2: 0.65 },
                    eyeFocusBox: { x1: 0.38, y1: 0.12, x2: 0.52, y2: 0.24 },
                    primaryKeypoints: [],
                    faceEyeScore: 88,
                    eyesVisible: true,
                    faceOrientation: "frontal",
                    poseMovementScore: 80,
                    framingType: "whole_body",
                    framingScore: 85,
                  },
                },
              });
            });
          } else if (req.type === "run_layer3_siglip") {
            dispatched.push(`siglip:${req.photoId}`);
            responders.push(() => {
              worker.onmessage?.({
                data: {
                  type: "layer3_siglip_result",
                  requestId: req.requestId,
                  photoId: req.photoId,
                  ok: true,
                  siglipActionScore: 84,
                  siglipPortraitScore: 76,
                  siglipFramingScore: 82,
                },
              });
            });
          }
        },
      };
      return worker;
    };

    const client = new InferenceWorkerClient(createControlledInferenceWorker);
    const s1 = client.runLayer3Siglip("s1", new Blob(["1"]), "siglip");
    const s2 = client.runLayer3Siglip("s2", new Blob(["2"]), "siglip");
    const p1 = client.runLayer2Pose("p1", new Blob(["3"]), "Xenova/RTMO-l");
    const p2 = client.runLayer2Pose("p2", new Blob(["4"]), "Xenova/RTMO-l");

    while (responders.length > 0) {
      responders.shift()!();
    }
    await Promise.all([s1, s2, p1, p2]);
    // s1 was already in flight; queued p1 and p2 run ahead of queued s2 in FIFO order.
    expect(dispatched).toEqual(["siglip:s1", "pose:p1", "pose:p2", "siglip:s2"]);
    client.terminate();
  });

  it("immediately rejects in-flight and queued MetricsWorkerPool jobs on abort and strips AbortSignal from postMessage", async () => {
    let terminatedCount = 0;
    const sentMessages: Array<Record<string, unknown>> = [];

    const createHangingMetricsWorker = (): WorkerLike => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate() {
          terminatedCount += 1;
        },
        postMessage(raw) {
          sentMessages.push(raw as Record<string, unknown>);
          // Deliberately never resolves
        },
      };
      return worker;
    };

    const pool = new MetricsWorkerPool(createHangingMetricsWorker, 1);
    const abortController = new AbortController();

    const first = pool.analyzeFile({
      file: new Blob(["a"]),
      fileName: "A.JPG",
      relativePath: "A.JPG",
      lastModified: 1,
      signal: abortController.signal,
    });
    const queued = pool.analyzeFile({
      file: new Blob(["b"]),
      fileName: "B.JPG",
      relativePath: "B.JPG",
      lastModified: 2,
      signal: abortController.signal,
    });

    expect(sentMessages).toHaveLength(1);
    expect("signal" in sentMessages[0]!).toBe(false);

    abortController.abort();

    await expect(first).rejects.toMatchObject({ name: "AbortError" });
    await expect(queued).rejects.toMatchObject({ name: "AbortError" });
    expect(terminatedCount).toBe(1);
    pool.terminate();
  });

  it("immediately builds cancelled idle progress and unblocks pauseController on abort", async () => {
    const cancelled = createCancelledProgress({
      ...createInitialProgress(450),
      phase: "paused",
      layer1Completed: 450,
      layer3Completed: 63,
      layer3Total: 450,
      modelDownloadPercent: 42,
      activeModelLabel: "SigLIP (downloading)",
      errorDetail: "stale error",
      failedPhase: "layer3_siglip",
      message: "Paused. Scoring action: 63 / 450",
    });

    expect(cancelled.phase).toBe("idle");
    expect(cancelled.layer3Completed).toBe(63);
    expect(cancelled.layer3Total).toBe(450);
    expect(cancelled.modelDownloadPercent).toBeNull();
    expect(cancelled.activeModelLabel).toBeNull();
    expect(cancelled.errorDetail).toBeUndefined();
    expect(cancelled.failedPhase).toBeUndefined();
    expect(cancelled.message).toContain("cancelled");

    const pauseCtrl = createPauseController();
    pauseCtrl.pause();
    const ac = new AbortController();
    const waiting = pauseCtrl.controller.waitIfPaused(ac.signal);
    ac.abort();
    await expect(waiting).rejects.toMatchObject({ name: "AbortError" });

    // Also rejects immediately when already aborted even if not paused
    pauseCtrl.resume();
    await expect(pauseCtrl.controller.waitIfPaused(ac.signal)).rejects.toMatchObject({
      name: "AbortError",
    });
  });

  it("supports secondary Player Sharp requests and immediate AbortSignal cancellation in MetricsWorkerPool", async () => {
    let terminatedCount = 0;
    const pool = new MetricsWorkerPool(
      () => {
        const worker: WorkerLike = {
          onmessage: null,
          onerror: null,
          terminate() {
            terminatedCount += 1;
          },
          postMessage(raw) {
            const req = raw as MetricsWorkerRequest;
            if (req.type === "measure_player_sharpness" && req.photoId === "sharp_1") {
              queueMicrotask(() => {
                worker.onmessage?.({
                  data: {
                    type: "player_sharpness_result",
                    requestId: req.requestId,
                    photoId: req.photoId,
                    ok: true,
                    subjectSharpnessScore: 84,
                    subjectBackgroundBlurRatio: 1.7,
                    playerSharpnessScore: 86,
                    headSharpnessScore: 88,
                    subjectFocusRatio: 1.5,
                    playerFocusQuality: "tack_sharp",
                  },
                });
              });
            }
            // "hang_2" deliberately never replies to verify instant abort
          },
        };
        return worker;
      },
      1,
    );

    const sharp = await pool.measurePlayerSharpness({
      photoId: "sharp_1",
      imageBlob: new Blob(["img"]),
      primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.7, y2: 0.9 },
      eyeFocusBox: { x1: 0.4, y1: 0.15, x2: 0.55, y2: 0.25 },
      primaryKeypoints: [{ x: 0.45, y: 0.2, score: 0.9 }],
      eyesVisible: true,
      framingType: "whole_body",
    });
    expect(sharp.playerFocusQuality).toBe("tack_sharp");
    expect(sharp.playerSharpnessScore).toBe(86);

    const ac = new AbortController();
    const hanging = pool.measurePlayerSharpness({
      photoId: "hang_2",
      imageBlob: new Blob(["img"]),
      primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.7, y2: 0.9 },
      eyeFocusBox: null,
      primaryKeypoints: [{ x: 0.45, y: 0.2, score: 0.9 }],
      eyesVisible: false,
      framingType: "whole_body",
      signal: ac.signal,
    });
    ac.abort();
    await expect(hanging).rejects.toMatchObject({ name: "AbortError" });
    expect(terminatedCount).toBe(1);
    pool.terminate();
  });
});
