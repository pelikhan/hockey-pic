import { describe, expect, it } from "vitest";
import {
  InferenceWorkerClient,
  MetricsWorkerPool,
  type WorkerLike,
} from "../src/pipeline/workerClient";
import type {
  InferenceWorkerRequest,
  MetricsWorkerRequest,
} from "../src/types";

describe("MetricsWorkerPool & InferenceWorkerClient", () => {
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
                  sharpnessScore: 82,
                  globalSharpnessScore: 70,
                  backgroundBlurRatio: 1.6,
                  opticalMotionScore: 68,
                  exposureScore: 88,
                  technicalQuality: 84,
                  dHashHex: "0123456789abcdef",
                  dominantSwatchHex: "#1e3a8a",
                  isBlurry: false,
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
        minSharpnessGate: 26,
      }),
    );

    const results = await Promise.all(jobs);
    expect(results).toHaveLength(7);
    expect(maxObservedConcurrency).toBeLessThanOrEqual(2);
    expect(results[3].fingerprint).toBe("fp_IMG_0003.CR3");
    pool.terminate();
  });

  it("routes WebGPU model download progress and resolves pose/VLM calls", async () => {
    const progressEvents: Array<{ modelId: string; percent: number }> = [];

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
      (modelId, percent) => progressEvents.push({ modelId, percent }),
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
      { modelId: "Xenova/yolov8n-pose", percent: 55 },
    ]);
    client.terminate();
  });
});
