import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type ComputeWorkerRequest,
  type ComputeWorkerResponse,
  type PhotoRecord,
} from "../src/types";
import { ComputeWorkerClient } from "../src/lib/computeWorkerClient";
import { handleComputeWorkerRequest } from "../src/workers/computeWorker";
import type { WorkerLike } from "../src/pipeline/workerClient";
import { resolveLoupeFullResolution } from "../src/pipeline/pipelineController";

function makePhoto(id: string, captureTimeMs: number, quality: number): PhotoRecord {
  return {
    id,
    sessionId: "sess-worker",
    stemKey: id,
    fileName: `${id}.JPG`,
    rawFileName: null,
    relativePath: `DCIM/101EOS7D/${id}.JPG`,
    fingerprint: `fp-${id}`,
    fileSize: 200_000,
    lastModified: captureTimeMs,
    stageStatus: "layer2_scored",
    burstId: id,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs,
      exposureTimeSec: 0.001,
      shutterLabel: "1/1000s",
      fNumber: 2.8,
      iso: 2000,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Canon EOS 7D Mark II",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 768,
      height: 512,
      opticalMotionScore: 54,
      exposureScore: quality,
      technicalQuality: quality,
      dHashHex: "0011223344556677",
      dominantSwatchHex: "#162850",
    },
    layer2: {
      playerCount: 1, primarySubjectBox: null, jerseyCropBox: null, eyeFocusBox: null, primaryKeypoints: null,
      faceEyeScore: 70, eyesVisible: true, faceOrientation: "frontal", poseMovementScore: 60,
      framingType: "whole_body", framingScore: 80, playerSharpnessScore: quality, playerSharpnessChecked: true,
    },
    layer3: null,
    matchedPlayers: [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 0,
    sharpnessSubScore: 0,
    faceEyeSubScore: 0,
    movementSubScore: 0,
    framingSubScore: 0,
    editorialSubScore: 0,
    finalScore: 0,
    globalRank: 0,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  };
}

describe("ComputeWorkerClient off-main-thread execution", () => {
  it("rejects a paired RAW that changed after scanning instead of displaying the wrong image", async () => {
    const photo = makePhoto("changed", 1, 80);
    const jpeg = new File(["jpeg"], photo.fileName);
    const snapshot = new File(["original raw"], "changed.CR3", { lastModified: 1 });
    const changed = new File(["changed raw data"], snapshot.name, { lastModified: 2 });
    const asset = {
      id: photo.id, stemKey: photo.stemKey, fileName: jpeg.name, relativePath: jpeg.name,
      fileSize: jpeg.size, lastModified: jpeg.lastModified, primaryFile: jpeg,
      rawFileSize: snapshot.size, rawLastModified: snapshot.lastModified, rawFileName: snapshot.name,
      rawHandle: { name: snapshot.name, getFile: async () => changed } as FileSystemFileHandle,
    };
    await expect(resolveLoupeFullResolution(photo, new Map([[photo.id, asset]])))
      .rejects.toThrow("Original missing or changed");
    const { rawFileSize: _rawFileSize, rawLastModified: _rawLastModified, ...withoutSnapshot } = asset;
    await expect(resolveLoupeFullResolution(photo, new Map([[photo.id, withoutSnapshot]])))
      .rejects.toThrow("RAW source metadata missing");
  });

  it("decodes the paired RAW in a disposable Loupe worker and closes late bitmaps after cancellation", async () => {
    const photo = makePhoto("loupe", 1, 80);
    const jpeg = new File(["jpeg"], photo.fileName);
    const raw = new File(["raw"], "loupe.CR3");
    const assetMap = new Map([[photo.id, {
      id: photo.id, stemKey: photo.stemKey, fileName: jpeg.name, relativePath: jpeg.name,
      fileSize: jpeg.size, lastModified: jpeg.lastModified, primaryFile: jpeg, rawFile: raw,
    }]]);
    const requests: ComputeWorkerRequest[] = [];
    const workers: WorkerLike[] = [];
    const terminate = vi.fn();
    vi.stubGlobal("Worker", class implements WorkerLike {
      onmessage: WorkerLike["onmessage"] = null;
      onerror: WorkerLike["onerror"] = null;
      terminate = terminate;
      constructor() { workers.push(this); }
      postMessage(request: ComputeWorkerRequest) { requests.push(request); }
    });
    const bitmap = { close: vi.fn() };
    try {
      const controller = new AbortController();
      const pending = resolveLoupeFullResolution(photo, assetMap, controller.signal);
      const rejected = expect(pending).rejects.toThrow("terminated");
      await vi.waitFor(() => expect(requests).toHaveLength(1));
      expect(requests[0]).toMatchObject({ type: "decode_original", file: raw, fileName: raw.name });
      controller.abort();
      await rejected;
      expect(terminate).toHaveBeenCalledOnce();
      workers[0].onmessage?.({ data: {
        type: "decode_original_result", requestId: requests[0].requestId, ok: true, bitmap,
      } });
      expect(bitmap.close).toHaveBeenCalledOnce();

      const completed = resolveLoupeFullResolution(photo, assetMap);
      await vi.waitFor(() => expect(requests).toHaveLength(2));
      workers[1].onmessage?.({ data: {
        type: "decode_original_result", requestId: requests[1].requestId, ok: true,
        bitmap, width: 6000, height: 4000, previewBlob: new Blob(),
      } });
      expect(await completed).toMatchObject({ bitmap, width: 6000, height: 4000 });
      expect(terminate).toHaveBeenCalledTimes(2);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("keeps one pick per worker, refills the first free worker and drains active writes on stop", async () => {
    vi.stubGlobal("navigator", { hardwareConcurrency: 16, deviceMemory: 4 });
    const photos = Array.from({ length: 20 }, (_, i) => ({
      ...makePhoto(`pick-${i}`, 1, 80), selectedForGame: true, selectionRank: i + 1,
    }));
    const assetMap = new Map(photos.map((p) => [p.id, {
      id: p.id, stemKey: p.stemKey, fileName: p.fileName, relativePath: p.relativePath,
      fileSize: p.fileSize, lastModified: p.lastModified,
      primaryFile: new File([], p.fileName),
      primaryHandle: { name: p.fileName } as FileSystemFileHandle,
    }]));
    const controller = new AbortController();
    const progress: number[] = [];
    const jobs: Array<{ worker: WorkerLike; finish: () => void; request: ComputeWorkerRequest }> = [];
    const terminate = vi.fn();
    const client = new ComputeWorkerClient(() => {
      const worker: WorkerLike = {
        onmessage: null, onerror: null, terminate,
        postMessage(request: ComputeWorkerRequest) {
          jobs.push({ worker, request, finish: () => worker.onmessage?.({
            data: { type: "enhance_pick_result", requestId: request.requestId, ok: true },
          }) });
        },
      };
      return worker;
    });
    try {
      const run = client.enhancePicks({
        photos, assetMap, destination: { name: "Prints" } as FileSystemDirectoryHandle,
        signal: controller.signal, onProgress: ({ completed }) => progress.push(completed),
      });
      expect(jobs).toHaveLength(2);
      expect(jobs[0].worker).not.toBe(jobs[1].worker);
      expect(jobs[0].request).toMatchObject({
        type: "enhance_pick", source: { rank: 1, original: assetMap.get(photos[0].id)?.primaryHandle },
      });
      expect(jobs[0].request).not.toHaveProperty("assets");
      jobs[1].finish();
      await vi.waitFor(() => expect(jobs).toHaveLength(3));
      expect(jobs[2].worker).toBe(jobs[1].worker);
      expect(jobs[2].request).toMatchObject({ source: { rank: 3 } });
      controller.abort();
      jobs[0].finish();
      jobs[2].finish();
      expect(await run).toMatchObject({ saved: 3, failedFiles: [], stopped: true });
      expect(jobs).toHaveLength(3);
      expect(progress).toEqual([1, 2, 3]);
      expect(terminate).toHaveBeenCalledTimes(1);
    } finally {
      client.terminate();
      vi.unstubAllGlobals();
    }
  });

  it("runs assignBursts and scoreAndRank through a WorkerLike transport", async () => {
    const receivedTypes: string[] = [];
    const mockWorker: WorkerLike = {
      onmessage: null,
      onerror: null,
      postMessage(msg: unknown) {
        const req = msg as ComputeWorkerRequest;
        receivedTypes.push(req.type);
        queueMicrotask(() => {
          void handleComputeWorkerRequest(req, (response: ComputeWorkerResponse) => {
            mockWorker.onmessage?.({ data: response });
          });
        });
      },
      terminate() {},
    };

    const client = new ComputeWorkerClient(() => mockWorker);
    const photos = [
      makePhoto("0Q2A0001", 1_700_000_000_000, 62),
      makePhoto("0Q2A0002", 1_700_000_000_100, 78),
      makePhoto("0Q2A0003", 1_700_000_000_200, 55),
    ];

    const bursted = await client.assignBursts({
      photos,
      burstGapMs: DEFAULT_PIPELINE_CONFIG.burstGapMs,
      burstHashSplitDistance: DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
      maxSurvivorsPerSubBurst: 1,
    });
    expect(bursted).toHaveLength(3);
    expect(bursted.filter((p) => p.isBurstLeader)).toHaveLength(1);
    expect(bursted.find((p) => p.isBurstLeader)?.id).toBe("0Q2A0002");

    const ranked = await client.scoreAndRank({
      photos: bursted,
      weights: DEFAULT_SCORING_WEIGHTS,
      roster: [],
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 2 },
      targetTeamName: DEFAULT_PIPELINE_CONFIG.targetTeamName,
    });
    expect(ranked.photos[0]!.id).toBe("0Q2A0002");
    expect(receivedTypes).toEqual(["assign_bursts", "score_and_rank"]);
    client.terminate();
  });

  it("returns compact patches from scoreAndRank and preserves input nested object references across structuredClone", async () => {
    const rawResponses: ComputeWorkerResponse[] = [];
    const cloningWorker: WorkerLike = {
      onmessage: null,
      onerror: null,
      postMessage(msg: unknown) {
        const req = structuredClone(msg) as ComputeWorkerRequest;
        queueMicrotask(() => {
          void handleComputeWorkerRequest(req, (response: ComputeWorkerResponse) => {
            const cloned = structuredClone(response);
            rawResponses.push(cloned);
            cloningWorker.onmessage?.({ data: cloned });
          });
        });
      },
      terminate() {},
    };

    const client = new ComputeWorkerClient(() => cloningWorker);
    const photos = [
      makePhoto("0Q2A0201", 1_700_000_000_000, 62),
      makePhoto("0Q2A0202", 1_700_000_000_100, 84),
    ];

    const ranked = await client.scoreAndRank({
      photos,
      weights: DEFAULT_SCORING_WEIGHTS,
      roster: [],
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      targetTeamName: DEFAULT_PIPELINE_CONFIG.targetTeamName,
    });

    const response = rawResponses[0];
    expect(response?.type).toBe("score_and_rank_result");
    if (response?.type === "score_and_rank_result") {
      expect(response.ranked.patches).toHaveLength(2);
      expect(response.ranked.selectedIds).toEqual(["0Q2A0202"]);
      expect("exif" in response.ranked.patches[0]!).toBe(false);
      expect("layer1" in response.ranked.patches[0]!).toBe(false);
    }

    const inputById = new Map(photos.map((p) => [p.id, p]));
    for (const out of ranked.photos) {
      const orig = inputById.get(out.id)!;
      expect(out.exif).toBe(orig.exif);
      expect(out.layer1).toBe(orig.layer1);
      expect(out.layer2).toBe(orig.layer2);
      expect(out.layer3).toBe(orig.layer3);
    }
    expect(ranked.selectedPhotos.map((p) => p.id)).toEqual(["0Q2A0202"]);
    expect(ranked.selectedPhotos[0]!.finalScore).toBeGreaterThan(0);
    client.terminate();
  });

  it("coalesces rapid scoreAndRankLatest calls so only the latest slider state runs after the active job", async () => {
    let dispatchedCount = 0;
    const pendingJobs: Array<() => void> = [];

    const delayedWorker: WorkerLike = {
      onmessage: null,
      onerror: null,
      postMessage(msg: unknown) {
        dispatchedCount += 1;
        const req = msg as ComputeWorkerRequest;
        pendingJobs.push(() => {
          void handleComputeWorkerRequest(req, (response: ComputeWorkerResponse) => {
            delayedWorker.onmessage?.({ data: response });
          });
        });
      },
      terminate() {},
    };

    const client = new ComputeWorkerClient(() => delayedWorker);
    const photos = [makePhoto("0Q2A0100", 1_700_000_000_000, 70)];

    const p1 = client.scoreAndRankLatest({
      photos,
      weights: DEFAULT_SCORING_WEIGHTS,
      roster: [],
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      targetTeamName: DEFAULT_PIPELINE_CONFIG.targetTeamName,
    });
    const p2 = client.scoreAndRankLatest({
      photos,
      weights: { ...DEFAULT_SCORING_WEIGHTS, playerSharpness: 10 },
      roster: [],
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      targetTeamName: DEFAULT_PIPELINE_CONFIG.targetTeamName,
    });
    const p3 = client.scoreAndRankLatest({
      photos,
      weights: { ...DEFAULT_SCORING_WEIGHTS, playerSharpness: 40 },
      roster: [],
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      targetTeamName: DEFAULT_PIPELINE_CONFIG.targetTeamName,
    });
    const p4 = client.scoreAndRankLatest({
      photos,
      weights: { ...DEFAULT_SCORING_WEIGHTS, playerSharpness: 80 },
      roster: [],
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      targetTeamName: DEFAULT_PIPELINE_CONFIG.targetTeamName,
    });

    // Only p1 should have been dispatched while in-flight
    expect(dispatchedCount).toBe(1);
    pendingJobs.shift()!();
    await p1;

    // Now the coalesced latest job (p4) is dispatched once (skipping intermediate p2/p3)
    await new Promise((r) => setTimeout(r, 0));
    expect(dispatchedCount).toBe(2);
    pendingJobs.shift()!();

    const [r2, r3, r4] = await Promise.all([p2, p3, p4]);
    expect(r2.photos[0]!.finalScore).toBe(r4.photos[0]!.finalScore);
    expect(r3.photos[0]!.finalScore).toBe(r4.photos[0]!.finalScore);
    client.terminate();
  });

  it("forwards group crop overrides, panoramic subfolder option, and tracks panoramic summary count in enhancePicks", async () => {
    const requests: ComputeWorkerRequest[] = [];
    const client = new ComputeWorkerClient(() => {
      const worker: WorkerLike = {
        onmessage: null,
        onerror: null,
        terminate() {},
        postMessage(request: ComputeWorkerRequest) {
          requests.push(request);
          queueMicrotask(() => {
            worker.onmessage?.({
              data: {
                type: "enhance_pick_result",
                requestId: request.requestId,
                ok: true,
                cropped: true,
                panoramic: true,
              },
            });
          });
        },
      };
      return worker;
    });

    const photo: PhotoRecord = {
      ...makePhoto("group-pano-1", 1_700_000_000_000, 88),
      selectedForGame: true,
      selectionRank: 1,
      disableGroupAutoCrop: true,
      manualGroupCategory: "group_celebration",
      manualExcludedSubjectIds: ["det_2"],
    };
    const box = { x1: 0.2, y1: 0.1, x2: 0.4, y2: 0.9 };
    photo.layer2!.primarySubjectBox = box;
    const assetMap = new Map([
      [
        photo.id,
        {
          id: photo.id,
          stemKey: photo.stemKey,
          fileName: photo.fileName,
          relativePath: photo.relativePath,
          fileSize: photo.fileSize,
          lastModified: photo.lastModified,
          primaryFile: new File([], photo.fileName),
          primaryHandle: { name: photo.fileName } as FileSystemFileHandle,
        },
      ],
    ]);

    try {
      const summary = await client.enhancePicks({
        photos: [photo],
        assetMap,
        destination: { name: "Prints" } as FileSystemDirectoryHandle,
        signal: new AbortController().signal,
        onProgress: () => {},
        organizePanoramicSubfolders: true,
      });

      expect(requests).toHaveLength(1);
      expect((requests[0] as { source?: { blurSubject?: unknown } }).source?.blurSubject).toBeUndefined();
      expect(requests[0]).toMatchObject({
        type: "enhance_pick",
        organizePanoramicSubfolders: true,
        source: {
          crop: {
            disableGroupAutoCrop: true,
            manualGroupCategory: "group_celebration",
            manualExcludedSubjectIds: ["det_2"],
          },
        },
      });
      expect(summary).toMatchObject({
        saved: 1,
        cropped: 1,
        panoramic: 1,
        failedFiles: [],
      });

      const portraitPhoto: PhotoRecord = {
        ...photo,
        layer2: {
          ...photo.layer2!,
          playerCount: 1,
          framingType: "portrait_closeup",
          eyesVisible: true,
          faceOrientation: "frontal",
        },
      };
      await client.enhancePicks({
        photos: [portraitPhoto], assetMap, cropMode: "none", backgroundBlur: "on",
        destination: { name: "Prints" } as FileSystemDirectoryHandle,
        signal: new AbortController().signal, onProgress: () => {},
      });
      expect(requests[1]).not.toHaveProperty("source.crop");
      expect(requests[1]).toMatchObject({ source: { blurSubject: { box, mode: "on" } } });
    } finally {
      client.terminate();
    }
  });

  it("runs enhance_preview in the compute worker, transfers ImageBitmap, and coalesces rapid preview requests", async () => {
    const transferred: Array<Transferable[] | undefined> = [];
    const outputBitmap = { width: 4, height: 2, close: vi.fn() } as unknown as ImageBitmap;
    const inputBitmap = { width: 4, height: 2, close: vi.fn() } as unknown as ImageBitmap;
    const pixels = new Uint8ClampedArray(4 * 2 * 4);
    for (let i = 0; i < pixels.length; i += 4) {
      pixels[i] = 205;
      pixels[i + 1] = 195;
      pixels[i + 2] = 155;
      pixels[i + 3] = 255;
    }

    vi.stubGlobal("createImageBitmap", vi.fn(async () => inputBitmap));
    vi.stubGlobal(
      "OffscreenCanvas",
      class MockOffscreenCanvas {
        constructor(public width: number, public height: number) {}
        getContext() {
          return {
            drawImage() {},
            getImageData: () => ({ data: pixels.slice(), width: this.width, height: this.height }),
            putImageData() {},
          };
        }
        transferToImageBitmap() {
          return outputBitmap;
        }
      },
    );

    const dispatched: Array<() => void> = [];
    const requests: ComputeWorkerRequest[] = [];
    const delayedWorker: WorkerLike = {
      onmessage: null,
      onerror: null,
      terminate() {},
      postMessage(msg: unknown) {
        const req = msg as ComputeWorkerRequest;
        requests.push(req);
        dispatched.push(() => {
          void handleComputeWorkerRequest(req, (response, transfer) => {
            transferred.push(transfer);
            delayedWorker.onmessage?.({ data: response });
          });
        });
      },
    };

    const client = new ComputeWorkerClient(() => delayedWorker);
    try {
      const p1 = client.enhancePreviewLatest({
        blob: new Blob([new Uint8Array([1])]),
        maxDim: 768,
      });
      const p2 = client.enhancePreviewLatest({
        blob: new Blob([new Uint8Array([2])]),
        maxDim: 1024,
      });
      const p3 = client.enhancePreviewLatest({
        blob: new Blob([new Uint8Array([3])]),
        cropRect: { x1: 0.1, y1: 0.1, x2: 0.9, y2: 0.9 },
        blurSubject: { mode: "auto", box: { x1: 0.3, y1: 0.2, x2: 0.7, y2: 0.8 }, keypoints: null, eyeFocusBox: null },
        maxDim: 2400,
      });

      // Only p1 is dispatched immediately; p2 is superseded and resolves null.
      expect(requests).toHaveLength(1);
      expect(await p2).toBeNull();

      dispatched.shift()!();
      const r1 = await p1;
      expect(r1?.bitmap).toBe(outputBitmap);
      expect(r1?.metrics.whiteBalance.gb).toBeGreaterThan(r1!.metrics.whiteBalance.gr);
      expect(transferred[0]).toEqual([outputBitmap]);

      // After p1 completes, only the latest queued request (p3) is dispatched.
      await vi.waitFor(() => expect(requests).toHaveLength(2));
      expect(requests[1]).toMatchObject({
        type: "enhance_preview",
        blurSubject: { box: { x1: 0.3, y1: 0.2, x2: 0.7, y2: 0.8 } },
        cropRect: { x1: 0.1, y1: 0.1, x2: 0.9, y2: 0.9 },
        maxDim: 2400,
      });
      dispatched.shift()!();
      const r3 = await p3;
      expect(r3?.bitmap).toBe(outputBitmap);
      expect(transferred[1]).toEqual([outputBitmap]);
    } finally {
      client.terminate();
      vi.unstubAllGlobals();
    }
  });
});
