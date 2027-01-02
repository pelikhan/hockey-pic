import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  BackgroundJobStore,
  BackgroundProcessorEngine,
  BackgroundServiceClient,
  buildCacheBustedSwUrl,
  clearSwLogs,
  getRecentSwLogs,
  isVersionInSync,
  purgeObsoleteCaches,
  SW_BUILD_VERSION,
  SW_CACHE_NAME,
  SW_PROTOCOL_VERSION,
} from "../src/background";
import {
  BackgroundProcessorClient,
  createInMemoryGrpcPair,
  GrpcChannel,
  GrpcServer,
  registerBackgroundProcessorService,
  registerWorkerExecutionService,
  WorkerExecutionClient,
  type JobProgressEvent,
  type JobState,
  type JobStatus,
} from "../src/grpc";
import { createComputeGrpcHandlers } from "../src/workers/computeWorker";
import type { PhotoRecord } from "../src/types";

function makeSyntheticPhoto(id: string, sessionId: string, fileName: string, lastModified: number): PhotoRecord {
  return {
    id,
    sessionId,
    stemKey: id,
    fileName,
    rawFileName: null,
    relativePath: fileName,
    fingerprint: `fp-${id}`,
    fileSize: 2048,
    lastModified,
    stageStatus: "layer1_passed",
    burstId: id,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: lastModified,
      exposureTimeSec: 0.001,
      shutterLabel: "1/1000s",
      fNumber: 2.8,
      iso: 2000,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Synthetic Camera",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 768,
      height: 512,
      opticalMotionScore: 60,
      exposureScore: 80,
      technicalQuality: 80,
      dHashHex: "0011223344556677",
      dominantSwatchHex: "#162850",
    },
    layer2: null,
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

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForJobState(
  client: BackgroundProcessorClient,
  jobId: string,
  targetStates: JobState[],
  timeoutMs = 5_000,
): Promise<JobStatus> {
  const deadline = Date.now() + timeoutMs;
  let last: JobStatus | undefined;
  while (Date.now() < deadline) {
    const job = await client.getJobStatus({ jobId });
    last = job;
    if (targetStates.includes(job.state)) {
      return job;
    }
    await sleep(15);
  }
  throw new Error(
    `Timed out waiting for job ${jobId} to reach ${targetStates.join("|")}; last=${last?.state}`,
  );
}

describe("BackgroundServiceClient & gRPC end-to-end integration", () => {
  beforeEach(() => {
    clearSwLogs();
  });

  it("connects via local gRPC fallback, verifies health/version sync, streams progress, and disposes cleanly", async () => {
    const streamedEvents: JobProgressEvent[] = [];
    const client = new BackgroundServiceClient({
      forceLocalFallback: true,
      autoReloadOnVersionMismatch: false,
      onProgressEvent: (evt) => streamedEvents.push(evt),
    });

    const health = await client.healthCheck();
    expect(health.status).toBe("SERVING_STATUS_SERVING");
    expect(health.serviceVersion).toBe(SW_BUILD_VERSION);
    expect(health.protocolVersion).toBe(SW_PROTOCOL_VERSION);
    expect(isVersionInSync(SW_BUILD_VERSION, health.serviceVersion ?? "")).toBe(true);
    expect(client.transportMode).toBe("local_fallback");

    // Enqueue a job and cancel it cleanly through the high-level client facade
    const enqueued = await client.enqueueJob({
      sessionId: "integration-client-sess",
      items: [
        {
          photoId: "p1",
          sessionId: "integration-client-sess",
          fileName: "IMG_1001.JPG",
          relativePath: "IMG_1001.JPG",
          fileSize: 4096,
          lastModified: 1_700_000_000_000,
          stage: "PROCESSING_STAGE_CAPTURE_METRICS",
          requiresMedia: true,
        },
      ],
    });
    expect(enqueued.job.jobId).toBeTruthy();

    const paused = await client.pauseJob(enqueued.job.jobId, "User clicked pause");
    expect(paused.state).toBe("JOB_STATE_PAUSED");

    const cancelled = await client.cancelJob(enqueued.job.jobId, "Integration cleanup");
    expect(cancelled.state).toBe("JOB_STATE_CANCELLED");

    const jobs = await client.listJobs("integration-client-sess");
    expect(jobs.some((j) => j.jobId === enqueued.job.jobId && j.state === "JOB_STATE_CANCELLED")).toBe(true);

    client.dispose();
  });

  it("chains BackgroundProcessorEngine tasks into ComputeWorker over WorkerExecutionService gRPC", async () => {
    // Wire up a real ComputeWorker gRPC server on an in-memory transport pair
    const [workerClientTransport, workerServerTransport] = createInMemoryGrpcPair();
    const workerServer = new GrpcServer();
    registerWorkerExecutionService(workerServer, createComputeGrpcHandlers());
    workerServer.attachTransport(workerServerTransport);
    const workerClient = new WorkerExecutionClient(
      new GrpcChannel(workerClientTransport, { senderRole: "service_worker" }),
    );

    const store = new BackgroundJobStore();
    const assignedBurstCounts: number[] = [];

    // Engine executor delegates actual burst computation to the ComputeWorker over gRPC
    const engine = new BackgroundProcessorEngine({
      store,
      persistResult: async () => {},
      executor: async (task) => {
        const res = await workerClient.assignBursts({
          photos: [
            makeSyntheticPhoto(task.photoId, task.sessionId, task.fileName, task.lastModified),
          ],
          burstGapMs: 1_500,
          burstHashSplitDistance: 10,
          maxSurvivorsPerSubBurst: 2,
        });
        assignedBurstCounts.push(res.photos.length);
        return { fingerprint: `fp-${task.photoId}` };
      },
    });

    const [pageTransport, swTransport] = createInMemoryGrpcPair();
    const swServer = new GrpcServer();
    registerBackgroundProcessorService(swServer, engine.createGrpcHandlers());
    swServer.attachTransport(swTransport);
    const pageClient = new BackgroundProcessorClient(
      new GrpcChannel(pageTransport, { senderRole: "page" }),
    );

    const watchedStates: JobState[] = [];
    const watchAbort = new AbortController();

    const { job } = await pageClient.enqueueJob({
      sessionId: "sess-chained-grpc",
      items: [
        {
          photoId: "ch-1",
          sessionId: "sess-chained-grpc",
          fileName: "IMG_01.JPG",
          relativePath: "IMG_01.JPG",
          fileSize: 2048,
          lastModified: 1_700_000_001_000,
          stage: "PROCESSING_STAGE_CAPTURE_METRICS",
        },
        {
          photoId: "ch-2",
          sessionId: "sess-chained-grpc",
          fileName: "IMG_02.JPG",
          relativePath: "IMG_02.JPG",
          fileSize: 2048,
          lastModified: 1_700_000_002_000,
          stage: "PROCESSING_STAGE_CAPTURE_METRICS",
        },
      ],
    });

    const watchDone = (async () => {
      try {
        for await (const evt of pageClient.watchJobProgress({ jobId: job.jobId }, { signal: watchAbort.signal })) {
          watchedStates.push(evt.payload.job.state);
          if (evt.payload.job.state === "JOB_STATE_COMPLETED") break;
        }
      } catch (err) {
        if (!watchAbort.signal.aborted) throw err;
      }
    })();

    const final = await waitForJobState(pageClient, job.jobId, ["JOB_STATE_COMPLETED"]);
    expect(final.completedTasks).toBe(2);
    expect(final.failedTasks).toBe(0);
    expect(assignedBurstCounts).toEqual([1, 1]);

    await watchDone;
    expect(watchedStates).toContain("JOB_STATE_COMPLETED");

    // Verify structured SW logger captured engine completion events
    const logs = getRecentSwLogs(50);
    const completedLogs = logs.filter((entry) => entry.event === "task:completed");
    expect(completedLogs.length).toBeGreaterThanOrEqual(2);
    expect(completedLogs.every((entry) => entry.version === SW_BUILD_VERSION)).toBe(true);

    watchAbort.abort();
    engine.dispose();
    pageClient.channel.close();
    swServer.closeAll();
    workerClient.channel.close();
    workerServer.closeAll();
  });

  it("purges obsolete CacheStorage buckets and generates cache-busted SW URLs on upgrade", async () => {
    const cachesMap = new Map<string, boolean>([
      ["hockeypic-sw-cache-1.0.0-old", true],
      ["hockeypic-sw-cache-2.0.0-prev", true],
      [SW_CACHE_NAME, true],
    ]);

    const mockCacheStorage = {
      keys: async () => Array.from(cachesMap.keys()),
      delete: async (key: string) => cachesMap.delete(key),
    };

    const purged = await purgeObsoleteCaches(mockCacheStorage, SW_CACHE_NAME);
    expect(purged).toEqual(["hockeypic-sw-cache-1.0.0-old", "hockeypic-sw-cache-2.0.0-prev"]);
    expect(Array.from(cachesMap.keys())).toEqual([SW_CACHE_NAME]);

    expect(buildCacheBustedSwUrl("./sw.js", "2.0.0-abc1234")).toBe("./sw.js?v=2.0.0-abc1234");
    expect(buildCacheBustedSwUrl("./sw.js?scope=app", "2.0.0-abc1234")).toBe(
      "./sw.js?scope=app&v=2.0.0-abc1234",
    );
    expect(buildCacheBustedSwUrl("./sw.js", "dev")).toBe("./sw.js");
    expect(isVersionInSync("2.0.0-abc", "2.0.0-abc")).toBe(true);
    expect(isVersionInSync("2.0.0-abc", "2.0.0-def")).toBe(false);
  });

  describe("version-mismatch reload", () => {
    afterEach(() => {
      vi.unstubAllGlobals();
    });

    it("waits for blocking work to finish before reloading into a new SW version", async () => {
      const reload = vi.fn();
      const storage = new Map<string, string>();
      vi.stubGlobal("window", { location: { href: "https://example.org/studio/?game=1#picks", replace: reload } });
      vi.stubGlobal("sessionStorage", {
        getItem: (key: string) => storage.get(key) ?? null,
        setItem: (key: string, value: string) => storage.set(key, value),
      });
      const client = new BackgroundServiceClient({ forceLocalFallback: true });
      const grpc = await client.ensureConnected();
      const health = await grpc.healthCheck({});
      grpc.healthCheck = async () => ({ ...health, serviceVersion: "next-build" });

      let busy = true;
      client.setReloadBlocker(() => busy);
      const pending: (string | null)[] = [];
      client.onPendingReloadChange((version) => pending.push(version));

      expect(await client.verifyVersionSync()).toBe(false);
      expect(reload).not.toHaveBeenCalled();
      expect(client.pendingReloadVersion).toBe("next-build");
      expect(client.applyPendingReload()).toBe(false);

      busy = false;
      expect(client.applyPendingReload()).toBe(true);
      expect(reload).toHaveBeenCalledTimes(1);
      expect(reload.mock.calls[0][0].href).toBe("https://example.org/studio/?game=1&rinkrank-update=next-build#picks");
      expect(client.pendingReloadVersion).toBeNull();
      expect(pending).toEqual(["next-build", null]);
      client.dispose();
    });
  });
});
