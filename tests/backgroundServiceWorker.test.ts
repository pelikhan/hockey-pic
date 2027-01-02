import { describe, expect, it } from "vitest";
import {
  BackgroundJobStore,
  BackgroundProcessorEngine,
  buildCacheBustedSwUrl,
  classifyStorageError,
  isVersionInSync,
  purgeObsoleteCaches,
  SW_BUILD_VERSION,
  type BackgroundTaskRecord,
} from "../src/background";
import {
  BackgroundProcessorClient,
  createInMemoryGrpcPair,
  GrpcChannel,
  GrpcServer,
  registerBackgroundProcessorService,
  type JobStatus,
} from "../src/grpc";

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function waitForJobState(
  client: BackgroundProcessorClient,
  jobId: string,
  expected: JobStatus["state"][],
  timeoutMs = 3_000,
): Promise<JobStatus> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const status = await client.getJobStatus({ jobId });
    if (expected.includes(status.state)) {
      return status;
    }
    await sleep(15);
  }
  const finalStatus = await client.getJobStatus({ jobId });
  throw new Error(
    `Timed out waiting for job ${jobId} to reach ${expected.join("|")}; current state=${finalStatus.state}`,
  );
}

function createFakeDirectoryHandle(options: {
  mounted: () => boolean;
  permission?: "granted" | "prompt" | "denied";
  files?: Set<string>;
  name?: string;
}): FileSystemDirectoryHandle {
  const files = options.files ?? new Set(["IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"]);
  const handle = {
    kind: "directory" as const,
    name: options.name ?? "SD_CARD",
    async queryPermission() {
      return options.permission ?? "granted";
    },
    async *entries() {
      if (!options.mounted()) {
        throw new DOMException("The requested file could not be read", "NotReadableError");
      }
      for (const name of files) {
        yield [name, { kind: "file", name }] as const;
      }
    },
    async getFileHandle(name: string) {
      if (!options.mounted()) {
        throw new DOMException("Device disconnected", "NotReadableError");
      }
      if (!files.has(name)) {
        throw new DOMException("File not found", "NotFoundError");
      }
      return {
        kind: "file" as const,
        name,
        async getFile() {
          if (!options.mounted()) {
            throw new DOMException("Device disconnected", "NotReadableError");
          }
          return new File([new Uint8Array([1, 2, 3])], name, { type: "image/jpeg" });
        },
      };
    },
    async getDirectoryHandle() {
      throw new DOMException("No subdirectories", "NotFoundError");
    },
  };
  return handle as unknown as FileSystemDirectoryHandle;
}

describe("BackgroundProcessorEngine durability, pause/resume, and crash recovery", () => {
  it("isolates per-photo errors with retry backoff while completing sibling photos", async () => {
    const store = new BackgroundJobStore();
    const attemptsByPhoto = new Map<string, number>();

    const engine = new BackgroundProcessorEngine({
      store,
      baseBackoffMs: 10,
      maxBackoffMs: 25,
      persistResult: async () => {},
      executor: async (task) => {
        const count = (attemptsByPhoto.get(task.photoId) ?? 0) + 1;
        attemptsByPhoto.set(task.photoId, count);
        if (task.photoId === "p-flaky" && count === 1) {
          throw new Error("Transient decode failure");
        }
        if (task.photoId === "p-poison") {
          throw new Error("Permanent corrupt JPEG");
        }
        return { fingerprint: `fp-${task.photoId}` };
      },
    });

    const [cTransport, sTransport] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    registerBackgroundProcessorService(server, engine.createGrpcHandlers());
    server.attachTransport(sTransport);
    const client = new BackgroundProcessorClient(new GrpcChannel(cTransport));

    const { job } = await client.enqueueJob({
      sessionId: "sess-1",
      maxAttempts: 2,
      items: [
        { photoId: "p-ok", sessionId: "sess", fileName: "ok.jpg", relativePath: "ok.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
        { photoId: "p-flaky", sessionId: "sess", fileName: "flaky.jpg", relativePath: "flaky.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
        { photoId: "p-poison", sessionId: "sess", fileName: "poison.jpg", relativePath: "poison.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
      ],
    });
    const jobId = job.jobId;

    const final = await waitForJobState(client, jobId, ["JOB_STATE_COMPLETED"]);
    expect(final.completedTasks).toBe(2);
    expect(final.failedTasks).toBe(1);
    expect(attemptsByPhoto.get("p-flaky")).toBe(2);
    expect(attemptsByPhoto.get("p-poison")).toBe(1); // corrupt file dead-letters immediately without wasting retries

    engine.dispose();
    client.channel.close();
    server.closeAll();
  });

  it("keeps PAUSED jobs paused across Service Worker restart and resumes cleanly on user resume", async () => {
    const store = new BackgroundJobStore();
    let releaseFirstTask: (() => void) | null = null;
    const executed: string[] = [];

    const makeExecutor = () => async (task: BackgroundTaskRecord) => {
      executed.push(task.photoId);
      if (task.photoId === "p1" && !releaseFirstTask) {
        await new Promise<void>((resolve) => {
          releaseFirstTask = resolve;
        });
      }
      return { fingerprint: `fp-${task.photoId}` };
    };

    const engine1 = new BackgroundProcessorEngine({
      store,
      persistResult: async () => {},
      executor: makeExecutor(),
    });
    const [c1, s1] = createInMemoryGrpcPair();
    const server1 = new GrpcServer();
    registerBackgroundProcessorService(server1, engine1.createGrpcHandlers());
    server1.attachTransport(s1);
    const client1 = new BackgroundProcessorClient(new GrpcChannel(c1));

    const { job } = await client1.enqueueJob({
      sessionId: "sess-pause",
      items: [
        { photoId: "p1", sessionId: "sess", fileName: "1.jpg", relativePath: "1.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
        { photoId: "p2", sessionId: "sess", fileName: "2.jpg", relativePath: "2.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
      ],
    });
    const jobId = job.jobId;

    // Wait until p1 is in flight, then pause the job
    while (!releaseFirstTask) await sleep(5);
    const paused = await client1.pauseJob({ jobId, reason: "User paused" });
    expect(paused.state).toBe("JOB_STATE_PAUSED");

    // Simulate SW eviction/crash and restart with a fresh engine sharing the durable store
    engine1.dispose();
    client1.channel.close();
    server1.closeAll();

    const engine2 = new BackgroundProcessorEngine({
      store,
      persistResult: async () => {},
      executor: async (task) => {
        executed.push(`resumed:${task.photoId}`);
        return { fingerprint: `fp-${task.photoId}` };
      },
    });
    await engine2.recoverAndResume();

    const [c2, s2] = createInMemoryGrpcPair();
    const server2 = new GrpcServer();
    registerBackgroundProcessorService(server2, engine2.createGrpcHandlers());
    server2.attachTransport(s2);
    const client2 = new BackgroundProcessorClient(new GrpcChannel(c2));

    // Must remain PAUSED after SW restart!
    const afterRestart = await client2.getJobStatus({ jobId });
    expect(afterRestart.state).toBe("JOB_STATE_PAUSED");
    expect(executed.filter((e) => e.startsWith("resumed:"))).toEqual([]);

    // User explicitly resumes -> remaining tasks finish cleanly without burned attempts
    await client2.resumeJob({ jobId });
    const done = await waitForJobState(client2, jobId, ["JOB_STATE_COMPLETED"]);
    expect(done.completedTasks).toBe(2);
    expect(done.failedTasks).toBe(0);

    engine2.dispose();
    client2.channel.close();
    server2.closeAll();
  });

  it("reclaims expired processing leases after a Service Worker crash without burning retry attempts", async () => {
    const store = new BackgroundJobStore();
    await store.enqueueJobTasks({
      jobId: "job-crash",
      sessionId: "sess-crash",
      sourceHandleKey: "source_dir",
      maxAttempts: 2,
      concurrency: 2,
      items: [
        { photoId: "c1", sessionId: "sess", fileName: "c1.jpg", relativePath: "c1.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
        { photoId: "c2", sessionId: "sess", fileName: "c2.jpg", relativePath: "c2.jpg", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS" },
      ],
    });

    // Simulate SW1 claiming c1 with a lease that expired in the past, then crashing
    const claimed = await store.claimNextRunnableTask("job-crash", {
      leaseDurationMs: 1,
      allowMediaTasks: true,
      nowMs: 100,
    });
    expect(claimed?.photoId).toBe("c1");
    const reclaimed = await store.reclaimExpiredLeases(10_000);
    expect(reclaimed).toBe(1);

    const tasks = await store.getTasksForJob("job-crash");
    const c1 = tasks.find((t) => t.photoId === "c1")!;
    expect(c1.status).toBe("queued");
    expect(c1.attempts).toBe(0); // crash lease recovery must NOT burn attempts

    // SW2 boots and calls recoverAndResume -> finishes both c1 and c2
    const engine = new BackgroundProcessorEngine({
      store,
      persistResult: async () => {},
      executor: async (task) => ({ fingerprint: `fp-${task.photoId}` }),
    });
    await engine.recoverAndResume();

    const [c, s] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    registerBackgroundProcessorService(server, engine.createGrpcHandlers());
    server.attachTransport(s);
    const client = new BackgroundProcessorClient(new GrpcChannel(c));

    const done = await waitForJobState(client, "job-crash", ["JOB_STATE_COMPLETED"]);
    expect(done.completedTasks).toBe(2);
    expect(done.failedTasks).toBe(0);

    engine.dispose();
    client.channel.close();
    server.closeAll();
  });
});

describe("SD card removal and seamless reinsertion", () => {
  it("transitions to WAITING_FOR_MEDIA on SD card removal without burning attempts, continues cached tasks, and resumes on reinsertion", async () => {
    let mounted = true;
    const files = new Set(["IMG_0001.JPG", "IMG_0002.JPG", "IMG_CACHED.JPG"]);
    const dirHandle = createFakeDirectoryHandle({ mounted: () => mounted, files });
    const store = new BackgroundJobStore();
    const executedOrder: string[] = [];

    const engine = new BackgroundProcessorEngine({
      store,
      mediaProbeIntervalMs: 30,
      mediaProbeMaxIntervalMs: 60,
      loadHandle: async () => dirHandle,
      persistResult: async () => {},
      executor: async (task) => {
        if (task.requiresMedia && !mounted) {
          throw new DOMException("SD card ejected", "NotReadableError");
        }
        executedOrder.push(task.photoId);
        // Simulate SD card ejection right after first media photo finishes
        if (task.photoId === "sd-1") {
          mounted = false;
        }
        return { fingerprint: `fp-${task.photoId}` };
      },
    });

    const [c, s] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    registerBackgroundProcessorService(server, engine.createGrpcHandlers());
    server.attachTransport(s);
    const client = new BackgroundProcessorClient(new GrpcChannel(c));

    const { job } = await client.enqueueJob({
      sessionId: "sess-sd",
      maxAttempts: 1, // Even with maxAttempts=1, SD card removal must NOT fail the photo!
      items: [
        { photoId: "sd-1", sessionId: "sess", fileName: "IMG_0001.JPG", relativePath: "IMG_0001.JPG", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS", requiresMedia: true },
        { photoId: "sd-2", sessionId: "sess", fileName: "IMG_0002.JPG", relativePath: "IMG_0002.JPG", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS", requiresMedia: true },
        { photoId: "cached-3", sessionId: "sess", fileName: "IMG_CACHED.JPG", relativePath: "IMG_CACHED.JPG", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS", requiresMedia: false },
      ],
    });
    const jobId = job.jobId;

    // Job must enter WAITING_FOR_MEDIA after sd-1 triggers ejection, while cached-3 still completes!
    const waiting = await waitForJobState(client, jobId, ["JOB_STATE_WAITING_FOR_MEDIA"]);
    expect(waiting.mediaStatus).toBe("MEDIA_STATUS_DISCONNECTED");

    // Wait briefly so cached-3 drains even while SD card is ejected
    await sleep(60);
    expect(executedOrder).toContain("cached-3");

    // Verify sd-2 did NOT burn any retry attempt while waiting
    const tasksWhileWaiting = await store.getTasksForJob(jobId);
    const sd2 = tasksWhileWaiting.find((t) => t.photoId === "sd-2")!;
    expect(sd2.status).toBe("queued");
    expect(sd2.attempts).toBe(0);

    // Reinsert the SD card -> MediaMonitor detects it automatically and resumes sd-2!
    mounted = true;
    const completed = await waitForJobState(client, jobId, ["JOB_STATE_COMPLETED"]);
    expect(completed.completedTasks).toBe(3);
    expect(completed.failedTasks).toBe(0);
    expect(completed.mediaStatus).toBe("MEDIA_STATUS_RECONNECTED");

    engine.dispose();
    client.channel.close();
    server.closeAll();
  });

  it("detects wrong SD card on NotifyMediaReinserted and accepts the right card seamlessly", async () => {
    const store = new BackgroundJobStore();
    let currentHandle = createFakeDirectoryHandle({
      mounted: () => false,
      files: new Set(["GAME_01.JPG"]),
    });

    const engine = new BackgroundProcessorEngine({
      store,
      mediaProbeIntervalMs: 5_000, // manual notification drives this test
      loadHandle: async () => currentHandle,
      saveHandle: async (_key, handle) => {
        currentHandle = handle;
      },
      persistResult: async () => {},
      executor: async (task, ctx) => {
        const handle = await ctx.getSourceHandle();
        if (!handle) throw new DOMException("No handle", "NotReadableError");
        await handle.getFileHandle(task.fileName);
        return { fingerprint: `fp-${task.photoId}` };
      },
    });

    const [c, s] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    registerBackgroundProcessorService(server, engine.createGrpcHandlers());
    server.attachTransport(s);
    const client = new BackgroundProcessorClient(new GrpcChannel(c));

    const { job } = await client.enqueueJob({
      sessionId: "sess-wrong-card",
      items: [{ photoId: "g1", sessionId: "sess", fileName: "GAME_01.JPG", relativePath: "GAME_01.JPG", fileSize: 1024, lastModified: 1700000000000, stage: "PROCESSING_STAGE_CAPTURE_METRICS", requiresMedia: true }],
    });
    const jobId = job.jobId;
    await waitForJobState(client, jobId, ["JOB_STATE_WAITING_FOR_MEDIA"]);

    // Insert a different SD card that doesn't contain GAME_01.JPG
    const wrongCard = createFakeDirectoryHandle({
      mounted: () => true,
      files: new Set(["OTHER_VACATION.JPG"]),
      name: "WRONG_CARD",
    });
    const wrongRes = await client.notifyMediaReinserted({ sessionId: "sess-wrong-card" }, wrongCard);
    expect(wrongRes.mediaStatus).toBe("MEDIA_STATUS_WRONG_CARD");
    expect(wrongRes.resumedJobIds).toEqual([]);

    // Now insert the correct SD card
    const rightCard = createFakeDirectoryHandle({
      mounted: () => true,
      files: new Set(["GAME_01.JPG"]),
      name: "HOCKEY_CARD",
    });
    const rightRes = await client.notifyMediaReinserted({ sessionId: "sess-wrong-card" }, rightCard);
    expect(rightRes.mediaStatus).toBe("MEDIA_STATUS_RECONNECTED");
    expect(rightRes.resumedJobIds).toContain(jobId);

    const done = await waitForJobState(client, jobId, ["JOB_STATE_COMPLETED"]);
    expect(done.completedTasks).toBe(1);

    engine.dispose();
    client.channel.close();
    server.closeAll();
  });

  it("classifies DOMException storage errors accurately", () => {
    expect(classifyStorageError(new DOMException("Not readable", "NotReadableError"))).toBe("media_removed");
    expect(classifyStorageError(new DOMException("Permission denied", "NotAllowedError"))).toBe("permission_required");
    expect(classifyStorageError(new DOMException("Quota exceeded", "QuotaExceededError"))).toBe("transient");
    expect(classifyStorageError(new Error("random failure"))).toBe("fatal");
  });
});

describe("Service Worker seamless upgrade and cache busting", () => {
  it("builds cache-busted SW URLs and detects frontend/backend version drift", () => {
    expect(buildCacheBustedSwUrl("./sw.js", "2.0.0-abc123")).toBe("./sw.js?v=2.0.0-abc123");
    expect(buildCacheBustedSwUrl("./sw.js?foo=1", "2.0.0-abc123")).toBe("./sw.js?foo=1&v=2.0.0-abc123");
    expect(buildCacheBustedSwUrl("./sw.js", "dev")).toBe("./sw.js");

    expect(isVersionInSync("2.0.0-abc", "2.0.0-abc")).toBe(true);
    expect(isVersionInSync("2.0.0-abc", "2.0.0-def")).toBe(false);
    expect(isVersionInSync("dev", "dev")).toBe(true);
  });

  it("purges obsolete Cache Storage entries while keeping the current build cache", async () => {
    const entries = new Map<string, boolean>([
      ["hockeypic-sw-cache-2.0.0-old1", true],
      ["hockeypic-sw-cache-2.0.0-old2", true],
      ["hockeypic-sw-cache-2.0.0-current", true],
      ["hockeypic-sw-cache-other-site", true],
      ["unrelated", true],
    ]);
    const fakeCaches = {
      async keys() {
        return Array.from(entries.keys());
      },
      async delete(key: string) {
        return entries.delete(key);
      },
    };

    const deleted = await purgeObsoleteCaches(fakeCaches, "hockeypic-sw-cache-2.0.0-current", "hockeypic-sw-cache-2.0.0-");
    expect(deleted).toEqual(["hockeypic-sw-cache-2.0.0-old1", "hockeypic-sw-cache-2.0.0-old2"]);
    expect(Array.from(entries.keys())).toEqual(["hockeypic-sw-cache-2.0.0-current", "hockeypic-sw-cache-other-site", "unrelated"]);

    // Turning offline mode off also clears a cache from a build with the same version.
    expect(await purgeObsoleteCaches(fakeCaches, null, "hockeypic-sw-cache-2.0.0-"))
      .toEqual(["hockeypic-sw-cache-2.0.0-current"]);
  });

  it("reports build version in HealthCheck RPC for frontend/backend parity", async () => {
    const engine = new BackgroundProcessorEngine({ store: new BackgroundJobStore() });
    const [c, s] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    registerBackgroundProcessorService(server, engine.createGrpcHandlers());
    server.attachTransport(s);
    const client = new BackgroundProcessorClient(new GrpcChannel(c));

    const health = await client.healthCheck();
    expect(health.status).toBe("SERVING_STATUS_SERVING");
    expect(health.serviceVersion).toBe(SW_BUILD_VERSION);
    expect(health.protocolVersion).toBe("1.0.0");

    engine.dispose();
    client.channel.close();
    server.closeAll();
  });
});
