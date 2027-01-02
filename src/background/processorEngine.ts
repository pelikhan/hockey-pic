import {
  GrpcChannel,
  GrpcError,
  GrpcStatusCode,
  MessagePortGrpcTransport,
  WorkerExecutionClient,
  type BackgroundProcessorServiceHandlers,
  type GrpcServerWriter,
  type JobProgressEvent,
  type JobStatus,
  type MediaStatus,
  type PhotoWorkItem,
  type PhotoWorkResult,
  type WorkerKind,
} from "../grpc";
import {
  loadDirectoryHandle,
  loadPhotoThumbnail,
  loadSessionPhotos,
  saveDirectoryHandle,
  savePhotoPreviews,
  savePhotoThumbnail,
  savePhotosBatch,
} from "../lib/storage";
import { handleMetricsWorkerRequest } from "../workers/metricsWorker";
import type { PhotoRecord } from "../types";
import {
  BackgroundJobStore,
  isTerminalJobState,
  type BackgroundJobRecord,
  type BackgroundTaskRecord,
} from "./jobStore";
import {
  classifyStorageError,
  isMediaUnavailableClass,
  MediaMonitor,
  probeDirectoryHandle,
  resolveFileHandleByRelativePath,
  type MediaProbeResult,
} from "./mediaMonitor";
import { duringRun, SW_BUILD_VERSION, SW_PROTOCOL_VERSION } from "./swVersion";
import { createSwLogger } from "./swLogger";

const engineLog = createSwLogger("engine");

export interface ConnectedWorkerEntry {
  workerId: string;
  kind: WorkerKind;
  maxConcurrency: number;
  inFlight: number;
  healthy: boolean;
  client: WorkerExecutionClient;
  close: () => void;
}

export interface TaskExecutionOutput {
  fingerprint?: string;
  thumbnailBlob?: Blob;
  analysisBlob?: Blob;
  updatedPhoto?: Partial<PhotoRecord>;
}

export type TaskExecutor = (
  task: BackgroundTaskRecord,
  context: {
    signal: AbortSignal;
    getSourceHandle: () => Promise<FileSystemDirectoryHandle | null>;
    getCachedBlob: (kind: "preview" | "thumbnail") => Promise<Blob | null>;
    getWorker: (kind: WorkerKind) => ConnectedWorkerEntry | null;
    markWorkerUnhealthy: (workerId: string) => void;
  },
) => Promise<TaskExecutionOutput>;

export interface BackgroundProcessorEngineOptions {
  store?: BackgroundJobStore;
  executor?: TaskExecutor;
  leaseDurationMs?: number;
  baseBackoffMs?: number;
  maxBackoffMs?: number;
  mediaProbeIntervalMs?: number;
  mediaProbeMaxIntervalMs?: number;
  /** Optional custom handle loader/saver for tests or non-IDB environments. */
  loadHandle?: (key: string) => Promise<FileSystemDirectoryHandle | null>;
  saveHandle?: (key: string, handle: FileSystemDirectoryHandle) => Promise<void>;
  /** Optional custom cached-blob loader for tests. */
  loadCachedBlob?: (
    photoId: string,
    kind: "preview" | "thumbnail",
  ) => Promise<Blob | null>;
  /** Optional custom persistence hook for completed task outputs. */
  persistResult?: (
    task: BackgroundTaskRecord,
    output: TaskExecutionOutput,
  ) => Promise<void>;
  /** Service Worker waitUntil hook so active background loops keep the SW alive. */
  onKeepAlive?: (promise: Promise<unknown>) => void;
}

interface ProgressSubscriber {
  jobId?: string;
  sessionId?: string;
  writer: GrpcServerWriter<JobProgressEvent>;
  signal: AbortSignal;
  onEnd: () => void;
}

/**
 * Default photo task executor that runs inside the Service Worker (or delegates to
 * connected gRPC workers with automatic local fallback when a worker crashes/times out).
 * Checks IndexedDB cached blobs first so cached tasks can run even while the SD card is removed.
 */
export const defaultTaskExecutor: TaskExecutor = async (task, ctx) => {
  if (ctx.signal.aborted) {
    throw new DOMException("Task aborted", "AbortError");
  }

  // Prefer cached preview blob for non-capture stages or when already cached
  let fileBlob: Blob | null = null;
  if (!task.requiresMedia) {
    fileBlob = await ctx.getCachedBlob("preview");
  }

  if (!fileBlob) {
    const dirHandle = await ctx.getSourceHandle();
    if (!dirHandle) {
      throw new DOMException("Source SD card handle is not available", "NotFoundError");
    }
    const fileHandle = await resolveFileHandleByRelativePath(dirHandle, task.relativePath);
    fileBlob = await fileHandle.getFile();
  }

  if (ctx.signal.aborted) {
    throw new DOMException("Task aborted", "AbortError");
  }

  // Try connected gRPC metrics worker first if available, falling back to local SW execution
  const worker = ctx.getWorker("WORKER_KIND_METRICS");
  if (worker && task.stage === "PROCESSING_STAGE_CAPTURE_METRICS") {
    worker.inFlight += 1;
    try {
      const env = await worker.client.analyzePhoto(
        {
          photoId: task.photoId,
          fileName: task.fileName,
          relativePath: task.relativePath,
          lastModified: task.lastModified,
          collectIdentity: task.collectIdentity,
          thumbnailMaxDim: task.thumbnailMaxDim,
          analysisMaxDim: task.analysisMaxDim,
        },
        fileBlob,
        { signal: ctx.signal, deadlineMs: 45_000 },
      );
      const thumb = env.attachments?.thumbnailBlob as Blob | undefined;
      const preview = env.attachments?.analysisBlob as Blob | undefined;
      return {
        fingerprint: env.payload.fingerprint,
        thumbnailBlob: thumb ?? env.payload.thumbnailBlob,
        analysisBlob: preview ?? env.payload.analysisBlob,
        updatedPhoto: {
          fingerprint: env.payload.fingerprint,
          ...(env.payload.learningId ? { learningId: env.payload.learningId } : {}),
          exif: env.payload.exif,
          layer1: env.payload.layer1,
          stageStatus: "layer1_passed",
        },
      };
    } catch (err) {
      if (ctx.signal.aborted) throw err;
      // Worker failed/crashed: mark unhealthy and fall back transparently to in-SW execution!
      ctx.markWorkerUnhealthy(worker.workerId);
    } finally {
      worker.inFlight = Math.max(0, worker.inFlight - 1);
    }
  }

  // Local execution does not require a connected page while the worker is alive.
  const response = await handleMetricsWorkerRequest({
    type: "analyze_file",
    requestId: `sw_${task.taskId}`,
    file: fileBlob,
    fileName: task.fileName,
    relativePath: task.relativePath,
    lastModified: task.lastModified,
    collectIdentity: task.collectIdentity,
    thumbnailMaxDim: task.thumbnailMaxDim,
    analysisMaxDim: task.analysisMaxDim,
  });

  if (!response.ok || response.type !== "analyze_result") {
    throw new Error(response.ok ? "Unexpected metrics response" : response.error);
  }

  return {
    fingerprint: response.fingerprint,
    thumbnailBlob: response.thumbnailBlob,
    analysisBlob: response.analysisBlob,
    updatedPhoto: {
      fingerprint: response.fingerprint,
      ...(response.learningId ? { learningId: response.learningId } : {}),
      exif: response.exif,
      layer1: response.layer1,
      stageStatus: "layer1_passed",
    },
  };
};

/**
 * Durable, error-resilient background picture processing engine designed to run inside
 * a Service Worker (or in-process fallback).
 *
 * Key guarantees:
 * - All job & per-photo task state is persisted in IndexedDB (`BackgroundJobStore`).
 * - Jobs are cleanly pauseable, resumable, and cancellable at any point without losing work.
 * - SD card removal transitions media-dependent jobs to `JOB_STATE_WAITING_FOR_MEDIA`
 *   without burning retries or dead-lettering healthy photos, while cached tasks can continue.
 * - SD card reinsertion is detected automatically by `MediaMonitor` or immediately via
 *   `NotifyMediaReinserted` gRPC RPC, resuming seamlessly from the exact checkpoint.
 * - Connected dedicated workers are invoked via gRPC with automatic fallback to local SW
 *   execution if a worker crashes or disconnects.
 */
export class BackgroundProcessorEngine {
  readonly store: BackgroundJobStore;
  private readonly executor: TaskExecutor;
  private readonly leaseDurationMs: number;
  private readonly baseBackoffMs: number;
  private readonly maxBackoffMs: number;
  private readonly mediaProbeIntervalMs: number;
  private readonly mediaProbeMaxIntervalMs: number;
  private readonly loadHandleFn: (key: string) => Promise<FileSystemDirectoryHandle | null>;
  private readonly saveHandleFn: (key: string, handle: FileSystemDirectoryHandle) => Promise<void>;
  private readonly loadCachedBlobFn: (
    photoId: string,
    kind: "preview" | "thumbnail",
  ) => Promise<Blob | null>;
  private readonly persistResultFn: (
    task: BackgroundTaskRecord,
    output: TaskExecutionOutput,
  ) => Promise<void>;
  private readonly onKeepAlive?: (promise: Promise<unknown>) => void;

  private readonly startedAtMs = Date.now();
  private readonly activeLoops = new Map<string, Promise<void>>();
  private readonly pendingReschedule = new Set<string>();
  private readonly jobAbortControllers = new Map<string, AbortController>();
  private readonly retryTimers = new Map<string, ReturnType<typeof setTimeout>>();
  private readonly mediaMonitors = new Map<string, MediaMonitor>();
  private readonly subscribers = new Set<ProgressSubscriber>();
  private readonly workers = new Map<string, ConnectedWorkerEntry>();
  private eventSeq = 1;
  private disposed = false;

  constructor(options: BackgroundProcessorEngineOptions = {}) {
    this.store = options.store ?? new BackgroundJobStore();
    this.executor = options.executor ?? defaultTaskExecutor;
    this.leaseDurationMs = options.leaseDurationMs ?? 60_000;
    this.baseBackoffMs = options.baseBackoffMs ?? 500;
    this.maxBackoffMs = options.maxBackoffMs ?? 30_000;
    this.mediaProbeIntervalMs = options.mediaProbeIntervalMs ?? 1_500;
    this.mediaProbeMaxIntervalMs = options.mediaProbeMaxIntervalMs ?? 15_000;
    this.loadHandleFn = options.loadHandle ?? ((key) => loadDirectoryHandle(key));
    this.saveHandleFn = options.saveHandle ?? ((key, handle) => saveDirectoryHandle(key, handle));
    this.loadCachedBlobFn =
      options.loadCachedBlob ?? ((photoId) => loadPhotoThumbnail(photoId));
    this.persistResultFn = options.persistResult ?? ((task, out) => this.defaultPersistResult(task, out));
    this.onKeepAlive = options.onKeepAlive;
  }

  private async defaultPersistResult(
    task: BackgroundTaskRecord,
    output: TaskExecutionOutput,
  ): Promise<void> {
    if (output.thumbnailBlob && output.analysisBlob) {
      await savePhotoPreviews(task.photoId, output.thumbnailBlob, output.analysisBlob).catch(() => {});
    } else if (output.thumbnailBlob) {
      await savePhotoThumbnail(task.photoId, output.thumbnailBlob).catch(() => {});
    }
    if (output.updatedPhoto) {
      const existing = await loadSessionPhotos(task.sessionId).catch(() => []);
      const match = existing.find((p) => p.id === task.photoId);
      if (match) {
        await savePhotosBatch([{ ...match, ...output.updatedPhoto }]).catch(() => {});
      }
    }
  }

  /**
   * Called on Service Worker `activate`, `sync`, `periodicsync`, or reconnect.
   * Reclaims expired leases from any prior SW eviction/crash, resumes active jobs,
   * and probes media for jobs waiting on an ejected SD card.
   * Crucially: jobs in `JOB_STATE_PAUSED` stay paused until explicitly resumed.
   */
  async recoverAndResume(): Promise<void> {
    if (this.disposed) return;
    const reclaimed = await this.store.reclaimExpiredLeases();
    const jobs = await this.store.listJobs();
    engineLog.info("recoverAndResume:start", {
      reclaimedLeases: reclaimed,
      totalJobs: jobs.length,
      pausedJobs: jobs.filter((j) => j.state === "JOB_STATE_PAUSED").length,
      waitingForMediaJobs: jobs.filter((j) => j.state === "JOB_STATE_WAITING_FOR_MEDIA").length,
    });
    const promises: Promise<void>[] = [];

    for (const job of jobs) {
      if (job.state === "JOB_STATE_QUEUED" || job.state === "JOB_STATE_RUNNING") {
        engineLog.info("recoverAndResume:resuming_job", { jobId: job.jobId, state: job.state });
        promises.push(this.scheduleJobLoop(job.jobId));
      } else if (job.state === "JOB_STATE_WAITING_FOR_MEDIA") {
        const probeResult = await this.probeJobMedia(job);
        engineLog.info("recoverAndResume:probed_media", {
          jobId: job.jobId,
          mediaStatus: probeResult.status,
          detail: probeResult.detail,
        });
        if (probeResult.status === "MEDIA_STATUS_AVAILABLE") {
          await this.transitionJobMediaReconnected(job, probeResult.detail);
          promises.push(this.scheduleJobLoop(job.jobId));
        } else {
          this.ensureMediaMonitor(job);
          // Also drain any cache-ready tasks while waiting for SD card reinsertion
          promises.push(this.scheduleJobLoop(job.jobId));
        }
      }
    }

    if (promises.length > 0) {
      const all = Promise.allSettled(promises).then(() => undefined);
      this.onKeepAlive?.(all);
      await all;
    }
  }

  private async emitProgress(jobId: string, lastResult?: PhotoWorkResult): Promise<void> {
    const status = await this.store.buildJobStatus(jobId);
    if (!status) return;
    const event: JobProgressEvent = {
      eventId: `evt_${this.eventSeq++}`,
      job: status,
      ...(lastResult ? { lastResult } : {}),
      timestampMs: Date.now(),
    };
    for (const sub of [...this.subscribers]) {
      if (sub.signal.aborted) {
        this.subscribers.delete(sub);
        continue;
      }
      if (sub.jobId && sub.jobId !== status.jobId) continue;
      if (sub.sessionId && sub.sessionId !== status.sessionId) continue;
      try {
        sub.writer.send(event);
      } catch {
        this.subscribers.delete(sub);
        sub.onEnd();
      }
    }
  }

  private clearRetryTimer(jobId: string): void {
    const timer = this.retryTimers.get(jobId);
    if (timer) {
      clearTimeout(timer);
      this.retryTimers.delete(jobId);
    }
  }

  private stopMediaMonitor(jobId: string): void {
    const monitor = this.mediaMonitors.get(jobId);
    if (monitor) {
      monitor.stop();
      this.mediaMonitors.delete(jobId);
    }
  }

  private async probeJobMedia(job: BackgroundJobRecord): Promise<MediaProbeResult> {
    const handle = await this.loadHandleFn(job.sourceHandleKey).catch(() => null);
    return probeDirectoryHandle(handle, job.expectedSamplePath);
  }

  private ensureMediaMonitor(job: BackgroundJobRecord): void {
    if (this.disposed || this.mediaMonitors.has(job.jobId)) return;
    const monitor = new MediaMonitor(
      async () => {
        const latest = await this.store.getJob(job.jobId);
        if (!latest || latest.state !== "JOB_STATE_WAITING_FOR_MEDIA") {
          monitor.stop();
          this.mediaMonitors.delete(job.jobId);
          return {
            status: "MEDIA_STATUS_DISCONNECTED",
            detail: "Job no longer waiting for media",
            checkedAtMs: Date.now(),
          };
        }
        return this.probeJobMedia(latest);
      },
      (reconnected) => {
        this.mediaMonitors.delete(job.jobId);
        void this.handleAutoReconnected(job.jobId, reconnected.detail);
      },
      (update) => {
        void this.updateWaitingMediaStatus(job.jobId, update);
      },
      {
        initialIntervalMs: this.mediaProbeIntervalMs,
        maxIntervalMs: this.mediaProbeMaxIntervalMs,
      },
    );
    this.mediaMonitors.set(job.jobId, monitor);
    monitor.start();
  }

  private async updateWaitingMediaStatus(
    jobId: string,
    probe: MediaProbeResult,
  ): Promise<void> {
    const job = await this.store.getJob(jobId);
    if (!job || job.state !== "JOB_STATE_WAITING_FOR_MEDIA") return;
    if (job.mediaStatus === probe.status && job.mediaDetail === probe.detail) return;
    await this.store.putJob({
      ...job,
      mediaStatus: probe.status,
      mediaDetail: probe.detail,
      updatedAtMs: Date.now(),
    });
    await this.emitProgress(jobId);
  }

  private async handleAutoReconnected(jobId: string, detail: string): Promise<void> {
    const job = await this.store.getJob(jobId);
    if (!job || job.state !== "JOB_STATE_WAITING_FOR_MEDIA") return;
    await this.transitionJobMediaReconnected(job, detail);
    void this.scheduleJobLoop(jobId);
  }

  private async transitionJobMediaReconnected(
    job: BackgroundJobRecord,
    detail: string,
  ): Promise<void> {
    this.stopMediaMonitor(job.jobId);
    engineLog.info("media:reconnected", { jobId: job.jobId, detail });
    await this.store.putJob({
      ...job,
      state: "JOB_STATE_RUNNING",
      mediaStatus: "MEDIA_STATUS_RECONNECTED",
      mediaDetail: detail,
      lastError: undefined,
      updatedAtMs: Date.now(),
    });
    await this.emitProgress(job.jobId);
  }

  private scheduleJobLoop(jobId: string): Promise<void> {
    const existing = this.activeLoops.get(jobId);
    if (existing) {
      this.pendingReschedule.add(jobId);
      return existing;
    }
    this.clearRetryTimer(jobId);

    const loopPromise = duringRun("worker", () => this.runJobLoop(jobId)).finally(() => {
      this.activeLoops.delete(jobId);
      this.jobAbortControllers.delete(jobId);
      if (this.pendingReschedule.delete(jobId) && !this.disposed) {
        void this.scheduleJobLoop(jobId);
      }
    });
    this.activeLoops.set(jobId, loopPromise);
    this.onKeepAlive?.(loopPromise);
    return loopPromise;
  }

  private async runJobLoop(jobId: string): Promise<void> {
    const controller = new AbortController();
    this.jobAbortControllers.set(jobId, controller);

    while (!this.disposed && !controller.signal.aborted) {
      const job = await this.store.getJob(jobId);
      if (controller.signal.aborted || !job || isTerminalJobState(job.state) || job.state === "JOB_STATE_PAUSED") {
        return;
      }

      const allowMediaTasks = job.state !== "JOB_STATE_WAITING_FOR_MEDIA";

      if (job.state === "JOB_STATE_QUEUED") {
        await this.store.putJob({
          ...job,
          state: "JOB_STATE_RUNNING",
          updatedAtMs: Date.now(),
        });
        await this.emitProgress(jobId);
      }

      if (controller.signal.aborted) return;
      const task = await this.store.claimNextRunnableTask(jobId, {
        leaseDurationMs: this.leaseDurationMs,
        allowMediaTasks,
      });
      // Pause can race the IndexedDB claim. Never write the stale RUNNING state back.
      if (controller.signal.aborted) {
        if (task) await this.store.requeueForMediaLoss(task.taskId);
        return;
      }

      if (!task) {
        const tasks = await this.store.getTasksForJob(jobId);
        if (controller.signal.aborted) return;
        const queued = tasks.filter((t) => t.status === "queued");
        const processing = tasks.filter((t) => t.status === "processing");
        const completed = tasks.filter((t) => t.status === "completed");
        const failed = tasks.filter((t) => t.status === "failed");

        // All tasks finished (completed or failed) -> finalize job state
        if (queued.length === 0 && processing.length === 0) {
          this.stopMediaMonitor(jobId);
          const finalState =
            completed.length === 0 && failed.length > 0
              ? "JOB_STATE_FAILED"
              : "JOB_STATE_COMPLETED";
          await this.store.putJob({
            ...job,
            state: finalState,
            currentFile: undefined,
            updatedAtMs: Date.now(),
          });
          await this.emitProgress(jobId);
          return;
        }

        // If waiting for media and only media-dependent tasks remain, stop loop & let MediaMonitor wake us
        if (!allowMediaTasks && queued.every((t) => t.requiresMedia)) {
          this.ensureMediaMonitor(job);
          return;
        }

        // Otherwise queued tasks are waiting on exponential backoff timers
        const nextReadyAt = Math.min(
          ...queued
            .filter((t) => allowMediaTasks || !t.requiresMedia)
            .map((t) => t.nextRetryAtMs),
        );
        const delayMs = Math.max(10, nextReadyAt - Date.now());
        if (Number.isFinite(delayMs) && !this.disposed) {
          const timer = setTimeout(() => {
            this.retryTimers.delete(jobId);
            void this.scheduleJobLoop(jobId);
          }, delayMs);
          this.retryTimers.set(jobId, timer);
        }
        return;
      }

      // Record current file on job
      await this.store.putJob({
        ...job,
        state: allowMediaTasks ? "JOB_STATE_RUNNING" : job.state,
        currentFile: task.fileName,
        updatedAtMs: Date.now(),
      });

      const taskStartedAt = Date.now();
      try {
        const output = await this.executor(task, {
          signal: controller.signal,
          getSourceHandle: () => this.loadHandleFn(job.sourceHandleKey),
          getCachedBlob: (kind) => this.loadCachedBlobFn(task.photoId, kind),
          getWorker: (kind) => this.pickHealthyWorker(kind),
          markWorkerUnhealthy: (workerId) => this.markWorkerUnhealthy(workerId),
        });

        // Re-check job state after async execution (user may have paused or cancelled mid-task)
        const afterJob = await this.store.getJob(jobId);
        if (!afterJob || afterJob.state === "JOB_STATE_CANCELLED") {
          return;
        }

        await this.persistResultFn(task, output);
        await this.store.completeTask(task.taskId);
        engineLog.debug("task:completed", {
          jobId,
          taskId: task.taskId,
          photoId: task.photoId,
          fileName: task.fileName,
          durationMs: Date.now() - taskStartedAt,
        });

        const result: PhotoWorkResult = {
          photoId: task.photoId,
          sessionId: task.sessionId,
          stage: task.stage,
          ok: true,
          grpcStatusCode: GrpcStatusCode.OK,
          ...(output.fingerprint ? { fingerprint: output.fingerprint } : {}),
          processedAtMs: Date.now(),
        };
        await this.emitProgress(jobId, result);
      } catch (err) {
        const latestJob = await this.store.getJob(jobId);
        if (!latestJob || latestJob.state === "JOB_STATE_CANCELLED") {
          return;
        }

        // If aborted due to pause (not cancel), requeue cleanly without burning attempts!
        if (latestJob.state === "JOB_STATE_PAUSED") {
          await this.store.requeueForMediaLoss(task.taskId);
          await this.emitProgress(jobId);
          return;
        }

        const storageClass = classifyStorageError(err);
        const errorMessage = err instanceof Error ? err.message : String(err);

        // SD card removed or permission revoked: preserve task without burning retry attempts!
        if (isMediaUnavailableClass(storageClass)) {
          engineLog.warn("media:unavailable_during_task", {
            jobId,
            taskId: task.taskId,
            photoId: task.photoId,
            storageClass,
            errorMessage,
          });
          await this.store.requeueForMediaLoss(task.taskId);
          // Re-read after awaiting IDB write so a concurrent PauseJob/CancelJob is never overwritten.
          const freshJob = await this.store.getJob(jobId);
          if (
            !freshJob ||
            freshJob.state === "JOB_STATE_PAUSED" ||
            freshJob.state === "JOB_STATE_CANCELLED"
          ) {
            return;
          }
          const mediaStatus: MediaStatus =
            storageClass === "permission_required"
              ? "MEDIA_STATUS_REAUTH_REQUIRED"
              : "MEDIA_STATUS_DISCONNECTED";
          const mediaDetail =
            storageClass === "permission_required"
              ? "SD card permission needs re-confirmation to resume."
              : "SD card removed — waiting for reinsertion to resume automatically.";

          const updatedJob: BackgroundJobRecord = {
            ...freshJob,
            state: "JOB_STATE_WAITING_FOR_MEDIA",
            mediaStatus,
            mediaDetail,
            lastError: errorMessage,
            updatedAtMs: Date.now(),
          };
          await this.store.putJob(updatedJob);
          this.ensureMediaMonitor(updatedJob);

          await this.emitProgress(jobId, {
            photoId: task.photoId,
            sessionId: task.sessionId,
            stage: task.stage,
            ok: false,
            grpcStatusCode: GrpcStatusCode.UNAVAILABLE,
            errorMessage,
            retryable: true,
            mediaUnavailable: true,
            processedAtMs: Date.now(),
          });
          // Continue loop iteration so any cache-ready tasks (`requiresMedia === false`) still drain!
          continue;
        }

        // Per-photo error isolation: retry transient/fatal runtime errors with backoff up to maxAttempts;
        // dead-letter corrupt files immediately without blocking sibling photos.
        const retryable = storageClass !== "corrupt_file";
        const { deadLettered } = await this.store.failTask(
          task.taskId,
          errorMessage,
          retryable,
          {
            baseBackoffMs: this.baseBackoffMs,
            maxBackoffMs: this.maxBackoffMs,
          },
        );
        engineLog.warn("task:failed", {
          jobId,
          taskId: task.taskId,
          photoId: task.photoId,
          storageClass,
          retryable,
          deadLettered,
          errorMessage,
        });
        const postFailJob = await this.store.getJob(jobId);
        if (postFailJob && postFailJob.state !== "JOB_STATE_CANCELLED") {
          await this.store.putJob({
            ...postFailJob,
            lastError: errorMessage,
            updatedAtMs: Date.now(),
          });
        }
        await this.emitProgress(jobId, {
          photoId: task.photoId,
          sessionId: task.sessionId,
          stage: task.stage,
          ok: false,
          grpcStatusCode: deadLettered
            ? GrpcStatusCode.DATA_LOSS
            : GrpcStatusCode.UNAVAILABLE,
          errorMessage,
          retryable: !deadLettered,
          mediaUnavailable: false,
          processedAtMs: Date.now(),
        });
      }
    }
  }

  private pickHealthyWorker(kind: WorkerKind): ConnectedWorkerEntry | null {
    let best: ConnectedWorkerEntry | null = null;
    for (const entry of this.workers.values()) {
      if (entry.kind !== kind || !entry.healthy) continue;
      if (entry.inFlight >= entry.maxConcurrency) continue;
      if (!best || entry.inFlight < best.inFlight) {
        best = entry;
      }
    }
    return best;
  }

  private markWorkerUnhealthy(workerId: string): void {
    const entry = this.workers.get(workerId);
    if (!entry) return;
    entry.healthy = false;
    entry.close();
    this.workers.delete(workerId);
  }

  registerWorkerTransport(
    workerId: string,
    kind: WorkerKind,
    transport: MessagePortGrpcTransport | import("../grpc").GrpcTransport,
    maxConcurrency = 2,
  ): number {
    const existing = this.workers.get(workerId);
    if (existing) {
      existing.close();
      this.workers.delete(workerId);
    }
    const channel = new GrpcChannel(transport, {
      senderRole: "service_worker",
      retryPolicy: { maxAttempts: 2, initialBackoffMs: 100 },
    });
    const client = new WorkerExecutionClient(channel);
    const unsubClose = transport.onClose(() => {
      this.workers.delete(workerId);
    });
    this.workers.set(workerId, {
      workerId,
      kind,
      maxConcurrency: Math.max(1, maxConcurrency),
      inFlight: 0,
      healthy: true,
      client,
      close: () => {
        unsubClose();
        channel.close("Worker unregistered");
        transport.close("Worker unregistered");
      },
    });
    return this.workers.size;
  }

  /**
   * Returns the gRPC service handler bundle for `BackgroundProcessorService`.
   */
  createGrpcHandlers(): BackgroundProcessorServiceHandlers {
    return {
      enqueueJob: async (req) => {
        if (!req.sessionId || !Array.isArray(req.items)) {
          throw new GrpcError(
            GrpcStatusCode.INVALID_ARGUMENT,
            "sessionId and items[] are required",
          );
        }
        const jobId =
          req.jobId?.trim() || `job_${req.sessionId}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;
        const sourceHandleKey = req.sourceHandleKey?.trim() || "source_dir";
        const expectedSamplePath =
          req.expectedSamplePath ?? req.items.find((i) => i.relativePath)?.relativePath;

        const { enqueuedCount, deduplicatedCount } = await this.store.enqueueJobTasks({
          jobId,
          sessionId: req.sessionId,
          sourceHandleKey,
          expectedSamplePath,
          items: req.items,
          maxAttempts: req.maxAttempts ?? 3,
          concurrency: req.concurrency ?? 2,
        });

        const status = await this.store.buildJobStatus(jobId);
        if (!status) {
          throw new GrpcError(GrpcStatusCode.INTERNAL, "Failed to persist background job");
        }
        void this.scheduleJobLoop(jobId);
        return {
          job: status,
          enqueuedCount,
          deduplicatedCount,
        };
      },

      getJobStatus: async (req) => {
        if (!req.jobId) {
          throw new GrpcError(GrpcStatusCode.INVALID_ARGUMENT, "jobId is required");
        }
        const status = await this.store.buildJobStatus(req.jobId);
        if (!status) {
          throw new GrpcError(GrpcStatusCode.NOT_FOUND, `Job ${req.jobId} not found`);
        }
        return status;
      },

      listJobs: async (req) => {
        const jobs = await this.store.listJobs({
          sessionId: req.sessionId,
          states: req.states,
        });
        const statuses: JobStatus[] = [];
        for (const job of jobs) {
          const status = await this.store.buildJobStatus(job.jobId);
          if (status) statuses.push(status);
        }
        return { jobs: statuses };
      },

      pauseJob: async (req) => {
        const job = await this.store.getJob(req.jobId);
        if (!job) {
          throw new GrpcError(GrpcStatusCode.NOT_FOUND, `Job ${req.jobId} not found`);
        }
        if (isTerminalJobState(job.state)) {
          const status = await this.store.buildJobStatus(job.jobId);
          return status!;
        }
        this.clearRetryTimer(job.jobId);
        this.stopMediaMonitor(job.jobId);
        this.jobAbortControllers.get(job.jobId)?.abort();
        await this.store.putJob({
          ...job,
          state: "JOB_STATE_PAUSED",
          currentFile: undefined,
          updatedAtMs: Date.now(),
        });
        // Interrupt active execution cleanly and durably requeue any processing tasks without burning attempts
        const requeued = await this.store.requeueProcessingTasksForJob(job.jobId);
        engineLog.info("job:paused", { jobId: job.jobId, reason: req.reason, requeuedTasks: requeued });
        await this.emitProgress(job.jobId);
        return (await this.store.buildJobStatus(job.jobId))!;
      },

      resumeJob: async (req) => {
        const job = await this.store.getJob(req.jobId);
        if (!job) {
          throw new GrpcError(GrpcStatusCode.NOT_FOUND, `Job ${req.jobId} not found`);
        }
        if (isTerminalJobState(job.state)) {
          return (await this.store.buildJobStatus(job.jobId))!;
        }
        await this.store.reclaimExpiredLeases();
        await this.store.putJob({
          ...job,
          state: "JOB_STATE_RUNNING",
          updatedAtMs: Date.now(),
        });
        engineLog.info("job:resumed", { jobId: job.jobId });
        await this.emitProgress(job.jobId);
        void this.scheduleJobLoop(job.jobId);
        return (await this.store.buildJobStatus(job.jobId))!;
      },

      cancelJob: async (req) => {
        const job = await this.store.getJob(req.jobId);
        if (!job) {
          throw new GrpcError(GrpcStatusCode.NOT_FOUND, `Job ${req.jobId} not found`);
        }
        this.clearRetryTimer(job.jobId);
        this.stopMediaMonitor(job.jobId);
        await this.store.putJob({
          ...job,
          state: "JOB_STATE_CANCELLED",
          currentFile: undefined,
          updatedAtMs: Date.now(),
        });
        this.jobAbortControllers.get(job.jobId)?.abort();
        await this.store.cancelJobTasks(job.jobId);
        engineLog.info("job:cancelled", { jobId: job.jobId, reason: req.reason });
        await this.emitProgress(job.jobId);
        return (await this.store.buildJobStatus(job.jobId))!;
      },

      notifyMediaReinserted: async (req, _ctx, attachments) => {
        const handleKey = req.sourceHandleKey?.trim() || "source_dir";
        const newHandle = attachments?.dirHandle as FileSystemDirectoryHandle | undefined;
        const candidateHandle =
          newHandle ?? (await this.loadHandleFn(handleKey).catch(() => null));
        const probe = await probeDirectoryHandle(candidateHandle, req.expectedSamplePath);
        engineLog.info("media:notifyReinserted", {
          sessionId: req.sessionId,
          handleKey,
          probeStatus: probe.status,
          detail: probe.detail,
        });

        if (probe.status !== "MEDIA_STATUS_AVAILABLE") {
          return {
            mediaStatus: probe.status,
            detail: probe.detail,
            resumedJobIds: [],
          };
        }

        const waitingJobs = await this.store.listJobs({
          sessionId: req.sessionId,
          states: ["JOB_STATE_WAITING_FOR_MEDIA"],
        });

        const resumedJobIds: string[] = [];
        let lastMismatchProbe: MediaProbeResult | null = null;
        for (const job of waitingJobs) {
          if (job.sourceHandleKey !== handleKey && req.sourceHandleKey) continue;
          // Verify each job's expected sample path if present
          if (job.expectedSamplePath && job.expectedSamplePath !== req.expectedSamplePath) {
            const jobProbe = await probeDirectoryHandle(candidateHandle, job.expectedSamplePath);
            if (jobProbe.status !== "MEDIA_STATUS_AVAILABLE") {
              engineLog.warn("media:wrong_card_or_unavailable", {
                jobId: job.jobId,
                status: jobProbe.status,
                detail: jobProbe.detail,
              });
              lastMismatchProbe = jobProbe;
              await this.updateWaitingMediaStatus(job.jobId, jobProbe);
              continue;
            }
          }
          if (newHandle) {
            await this.saveHandleFn(handleKey, newHandle);
          }
          await this.transitionJobMediaReconnected(job, probe.detail);
          resumedJobIds.push(job.jobId);
          void this.scheduleJobLoop(job.jobId);
        }

        if (waitingJobs.length === 0 && newHandle) {
          await this.saveHandleFn(handleKey, newHandle);
        }

        if (waitingJobs.length > 0 && resumedJobIds.length === 0 && lastMismatchProbe) {
          return {
            mediaStatus: lastMismatchProbe.status,
            detail: lastMismatchProbe.detail,
            resumedJobIds: [],
          };
        }

        return {
          mediaStatus: "MEDIA_STATUS_RECONNECTED",
          detail: probe.detail,
          resumedJobIds,
        };
      },

      probeMedia: async (req) => {
        const handleKey = req.sourceHandleKey?.trim() || "source_dir";
        const handle = await this.loadHandleFn(handleKey).catch(() => null);
        const result = await probeDirectoryHandle(handle, req.expectedSamplePath);
        return {
          mediaStatus: result.status,
          detail: result.detail,
          checkedAtMs: result.checkedAtMs,
        };
      },

      watchJobProgress: async (req, writer, ctx) => {
        if (req.includeInitialSnapshot !== false) {
          const jobs = req.jobId
            ? [await this.store.getJob(req.jobId)].filter(
                (j): j is BackgroundJobRecord => Boolean(j),
              )
            : await this.store.listJobs({ sessionId: req.sessionId });
          for (const job of jobs) {
            const status = await this.store.buildJobStatus(job.jobId);
            if (status && !ctx.signal.aborted) {
              writer.send({
                eventId: `evt_${this.eventSeq++}`,
                job: status,
                timestampMs: Date.now(),
              });
            }
          }
        }

        await new Promise<void>((resolve) => {
          if (ctx.signal.aborted) {
            resolve();
            return;
          }
          const sub: ProgressSubscriber = {
            jobId: req.jobId,
            sessionId: req.sessionId,
            writer,
            signal: ctx.signal,
            onEnd: () => {
              this.subscribers.delete(sub);
              resolve();
            },
          };
          this.subscribers.add(sub);
          ctx.signal.addEventListener("abort", () => sub.onEnd(), { once: true });
        });
      },

      processPhotoStream: async (input, writer, ctx) => {
        for await (const envelope of input) {
          if (ctx.signal.aborted) break;
          const item: PhotoWorkItem = envelope.payload;
          const attachedBlob = envelope.attachments?.file as Blob | undefined;
          const syntheticTask: BackgroundTaskRecord = {
            taskId: `stream::${item.photoId}::${item.stage}`,
            jobId: `stream_${item.sessionId}`,
            sessionId: item.sessionId,
            photoId: item.photoId,
            fileName: item.fileName,
            relativePath: item.relativePath,
            fileSize: item.fileSize,
            lastModified: item.lastModified,
            stage: item.stage,
            requiresMedia: item.requiresMedia ?? !attachedBlob,
            collectIdentity: Boolean(item.collectIdentity),
            thumbnailMaxDim: item.thumbnailMaxDim,
            analysisMaxDim: item.analysisMaxDim,
            status: "processing",
            attempts: 0,
            maxAttempts: 1,
            nextRetryAtMs: 0,
            leaseExpiresAtMs: null,
            updatedAtMs: Date.now(),
          };
          try {
            const output = await this.executor(syntheticTask, {
              signal: ctx.signal,
              getSourceHandle: () => this.loadHandleFn("source_dir"),
              getCachedBlob: async (kind) =>
                attachedBlob ?? this.loadCachedBlobFn(item.photoId, kind),
              getWorker: (kind) => this.pickHealthyWorker(kind),
              markWorkerUnhealthy: (workerId) => this.markWorkerUnhealthy(workerId),
            });
            await this.persistResultFn(syntheticTask, output);
            writer.send({
              photoId: item.photoId,
              sessionId: item.sessionId,
              stage: item.stage,
              ok: true,
              grpcStatusCode: GrpcStatusCode.OK,
              ...(output.fingerprint ? { fingerprint: output.fingerprint } : {}),
              processedAtMs: Date.now(),
            });
          } catch (err) {
            const cls = classifyStorageError(err);
            const mediaUnavailable = isMediaUnavailableClass(cls);
            writer.send({
              photoId: item.photoId,
              sessionId: item.sessionId,
              stage: item.stage,
              ok: false,
              grpcStatusCode: mediaUnavailable
                ? GrpcStatusCode.UNAVAILABLE
                : GrpcStatusCode.INTERNAL,
              errorMessage: err instanceof Error ? err.message : String(err),
              retryable: mediaUnavailable || cls === "transient",
              mediaUnavailable,
              processedAtMs: Date.now(),
            });
          }
        }
      },

      registerWorker: async (req, _ctx, attachments) => {
        const port = attachments?.port as MessagePort | undefined;
        if (!req.workerId || !port) {
          throw new GrpcError(
            GrpcStatusCode.INVALID_ARGUMENT,
            "workerId and transferred MessagePort are required",
          );
        }
        const transport = new MessagePortGrpcTransport(port);
        const activeWorkers = this.registerWorkerTransport(
          req.workerId,
          req.kind,
          transport,
          req.maxConcurrency ?? 2,
        );
        return {
          accepted: true,
          workerId: req.workerId,
          activeWorkers,
        };
      },

      healthCheck: async () => {
        const jobs = await this.store.listJobs();
        const activeJobs = jobs.filter(
          (j) => j.state === "JOB_STATE_QUEUED" || j.state === "JOB_STATE_RUNNING",
        ).length;
        const waitingForMediaJobs = jobs.filter(
          (j) => j.state === "JOB_STATE_WAITING_FOR_MEDIA",
        ).length;
        return {
          status:
            waitingForMediaJobs > 0
              ? "SERVING_STATUS_DEGRADED"
              : "SERVING_STATUS_SERVING",
          activeJobs,
          waitingForMediaJobs,
          connectedWorkers: this.workers.size,
          uptimeMs: Date.now() - this.startedAtMs,
          serviceVersion: SW_BUILD_VERSION,
          protocolVersion: SW_PROTOCOL_VERSION,
          detail:
            waitingForMediaJobs > 0
              ? `${waitingForMediaJobs} job(s) waiting for SD card reinsertion`
              : "Background Service Worker healthy",
        };
      },
    };
  }

  dispose(): void {
    this.disposed = true;
    for (const timer of this.retryTimers.values()) clearTimeout(timer);
    this.retryTimers.clear();
    for (const monitor of this.mediaMonitors.values()) monitor.stop();
    this.mediaMonitors.clear();
    for (const ctrl of this.jobAbortControllers.values()) ctrl.abort();
    this.jobAbortControllers.clear();
    for (const worker of this.workers.values()) worker.close();
    this.workers.clear();
    for (const sub of [...this.subscribers]) sub.onEnd();
    this.subscribers.clear();
  }
}
