import { deleteDB, openDB, type DBSchema, type IDBPDatabase } from "idb";
import type {
  JobState,
  JobStatus,
  MediaStatus,
  PhotoWorkItem,
  ProcessingStage,
} from "../grpc/protocol";
import { buildRepoIndexedDbName } from "../pipeline/storageNamespace";

export const BG_JOBS_DB_NAME = buildRepoIndexedDbName("bg-jobs-v1");
const BG_JOBS_DB_VERSION = 1;

export type BackgroundTaskStatus =
  | "queued"
  | "processing"
  | "completed"
  | "failed"
  | "cancelled";

export interface BackgroundJobRecord {
  jobId: string;
  sessionId: string;
  sourceHandleKey: string;
  expectedSamplePath?: string;
  state: JobState;
  mediaStatus: MediaStatus;
  mediaDetail?: string;
  maxAttempts: number;
  concurrency: number;
  currentFile?: string;
  lastError?: string;
  createdAtMs: number;
  updatedAtMs: number;
}

export interface BackgroundTaskRecord {
  /** Composite key `${jobId}::${photoId}::${stage}` for idempotent deduplication. */
  taskId: string;
  jobId: string;
  sessionId: string;
  photoId: string;
  fileName: string;
  relativePath: string;
  fileSize: number;
  lastModified: number;
  stage: ProcessingStage;
  requiresMedia: boolean;
  collectIdentity: boolean;
  thumbnailMaxDim?: number;
  analysisMaxDim?: number;
  status: BackgroundTaskStatus;
  attempts: number;
  maxAttempts: number;
  nextRetryAtMs: number;
  leaseExpiresAtMs: number | null;
  lastError?: string;
  updatedAtMs: number;
}

interface BackgroundJobsDbSchema extends DBSchema {
  jobs: {
    key: string;
    value: BackgroundJobRecord;
    indexes: {
      "by-session": string;
      "by-state": JobState;
    };
  };
  tasks: {
    key: string;
    value: BackgroundTaskRecord;
    indexes: {
      "by-job": string;
      "by-status": BackgroundTaskStatus;
    };
  };
}

let dbPromise: Promise<IDBPDatabase<BackgroundJobsDbSchema>> | null = null;
let bgDbDeleted = false;

function hasIndexedDb(): boolean {
  return typeof indexedDB !== "undefined" && indexedDB !== null;
}

function getBgDb(): Promise<IDBPDatabase<BackgroundJobsDbSchema>> {
  if (bgDbDeleted) {
    return Promise.reject(new Error("Background jobs database was cleared."));
  }
  if (!dbPromise) {
    dbPromise = openDB<BackgroundJobsDbSchema>(BG_JOBS_DB_NAME, BG_JOBS_DB_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains("jobs")) {
          const jobs = db.createObjectStore("jobs", { keyPath: "jobId" });
          jobs.createIndex("by-session", "sessionId");
          jobs.createIndex("by-state", "state");
        }
        if (!db.objectStoreNames.contains("tasks")) {
          const tasks = db.createObjectStore("tasks", { keyPath: "taskId" });
          tasks.createIndex("by-job", "jobId");
          tasks.createIndex("by-status", "status");
        }
      },
      blocking(_current, next, event) {
        if (next === null) bgDbDeleted = true;
        (event.target as IDBDatabase).close();
        dbPromise = null;
      },
      terminated() {
        dbPromise = null;
      },
    });
  }
  return dbPromise;
}

export async function closeBackgroundJobsDatabase(): Promise<void> {
  if (dbPromise) {
    try {
      const db = await dbPromise;
      db.close();
    } catch {
      // ignore
    }
    dbPromise = null;
  }
}

export async function deleteBackgroundJobsDatabase(blocked: () => void): Promise<void> {
  bgDbDeleted = true;
  await closeBackgroundJobsDatabase();
  if (hasIndexedDb()) {
    await deleteDB(BG_JOBS_DB_NAME, { blocked });
  }
}

export function makeTaskId(
  jobId: string,
  photoId: string,
  stage: ProcessingStage,
): string {
  return `${jobId}::${photoId}::${stage}`;
}

export function isTerminalJobState(state: JobState): boolean {
  return (
    state === "JOB_STATE_COMPLETED" ||
    state === "JOB_STATE_FAILED" ||
    state === "JOB_STATE_CANCELLED"
  );
}

/**
 * Durable job & task state store backed by IndexedDB in browsers/Service Workers
 * and an isolated in-memory map in Node/Vitest (or when `useMemoryOnly` is set).
 *
 * State transitions directly mirror `specs/tla/BackgroundJobStateMachine.tla`.
 */
export class BackgroundJobStore {
  private readonly memJobs = new Map<string, BackgroundJobRecord>();
  private readonly memTasks = new Map<string, BackgroundTaskRecord>();
  private readonly useIdb: boolean;

  constructor(options?: { useMemoryOnly?: boolean }) {
    this.useIdb = !options?.useMemoryOnly && hasIndexedDb();
  }

  async putJob(job: BackgroundJobRecord): Promise<void> {
    if (!this.useIdb) {
      this.memJobs.set(job.jobId, { ...job });
      return;
    }
    const db = await getBgDb();
    await db.put("jobs", job);
  }

  async getJob(jobId: string): Promise<BackgroundJobRecord | null> {
    if (!this.useIdb) {
      const j = this.memJobs.get(jobId);
      return j ? { ...j } : null;
    }
    const db = await getBgDb();
    return (await db.get("jobs", jobId)) ?? null;
  }

  async listJobs(filter?: {
    sessionId?: string;
    states?: JobState[];
  }): Promise<BackgroundJobRecord[]> {
    let jobs: BackgroundJobRecord[];
    if (!this.useIdb) {
      jobs = [...this.memJobs.values()].map((j) => ({ ...j }));
    } else {
      const db = await getBgDb();
      jobs = filter?.sessionId
        ? await db.getAllFromIndex("jobs", "by-session", filter.sessionId)
        : await db.getAll("jobs");
    }
    if (filter?.sessionId) {
      jobs = jobs.filter((j) => j.sessionId === filter.sessionId);
    }
    if (filter?.states && filter.states.length > 0) {
      const allowed = new Set(filter.states);
      jobs = jobs.filter((j) => allowed.has(j.state));
    }
    return jobs.sort((a, b) => b.updatedAtMs - a.updatedAtMs);
  }

  async getTasksForJob(jobId: string): Promise<BackgroundTaskRecord[]> {
    if (!this.useIdb) {
      return [...this.memTasks.values()]
        .filter((t) => t.jobId === jobId)
        .map((t) => ({ ...t }));
    }
    const db = await getBgDb();
    return db.getAllFromIndex("tasks", "by-job", jobId);
  }

  async putTask(task: BackgroundTaskRecord): Promise<void> {
    if (!this.useIdb) {
      this.memTasks.set(task.taskId, { ...task });
      return;
    }
    const db = await getBgDb();
    await db.put("tasks", task);
  }

  async enqueueJobTasks(params: {
    jobId: string;
    sessionId: string;
    sourceHandleKey: string;
    expectedSamplePath?: string;
    items: PhotoWorkItem[];
    maxAttempts: number;
    concurrency: number;
    nowMs?: number;
  }): Promise<{ job: BackgroundJobRecord; enqueuedCount: number; deduplicatedCount: number }> {
    const now = params.nowMs ?? Date.now();
    const existingJob = await this.getJob(params.jobId);
    const job: BackgroundJobRecord = existingJob
      ? {
          ...existingJob,
          sourceHandleKey: params.sourceHandleKey || existingJob.sourceHandleKey,
          expectedSamplePath: params.expectedSamplePath ?? existingJob.expectedSamplePath,
          state: isTerminalJobState(existingJob.state) ? "JOB_STATE_QUEUED" : existingJob.state,
          updatedAtMs: now,
        }
      : {
          jobId: params.jobId,
          sessionId: params.sessionId,
          sourceHandleKey: params.sourceHandleKey,
          expectedSamplePath: params.expectedSamplePath,
          state: "JOB_STATE_QUEUED",
          mediaStatus: "MEDIA_STATUS_AVAILABLE",
          maxAttempts: Math.max(1, params.maxAttempts),
          concurrency: Math.max(1, Math.min(params.concurrency, 4)),
          createdAtMs: now,
          updatedAtMs: now,
        };

    const existingTasks = await this.getTasksForJob(params.jobId);
    const existingById = new Map(existingTasks.map((t) => [t.taskId, t]));

    let enqueuedCount = 0;
    let deduplicatedCount = 0;
    const toInsert: BackgroundTaskRecord[] = [];

    for (const item of params.items) {
      const taskId = makeTaskId(params.jobId, item.photoId, item.stage);
      if (existingById.has(taskId)) {
        deduplicatedCount += 1;
        continue;
      }
      const task: BackgroundTaskRecord = {
        taskId,
        jobId: params.jobId,
        sessionId: params.sessionId,
        photoId: item.photoId,
        fileName: item.fileName,
        relativePath: item.relativePath,
        fileSize: item.fileSize,
        lastModified: item.lastModified,
        stage: item.stage,
        requiresMedia: item.requiresMedia ?? true,
        collectIdentity: Boolean(item.collectIdentity),
        thumbnailMaxDim: item.thumbnailMaxDim,
        analysisMaxDim: item.analysisMaxDim,
        status: "queued",
        attempts: 0,
        maxAttempts: Math.max(1, params.maxAttempts),
        nextRetryAtMs: 0,
        leaseExpiresAtMs: null,
        updatedAtMs: now,
      };
      existingById.set(taskId, task);
      toInsert.push(task);
      enqueuedCount += 1;
    }

    if (!this.useIdb) {
      this.memJobs.set(job.jobId, { ...job });
      for (const task of toInsert) {
        this.memTasks.set(task.taskId, { ...task });
      }
    } else {
      const db = await getBgDb();
      const tx = db.transaction(["jobs", "tasks"], "readwrite");
      await tx.objectStore("jobs").put(job);
      for (const task of toInsert) {
        await tx.objectStore("tasks").put(task);
      }
      await tx.done;
    }

    return { job, enqueuedCount, deduplicatedCount };
  }

  /**
   * Reclaims tasks whose SW lease expired after a crash or browser eviction,
   * returning them cleanly to `queued` without burning an extra retry attempt.
   */
  async reclaimExpiredLeases(nowMs = Date.now()): Promise<number> {
    let tasks: BackgroundTaskRecord[];
    if (!this.useIdb) {
      tasks = [...this.memTasks.values()];
    } else {
      const db = await getBgDb();
      tasks = await db.getAllFromIndex("tasks", "by-status", "processing");
    }

    let reclaimed = 0;
    for (const task of tasks) {
      if (
        task.status === "processing" &&
        task.leaseExpiresAtMs !== null &&
        task.leaseExpiresAtMs <= nowMs
      ) {
        await this.putTask({
          ...task,
          status: "queued",
          leaseExpiresAtMs: null,
          updatedAtMs: nowMs,
        });
        reclaimed += 1;
      }
    }
    return reclaimed;
  }

  /**
   * Claims the next runnable queued task for a job.
   * When `allowMediaTasks` is false (SD card disconnected), only cache-ready
   * tasks (`requiresMedia === false`) are claimed so cached work still progresses.
   */
  async claimNextRunnableTask(
    jobId: string,
    options: {
      leaseDurationMs: number;
      allowMediaTasks: boolean;
      nowMs?: number;
    },
  ): Promise<BackgroundTaskRecord | null> {
    const now = options.nowMs ?? Date.now();
    const tasks = await this.getTasksForJob(jobId);
    const candidate = tasks.find(
      (t) =>
        t.status === "queued" &&
        t.nextRetryAtMs <= now &&
        (options.allowMediaTasks || !t.requiresMedia),
    );
    if (!candidate) return null;

    const claimed: BackgroundTaskRecord = {
      ...candidate,
      status: "processing",
      leaseExpiresAtMs: now + options.leaseDurationMs,
      updatedAtMs: now,
    };
    await this.putTask(claimed);
    return claimed;
  }

  async completeTask(taskId: string, nowMs = Date.now()): Promise<void> {
    const task = await this.getTask(taskId);
    if (!task || task.status === "cancelled") return;
    await this.putTask({
      ...task,
      status: "completed",
      leaseExpiresAtMs: null,
      lastError: undefined,
      updatedAtMs: nowMs,
    });
  }

  /**
   * Requeues a task without incrementing its retry attempt counter when the
   * SD card is removed or permission needs re-confirmation.
   */
  async requeueForMediaLoss(taskId: string, nowMs = Date.now()): Promise<void> {
    const task = await this.getTask(taskId);
    if (!task || task.status !== "processing") return;
    await this.putTask({
      ...task,
      status: "queued",
      leaseExpiresAtMs: null,
      nextRetryAtMs: 0,
      updatedAtMs: nowMs,
    });
  }

  /**
   * Immediately returns all in-flight `"processing"` tasks for a job back to `"queued"`
   * without incrementing `attempts`. Used by `pauseJob` so a Service Worker restart
   * right after pausing never leaves tasks stuck behind a 45-second lease timeout.
   */
  async requeueProcessingTasksForJob(jobId: string, nowMs = Date.now()): Promise<number> {
    const tasks = await this.getTasksForJob(jobId);
    let count = 0;
    for (const task of tasks) {
      if (task.status === "processing") {
        await this.putTask({
          ...task,
          status: "queued",
          leaseExpiresAtMs: null,
          nextRetryAtMs: 0,
          updatedAtMs: nowMs,
        });
        count += 1;
      }
    }
    return count;
  }

  /**
   * Records a processing failure. Retryable errors below `maxAttempts` are
   * requeued with exponential backoff; non-retryable or exhausted tasks move
   * to `failed` (dead-letter) without blocking other photos.
   */
  async failTask(
    taskId: string,
    errorMessage: string,
    retryable: boolean,
    options?: { baseBackoffMs?: number; maxBackoffMs?: number; nowMs?: number },
  ): Promise<{ deadLettered: boolean; nextRetryAtMs: number }> {
    const now = options?.nowMs ?? Date.now();
    const task = await this.getTask(taskId);
    if (!task || task.status === "cancelled" || task.status === "completed") {
      return { deadLettered: false, nextRetryAtMs: 0 };
    }
    const attempts = task.attempts + 1;
    const baseBackoffMs = options?.baseBackoffMs ?? 500;
    const maxBackoffMs = options?.maxBackoffMs ?? 30_000;

    if (retryable && attempts < task.maxAttempts) {
      const delayMs = Math.min(maxBackoffMs, baseBackoffMs * Math.pow(2, attempts - 1));
      const nextRetryAtMs = now + delayMs;
      await this.putTask({
        ...task,
        status: "queued",
        attempts,
        leaseExpiresAtMs: null,
        nextRetryAtMs,
        lastError: errorMessage,
        updatedAtMs: now,
      });
      return { deadLettered: false, nextRetryAtMs };
    }

    await this.putTask({
      ...task,
      status: "failed",
      attempts,
      leaseExpiresAtMs: null,
      lastError: errorMessage,
      updatedAtMs: now,
    });
    return { deadLettered: true, nextRetryAtMs: 0 };
  }

  async cancelJobTasks(jobId: string, nowMs = Date.now()): Promise<void> {
    const tasks = await this.getTasksForJob(jobId);
    for (const task of tasks) {
      if (task.status === "queued" || task.status === "processing") {
        await this.putTask({
          ...task,
          status: "cancelled",
          leaseExpiresAtMs: null,
          updatedAtMs: nowMs,
        });
      }
    }
  }

  async getTask(taskId: string): Promise<BackgroundTaskRecord | null> {
    if (!this.useIdb) {
      const t = this.memTasks.get(taskId);
      return t ? { ...t } : null;
    }
    const db = await getBgDb();
    return (await db.get("tasks", taskId)) ?? null;
  }

  /**
   * Computes a consistent JobStatus snapshot obeying count conservation:
   * completed + failed + queued + processing + cancelled == total.
   */
  async buildJobStatus(jobId: string): Promise<JobStatus | null> {
    const job = await this.getJob(jobId);
    if (!job) return null;
    const tasks = await this.getTasksForJob(jobId);
    let completedTasks = 0;
    let failedTasks = 0;
    let queuedTasks = 0;
    let processingTasks = 0;
    for (const t of tasks) {
      switch (t.status) {
        case "completed":
          completedTasks += 1;
          break;
        case "failed":
          failedTasks += 1;
          break;
        case "queued":
          queuedTasks += 1;
          break;
        case "processing":
          processingTasks += 1;
          break;
        case "cancelled":
          break;
      }
    }
    return {
      jobId: job.jobId,
      sessionId: job.sessionId,
      state: job.state,
      mediaStatus: job.mediaStatus,
      totalTasks: tasks.length,
      completedTasks,
      failedTasks,
      queuedTasks,
      processingTasks,
      ...(job.currentFile ? { currentFile: job.currentFile } : {}),
      ...(job.lastError ? { lastError: job.lastError } : {}),
      ...(job.mediaDetail ? { mediaDetail: job.mediaDetail } : {}),
      createdAtMs: job.createdAtMs,
      updatedAtMs: job.updatedAtMs,
    };
  }
}
