import { describe, expect, it } from "vitest";
import { BackgroundJobStore } from "../src/background/jobStore";
import type { JobState } from "../src/grpc";
import tlcFixture from "./fixtures/tlcGeneratedTraces.json";

interface TlcStateSnapshot {
  jobState: string;
  taskState: Record<string, string>;
  attempts: Record<string, number>;
  mediaAvailable: boolean;
  swAlive: boolean;
}

interface TlcStep {
  step: number;
  action: string;
  taskId?: string;
  expected: TlcStateSnapshot;
}

interface TlcTrace {
  id: string;
  description: string;
  constants: {
    tasks: string[];
    mediaTasks: string[];
    maxAttempts: number;
  };
  initialState: TlcStateSnapshot;
  steps: TlcStep[];
}

const TLA_TO_GRPC_STATE: Record<string, JobState> = {
  QUEUED: "JOB_STATE_QUEUED",
  RUNNING: "JOB_STATE_RUNNING",
  PAUSED: "JOB_STATE_PAUSED",
  WAITING_FOR_MEDIA: "JOB_STATE_WAITING_FOR_MEDIA",
  COMPLETED: "JOB_STATE_COMPLETED",
  FAILED: "JOB_STATE_FAILED",
  CANCELLED: "JOB_STATE_CANCELLED",
};

describe("TLC-generated formal model-based test traces", () => {
  const traces = tlcFixture.traces as TlcTrace[];

  it("loads non-empty traces synthesized by TLC", () => {
    expect(tlcFixture.generatedBy).toBe("TLC");
    expect(traces.length).toBeGreaterThanOrEqual(6);
  });

  for (const trace of traces) {
    it(`replays TLC trace "${trace.id}": ${trace.description}`, async () => {
      const store = new BackgroundJobStore();
      const jobId = `tlc_${trace.id}`;
      const sessionId = `sess_${trace.id}`;
      const mediaSet = new Set(trace.constants.mediaTasks);
      const baseNow = 1_700_000_000_000;
      let clockMs = baseNow;
      let mediaAvailable = trace.initialState.mediaAvailable;
      let swAlive = trace.initialState.swAlive;

      const fullTaskId = (t: string) =>
        `${jobId}::${t}::PROCESSING_STAGE_CAPTURE_METRICS`;

      await store.enqueueJobTasks({
        jobId,
        sessionId,
        sourceHandleKey: "source_dir",
        maxAttempts: trace.constants.maxAttempts,
        concurrency: trace.constants.tasks.length,
        nowMs: clockMs,
        items: trace.constants.tasks.map((t) => ({
          photoId: t,
          sessionId,
          fileName: `${t}.JPG`,
          relativePath: `${t}.JPG`,
          fileSize: 4096,
          lastModified: baseNow,
          stage: "PROCESSING_STAGE_CAPTURE_METRICS",
          requiresMedia: mediaSet.has(t),
        })),
      });

      for (const step of trace.steps) {
        clockMs += 100;
        const job = await store.getJob(jobId);
        expect(job).not.toBeNull();
        if (!job) throw new Error(`Missing job ${jobId}`);

        switch (step.action) {
          case "StartJob": {
            await store.putJob({
              ...job,
              state: "JOB_STATE_RUNNING",
              updatedAtMs: clockMs,
            });
            break;
          }
          case "ClaimTask": {
            const task = await store.getTask(fullTaskId(step.taskId!));
            expect(task).not.toBeNull();
            expect(task!.status).toBe("queued");
            await store.putTask({
              ...task!,
              status: "processing",
              leaseExpiresAtMs: clockMs + 60_000,
              updatedAtMs: clockMs,
            });
            break;
          }
          case "CompleteTask": {
            await store.completeTask(fullTaskId(step.taskId!), clockMs);
            break;
          }
          case "FailTaskTransient": {
            await store.failTask(fullTaskId(step.taskId!), "Transient error", true, {
              nowMs: clockMs,
              baseBackoffMs: 0,
              maxBackoffMs: 0,
            });
            break;
          }
          case "FailTaskFatal": {
            await store.failTask(fullTaskId(step.taskId!), "Corrupt file", false, {
              nowMs: clockMs,
              baseBackoffMs: 0,
              maxBackoffMs: 0,
            });
            break;
          }
          case "DetectMediaLossDuringTask": {
            await store.requeueForMediaLoss(fullTaskId(step.taskId!), clockMs);
            await store.putJob({
              ...job,
              state: "JOB_STATE_WAITING_FOR_MEDIA",
              mediaStatus: "MEDIA_STATUS_DISCONNECTED",
              updatedAtMs: clockMs,
            });
            break;
          }
          case "RemoveMedia": {
            mediaAvailable = false;
            break;
          }
          case "ReinsertMedia": {
            mediaAvailable = true;
            break;
          }
          case "ReconnectMedia": {
            await store.putJob({
              ...job,
              state: "JOB_STATE_RUNNING",
              mediaStatus: "MEDIA_STATUS_RECONNECTED",
              updatedAtMs: clockMs,
            });
            break;
          }
          case "PauseJob": {
            await store.requeueProcessingTasksForJob(jobId, clockMs);
            await store.putJob({
              ...job,
              state: "JOB_STATE_PAUSED",
              updatedAtMs: clockMs,
            });
            break;
          }
          case "ResumeJob": {
            await store.putJob({
              ...job,
              state: "JOB_STATE_RUNNING",
              updatedAtMs: clockMs,
            });
            break;
          }
          case "CancelJob": {
            await store.cancelJobTasks(jobId, clockMs);
            await store.putJob({
              ...job,
              state: "JOB_STATE_CANCELLED",
              updatedAtMs: clockMs,
            });
            break;
          }
          case "ServiceWorkerCrash": {
            swAlive = false;
            break;
          }
          case "RecoverAfterRestart": {
            swAlive = true;
            // Advance clock beyond lease expiration to simulate SW restart lease reclamation
            clockMs += 120_000;
            await store.reclaimExpiredLeases(clockMs);
            const afterCrashJob = (await store.getJob(jobId))!;
            if (
              afterCrashJob.state === "JOB_STATE_WAITING_FOR_MEDIA" &&
              mediaAvailable
            ) {
              await store.putJob({
                ...afterCrashJob,
                state: "JOB_STATE_RUNNING",
                mediaStatus: "MEDIA_STATUS_RECONNECTED",
                updatedAtMs: clockMs,
              });
            }
            break;
          }
          case "FinalizeJob": {
            const tasks = await store.getTasksForJob(jobId);
            const completedCount = tasks.filter((t) => t.status === "completed").length;
            const failedCount = tasks.filter((t) => t.status === "failed").length;
            await store.putJob({
              ...job,
              state:
                completedCount === 0 && failedCount > 0
                  ? "JOB_STATE_FAILED"
                  : "JOB_STATE_COMPLETED",
              updatedAtMs: clockMs,
            });
            break;
          }
          default:
            throw new Error(`Unhandled TLC action: ${step.action}`);
        }

        // Assert exact equivalence between real store and TLC expected state at every step
        const status = await store.buildJobStatus(jobId);
        expect(status).not.toBeNull();
        expect(status!.state).toBe(TLA_TO_GRPC_STATE[step.expected.jobState]);
        expect(mediaAvailable).toBe(step.expected.mediaAvailable);
        expect(swAlive).toBe(step.expected.swAlive);

        const actualTasks = await store.getTasksForJob(jobId);
        expect(actualTasks.length).toBe(trace.constants.tasks.length);

        for (const t of trace.constants.tasks) {
          const rec = actualTasks.find((r) => r.photoId === t);
          expect(rec).toBeDefined();
          expect(rec!.status).toBe(step.expected.taskState[t]);
          expect(rec!.attempts).toBe(step.expected.attempts[t]);
          // TLA+ AttemptBoundInvariant
          expect(rec!.attempts).toBeLessThanOrEqual(trace.constants.maxAttempts);
        }

        // Verify TLA+ safety invariants on real store state
        const queued = actualTasks.filter((r) => r.status === "queued").length;
        const processing = actualTasks.filter((r) => r.status === "processing").length;
        const completed = actualTasks.filter((r) => r.status === "completed").length;
        const failed = actualTasks.filter((r) => r.status === "failed").length;
        const cancelled = actualTasks.filter((r) => r.status === "cancelled").length;

        // CountConservation
        expect(queued + processing + completed + failed + cancelled).toBe(
          trace.constants.tasks.length,
        );
        // CancelledJobHasNoActiveTasks
        if (status!.state === "JOB_STATE_CANCELLED") {
          expect(queued).toBe(0);
          expect(processing).toBe(0);
        }
        // PausedJobHasNoProcessingTasks
        if (swAlive && status!.state === "JOB_STATE_PAUSED") {
          expect(processing).toBe(0);
        }
        // TerminalCompletionExactness
        if (status!.state === "JOB_STATE_COMPLETED") {
          expect(queued).toBe(0);
          expect(processing).toBe(0);
          expect(cancelled).toBe(0);
        }
      }
    });
  }
});
