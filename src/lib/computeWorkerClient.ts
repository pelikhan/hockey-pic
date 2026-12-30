import type {
  ComputeWorkerRequest,
  ComputeWorkerResponse,
  DiscoveredAsset,
  ExportOptions,
  ExportSummary,
  PhotoRecord,
  PortfolioConfig,
  RankedGameOutput,
  RosterPlayer,
  ScoringWeights,
} from "../types";
import type { WorkerLike } from "../pipeline/workerClient";
import { handleComputeWorkerRequest } from "../workers/computeWorker";

interface PendingRequest {
  resolve: (response: ComputeWorkerResponse) => void;
  reject: (err: Error) => void;
  onScanProgress?: (count: number) => void;
  onExportProgress?: (done: number, total: number, currentFile: string) => void;
}

function defaultCreateComputeWorker(): WorkerLike | null {
  if (typeof Worker === "undefined") {
    return null;
  }
  return new Worker(new URL("../workers/computeWorker.ts", import.meta.url), {
    type: "module",
  }) as unknown as WorkerLike;
}

/**
 * Main-thread client for `computeWorker.ts`. Runs scanning, burst grouping,
 * portfolio scoring/ranking, and Finder XMP export in a Dedicated Web Worker
 * with transparent fallback in workerless test environments (e.g. Node/Vitest)
 * or when non-cloneable test handles are passed.
 */
export class ComputeWorkerClient {
  private worker: WorkerLike | null = null;
  private readonly pending = new Map<string, PendingRequest>();
  private nextId = 1;
  private disposed = false;

  // Latest-wins coalescing for interactive re-ranking (e.g. dragging scoring sliders)
  private rankInFlight = false;
  private latestQueuedRank: {
    params: {
      photos: PhotoRecord[];
      weights: ScoringWeights;
      roster: RosterPlayer[];
      portfolioConfig: PortfolioConfig;
      targetTeamName: string;
    };
    waiters: Array<{
      resolve: (ranked: RankedGameOutput) => void;
      reject: (err: Error) => void;
    }>;
  } | null = null;

  constructor(
    private readonly createWorker: () => WorkerLike | null = defaultCreateComputeWorker,
  ) {}

  private ensureWorker(): WorkerLike | null {
    if (this.disposed) {
      throw new Error("ComputeWorkerClient has been terminated");
    }
    if (this.worker) {
      return this.worker;
    }
    const created = this.createWorker();
    if (!created) {
      return null;
    }
    created.onmessage = (event) => {
      const msg = event.data as ComputeWorkerResponse | undefined;
      if (!msg || !("requestId" in msg)) return;
      const entry = this.pending.get(msg.requestId);
      if (!entry) return;

      if (msg.type === "scan_progress") {
        entry.onScanProgress?.(msg.count);
        return;
      }
      if (msg.type === "export_progress") {
        entry.onExportProgress?.(msg.done, msg.total, msg.currentFile);
        return;
      }

      this.pending.delete(msg.requestId);
      if (msg.type === "compute_error") {
        entry.reject(new Error(msg.error || "Compute worker failed"));
      } else {
        entry.resolve(msg);
      }
    };
    created.onerror = (event) => {
      const err = new Error(event?.message || "Compute worker crashed");
      for (const entry of this.pending.values()) {
        entry.reject(err);
      }
      this.pending.clear();
      try {
        created.terminate();
      } catch {
        // ignore
      }
      this.worker = null;
    };
    this.worker = created;
    return created;
  }

  private async runDirect<T extends ComputeWorkerResponse>(
    request: ComputeWorkerRequest,
    callbacks?: {
      onScanProgress?: (count: number) => void;
      onExportProgress?: (done: number, total: number, currentFile: string) => void;
    },
  ): Promise<T> {
    const responses: ComputeWorkerResponse[] = [];
    await handleComputeWorkerRequest(request, (msg) => {
      if (msg.type === "scan_progress") {
        callbacks?.onScanProgress?.(msg.count);
      } else if (msg.type === "export_progress") {
        callbacks?.onExportProgress?.(msg.done, msg.total, msg.currentFile);
      } else {
        responses.push(msg);
      }
    });
    const resp = responses[responses.length - 1];
    if (!resp) {
      throw new Error("Compute request produced no response");
    }
    if (resp.type === "compute_error") {
      throw new Error(resp.error || "Compute worker failed");
    }
    return resp as T;
  }

  private async send<T extends ComputeWorkerResponse>(
    buildRequest: (requestId: string) => ComputeWorkerRequest,
    callbacks?: {
      onScanProgress?: (count: number) => void;
      onExportProgress?: (done: number, total: number, currentFile: string) => void;
    },
  ): Promise<T> {
    const requestId = `c_${this.nextId++}`;
    const request = buildRequest(requestId);
    const worker = this.ensureWorker();
    if (!worker) {
      return this.runDirect<T>(request, callbacks);
    }

    return new Promise<T>((resolve, reject) => {
      this.pending.set(requestId, {
        resolve: resolve as (response: ComputeWorkerResponse) => void,
        reject,
        onScanProgress: callbacks?.onScanProgress,
        onExportProgress: callbacks?.onExportProgress,
      });
      try {
        worker.postMessage(request);
      } catch (err) {
        this.pending.delete(requestId);
        // Handle non-cloneable test mocks gracefully without failing callers
        if (
          err instanceof Error &&
          (err.name === "DataCloneError" || /could not be cloned/i.test(err.message))
        ) {
          void this.runDirect<T>(request, callbacks).then(resolve, reject);
          return;
        }
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  async scanDirectory(
    dirHandle: FileSystemDirectoryHandle,
    onProgress?: (count: number) => void,
  ): Promise<DiscoveredAsset[]> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "scan_directory_result" }>
    >(
      (requestId) => ({
        type: "scan_directory",
        requestId,
        dirHandle,
      }),
      { onScanProgress: onProgress },
    );
    return res.assets;
  }

  async assignBursts(params: {
    photos: PhotoRecord[];
    burstGapMs: number;
    burstHashSplitDistance: number;
    maxSurvivorsPerSubBurst: number;
  }): Promise<PhotoRecord[]> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "assign_bursts_result" }>
    >((requestId) => ({
      type: "assign_bursts",
      requestId,
      ...params,
    }));
    return res.photos;
  }

  async scoreAndRank(params: {
    photos: PhotoRecord[];
    weights: ScoringWeights;
    roster: RosterPlayer[];
    portfolioConfig: PortfolioConfig;
    targetTeamName: string;
  }): Promise<RankedGameOutput> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "score_and_rank_result" }>
    >((requestId) => ({
      type: "score_and_rank",
      requestId,
      ...params,
    }));
    return res.ranked;
  }

  /**
   * Coalesced latest-wins ranking for interactive UI controls (weight sliders,
   * rapid pick/reject triage). At most one in-flight and one latest queued
   * computation exist at a time, eliminating worker queue buildup.
   */
  scoreAndRankLatest(params: {
    photos: PhotoRecord[];
    weights: ScoringWeights;
    roster: RosterPlayer[];
    portfolioConfig: PortfolioConfig;
    targetTeamName: string;
  }): Promise<RankedGameOutput> {
    if (!this.rankInFlight) {
      this.rankInFlight = true;
      return this.scoreAndRank(params).finally(() => {
        this.rankInFlight = false;
        this.flushLatestQueuedRank();
      });
    }

    return new Promise<RankedGameOutput>((resolve, reject) => {
      if (this.latestQueuedRank) {
        this.latestQueuedRank.params = params;
        this.latestQueuedRank.waiters.push({ resolve, reject });
      } else {
        this.latestQueuedRank = {
          params,
          waiters: [{ resolve, reject }],
        };
      }
    });
  }

  private flushLatestQueuedRank(): void {
    if (this.disposed || this.rankInFlight || !this.latestQueuedRank) {
      return;
    }
    const next = this.latestQueuedRank;
    this.latestQueuedRank = null;
    this.rankInFlight = true;
    void this.scoreAndRank(next.params)
      .then(
        (ranked) => {
          for (const w of next.waiters) w.resolve(ranked);
        },
        (err) => {
          const error = err instanceof Error ? err : new Error(String(err));
          for (const w of next.waiters) w.reject(error);
        },
      )
      .finally(() => {
        this.rankInFlight = false;
        this.flushLatestQueuedRank();
      });
  }

  async exportFinder(params: {
    targetDirHandle: FileSystemDirectoryHandle;
    sourceDirHandle?: FileSystemDirectoryHandle | null;
    photos: PhotoRecord[];
    assets: DiscoveredAsset[];
    options: ExportOptions;
    onProgress?: (done: number, total: number, currentFile: string) => void;
  }): Promise<ExportSummary> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "export_finder_result" }>
    >(
      (requestId) => ({
        type: "export_finder",
        requestId,
        targetDirHandle: params.targetDirHandle,
        sourceDirHandle: params.sourceDirHandle ?? null,
        photos: params.photos,
        assets: params.assets,
        options: params.options,
      }),
      { onExportProgress: params.onProgress },
    );
    return res.summary;
  }

  terminate(): void {
    this.disposed = true;
    const err = new Error("ComputeWorkerClient terminated");
    for (const entry of this.pending.values()) {
      entry.reject(err);
    }
    this.pending.clear();
    if (this.latestQueuedRank) {
      for (const w of this.latestQueuedRank.waiters) {
        w.reject(err);
      }
      this.latestQueuedRank = null;
    }
    if (this.worker) {
      try {
        this.worker.terminate();
      } catch {
        // ignore
      }
      this.worker = null;
    }
  }
}

let sharedComputeWorkerClient: ComputeWorkerClient | null = null;

export function getSharedComputeWorkerClient(): ComputeWorkerClient {
  if (!sharedComputeWorkerClient) {
    sharedComputeWorkerClient = new ComputeWorkerClient();
  }
  return sharedComputeWorkerClient;
}
