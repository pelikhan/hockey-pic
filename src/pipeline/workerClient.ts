import type {
  BoundingBoxNormalized,
  GameJersey,
  InferenceWorkerRequest,
  InferenceWorkerResponse,
  Layer2PoseAnalysis,
  Layer3SemanticAnalysis,
  MetricsWorkerAnalyzeSuccess,
  MetricsWorkerRequest,
  MetricsWorkerResponse,
  PipelineConfig,
  RosterPlayer,
  WebGpuCapabilityReport,
} from "../types";

export interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
  onmessage: ((event: { data: unknown }) => void) | null;
  onerror: ((event: { message?: string }) => void) | null;
}

interface PendingTask<T> {
  resolve: (value: T) => void;
  reject: (reason: Error) => void;
  timer: ReturnType<typeof setTimeout>;
}

/**
 * Bounded Web Worker pool for Layer 1 container slicing, oriented preview decoding,
 * and subject-aware sharpness/motion metrics. Limits concurrent microSD reads so
 * removable flash storage stays sequential and responsive.
 */
export class MetricsWorkerPool {
  private readonly workers: WorkerLike[] = [];
  private readonly idleWorkers: WorkerLike[] = [];
  private readonly queue: Array<{
    request: MetricsWorkerRequest;
    resolve: (res: MetricsWorkerAnalyzeSuccess) => void;
    reject: (err: Error) => void;
  }> = [];
  private readonly inflight = new Map<
    string,
    PendingTask<MetricsWorkerAnalyzeSuccess> & { worker: WorkerLike }
  >();
  private nextId = 1;
  private disposed = false;

  constructor(
    private readonly createWorker: () => WorkerLike,
    poolSize?: number,
    private readonly timeoutMs = 45_000,
  ) {
    const hw =
      typeof navigator !== "undefined" && navigator.hardwareConcurrency
        ? navigator.hardwareConcurrency
        : 4;
    const count = Math.max(1, Math.min(poolSize ?? Math.max(2, Math.min(4, hw - 2)), 8));
    for (let i = 0; i < count; i += 1) {
      const worker = this.spawnWorker();
      this.workers.push(worker);
      this.idleWorkers.push(worker);
    }
  }

  private spawnWorker(): WorkerLike {
    const worker = this.createWorker();
    worker.onmessage = (event) => {
      const msg = event.data as MetricsWorkerResponse | undefined;
      if (!msg || msg.type !== "analyze_result") return;
      const entry = this.inflight.get(msg.requestId);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.inflight.delete(msg.requestId);
      if (!this.disposed) {
        this.idleWorkers.push(entry.worker);
        this.pump();
      }
      if (msg.ok) {
        entry.resolve(msg);
      } else {
        entry.reject(new Error(msg.error || "Metrics worker failed"));
      }
    };
    worker.onerror = (event) => {
      const errMessage = event?.message || "Metrics worker crashed";
      for (const [reqId, entry] of this.inflight.entries()) {
        if (entry.worker === worker) {
          clearTimeout(entry.timer);
          this.inflight.delete(reqId);
          entry.reject(new Error(errMessage));
        }
      }
      if (!this.disposed) {
        const idx = this.workers.indexOf(worker);
        try {
          worker.terminate();
        } catch {
          // ignore
        }
        const replacement = this.spawnWorker();
        if (idx >= 0) {
          this.workers[idx] = replacement;
        } else {
          this.workers.push(replacement);
        }
        this.idleWorkers.push(replacement);
        this.pump();
      }
    };
    return worker;
  }

  analyzeFile(params: {
    file: Blob;
    fileName: string;
    relativePath: string;
    lastModified: number;
    minSharpnessGate: number;
    thumbnailMaxDim?: number;
    analysisMaxDim?: number;
  }): Promise<MetricsWorkerAnalyzeSuccess> {
    if (this.disposed) {
      return Promise.reject(new Error("MetricsWorkerPool has been terminated"));
    }
    const requestId = `m_${this.nextId++}`;
    const request: MetricsWorkerRequest = {
      type: "analyze_file",
      requestId,
      ...params,
    };
    return new Promise<MetricsWorkerAnalyzeSuccess>((resolve, reject) => {
      this.queue.push({ request, resolve, reject });
      this.pump();
    });
  }

  private pump(): void {
    while (!this.disposed && this.idleWorkers.length > 0 && this.queue.length > 0) {
      const worker = this.idleWorkers.pop()!;
      const job = this.queue.shift()!;
      const timer = setTimeout(() => {
        this.inflight.delete(job.request.requestId);
        if (!this.disposed) {
          this.idleWorkers.push(worker);
          this.pump();
        }
        job.reject(
          new Error(`Metrics worker timed out on ${job.request.fileName}`),
        );
      }, this.timeoutMs);

      this.inflight.set(job.request.requestId, {
        resolve: job.resolve,
        reject: job.reject,
        timer,
        worker,
      });
      worker.postMessage(job.request);
    }
  }

  terminate(): void {
    this.disposed = true;
    for (const entry of this.inflight.values()) {
      clearTimeout(entry.timer);
      entry.reject(new Error("MetricsWorkerPool terminated"));
    }
    this.inflight.clear();
    while (this.queue.length > 0) {
      const job = this.queue.shift()!;
      job.reject(new Error("MetricsWorkerPool terminated"));
    }
    for (const worker of this.workers) {
      try {
        worker.terminate();
      } catch {
        // ignore
      }
    }
    this.workers.length = 0;
    this.idleWorkers.length = 0;
  }
}

/**
 * Dedicated single-worker WebGPU inference client for Layer 2 (YOLOv8n-pose)
 * and Layer 3 (SigLIP-2 + Qwen3-VL-2B in-browser WebGPU VLM), ensuring serialized
 * GPU command queue access within the M5 24 GB unified memory budget.
 */
export class InferenceWorkerClient {
  private worker: WorkerLike | null = null;
  private readonly pending = new Map<string, PendingTask<InferenceWorkerResponse>>();
  private nextId = 1;
  private disposed = false;

  constructor(
    private readonly createWorker: () => WorkerLike,
    private readonly onModelProgress?: (
      modelId: string,
      percent: number,
      statusText: string,
    ) => void,
    private readonly timeoutMs = 240_000,
  ) {}

  private ensureWorker(): WorkerLike {
    if (this.disposed) {
      throw new Error("InferenceWorkerClient has been terminated");
    }
    if (this.worker) {
      return this.worker;
    }
    const worker = this.createWorker();
    worker.onmessage = (event) => {
      const msg = event.data as InferenceWorkerResponse | undefined;
      if (!msg) return;
      if (msg.type === "model_progress") {
        this.onModelProgress?.(msg.modelId, msg.percent, msg.statusText);
        return;
      }
      const entry = this.pending.get(msg.requestId);
      if (!entry) return;
      clearTimeout(entry.timer);
      this.pending.delete(msg.requestId);
      if (!msg.ok) {
        entry.reject(new Error(msg.error || "Inference worker error"));
      } else {
        entry.resolve(msg);
      }
    };
    worker.onerror = (event) => {
      const err = new Error(event?.message || "Inference worker crashed");
      for (const entry of this.pending.values()) {
        clearTimeout(entry.timer);
        entry.reject(err);
      }
      this.pending.clear();
      try {
        worker.terminate();
      } catch {
        // ignore
      }
      this.worker = null;
    };
    this.worker = worker;
    return worker;
  }

  private send<T extends InferenceWorkerResponse>(
    buildRequest: (requestId: string) => InferenceWorkerRequest,
  ): Promise<T> {
    const worker = this.ensureWorker();
    const requestId = `i_${this.nextId++}`;
    const request = buildRequest(requestId);
    return new Promise<T>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pending.delete(requestId);
        reject(new Error(`Inference request ${request.type} timed out`));
      }, this.timeoutMs);
      this.pending.set(requestId, {
        resolve: resolve as (val: InferenceWorkerResponse) => void,
        reject,
        timer,
      });
      worker.postMessage(request);
    });
  }

  async checkCapabilities(): Promise<WebGpuCapabilityReport> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "capabilities_result" }>
    >((requestId) => ({
      type: "check_capabilities",
      requestId,
    }));
    return res.capabilities;
  }

  async runLayer2Pose(
    photoId: string,
    imageBlob: Blob,
    poseModelId: string,
  ): Promise<Layer2PoseAnalysis> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer2_pose_result" }>
    >((requestId) => ({
      type: "run_layer2_pose",
      requestId,
      photoId,
      imageBlob,
      poseModelId,
    }));
    return res.analysis;
  }

  async runLayer3Siglip(
    photoId: string,
    imageBlob: Blob,
    siglipModelId: string,
  ): Promise<{
    siglipActionScore: number;
    siglipPortraitScore: number;
    siglipFramingScore: number;
  }> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer3_siglip_result" }>
    >((requestId) => ({
      type: "run_layer3_siglip",
      requestId,
      photoId,
      imageBlob,
      siglipModelId,
    }));
    return {
      siglipActionScore: res.siglipActionScore,
      siglipPortraitScore: res.siglipPortraitScore,
      siglipFramingScore: res.siglipFramingScore,
    };
  }

  async runLayer3Vlm(params: {
    photoId: string;
    imageBlob: Blob;
    jerseyCropBox: BoundingBoxNormalized | null;
    gameJersey: GameJersey | null;
    config: PipelineConfig;
    rosterHint: RosterPlayer[];
  }): Promise<
    Omit<
      Layer3SemanticAnalysis,
      "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
    >
  > {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer3_vlm_result" }>
    >((requestId) => ({
      type: "run_layer3_vlm",
      requestId,
      ...params,
    }));
    return res.semantic;
  }

  async unloadModels(): Promise<void> {
    if (!this.worker) return;
    await this.send<Extract<InferenceWorkerResponse, { type: "unload_result" }>>(
      (requestId) => ({
        type: "unload_models",
        requestId,
      }),
    );
  }

  terminate(): void {
    this.disposed = true;
    for (const entry of this.pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(new Error("InferenceWorkerClient terminated"));
    }
    this.pending.clear();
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
