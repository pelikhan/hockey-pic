import type {
  BoundingBoxNormalized,
  FramingType,
  GameJersey,
  GroupSubjectSharpnessInput,
  InferenceWorkerRequest,
  InferenceWorkerResponse,
  JerseyOcrInferenceResult,
  Keypoint2D,
  Layer2PoseAnalysis,
  Layer3SemanticAnalysis,
  MetricsWorkerAnalyzeSuccess,
  MetricsWorkerPanoramicFocusSuccess,
  MetricsWorkerPlayerSharpSuccess,
  MetricsWorkerRequest,
  MetricsWorkerResponse,
  PipelineConfig,
  RosterPlayer,
  SiglipEmbeddingRequest,
  SiglipEmbeddingResult,
  SiglipGroupScores,
  SiglipMomentScores,
  WebGpuCapabilityReport,
} from "../types";
import { MODEL_DB_NAME } from "./storageNamespace";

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
  cleanup?: () => void;
}

function createAbortError(message: string): DOMException {
  return new DOMException(message, "AbortError");
}

function detachAndTerminate(worker: WorkerLike): void {
  worker.onmessage = null;
  worker.onerror = null;
  try {
    worker.terminate();
  } catch {
    // ignore
  }
}

type MetricsWorkerSuccess =
  | MetricsWorkerAnalyzeSuccess
  | MetricsWorkerPlayerSharpSuccess
  | MetricsWorkerPanoramicFocusSuccess;

/**
 * Bounded Web Worker pool for Layer 1 container slicing, oriented preview decoding,
 * exposure/motion metrics, and pose-guided Player Sharp scoring.
 * Limits concurrent microSD reads so removable flash storage stays sequential and responsive.
 */
export class MetricsWorkerPool {
  private readonly workers: WorkerLike[] = [];
  private readonly idleWorkers: WorkerLike[] = [];
  private readonly queue: Array<{
    request: MetricsWorkerRequest;
    resolve: (res: MetricsWorkerSuccess) => void;
    reject: (err: Error) => void;
    cleanup?: () => void;
    signal?: AbortSignal;
  }> = [];
  private readonly inflight = new Map<
    string,
    PendingTask<MetricsWorkerSuccess> & { worker: WorkerLike }
  >();
  private nextId = 1;
  private disposed = false;
  private paused = false;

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

  get size(): number {
    return this.workers.length;
  }

  setPaused(paused: boolean): void {
    this.paused = paused;
    if (!paused) this.pump();
  }

  private replaceWorker(worker: WorkerLike): void {
    const idx = this.workers.indexOf(worker);
    detachAndTerminate(worker);
    if (this.disposed) return;
    const replacement = this.spawnWorker();
    if (idx >= 0) {
      this.workers[idx] = replacement;
    } else {
      this.workers.push(replacement);
    }
    this.idleWorkers.push(replacement);
    this.pump();
  }

  private spawnWorker(): WorkerLike {
    const worker = this.createWorker();
    worker.onmessage = (event) => {
      if (this.disposed || !this.workers.includes(worker)) return;
      const msg = event.data as MetricsWorkerResponse | undefined;
      if (
        !msg ||
        (msg.type !== "analyze_result" &&
          msg.type !== "player_sharpness_result" &&
          msg.type !== "panoramic_focus_result")
      ) {
        return;
      }
      const entry = this.inflight.get(msg.requestId);
      if (!entry) return;
      clearTimeout(entry.timer);
      entry.cleanup?.();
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
      if (this.disposed || !this.workers.includes(worker)) return;
      const errMessage = event?.message || "Metrics worker crashed";
      for (const [reqId, entry] of this.inflight.entries()) {
        if (entry.worker === worker) {
          clearTimeout(entry.timer);
          entry.cleanup?.();
          this.inflight.delete(reqId);
          entry.reject(new Error(errMessage));
        }
      }
      this.replaceWorker(worker);
    };
    return worker;
  }

  private enqueueRequest<T extends MetricsWorkerSuccess>(
    request: MetricsWorkerRequest,
    signal?: AbortSignal,
  ): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error("MetricsWorkerPool has been terminated"));
    }
    if (signal?.aborted) {
      return Promise.reject(createAbortError("Metrics request aborted"));
    }
    return new Promise<T>((resolve, reject) => {
      const onAbort = () => {
        const queuedIdx = this.queue.findIndex(
          (q) => q.request.requestId === request.requestId,
        );
        if (queuedIdx >= 0) {
          this.queue.splice(queuedIdx, 1);
          reject(createAbortError("Metrics request aborted"));
          return;
        }
        const active = this.inflight.get(request.requestId);
        if (active) {
          clearTimeout(active.timer);
          this.inflight.delete(request.requestId);
          this.replaceWorker(active.worker);
          reject(createAbortError("Metrics request aborted"));
        }
      };
      const cleanup = signal
        ? () => {
            signal.removeEventListener("abort", onAbort);
          }
        : undefined;
      if (signal) {
        signal.addEventListener("abort", onAbort, { once: true });
      }
      const entry = {
        request,
        resolve: resolve as (res: MetricsWorkerSuccess) => void,
        reject,
        cleanup,
        signal,
      };
      if (request.type === "measure_player_sharpness") {
        // Prioritize Player Sharp ahead of queued Capture reads so Pose -> Player Sharp
        // chunks drain promptly and release in-memory previews without starving.
        const insertAt = this.queue.findIndex(
          (q) => q.request.type !== "measure_player_sharpness",
        );
        if (insertAt >= 0) {
          this.queue.splice(insertAt, 0, entry);
        } else {
          this.queue.push(entry);
        }
      } else {
        this.queue.push(entry);
      }
      this.pump();
    });
  }

  analyzeFile(params: {
    collectIdentity?: boolean;
    file: Blob;
    fileName: string;
    relativePath: string;
    lastModified: number;
    thumbnailMaxDim?: number;
    analysisMaxDim?: number;
    signal?: AbortSignal;
  }): Promise<MetricsWorkerAnalyzeSuccess> {
    const { signal, ...requestParams } = params;
    const requestId = `m_${this.nextId++}`;
    return this.enqueueRequest<MetricsWorkerAnalyzeSuccess>(
      {
        type: "analyze_file",
        requestId,
        ...requestParams,
      },
      signal,
    );
  }

  measurePlayerSharpness(params: {
    photoId: string;
    imageBlob: Blob;
    primarySubjectBox: BoundingBoxNormalized;
    eyeFocusBox: BoundingBoxNormalized | null;
    primaryKeypoints: Keypoint2D[];
    eyesVisible: boolean;
    framingType: FramingType;
    groupSubjects?: GroupSubjectSharpnessInput[];
    maxDim?: number;
    signal?: AbortSignal;
  }): Promise<MetricsWorkerPlayerSharpSuccess> {
    const { signal, ...requestParams } = params;
    const requestId = `ps_${this.nextId++}`;
    return this.enqueueRequest<MetricsWorkerPlayerSharpSuccess>(
      {
        type: "measure_player_sharpness",
        requestId,
        ...requestParams,
      },
      signal,
    );
  }

  verifyPanoramicFocus(params: {
    photoId: string;
    file?: Blob;
    fileName?: string;
    imageBlob?: Blob;
    shooterBox: BoundingBoxNormalized | null;
    shooterKeypoints?: Keypoint2D[] | null;
    goalieBox: BoundingBoxNormalized | null;
    goalieKeypoints?: Keypoint2D[] | null;
    maxDim?: number;
    signal?: AbortSignal;
  }): Promise<MetricsWorkerPanoramicFocusSuccess> {
    const { signal, ...requestParams } = params;
    const requestId = `pf_${this.nextId++}`;
    return this.enqueueRequest<MetricsWorkerPanoramicFocusSuccess>(
      {
        type: "verify_panoramic_focus",
        requestId,
        ...requestParams,
      },
      signal,
    );
  }

  private pump(): void {
    while (!this.disposed && !this.paused && this.idleWorkers.length > 0 && this.queue.length > 0) {
      const job = this.queue.shift()!;
      if (job.signal?.aborted) {
        job.cleanup?.();
        job.reject(createAbortError("Metrics request aborted"));
        continue;
      }
      const worker = this.idleWorkers.pop()!;
      const label =
        job.request.type === "analyze_file"
          ? job.request.fileName
          : job.request.photoId;
      const timer = setTimeout(() => {
        this.inflight.delete(job.request.requestId);
        job.cleanup?.();
        // A timed-out decode may still be holding a full-resolution bitmap.
        this.replaceWorker(worker);
        job.reject(new Error(`Metrics worker timed out on ${label}`));
      }, this.timeoutMs);

      this.inflight.set(job.request.requestId, {
        resolve: job.resolve,
        reject: job.reject,
        timer,
        cleanup: job.cleanup,
        worker,
      });
      worker.postMessage(job.request);
    }
  }

  terminate(): void {
    if (this.disposed) return;
    this.disposed = true;
    const inflightEntries = [...this.inflight.values()];
    this.inflight.clear();
    const queuedJobs = this.queue.splice(0, this.queue.length);
    const workers = this.workers.splice(0, this.workers.length);
    this.idleWorkers.length = 0;

    for (const worker of workers) {
      detachAndTerminate(worker);
    }
    const err = new Error("MetricsWorkerPool terminated");
    for (const entry of inflightEntries) {
      clearTimeout(entry.timer);
      entry.cleanup?.();
      entry.reject(err);
    }
    for (const job of queuedJobs) {
      job.cleanup?.();
      job.reject(err);
    }
  }
}

function createInferenceWorker(): WorkerLike {
  return new Worker(new URL("../workers/inferenceWorker.ts", import.meta.url), {
    type: "module",
    // The worker's own pathname starts with /src or /assets on root deployments.
    name: MODEL_DB_NAME,
  }) as unknown as WorkerLike;
}

interface QueuedInferenceJob {
  requestId: string;
  request: InferenceWorkerRequest;
  resolve: (value: InferenceWorkerResponse) => void;
  reject: (err: Error) => void;
  signal?: AbortSignal;
  cleanup?: () => void;
}

/**
 * Dedicated single-worker WebGPU inference client for Layer 2 (YOLOv8n-pose)
 * and Layer 3 (SigLIP-2 + Qwen3-VL-2B in-browser WebGPU VLM), ensuring serialized
 * GPU command queue access within the M5 24 GB unified memory budget.
 */
export class InferenceWorkerClient {
  private worker: WorkerLike | null = null;
  private readonly queue: QueuedInferenceJob[] = [];
  private inFlight: {
    job: QueuedInferenceJob;
    timer: ReturnType<typeof setTimeout>;
  } | null = null;
  private nextId = 1;
  private disposed = false;

  constructor(
    private readonly createWorker: () => WorkerLike = createInferenceWorker,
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
      if (this.disposed || this.worker !== worker) return;
      const msg = event.data as InferenceWorkerResponse | undefined;
      if (!msg) return;
      if (msg.type === "model_progress") {
        this.onModelProgress?.(msg.modelId, msg.percent, msg.statusText);
        return;
      }
      const active = this.inFlight;
      if (!active || active.job.requestId !== msg.requestId) return;
      this.inFlight = null;
      clearTimeout(active.timer);
      active.job.cleanup?.();
      if (!msg.ok) {
        active.job.reject(new Error(msg.error || "Inference worker error"));
      } else {
        active.job.resolve(msg);
      }
      this.pump();
    };
    worker.onerror = (event) => {
      if (this.disposed || this.worker !== worker) return;
      const err = new Error(event?.message || "Inference worker crashed");
      const active = this.inFlight;
      this.inFlight = null;
      const queuedJobs = this.queue.splice(0, this.queue.length);
      if (this.worker === worker) {
        this.worker = null;
      }
      detachAndTerminate(worker);
      if (active) {
        clearTimeout(active.timer);
        active.job.cleanup?.();
        active.job.reject(err);
      }
      for (const job of queuedJobs) {
        job.cleanup?.();
        job.reject(err);
      }
    };
    this.worker = worker;
    return worker;
  }

  private nextJobIndex(): number {
    // Keep upstream Pose & Eyes moving ahead of streamed Action (SigLIP) when both are
    // waiting on the single WebGPU worker, while preserving FIFO order for all other work.
    if (this.queue[0]?.request.type === "run_layer3_siglip") {
      const poseIdx = this.queue.findIndex((job) => job.request.type === "run_layer2_pose");
      if (poseIdx > 0) return poseIdx;
    }
    return 0;
  }

  private pump(): void {
    while (!this.disposed && this.inFlight === null && this.queue.length > 0) {
      const job = this.queue.splice(this.nextJobIndex(), 1)[0]!;
      if (job.signal?.aborted) {
        job.cleanup?.();
        job.reject(createAbortError("Inference request aborted"));
        continue;
      }
      let worker: WorkerLike;
      try {
        worker = this.ensureWorker();
      } catch (err) {
        job.cleanup?.();
        job.reject(err instanceof Error ? err : new Error(String(err)));
        continue;
      }
      const timer = setTimeout(() => {
        if (this.inFlight?.job !== job) return;
        this.inFlight = null;
        job.cleanup?.();
        if (this.worker === worker) {
          this.worker = null;
        }
        detachAndTerminate(worker);
        job.reject(new Error(`Inference request ${job.request.type} timed out`));
        this.pump();
      }, this.timeoutMs);
      this.inFlight = { job, timer };
      worker.postMessage(job.request);
      return;
    }
  }

  private send<T extends InferenceWorkerResponse>(
    buildRequest: (requestId: string) => InferenceWorkerRequest,
    signal?: AbortSignal,
  ): Promise<T> {
    if (this.disposed) {
      return Promise.reject(new Error("InferenceWorkerClient has been terminated"));
    }
    if (signal?.aborted) {
      return Promise.reject(createAbortError("Inference request aborted"));
    }
    const requestId = `i_${this.nextId++}`;
    const request = buildRequest(requestId);
    return new Promise<T>((resolve, reject) => {
      const job: QueuedInferenceJob = {
        requestId,
        request,
        resolve: resolve as (val: InferenceWorkerResponse) => void,
        reject,
        signal,
      };
      const onAbort = () => {
        const queuedIdx = this.queue.indexOf(job);
        if (queuedIdx >= 0) {
          this.queue.splice(queuedIdx, 1);
          job.cleanup?.();
          reject(createAbortError("Inference request aborted"));
          return;
        }
        if (this.inFlight?.job === job) {
          const active = this.inFlight;
          this.inFlight = null;
          clearTimeout(active.timer);
          job.cleanup?.();
          if (this.worker) {
            const worker = this.worker;
            this.worker = null;
            detachAndTerminate(worker);
          }
          reject(createAbortError("Inference request aborted"));
          this.pump();
        }
      };
      if (signal) {
        job.cleanup = () => {
          signal.removeEventListener("abort", onAbort);
        };
        signal.addEventListener("abort", onAbort, { once: true });
      }
      this.queue.push(job);
      this.pump();
    });
  }

  async checkCapabilities(signal?: AbortSignal): Promise<WebGpuCapabilityReport> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "capabilities_result" }>
    >(
      (requestId) => ({
        type: "check_capabilities",
        requestId,
      }),
      signal,
    );
    return res.capabilities;
  }

  async runLayer2Pose(
    photoId: string,
    imageBlob: Blob,
    poseModelId: string,
    signal?: AbortSignal,
    poseRefinementModelId?: string | null,
  ): Promise<Layer2PoseAnalysis> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer2_pose_result" }>
    >(
      (requestId) => ({
        type: "run_layer2_pose",
        requestId,
        photoId,
        imageBlob,
        poseModelId,
        ...(poseRefinementModelId !== undefined ? { poseRefinementModelId } : {}),
      }),
      signal,
    );
    return res.analysis;
  }

  async runSiglipEmbeddings(
    params: SiglipEmbeddingRequest,
    signal?: AbortSignal,
  ): Promise<SiglipEmbeddingResult> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "siglip_embeddings_result" }>
    >(
      (requestId) => ({ type: "run_siglip_embeddings", requestId, ...params }),
      signal,
    );
    return res.result;
  }

  async runLayer3Siglip(
    photoId: string,
    imageBlob: Blob,
    siglipModelId: string,
    signal?: AbortSignal,
    primarySubjectBox?: BoundingBoxNormalized | null,
  ): Promise<{
    siglipActionScore: number;
    siglipPortraitScore: number;
    siglipFramingScore: number;
    siglipMoments?: SiglipMomentScores;
    siglipGroup?: SiglipGroupScores;
    playerAppearance?: import("../types").PlayerAppearanceFeatures | null;
    siglipPromptVersion?: number;
    siglipFallbackReason: string | null;
  }> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer3_siglip_result" }>
    >(
      (requestId) => ({
        type: "run_layer3_siglip",
        requestId,
        photoId,
        imageBlob,
        siglipModelId,
        ...(primarySubjectBox !== undefined ? { primarySubjectBox } : {}),
      }),
      signal,
    );
    return {
      siglipActionScore: res.siglipActionScore,
      siglipPortraitScore: res.siglipPortraitScore,
      siglipFramingScore: res.siglipFramingScore,
      ...(res.siglipMoments ? { siglipMoments: res.siglipMoments } : {}),
      ...(res.siglipGroup ? { siglipGroup: res.siglipGroup } : {}),
      ...(res.playerAppearance ? { playerAppearance: res.playerAppearance } : {}),
      ...(res.siglipPromptVersion !== undefined
        ? { siglipPromptVersion: res.siglipPromptVersion }
        : {}),
      siglipFallbackReason: res.siglipFallbackReason ?? null,
    };
  }

  async runLayer3JerseyOcr(
    params: {
      photoId: string;
      imageBlob: Blob;
      jerseyCropBox: BoundingBoxNormalized | null;
      primaryKeypoints?: Keypoint2D[] | null;
      primarySubjectBox?: BoundingBoxNormalized | null;
      gameJersey: GameJersey | null;
      config: PipelineConfig;
      rosterHint: RosterPlayer[];
    },
    signal?: AbortSignal,
  ): Promise<JerseyOcrInferenceResult> {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer3_jersey_ocr_result" }>
    >(
      (requestId) => ({
        type: "run_layer3_jersey_ocr",
        requestId,
        ...params,
      }),
      signal,
    );
    return res.result;
  }

  async runLayer3Vlm(
    params: {
      photoId: string;
      imageBlob: Blob;
      jerseyCropBox: BoundingBoxNormalized | null;
      primaryKeypoints?: Keypoint2D[] | null;
      primarySubjectBox?: BoundingBoxNormalized | null;
      gameJersey: GameJersey | null;
      config: PipelineConfig;
      rosterHint: RosterPlayer[];
    },
    signal?: AbortSignal,
  ): Promise<
    Omit<
      Layer3SemanticAnalysis,
      "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
    >
  > {
    const res = await this.send<
      Extract<InferenceWorkerResponse, { type: "layer3_vlm_result" }>
    >(
      (requestId) => ({
        type: "run_layer3_vlm",
        requestId,
        ...params,
      }),
      signal,
    );
    return res.semantic;
  }

  async unloadModels(signal?: AbortSignal): Promise<void> {
    if (this.disposed || !this.worker) return;
    await this.send<Extract<InferenceWorkerResponse, { type: "unload_result" }>>(
      (requestId) => ({
        type: "unload_models",
        requestId,
      }),
      signal,
    );
  }

  terminate(): void {
    if (this.disposed) return;
    this.disposed = true;
    const active = this.inFlight;
    this.inFlight = null;
    const queuedJobs = this.queue.splice(0, this.queue.length);
    if (this.worker) {
      const worker = this.worker;
      this.worker = null;
      detachAndTerminate(worker);
    }
    const err = new Error("InferenceWorkerClient terminated");
    if (active) {
      clearTimeout(active.timer);
      active.job.cleanup?.();
      active.job.reject(err);
    }
    for (const job of queuedJobs) {
      job.cleanup?.();
      job.reject(err);
    }
  }
}
