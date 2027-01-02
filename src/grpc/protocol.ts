import type {
  BoundingBoxNormalized,
  BurstSelectionPolicy,
  FramingType,
  GroupSubjectSharpnessInput,
  Keypoint2D,
  Layer2PoseAnalysis,
  MetricsWorkerAnalyzeSuccess,
  MetricsWorkerPanoramicFocusSuccess,
  MetricsWorkerPlayerSharpSuccess,
  ModelLoadDiagnostic,
  PhotoRecord,
  PortfolioConfig,
  RankedGameOutput,
  RosterPlayer,
  ScoringWeights,
  SiglipGroupScores,
  SiglipMomentScores,
} from "../types";
import type {
  BidiStreamHandler,
  GrpcBidiStream,
  GrpcCallOptions,
  GrpcChannel,
  GrpcMessageEnvelope,
  GrpcServer,
  GrpcServerStream,
  ServerStreamHandler,
  UnaryHandler,
} from "./channel";
import type { GrpcStatusCodeValue } from "./status";

export const BACKGROUND_SERVICE_NAME =
  "hockeypic.background.v1.BackgroundProcessorService" as const;
export const WORKER_SERVICE_NAME =
  "hockeypic.background.v1.WorkerExecutionService" as const;

export const BackgroundProcessorMethods = {
  EnqueueJob: `/${BACKGROUND_SERVICE_NAME}/EnqueueJob`,
  GetJobStatus: `/${BACKGROUND_SERVICE_NAME}/GetJobStatus`,
  ListJobs: `/${BACKGROUND_SERVICE_NAME}/ListJobs`,
  PauseJob: `/${BACKGROUND_SERVICE_NAME}/PauseJob`,
  ResumeJob: `/${BACKGROUND_SERVICE_NAME}/ResumeJob`,
  CancelJob: `/${BACKGROUND_SERVICE_NAME}/CancelJob`,
  NotifyMediaReinserted: `/${BACKGROUND_SERVICE_NAME}/NotifyMediaReinserted`,
  ProbeMedia: `/${BACKGROUND_SERVICE_NAME}/ProbeMedia`,
  WatchJobProgress: `/${BACKGROUND_SERVICE_NAME}/WatchJobProgress`,
  ProcessPhotoStream: `/${BACKGROUND_SERVICE_NAME}/ProcessPhotoStream`,
  RegisterWorker: `/${BACKGROUND_SERVICE_NAME}/RegisterWorker`,
  HealthCheck: `/${BACKGROUND_SERVICE_NAME}/HealthCheck`,
} as const;

export const WorkerExecutionMethods = {
  AnalyzePhoto: `/${WORKER_SERVICE_NAME}/AnalyzePhoto`,
  MeasurePlayerSharpness: `/${WORKER_SERVICE_NAME}/MeasurePlayerSharpness`,
  VerifyPanoramicFocus: `/${WORKER_SERVICE_NAME}/VerifyPanoramicFocus`,
  AssignBursts: `/${WORKER_SERVICE_NAME}/AssignBursts`,
  ScoreAndRank: `/${WORKER_SERVICE_NAME}/ScoreAndRank`,
  RunPoseInference: `/${WORKER_SERVICE_NAME}/RunPoseInference`,
  RunSiglipInference: `/${WORKER_SERVICE_NAME}/RunSiglipInference`,
  Heartbeat: `/${WORKER_SERVICE_NAME}/Heartbeat`,
} as const;

export type JobState =
  | "JOB_STATE_UNSPECIFIED"
  | "JOB_STATE_QUEUED"
  | "JOB_STATE_RUNNING"
  | "JOB_STATE_PAUSED"
  | "JOB_STATE_WAITING_FOR_MEDIA"
  | "JOB_STATE_COMPLETED"
  | "JOB_STATE_FAILED"
  | "JOB_STATE_CANCELLED";

export type MediaStatus =
  | "MEDIA_STATUS_UNSPECIFIED"
  | "MEDIA_STATUS_AVAILABLE"
  | "MEDIA_STATUS_DISCONNECTED"
  | "MEDIA_STATUS_REAUTH_REQUIRED"
  | "MEDIA_STATUS_WRONG_CARD"
  | "MEDIA_STATUS_RECONNECTED";

export type ProcessingStage =
  | "PROCESSING_STAGE_CAPTURE_METRICS"
  | "PROCESSING_STAGE_PLAYER_SHARPNESS"
  | "PROCESSING_STAGE_PANORAMIC_FOCUS"
  | "PROCESSING_STAGE_POSE_INFERENCE"
  | "PROCESSING_STAGE_SIGLIP_INFERENCE"
  | "PROCESSING_STAGE_RANK_AND_BURST";

export type WorkerKind =
  | "WORKER_KIND_METRICS"
  | "WORKER_KIND_COMPUTE"
  | "WORKER_KIND_INFERENCE";

export type ServingStatus =
  | "SERVING_STATUS_UNKNOWN"
  | "SERVING_STATUS_SERVING"
  | "SERVING_STATUS_NOT_SERVING"
  | "SERVING_STATUS_DEGRADED";

export interface PhotoWorkItem {
  photoId: string;
  sessionId: string;
  fileName: string;
  relativePath: string;
  fileSize: number;
  lastModified: number;
  stage: ProcessingStage;
  requiresMedia?: boolean;
  collectIdentity?: boolean;
  thumbnailMaxDim?: number;
  analysisMaxDim?: number;
  attachmentKey?: string;
}

export interface PhotoWorkResult {
  photoId: string;
  sessionId: string;
  stage: ProcessingStage;
  ok: boolean;
  grpcStatusCode: GrpcStatusCodeValue;
  errorMessage?: string;
  retryable?: boolean;
  mediaUnavailable?: boolean;
  fingerprint?: string;
  processedAtMs: number;
}

export interface EnqueueJobRequest {
  jobId?: string;
  sessionId: string;
  sourceHandleKey?: string;
  items: PhotoWorkItem[];
  maxAttempts?: number;
  concurrency?: number;
  expectedSamplePath?: string;
}

export interface JobStatus {
  jobId: string;
  sessionId: string;
  state: JobState;
  mediaStatus: MediaStatus;
  totalTasks: number;
  completedTasks: number;
  failedTasks: number;
  queuedTasks: number;
  processingTasks: number;
  currentFile?: string;
  lastError?: string;
  mediaDetail?: string;
  createdAtMs: number;
  updatedAtMs: number;
}

export interface EnqueueJobResponse {
  job: JobStatus;
  enqueuedCount: number;
  deduplicatedCount: number;
}

export interface GetJobStatusRequest {
  jobId: string;
}

export interface ListJobsRequest {
  sessionId?: string;
  states?: JobState[];
}

export interface ListJobsResponse {
  jobs: JobStatus[];
}

export interface JobControlRequest {
  jobId: string;
  reason?: string;
}

export interface NotifyMediaReinsertedRequest {
  sessionId?: string;
  sourceHandleKey?: string;
  expectedSamplePath?: string;
  attachmentKey?: string;
}

export interface NotifyMediaReinsertedResponse {
  mediaStatus: MediaStatus;
  detail: string;
  resumedJobIds: string[];
}

export interface ProbeMediaRequest {
  sessionId?: string;
  sourceHandleKey?: string;
  expectedSamplePath?: string;
}

export interface ProbeMediaResponse {
  mediaStatus: MediaStatus;
  detail: string;
  checkedAtMs: number;
}

export interface WatchJobProgressRequest {
  jobId?: string;
  sessionId?: string;
  includeInitialSnapshot?: boolean;
}

export interface JobProgressEvent {
  eventId: string;
  job: JobStatus;
  lastResult?: PhotoWorkResult;
  timestampMs: number;
}

export interface RegisterWorkerRequest {
  workerId: string;
  kind: WorkerKind;
  maxConcurrency?: number;
}

export interface RegisterWorkerResponse {
  accepted: boolean;
  workerId: string;
  activeWorkers: number;
}

export interface HealthCheckRequest {
  service?: string;
}

export interface HealthCheckResponse {
  status: ServingStatus;
  activeJobs: number;
  waitingForMediaJobs: number;
  connectedWorkers: number;
  uptimeMs: number;
  detail: string;
  serviceVersion?: string;
  protocolVersion?: string;
}

// --- WorkerExecutionService payloads ---

export interface AnalyzePhotoRpcRequest {
  photoId: string;
  fileName: string;
  relativePath: string;
  lastModified: number;
  collectIdentity?: boolean;
  thumbnailMaxDim?: number;
  analysisMaxDim?: number;
}

export type AnalyzePhotoRpcResponse = Omit<MetricsWorkerAnalyzeSuccess, "type" | "requestId" | "ok"> & {
  photoId: string;
};

export interface MeasurePlayerSharpnessRpcRequest {
  photoId: string;
  primarySubjectBox: BoundingBoxNormalized;
  eyeFocusBox: BoundingBoxNormalized | null;
  primaryKeypoints: Keypoint2D[];
  eyesVisible: boolean;
  framingType: FramingType;
  groupSubjects?: GroupSubjectSharpnessInput[];
  maxDim?: number;
}

export type MeasurePlayerSharpnessRpcResponse = Omit<
  MetricsWorkerPlayerSharpSuccess,
  "type" | "requestId" | "ok"
>;

export interface VerifyPanoramicFocusRpcRequest {
  photoId: string;
  fileName?: string;
  shooterBox: BoundingBoxNormalized | null;
  shooterKeypoints?: Keypoint2D[] | null;
  goalieBox: BoundingBoxNormalized | null;
  goalieKeypoints?: Keypoint2D[] | null;
  maxDim?: number;
}

export type VerifyPanoramicFocusRpcResponse = Omit<
  MetricsWorkerPanoramicFocusSuccess,
  "type" | "requestId" | "ok"
>;

export interface AssignBurstsRpcRequest {
  photos: PhotoRecord[];
  burstGapMs: number;
  burstHashSplitDistance: number;
  burstDetectionMode?: "timestamp" | "adaptive";
  cadenceMultiplier?: number;
  minimumBurstGapMs?: number;
  maximumBurstGapMs?: number;
  maxSurvivorsPerSubBurst: number;
  burstSelectionPolicy?: BurstSelectionPolicy;
  minSharpnessGate?: number;
}

export interface AssignBurstsRpcResponse {
  photos: PhotoRecord[];
}

export interface ScoreAndRankRpcRequest {
  photos: PhotoRecord[];
  weights: ScoringWeights;
  roster: RosterPlayer[];
  portfolioConfig: PortfolioConfig;
  targetTeamName: string;
  gameGroups?: string[][];
}

export interface ScoreAndRankRpcResponse {
  ranked: RankedGameOutput;
}

export interface RunPoseInferenceRpcRequest {
  photoId: string;
  poseModelId: string;
  poseRefinementModelId?: string | null;
}

export interface RunSiglipInferenceRpcRequest {
  photoId: string;
  siglipModelId: string;
}

export type InferenceEvent =
  | {
      kind: "progress";
      photoId: string;
      modelId: string;
      percent: number;
      statusText: string;
      load?: ModelLoadDiagnostic;
      fileProgress?: import("../types").ModelFileProgress;
    }
  | {
      kind: "pose_result";
      photoId: string;
      analysis: Layer2PoseAnalysis;
    }
  | {
      kind: "siglip_result";
      photoId: string;
      siglipActionScore: number;
      siglipPortraitScore: number;
      siglipFramingScore: number;
      siglipMoments?: SiglipMomentScores;
      siglipGroup?: SiglipGroupScores;
      siglipPromptVersion?: number;
      siglipFallbackReason: string | null;
    };

export interface HeartbeatRequest {
  sentAtMs: number;
}

export interface HeartbeatResponse {
  sentAtMs: number;
  receivedAtMs: number;
  kind: WorkerKind;
}

// --- Service Handler Interfaces ---

export interface BackgroundProcessorServiceHandlers {
  enqueueJob: UnaryHandler<EnqueueJobRequest, EnqueueJobResponse>;
  getJobStatus: UnaryHandler<GetJobStatusRequest, JobStatus>;
  listJobs: UnaryHandler<ListJobsRequest, ListJobsResponse>;
  pauseJob: UnaryHandler<JobControlRequest, JobStatus>;
  resumeJob: UnaryHandler<JobControlRequest, JobStatus>;
  cancelJob: UnaryHandler<JobControlRequest, JobStatus>;
  notifyMediaReinserted: UnaryHandler<
    NotifyMediaReinsertedRequest,
    NotifyMediaReinsertedResponse
  >;
  probeMedia: UnaryHandler<ProbeMediaRequest, ProbeMediaResponse>;
  watchJobProgress: ServerStreamHandler<WatchJobProgressRequest, JobProgressEvent>;
  processPhotoStream: BidiStreamHandler<PhotoWorkItem, PhotoWorkResult>;
  registerWorker: UnaryHandler<RegisterWorkerRequest, RegisterWorkerResponse>;
  healthCheck: UnaryHandler<HealthCheckRequest, HealthCheckResponse>;
}

export interface WorkerExecutionServiceHandlers {
  analyzePhoto?: UnaryHandler<AnalyzePhotoRpcRequest, AnalyzePhotoRpcResponse>;
  measurePlayerSharpness?: UnaryHandler<
    MeasurePlayerSharpnessRpcRequest,
    MeasurePlayerSharpnessRpcResponse
  >;
  verifyPanoramicFocus?: UnaryHandler<
    VerifyPanoramicFocusRpcRequest,
    VerifyPanoramicFocusRpcResponse
  >;
  assignBursts?: UnaryHandler<AssignBurstsRpcRequest, AssignBurstsRpcResponse>;
  scoreAndRank?: UnaryHandler<ScoreAndRankRpcRequest, ScoreAndRankRpcResponse>;
  runPoseInference?: ServerStreamHandler<RunPoseInferenceRpcRequest, InferenceEvent>;
  runSiglipInference?: ServerStreamHandler<RunSiglipInferenceRpcRequest, InferenceEvent>;
  heartbeat: UnaryHandler<HeartbeatRequest, HeartbeatResponse>;
}

export function registerBackgroundProcessorService(
  server: GrpcServer,
  handlers: BackgroundProcessorServiceHandlers,
): void {
  server.registerUnary(BackgroundProcessorMethods.EnqueueJob, handlers.enqueueJob);
  server.registerUnary(BackgroundProcessorMethods.GetJobStatus, handlers.getJobStatus);
  server.registerUnary(BackgroundProcessorMethods.ListJobs, handlers.listJobs);
  server.registerUnary(BackgroundProcessorMethods.PauseJob, handlers.pauseJob);
  server.registerUnary(BackgroundProcessorMethods.ResumeJob, handlers.resumeJob);
  server.registerUnary(BackgroundProcessorMethods.CancelJob, handlers.cancelJob);
  server.registerUnary(
    BackgroundProcessorMethods.NotifyMediaReinserted,
    handlers.notifyMediaReinserted,
  );
  server.registerUnary(BackgroundProcessorMethods.ProbeMedia, handlers.probeMedia);
  server.registerServerStream(
    BackgroundProcessorMethods.WatchJobProgress,
    handlers.watchJobProgress,
  );
  server.registerBidiStream(
    BackgroundProcessorMethods.ProcessPhotoStream,
    handlers.processPhotoStream,
  );
  server.registerUnary(BackgroundProcessorMethods.RegisterWorker, handlers.registerWorker);
  server.registerUnary(BackgroundProcessorMethods.HealthCheck, handlers.healthCheck);
}

export function registerWorkerExecutionService(
  server: GrpcServer,
  handlers: WorkerExecutionServiceHandlers,
): void {
  if (handlers.analyzePhoto) {
    server.registerUnary(WorkerExecutionMethods.AnalyzePhoto, handlers.analyzePhoto);
  }
  if (handlers.measurePlayerSharpness) {
    server.registerUnary(
      WorkerExecutionMethods.MeasurePlayerSharpness,
      handlers.measurePlayerSharpness,
    );
  }
  if (handlers.verifyPanoramicFocus) {
    server.registerUnary(
      WorkerExecutionMethods.VerifyPanoramicFocus,
      handlers.verifyPanoramicFocus,
    );
  }
  if (handlers.assignBursts) {
    server.registerUnary(WorkerExecutionMethods.AssignBursts, handlers.assignBursts);
  }
  if (handlers.scoreAndRank) {
    server.registerUnary(WorkerExecutionMethods.ScoreAndRank, handlers.scoreAndRank);
  }
  if (handlers.runPoseInference) {
    server.registerServerStream(
      WorkerExecutionMethods.RunPoseInference,
      handlers.runPoseInference,
    );
  }
  if (handlers.runSiglipInference) {
    server.registerServerStream(
      WorkerExecutionMethods.RunSiglipInference,
      handlers.runSiglipInference,
    );
  }
  server.registerUnary(WorkerExecutionMethods.Heartbeat, handlers.heartbeat);
}

// --- Typed Client Stubs ---

export class BackgroundProcessorClient {
  constructor(readonly channel: GrpcChannel) {}

  async enqueueJob(
    req: EnqueueJobRequest,
    options?: GrpcCallOptions,
  ): Promise<EnqueueJobResponse> {
    const res = await this.channel.unary<EnqueueJobRequest, EnqueueJobResponse>(
      BackgroundProcessorMethods.EnqueueJob,
      req,
      options,
    );
    return res.payload;
  }

  async getJobStatus(
    req: GetJobStatusRequest,
    options?: GrpcCallOptions,
  ): Promise<JobStatus> {
    const res = await this.channel.unary<GetJobStatusRequest, JobStatus>(
      BackgroundProcessorMethods.GetJobStatus,
      req,
      options,
    );
    return res.payload;
  }

  async listJobs(
    req: ListJobsRequest = {},
    options?: GrpcCallOptions,
  ): Promise<ListJobsResponse> {
    const res = await this.channel.unary<ListJobsRequest, ListJobsResponse>(
      BackgroundProcessorMethods.ListJobs,
      req,
      options,
    );
    return res.payload;
  }

  async pauseJob(req: JobControlRequest, options?: GrpcCallOptions): Promise<JobStatus> {
    const res = await this.channel.unary<JobControlRequest, JobStatus>(
      BackgroundProcessorMethods.PauseJob,
      req,
      options,
    );
    return res.payload;
  }

  async resumeJob(req: JobControlRequest, options?: GrpcCallOptions): Promise<JobStatus> {
    const res = await this.channel.unary<JobControlRequest, JobStatus>(
      BackgroundProcessorMethods.ResumeJob,
      req,
      options,
    );
    return res.payload;
  }

  async cancelJob(req: JobControlRequest, options?: GrpcCallOptions): Promise<JobStatus> {
    const res = await this.channel.unary<JobControlRequest, JobStatus>(
      BackgroundProcessorMethods.CancelJob,
      req,
      options,
    );
    return res.payload;
  }

  async notifyMediaReinserted(
    req: NotifyMediaReinsertedRequest,
    dirHandle?: FileSystemDirectoryHandle,
    options?: GrpcCallOptions,
  ): Promise<NotifyMediaReinsertedResponse> {
    const res = await this.channel.unary<
      NotifyMediaReinsertedRequest,
      NotifyMediaReinsertedResponse
    >(BackgroundProcessorMethods.NotifyMediaReinserted, req, {
      ...options,
      ...(dirHandle ? { attachments: { ...(options?.attachments ?? {}), dirHandle } } : {}),
    });
    return res.payload;
  }

  async probeMedia(
    req: ProbeMediaRequest,
    options?: GrpcCallOptions,
  ): Promise<ProbeMediaResponse> {
    const res = await this.channel.unary<ProbeMediaRequest, ProbeMediaResponse>(
      BackgroundProcessorMethods.ProbeMedia,
      req,
      options,
    );
    return res.payload;
  }

  watchJobProgress(
    req: WatchJobProgressRequest,
    options?: GrpcCallOptions,
  ): GrpcServerStream<JobProgressEvent> {
    return this.channel.serverStream<WatchJobProgressRequest, JobProgressEvent>(
      BackgroundProcessorMethods.WatchJobProgress,
      req,
      options,
    );
  }

  processPhotoStream(
    options?: GrpcCallOptions,
  ): GrpcBidiStream<PhotoWorkItem, PhotoWorkResult> {
    return this.channel.bidiStream<PhotoWorkItem, PhotoWorkResult>(
      BackgroundProcessorMethods.ProcessPhotoStream,
      options,
    );
  }

  async registerWorker(
    req: RegisterWorkerRequest,
    port: MessagePort,
    options?: GrpcCallOptions,
  ): Promise<RegisterWorkerResponse> {
    const res = await this.channel.unary<RegisterWorkerRequest, RegisterWorkerResponse>(
      BackgroundProcessorMethods.RegisterWorker,
      req,
      {
        ...options,
        attachments: { ...(options?.attachments ?? {}), port },
        transfer: [port],
      },
    );
    return res.payload;
  }

  async healthCheck(
    req: HealthCheckRequest = {},
    options?: GrpcCallOptions,
  ): Promise<HealthCheckResponse> {
    const res = await this.channel.unary<HealthCheckRequest, HealthCheckResponse>(
      BackgroundProcessorMethods.HealthCheck,
      req,
      options,
    );
    return res.payload;
  }
}

export class WorkerExecutionClient {
  constructor(readonly channel: GrpcChannel) {}

  async analyzePhoto(
    req: AnalyzePhotoRpcRequest,
    file: Blob,
    options?: GrpcCallOptions,
  ): Promise<GrpcMessageEnvelope<AnalyzePhotoRpcResponse>> {
    return this.channel.unary<AnalyzePhotoRpcRequest, AnalyzePhotoRpcResponse>(
      WorkerExecutionMethods.AnalyzePhoto,
      req,
      {
        ...options,
        attachments: { ...(options?.attachments ?? {}), file },
      },
    );
  }

  async measurePlayerSharpness(
    req: MeasurePlayerSharpnessRpcRequest,
    imageBlob: Blob,
    options?: GrpcCallOptions,
  ): Promise<MeasurePlayerSharpnessRpcResponse> {
    const res = await this.channel.unary<
      MeasurePlayerSharpnessRpcRequest,
      MeasurePlayerSharpnessRpcResponse
    >(WorkerExecutionMethods.MeasurePlayerSharpness, req, {
      ...options,
      attachments: { ...(options?.attachments ?? {}), imageBlob },
    });
    return res.payload;
  }

  async verifyPanoramicFocus(
    req: VerifyPanoramicFocusRpcRequest,
    blobs: { file?: Blob; imageBlob?: Blob },
    options?: GrpcCallOptions,
  ): Promise<VerifyPanoramicFocusRpcResponse> {
    const res = await this.channel.unary<
      VerifyPanoramicFocusRpcRequest,
      VerifyPanoramicFocusRpcResponse
    >(WorkerExecutionMethods.VerifyPanoramicFocus, req, {
      ...options,
      attachments: { ...(options?.attachments ?? {}), ...blobs },
    });
    return res.payload;
  }

  async assignBursts(
    req: AssignBurstsRpcRequest,
    options?: GrpcCallOptions,
  ): Promise<AssignBurstsRpcResponse> {
    const res = await this.channel.unary<AssignBurstsRpcRequest, AssignBurstsRpcResponse>(
      WorkerExecutionMethods.AssignBursts,
      req,
      options,
    );
    return res.payload;
  }

  async scoreAndRank(
    req: ScoreAndRankRpcRequest,
    options?: GrpcCallOptions,
  ): Promise<ScoreAndRankRpcResponse> {
    const res = await this.channel.unary<ScoreAndRankRpcRequest, ScoreAndRankRpcResponse>(
      WorkerExecutionMethods.ScoreAndRank,
      req,
      options,
    );
    return res.payload;
  }

  runPoseInference(
    req: RunPoseInferenceRpcRequest,
    imageBlob: Blob,
    options?: GrpcCallOptions,
  ): GrpcServerStream<InferenceEvent> {
    return this.channel.serverStream<RunPoseInferenceRpcRequest, InferenceEvent>(
      WorkerExecutionMethods.RunPoseInference,
      req,
      {
        ...options,
        attachments: { ...(options?.attachments ?? {}), imageBlob },
      },
    );
  }

  runSiglipInference(
    req: RunSiglipInferenceRpcRequest,
    imageBlob: Blob,
    options?: GrpcCallOptions,
  ): GrpcServerStream<InferenceEvent> {
    return this.channel.serverStream<RunSiglipInferenceRpcRequest, InferenceEvent>(
      WorkerExecutionMethods.RunSiglipInference,
      req,
      {
        ...options,
        attachments: { ...(options?.attachments ?? {}), imageBlob },
      },
    );
  }

  async heartbeat(options?: GrpcCallOptions): Promise<HeartbeatResponse> {
    const res = await this.channel.unary<HeartbeatRequest, HeartbeatResponse>(
      WorkerExecutionMethods.Heartbeat,
      { sentAtMs: Date.now() },
      options,
    );
    return res.payload;
  }
}
