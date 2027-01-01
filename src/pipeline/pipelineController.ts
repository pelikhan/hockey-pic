import {
  DEFAULT_CROP_AGGRESSIVENESS,
  type CropAggressiveness,
  type DiscoveredAsset,
  type EnhanceCropMode,
  type Layer2PoseAnalysis,
  type Layer3SemanticAnalysis,
  type MetricsWorkerAnalyzeSuccess,
  type PhotoRecord,
  type PipelineConfig,
  type PipelineProgress,
  type PortfolioConfig,
  type RankedGameOutput,
  type RosterPlayer,
  type ScoringWeights,
} from "../types";
import { layer2Limit, MAX_RECOVERY_PHOTOS } from "../lib/timeForecast";
import {
  getSharedComputeWorkerClient,
  type ComputeWorkerClient,
} from "../lib/computeWorkerClient";
import {
  applyGroupSubjectSharpness,
  fuseGroupSemanticsAndTeam,
} from "../lib/groupInteraction";
import { livePhotoFields, type OperatorFields } from "../lib/operatorEdits";
import { hasPreview, isPhotoBlurry, isSameFile } from "../lib/photoAnalysis";
import { POSE_IDENTITY_VERSION } from "../lib/poseIdentity";
import { coverageNotice, isConfirmedMatch, normalizeJerseyNumber } from "../lib/roster";
import {
  applyBurstSelectionToGroup,
  burstIdForIndex,
  getEffectiveTimestampMs,
  groupBursts,
  scanFileList,
} from "../lib/sdScanner";
import { computePhotoAutoCrop } from "../lib/smartCrop";
import { matchPhotoPlayers } from "../lib/teamJersey";
import {
  evaluatePanoramicAction,
  isActivePanoramicPhoto,
  selectPanoramicVlmAnchor,
} from "../lib/panoramicDetection";
import {
  loadDirectoryHandle,
  savePhotosBatch,
  saveSessionMeta,
} from "../lib/storage";
import {
  detectGameSessions,
  type DetectedGameSession,
} from "./gameSessions";
import {
  propagateCrossFrameHockeyIdentities,
} from "./identityPropagation";
import {
  needsJerseyRead,
} from "./recoveryPlanner";
import {
  ACTION_CHUNK_SIZE,
  CAPTURE_CHUNK_SIZE,
  CaptureOutputChunker,
  computeFocusChunkSize,
  createPreviewPhaseQueue,
  createPreviewStageNode,
  DistinctOutputChunker,
  extractDisplaySafeBlob,
  FocusOutputChunker,
  groupActionOutputsForJersey,
  groupDistinctOutputsForAction,
  groupDistinctOutputsForJerseyOcr,
  groupRecoveryOutputsForJersey,
  JERSEY_CHUNK_SIZE,
  partitionIntoChunks,
  PhaseCoordinator,
  PhaseCounter,
  PhaseQueue,
  PoseOutputChunker,
  PreviewPipelineStore,
  resolveAssetBlob,
  runPhaseGraph,
  runPhaseStage,
  runPreviewPhaseStage,
  type CaptureWindowGroupingResult,
  type PhaseStageSpec,
  type PhotoChunkItem,
  type PreviewPhaseStageSpec,
  type StageChunk,
} from "./stageChunks";
import {
  InferenceWorkerClient,
  MetricsWorkerPool,
  type WorkerLike,
} from "./workerClient";

export interface PauseController {
  isPaused: () => boolean;
  isCapturePaused: () => boolean;
  waitIfPaused: (signal: AbortSignal) => Promise<void>;
}

export function createPauseController(): {
  controller: PauseController;
  pause: () => void;
  pauseCapture: () => void;
  resume: () => void;
} {
  let paused = false;
  let capturePaused = false;
  let waiters: Array<() => void> = [];

  return {
    controller: {
      isPaused: () => paused,
      isCapturePaused: () => capturePaused,
      waitIfPaused: (signal: AbortSignal) => {
        if (signal.aborted) {
          return Promise.reject(new DOMException("Pipeline cancelled", "AbortError"));
        }
        if (!paused) return Promise.resolve();
        return new Promise<void>((resolve, reject) => {
          const onAbort = () => {
            waiters = waiters.filter((fn) => fn !== wake);
            reject(new DOMException("Pipeline cancelled", "AbortError"));
          };
          const wake = () => {
            signal.removeEventListener("abort", onAbort);
            resolve();
          };
          signal.addEventListener("abort", onAbort, { once: true });
          waiters.push(wake);
        });
      },
    },
    pause: () => {
      paused = true;
    },
    pauseCapture: () => {
      // Capture closes its output for this run. Resuming it uses a new run.
      capturePaused = true;
    },
    resume: () => {
      paused = false;
      const toWake = waiters;
      waiters = [];
      for (const fn of toWake) fn();
    },
  };
}

export interface PipelineRuntimeHooks {
  createMetricsWorker?: () => WorkerLike;
  createInferenceWorker?: () => WorkerLike;
  computeClient?: ComputeWorkerClient;
  persistToIndexedDb?: boolean;
  /** Optional in-memory override for tests running without IndexedDB. */
  memoryBlobs?: {
    thumbnails: Map<string, Blob>;
    previews: Map<string, Blob>;
  };
}

export interface DiscoveryResult {
  assets: DiscoveredAsset[];
  assetMap: Map<string, DiscoveredAsset>;
  games: DetectedGameSession[];
  initialPhotos: PhotoRecord[];
}

export function buildInitialPhotoRecord(
  asset: DiscoveredAsset,
  sessionId: string,
): PhotoRecord {
  return {
    id: asset.id,
    sessionId,
    stemKey: asset.stemKey,
    fileName: asset.fileName,
    rawFileName: asset.rawFileName ?? null,
    relativePath: asset.relativePath,
    fingerprint: `${asset.relativePath}:${asset.fileSize}:${asset.lastModified}`,
    fileSize: asset.fileSize,
    lastModified: asset.lastModified,
    stageStatus: "discovered",
    burstId: asset.id,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: asset.lastModified,
      exposureTimeSec: null,
      shutterLabel: null,
      fNumber: null,
      iso: null,
      focalLengthMm: null,
      orientation: 1,
      cameraModel: null,
      width: null,
      height: null,
    },
    layer1: null,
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

export function buildDiscoveryResult(
  assets: DiscoveredAsset[],
  sessionId: string,
  existingById?: Map<string, PhotoRecord>,
): DiscoveryResult {
  const assetMap = new Map<string, DiscoveredAsset>();
  for (const asset of assets) {
    assetMap.set(asset.id, asset);
  }

  const knownPhoto = (asset: DiscoveredAsset) => {
    const prev = existingById?.get(asset.id);
    return prev && !asset.cachedIdentityMismatch && isSameFile(prev, asset) ? prev : undefined;
  };

  const games = detectGameSessions(
    assets.map((asset) => ({
      id: asset.id,
      fileName: asset.fileName,
      relativePath: asset.relativePath,
      // Saved photos stay in their game.
      lastModified: knownPhoto(asset)?.cameraLastModified ?? asset.lastModified,
      sizeBytes: asset.fileSize,
    })),
  );

  const initialPhotos = assets.map((asset) => {
    const prev = knownPhoto(asset);
    return prev
      ? { ...prev, sessionId, lastModified: asset.lastModified }
      : buildInitialPhotoRecord(asset, sessionId);
  });
  const byId = new Map(initialPhotos.map((p) => [p.id, p]));
  for (const game of games) {
    for (const id of game.photoIds) {
      const photo = byId.get(id)!;
      photo.learningGameId ??= `game-${game.startTimeMs}`;
    }
  }

  return { assets, assetMap, games, initialPhotos };
}

export async function discoverAssetsFromDirectory(
  dirHandle: FileSystemDirectoryHandle,
  sessionId: string,
  onProgress?: (count: number) => void,
  existingById?: Map<string, PhotoRecord>,
  computeClient: ComputeWorkerClient = getSharedComputeWorkerClient(),
): Promise<DiscoveryResult> {
  const verifyCached = new Map([...existingById?.values() ?? []].filter((p) => p.learningId)
    .map(({ id, fileSize, lastModified, learningId }) => [id, { fileSize, lastModified, learningId }]));
  const assets = await computeClient.scanDirectory(dirHandle, onProgress, verifyCached);
  return buildDiscoveryResult(assets, sessionId, existingById);
}

export async function discoverAssetsFromFiles(
  files: File[],
  sessionId: string,
  existingById?: Map<string, PhotoRecord>,
): Promise<DiscoveryResult> {
  const assets = await scanFileList(files);
  return buildDiscoveryResult(assets, sessionId, existingById);
}

const MAX_VLM_FAILURES = 3;

export function createInitialProgress(totalDiscovered = 0): PipelineProgress {
  return {
    phase: "idle",
    message: totalDiscovered > 0 ? `Ready to rank ${totalDiscovered.toLocaleString()} photos` : "Open a Canon SD card or folder to begin",
    totalDiscovered,
    layer1Completed: 0,
    layer2Completed: 0,
    layer2Total: 0,
    playerSharpCompleted: 0,
    playerSharpTotal: 0,
    playerSharpSurvivors: 0,
    distinctCompleted: 0,
    distinctSurvivors: 0,
    distinctDuplicates: 0,
    layer3Completed: 0,
    layer3Total: 0,
    selectedCount: 0,
    modelDownloadPercent: null,
    activeModelLabel: null,
    startedAtMs: null,
    elapsedMs: 0,
  };
}

export function createCancelledProgress(prev: PipelineProgress): PipelineProgress {
  return {
    ...prev,
    phase: "idle",
    modelDownloadPercent: null,
    activeModelLabel: null,
    errorDetail: undefined,
    message: "Pipeline cancelled. Partial progress is saved.",
  };
}

export interface RunPipelineParams {
  collectIdentity?: boolean;
  sessionId: string;
  sourceName: string;
  photos: PhotoRecord[];
  assetMap: Map<string, DiscoveredAsset>;
  roster: RosterPlayer[];
  pipelineConfig: PipelineConfig;
  scoringWeights: ScoringWeights;
  portfolioConfig: PortfolioConfig;
  enhanceCropMode?: EnhanceCropMode;
  cropAggressiveness?: CropAggressiveness;
  signal: AbortSignal;
  pauseController: PauseController;
  onProgress: (progress: PipelineProgress, photosPerSecond?: number) => void;
  onRankedSnapshot: (ranked: RankedGameOutput) => void;
  /** Latest changed records between ranked snapshots, batched for live review. */
  onLivePhotos?: (photos: PhotoRecord[]) => void;
  /** Publish the subset for review while its remaining analysis drains. */
  onCapturePaused?: (photos: PhotoRecord[]) => void;
  /**
   * Called synchronously when `signal` aborts with a snapshot of all completed
   * working photos so the UI can preserve partial progress immediately without
   * waiting for off-thread ranking cleanup.
   */
  onCancelPhotos?: (photos: PhotoRecord[]) => void;
  /** Called after each photo finishes a layer. Do not keep the record: copy it. */
  onPhotoProcessed?: (photo: Readonly<PhotoRecord>) => void;
  /**
   * Read edits and saved file details from the UI before checkpointing or ranking.
   */
  getOperatorFields?: (photoId: string) => PhotoRecord | OperatorFields | undefined;
  hooks?: PipelineRuntimeHooks;
}

function defaultCreateMetricsWorker(): WorkerLike {
  return new Worker(new URL("../workers/metricsWorker.ts", import.meta.url), {
    type: "module",
  }) as unknown as WorkerLike;
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) {
    throw new DOMException("Pipeline cancelled", "AbortError");
  }
}

export async function runLayeredPipeline(
  params: RunPipelineParams,
): Promise<RankedGameOutput> {
  const {
    sessionId,
    sourceName,
    assetMap,
    roster,
    pipelineConfig,
    scoringWeights,
    portfolioConfig,
    enhanceCropMode = "original",
    cropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
    signal,
    pauseController,
    onProgress,
    onRankedSnapshot,
    onLivePhotos,
    onCancelPhotos,
    onPhotoProcessed,
    getOperatorFields,
    hooks,
  } = params;

  const persistToIdb = hooks?.persistToIndexedDb !== false;
  const startedAtMs = Date.now();
  let workingPhotos = params.photos.map((p) => ({ ...p }));
  const photoById = new Map<string, PhotoRecord>();
  for (const p of workingPhotos) {
    photoById.set(p.id, p);
  }

  const liveById = new Map<string, PhotoRecord>();
  let liveTimer: ReturnType<typeof setTimeout> | undefined;
  const clearLivePhotos = () => {
    clearTimeout(liveTimer);
    liveTimer = undefined;
    liveById.clear();
  };
  const flushLivePhotos = () => {
    const photos = Array.from(liveById.values(), (photo) => ({ ...photo }));
    clearLivePhotos();
    if (photos.length > 0 && !signal.aborted) onLivePhotos?.(photos);
  };
  const queueLivePhoto = (photo: PhotoRecord) => {
    if (!onLivePhotos) return;
    liveById.set(photo.id, photo);
    liveTimer ??= setTimeout(flushLivePhotos, 1000);
  };
  const reportPhotoProcessed = (photo: PhotoRecord) => {
    queueLivePhoto(photo);
    onPhotoProcessed?.(photo);
  };
  const publishRankedSnapshot = (ranked: RankedGameOutput) => {
    clearLivePhotos();
    onRankedSnapshot(ranked);
  };

  let progress: PipelineProgress = {
    ...createInitialProgress(workingPhotos.length),
    phase: "scanning",
    message: "Reading photos...",
    startedAtMs,
  };

  const emitProgress = (
    patch: Partial<PipelineProgress>,
    photosPerSecond?: number,
  ) => {
    if (signal.aborted) return;
    progress = {
      ...progress,
      ...patch,
      elapsedMs: Date.now() - startedAtMs,
    };
    onProgress(progress, photosPerSecond);
  };

  const previewStore = new PreviewPipelineStore({
    assetMap,
    memoryBlobs: hooks?.memoryBlobs,
    persistToIdb,
  });

  const syncOperatorEdits = (batch: PhotoRecord[]) => {
    if (!getOperatorFields) return;
    for (const photo of batch) {
      const latest = getOperatorFields(photo.id);
      if (!latest) continue;
      const reassigned =
        latest.manualJerseyNumber !== photo.manualJerseyNumber ||
        latest.manualPlayerName !== photo.manualPlayerName;
      Object.assign(photo, livePhotoFields(photo, latest));
      if (reassigned) {
        photo.matchedPlayers = matchPhotoPlayers(photo, roster, pipelineConfig.targetTeamName);
      }
    }
  };

  const computeClient = hooks?.computeClient ?? getSharedComputeWorkerClient();

  const rankWorkingPhotos = async (): Promise<RankedGameOutput> => {
    syncOperatorEdits(workingPhotos);
    return computeClient.scoreAndRank({
      photos: workingPhotos,
      weights: scoringWeights,
      roster,
      portfolioConfig,
      targetTeamName: pipelineConfig.targetTeamName,
    });
  };

  const createdAtMs = Date.now();
  let poseCorpusVersion: number | undefined;
  let learnedPosePlayers: number | undefined;
  let poseInferredCount: number | undefined;

  const persistCheckpoint = async (batch: PhotoRecord[], phase = progress.phase) => {
    coordinator.clearDirty(batch);
    if (!persistToIdb || batch.length === 0) return;
    syncOperatorEdits(batch);
    await savePhotosBatch(batch).catch(() => {});
    await saveSessionMeta({
      id: sessionId,
      name: sourceName,
      sourceFolderName: sourceName,
      totalPhotos: params.photos.length,
      capturePaused: progress.capturePaused,
      selectedCount: workingPhotos.filter((p) => p.selectedForGame).length,
      phase,
      poseCorpusVersion,
      learnedPosePlayers,
      poseInferredCount,
      createdAtMs,
      updatedAtMs: Date.now(),
    }).catch(() => {});
  };

  const flushUnflushedInBackground = (phase: PipelineProgress["phase"]) => {
    const pending = coordinator.takeDirtyPhotos();
    if (pending.length === 0) return;
    void persistCheckpoint(pending, phase);
  };

  const metricsPool = new MetricsWorkerPool(
    hooks?.createMetricsWorker ?? defaultCreateMetricsWorker,
  );
  const inferenceClient = new InferenceWorkerClient(
    hooks?.createInferenceWorker,
    (modelId, percent, statusText) => {
      emitProgress({
        modelDownloadPercent: Math.round(percent),
        activeModelLabel: `${modelId} (${statusText})`,
      });
    },
  );

  let abortHandled = false;
  const onAbort = () => {
    if (abortHandled) return;
    abortHandled = true;
    clearLivePhotos();
    metricsPool.terminate();
    inferenceClient.terminate();
    if (onCancelPhotos) {
      syncOperatorEdits(workingPhotos);
      onCancelPhotos(workingPhotos.map((p) => ({ ...p })));
    }
  };
  signal.addEventListener("abort", onAbort, { once: true });

  // Share one pause/resume transition across the read, inference and metrics lanes.
  let resuming: Promise<void> | undefined;
  const waitForResuming = (activeSignal: AbortSignal) => {
    if (!resuming || activeSignal === signal) return resuming;
    return new Promise<void>((resolve, reject) => {
      const onStageAbort = () => reject(new DOMException("Pipeline cancelled", "AbortError"));
      if (activeSignal.aborted) {
        onStageAbort();
        return;
      }
      activeSignal.addEventListener("abort", onStageAbort, { once: true });
      resuming!.then(
        () => {
          activeSignal.removeEventListener("abort", onStageAbort);
          resolve();
        },
        (err) => {
          activeSignal.removeEventListener("abort", onStageAbort);
          reject(err);
        },
      );
    });
  };
  const waitToDispatch = async (activeSignal: AbortSignal = signal) => {
    throwIfAborted(activeSignal);
    if (pauseController.isPaused()) {
      flushUnflushedInBackground("paused");
      if (!resuming) {
        const { phase, message } = progress;
        metricsPool.setPaused(true);
        emitProgress({ phase: "paused", message: `Paused. ${message}` });
        resuming = pauseController.waitIfPaused(signal).then(() => {
          resuming = undefined;
          coordinator.resetAllMeters();
          emitProgress({ phase, message });
          metricsPool.setPaused(false);
        });
      }
      await waitForResuming(activeSignal);
      throwIfAborted(activeSignal);
    }
  };

  const coordinator = new PhaseCoordinator({
    signal,
    pauseController,
    waitToDispatch,
    checkpointBatchSize: 12,
    persistBatch: (batch) => persistCheckpoint(batch),
  });

  try {
    if (signal.aborted) {
      onAbort();
      throw new DOMException("Pipeline cancelled", "AbortError");
    }

    // Models fall back to pixel estimates instead of failing a photo, so record every
    // fallback and error here; otherwise a broken model looks like a working one.
    type SemanticModel = "pose" | "siglip" | "jersey_ocr" | "vlm";
    const modelProblems = new Map<SemanticModel, { count: number; reason: string }>();
    const noteModelProblem = (model: SemanticModel, reason: unknown) => {
      const text = reason instanceof Error ? reason.message : String(reason);
      const entry = modelProblems.get(model);
      if (entry) entry.count += 1;
      else modelProblems.set(model, { count: 1, reason: text || "unknown error" });
    };
    const modelProblemText: Record<SemanticModel, [string, string]> = {
      pose: ["Pose model failed on", "pixel estimate used"],
      siglip: ["Action scoring model failed on", "pixel estimate used"],
      jersey_ocr: ["Fast jersey OCR failed on", "escalating to VLM"],
      vlm: ["Jersey reader failed on", "jersey not read"],
    };
    const describeModelProblem = (model: SemanticModel) => {
      const entry = modelProblems.get(model);
      if (!entry) return "";
      const [failed, outcome] = modelProblemText[model];
      const photos = entry.count === 1 ? "photo" : "photos";
      return `${failed} ${entry.count.toLocaleString()} ${photos} (${outcome}): ${entry.reason}`;
    };
    const withModelProblem = (message: string, model: SemanticModel) => {
      const problem = describeModelProblem(model);
      return problem ? `${message} · ${problem}` : message;
    };

    // -------------------------------------------------------------------------
    // Capture -> Pose & Eyes -> Player Sharp -> Distinct run concurrently.
    // -------------------------------------------------------------------------
    syncOperatorEdits(workingPhotos);
    // Align Capture window order with FocusOutputChunker's chronological order so
    // out-of-order paths/mtimes (e.g. Canon folder rollovers) never stall Distinct streaming.
    workingPhotos.sort(
      (a, b) =>
        getEffectiveTimestampMs(a) - getEffectiveTimestampMs(b) ||
        a.relativePath.localeCompare(b.relativePath),
    );
    const layer2Cap = layer2Limit(workingPhotos.length, pipelineConfig, portfolioConfig);

    const applyPlayerGate = (photo: PhotoRecord) => {
      const blurry = isPhotoBlurry(photo, portfolioConfig.minSharpnessGate);
      photo.stageStatus = blurry ? "rejected_blur" : photo.layer3 ? "layer3_scored" : "layer2_scored";
      return !blurry;
    };

    // Partition photos by already-completed work so resumed runs skip finished stages
    // without blocking downstream stages on new Capture reads.
    const cachedPoses = workingPhotos.filter((p) => hasPreview(p) && p.layer2 !== null);
    const pendingCachedFocus = cachedPoses.filter((p) => !p.layer2?.playerSharpnessChecked);
    const pendingLayer1 = workingPhotos.filter((p) => p.layer1 === null);

    let cachedSharpSurvivors = 0;
    for (const photo of cachedPoses) {
      if (!photo.layer2?.playerSharpnessChecked) continue;
      const previousStatus = photo.stageStatus;
      if (applyPlayerGate(photo)) cachedSharpSurvivors += 1;
      if (previousStatus !== photo.stageStatus) queueLivePhoto(photo);
    }

    const captureChunker = new CaptureOutputChunker(
      workingPhotos,
      layer2Cap,
      CAPTURE_CHUNK_SIZE,
    );

    const initialLayer1Done = workingPhotos.length - pendingLayer1.length;
    const initialCachedChecked = cachedPoses.length - pendingCachedFocus.length;
    let layer1Done = initialLayer1Done;

    // Consistent conservation counters across Pose & Eyes, Player Sharp, Distinct, and Action.
    const poseCounter = new PhaseCounter({
      queued: cachedPoses.length,
      kept: cachedPoses.length,
      plannedTotal: cachedPoses.length + captureChunker.expectedPoseTotal,
    });
    const focusCounter = new PhaseCounter({
      queued: cachedPoses.length,
      kept: cachedSharpSurvivors,
      workerDropped: initialCachedChecked - cachedSharpSurvivors,
      plannedTotal: cachedPoses.length + captureChunker.expectedPoseTotal,
    });
    const getPoseWorkerDropped = () => poseCounter.completed - poseCounter.kept;
    const getPlayerSharpTotal = () =>
      Math.max(focusCounter.queued, poseCounter.queued - getPoseWorkerDropped());
    const getPlayerSharpPlannedTotal = () =>
      Math.max(getPlayerSharpTotal(), poseCounter.plannedTotal - getPoseWorkerDropped());

    let distinctSurvivors = 0;
    let distinctDuplicates = 0;
    const getDistinctCompleted = () => distinctSurvivors + distinctDuplicates;
    const getDistinctTotal = () => Math.max(getDistinctCompleted(), focusCounter.kept);

    const poseAndFocusCounts = () => ({
      layer2Completed: poseCounter.completed,
      layer2Total: poseCounter.queued,
      layer2PlannedTotal: poseCounter.plannedTotal,
      poseSurvivors: poseCounter.kept,
      poseSkipped: poseCounter.dropped,
      playerSharpCompleted: focusCounter.completed,
      playerSharpTotal: getPlayerSharpTotal(),
      playerSharpPlannedTotal: getPlayerSharpPlannedTotal(),
      playerSharpSurvivors: focusCounter.kept,
      distinctTotal: getDistinctTotal(),
    });

    let captureDone = pendingLayer1.length === 0;
    let poseDone = captureDone && captureChunker.expectedPoseTotal === 0;
    let focusDone = poseDone && pendingCachedFocus.length === 0;
    let distinctDone = false;

    const ocrModelId = pipelineConfig.jerseyOcrModelId?.trim() || "";
    const ocrEnabled = Boolean(ocrModelId) && roster.length > 0;

    const activeGraphPhase = (): PipelineProgress["phase"] => {
      if (!captureDone) return "scanning";
      if (!poseDone) return "layer2_pose";
      if (!focusDone) return "layer2_player_sharp";
      if (!distinctDone) return "grouping_bursts";
      return ocrEnabled ? "layer3_jersey_ocr" : "layer3_siglip";
    };
    const jerseyOcrAttemptedIds = new Set<string>();
    let jerseyOcrStreamQueued = 0;
    let jerseyOcrStreamCompleted = 0;
    let jerseyOcrStreamRetracted = 0;
    let jerseyOcrResolvedCount = workingPhotos.filter((photo) => photo.layer3?.vlmAnalyzed).length;

    const initialScoredNonPicks = workingPhotos.filter(
      (photo) =>
        photo.operatorDecision !== "reject" &&
        photo.operatorDecision !== "pick" &&
        photo.layer3?.siglipActionScore != null,
    ).length;
    let layer3SurvivorsCount = workingPhotos.filter(
      (photo) =>
        hasPreview(photo) &&
        photo.layer2 !== null &&
        !isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) &&
        photo.stageStatus !== "burst_duplicate" &&
        photo.layer3?.siglipActionScore != null,
    ).length;
    let actionStreamQueued = 0;
    let actionStreamCompleted = 0;
    let actionStreamRetracted = 0;

    const distinctChunker = new DistinctOutputChunker({
      totalPhotos: workingPhotos.length,
      pipelineConfig,
      portfolioConfig,
      alreadyScoredNonPicks: ocrEnabled ? 0 : initialScoredNonPicks,
      chunkSize: ocrEnabled ? JERSEY_CHUNK_SIZE : ACTION_CHUNK_SIZE,
    });

    const jerseyOcrStreamCounts = () => {
      if (!ocrEnabled || (jerseyOcrStreamQueued === 0 && jerseyOcrStreamCompleted === 0)) {
        return {};
      }
      const liveTotal = Math.max(
        jerseyOcrStreamCompleted,
        jerseyOcrStreamQueued - jerseyOcrStreamRetracted,
      );
      const maxOcrBudget = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
      const plannedTotal = distinctDone
        ? liveTotal
        : Math.max(liveTotal, Math.min(getPlayerSharpPlannedTotal(), maxOcrBudget));
      return {
        jerseyOcrCompleted: jerseyOcrStreamCompleted,
        jerseyOcrTotal: liveTotal,
        jerseyOcrPlannedTotal: plannedTotal,
        jerseyOcrResolved: jerseyOcrResolvedCount,
      };
    };

    const actionStreamCounts = () => {
      if (actionStreamQueued === 0 && actionStreamCompleted === 0) return {};
      const liveTotal = Math.max(
        actionStreamCompleted,
        actionStreamQueued - actionStreamRetracted,
      );
      const maxActionBudget = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
      const plannedTotal = distinctDone
        ? liveTotal
        : Math.max(liveTotal, Math.min(getPlayerSharpPlannedTotal(), maxActionBudget));
      return {
        layer3Completed: actionStreamCompleted,
        layer3Total: liveTotal,
        layer3PlannedTotal: plannedTotal,
        layer3Survivors: layer3SurvivorsCount,
        layer3Dropped: distinctChunker.skippedSurvivorCount + actionStreamRetracted,
      };
    };

    const emitPreDistinctProgress = (
      stage: "capture" | "pose" | "focus",
      speed?: number,
      clearModelDownload = false,
    ) => {
      if (resuming) return;
      const phase = activeGraphPhase();
      const speedMatchesPhase =
        (phase === "scanning" && stage === "capture") ||
        (phase === "layer2_pose" && stage === "pose") ||
        (phase === "layer2_player_sharp" && stage === "focus");
      const l2Done = poseCounter.completed;
      const l2Total = poseCounter.queued;
      const psCompleted = focusCounter.completed;
      const psTotal = getPlayerSharpTotal();
      let message: string;
      if (phase === "scanning") {
        const downstreamActive =
          l2Done > cachedPoses.length || psCompleted > initialCachedChecked;
        message = downstreamActive
          ? withModelProblem(
              `Read ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} · Pose ${l2Done.toLocaleString()} / ${l2Total.toLocaleString()} · Player sharp ${psCompleted.toLocaleString()} / ${psTotal.toLocaleString()}`,
              "pose",
            )
          : `Read ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} photos`;
      } else if (phase === "layer2_pose") {
        message = withModelProblem(
          `Layer 2 pose: ${l2Done.toLocaleString()} / ${l2Total.toLocaleString()} · Player sharp: ${psCompleted.toLocaleString()} / ${psTotal.toLocaleString()}`,
          "pose",
        );
      } else if (phase === "layer2_player_sharp") {
        message = `Player sharp: ${psCompleted.toLocaleString()} / ${psTotal.toLocaleString()} (${focusCounter.kept.toLocaleString()} kept)`;
      } else if (phase === "grouping_bursts") {
        message = "Choosing distinct photos from each burst...";
      } else if (phase === "layer3_jersey_ocr") {
        message = withModelProblem(
          `Fast jersey OCR: ${jerseyOcrStreamCompleted.toLocaleString()} / ${Math.max(jerseyOcrStreamCompleted, jerseyOcrStreamQueued - jerseyOcrStreamRetracted).toLocaleString()}`,
          "jersey_ocr",
        );
      } else {
        message = withModelProblem(
          `Scoring action and portraits: ${actionStreamCompleted.toLocaleString()} / ${Math.max(actionStreamCompleted, actionStreamQueued - actionStreamRetracted).toLocaleString()}`,
          "siglip",
        );
      }
      emitProgress(
        {
          phase,
          layer1Completed: layer1Done,
          ...poseAndFocusCounts(),
          ...jerseyOcrStreamCounts(),
          ...actionStreamCounts(),
          ...(clearModelDownload ? { modelDownloadPercent: null, activeModelLabel: null } : {}),
          message,
        },
        speedMatchesPhase ? speed : undefined,
      );
    };

    emitProgress({
      phase: "scanning",
      layer1Completed: layer1Done,
      ...poseAndFocusCounts(),
      message: `Reading ${workingPhotos.length.toLocaleString()} photos...`,
    });

    coordinator.resetAllMeters();
    coordinator.meterFor("capture").add(layer1Done);

    const applyLayer2PoseResult = (
      photo: PhotoRecord,
      analysis: Layer2PoseAnalysis,
    ) => {
      photo.layer2 = analysis;
      photo.panoramicAction = evaluatePanoramicAction(photo);
      photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode, cropAggressiveness);
      if (photo.stageStatus !== "layer3_scored") {
        photo.stageStatus = "layer2_scored";
      }
    };

    const evaluatePlayerSharpness = async (
      photo: PhotoRecord,
      previewBlob: Blob | null,
      activeSignal: AbortSignal,
    ): Promise<void> => {
      throwIfAborted(activeSignal);
      const l2 = photo.layer2;
      if (!l2 || l2.playerSharpnessChecked) return;

      if (
        l2.playerCount > 0 &&
        l2.primarySubjectBox &&
        l2.primaryKeypoints &&
        l2.primaryKeypoints.length > 0 &&
        previewBlob
      ) {
        try {
          const groupSubjects =
            l2.groupInteraction && l2.groupInteraction.subjects.length >= 2
              ? l2.groupInteraction.subjects.map((sub) => ({
                  subjectId: sub.subjectId,
                  box: sub.box,
                  eyeFocusBox: sub.eyeFocusBox,
                  keypoints: sub.keypoints,
                  eyesVisible: sub.visibility.eyesVisible,
                  framingType: sub.visibility.framingType,
                }))
              : undefined;
          const measured = await metricsPool.measurePlayerSharpness({
            photoId: photo.id,
            imageBlob: previewBlob,
            primarySubjectBox: l2.primarySubjectBox,
            eyeFocusBox: l2.eyeFocusBox,
            primaryKeypoints: l2.primaryKeypoints,
            eyesVisible: l2.eyesVisible,
            framingType: l2.framingType,
            ...(groupSubjects ? { groupSubjects } : {}),
            signal: activeSignal,
          });
          throwIfAborted(activeSignal);
          const updatedGroup = applyGroupSubjectSharpness(
            l2.groupInteraction,
            measured.groupSubjectSharpness,
            portfolioConfig.minSharpnessGate,
          );
          photo.layer2 = {
            ...l2,
            ...(updatedGroup ? { groupInteraction: updatedGroup } : {}),
            subjectSharpnessScore: measured.subjectSharpnessScore,
            subjectBackgroundBlurRatio: measured.subjectBackgroundBlurRatio,
            playerSharpnessScore: measured.playerSharpnessScore,
            headSharpnessScore: measured.headSharpnessScore,
            eyeDetailScore: measured.eyeDetailScore,
            torsoSharpnessScore: measured.torsoSharpnessScore,
            subjectFocusRatio: measured.subjectFocusRatio,
            playerFocusQuality: measured.playerFocusQuality,
            playerSharpnessChecked: true,
          };
        } catch (err) {
          if (activeSignal.aborted) throw err;
          photo.layer2 = { ...l2, playerSharpnessChecked: true };
        }
      } else {
        photo.layer2 = { ...l2, playerSharpnessChecked: true };
      }

      photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode, cropAggressiveness);
    };

    const emptyLayer3: Layer3SemanticAnalysis = {
      siglipActionScore: null,
      siglipPortraitScore: null,
      siglipFramingScore: null,
      vlmAnalyzed: false,
      detectedPlayers: [],
      actions: [],
      caption: "",
      vlmCoolnessScore: null,
      vlmFaceEyesVisible: null,
      needsJerseyReview: false,
      modelUsed: null,
    };

    const needsRead = (photo: PhotoRecord) =>
      needsJerseyRead(photo, portfolioConfig.minSharpnessGate);

    // A model that fails on several photos in a row does not work on this Mac, so the
    // run stops using it and says so instead of failing on every finalist.
    let vlmFailuresInARow = 0;
    let vlmError = "";
    let unread = 0;
    let ocrFailuresInARow = 0;
    const MAX_OCR_FAILURES = 2;
    const vlmHasStopped = () => vlmFailuresInARow >= MAX_VLM_FAILURES;
    const ocrHasStopped = () => ocrFailuresInARow >= MAX_OCR_FAILURES;

    const analyzeWithModel = async (
      photo: PhotoRecord,
      model: SemanticModel,
      prefetchedBlob: Blob | null,
      activeSignal: AbortSignal,
    ) => {
      const previewBlob =
        prefetchedBlob ?? (await previewStore.loadPreview(photo.id, photo.fileName));
      throwIfAborted(activeSignal);
      syncOperatorEdits([photo]);
      if (!previewBlob || photo.operatorDecision === "reject") return false;
      if ((model === "vlm" || model === "jersey_ocr") && !needsRead(photo)) return false;

      let layer3 = photo.layer3 ?? emptyLayer3;
      let ocrResolved = false;
      let ocrFailed = false;
      try {
        if (model === "siglip") {
          const scores = await inferenceClient.runLayer3Siglip(
            photo.id,
            previewBlob,
            pipelineConfig.siglipModelId,
            activeSignal,
          );
          throwIfAborted(activeSignal);
          if (scores.siglipFallbackReason) {
            noteModelProblem("siglip", scores.siglipFallbackReason);
          }
          layer3 = { ...layer3, ...scores };
        } else if (model === "jersey_ocr") {
          const vlmAnchor = selectPanoramicVlmAnchor(photo);
          const anchorPose =
            vlmAnchor?.detectionIndex !== undefined
              ? photo.layer2?.candidatePoses?.find(
                  (c) => c.detectionIndex === vlmAnchor.detectionIndex,
                )
              : undefined;
          const primaryKeypoints =
            anchorPose?.keypoints ??
            (vlmAnchor ? null : photo.layer2?.primaryKeypoints ?? null);
          const primarySubjectBox =
            vlmAnchor?.box ?? photo.layer2?.primarySubjectBox ?? null;

          const ocrResult = await inferenceClient.runLayer3JerseyOcr(
            {
              photoId: photo.id,
              imageBlob: previewBlob,
              jerseyCropBox: vlmAnchor?.box ?? photo.layer2?.jerseyCropBox ?? null,
              primaryKeypoints,
              primarySubjectBox,
              gameJersey: photo.teamJersey
                ? {
                    team: photo.teamJersey,
                    mainPlayer: vlmAnchor?.jerseyColor ?? photo.layer2?.jerseyColor ?? null,
                  }
                : null,
              config: pipelineConfig,
              rosterHint: roster,
            },
            activeSignal,
          );
          throwIfAborted(activeSignal);
          ocrFailuresInARow = 0;

          if (ocrResult.resolved) {
            ocrResolved = true;
            layer3 = {
              ...layer3,
              ...ocrResult.semantic,
            };
          } else if (
            ocrResult.semantic.partialObservations &&
            ocrResult.semantic.partialObservations.length > 0
          ) {
            layer3 = {
              ...layer3,
              partialObservations: [
                ...(layer3.partialObservations ?? []),
                ...ocrResult.semantic.partialObservations,
              ],
            };
          }
        } else {
          const vlmAnchor = selectPanoramicVlmAnchor(photo);
          const anchorPose =
            vlmAnchor?.detectionIndex !== undefined
              ? photo.layer2?.candidatePoses?.find(
                  (c) => c.detectionIndex === vlmAnchor.detectionIndex,
                )
              : undefined;
          const primaryKeypoints =
            anchorPose?.keypoints ??
            (vlmAnchor ? null : photo.layer2?.primaryKeypoints ?? null);
          const primarySubjectBox =
            vlmAnchor?.box ?? photo.layer2?.primarySubjectBox ?? null;

          const semantic = await inferenceClient.runLayer3Vlm(
            {
              photoId: photo.id,
              imageBlob: previewBlob,
              jerseyCropBox: vlmAnchor?.box ?? photo.layer2?.jerseyCropBox ?? null,
              primaryKeypoints,
              primarySubjectBox,
              gameJersey: photo.teamJersey
                ? {
                    team: photo.teamJersey,
                    mainPlayer: vlmAnchor?.jerseyColor ?? photo.layer2?.jerseyColor ?? null,
                  }
                : null,
              config: pipelineConfig,
              rosterHint: roster,
            },
            activeSignal,
          );
          throwIfAborted(activeSignal);

          // Anchor partial-observation boxes to Layer 2 detections so multi-player
          // pan-compensated burst tracklets associate occluded digits/nameplates cleanly.
          const anchoredPartialObs =
            semantic.partialObservations && semantic.partialObservations.length > 0 && photo.layer2
              ? (() => {
                  const otherBoxes = (photo.layer2.otherPlayerBoxes ?? []).filter(
                    (entry) => !entry.isReferee,
                  );
                  const nonPrimaryCount = semantic.detectedPlayers.filter(
                    (p) => !p.isPrimary,
                  ).length;
                  return semantic.partialObservations.map((obs) => {
                    if (obs.box) return obs;
                    if (obs.isPrimary && primarySubjectBox) {
                      return { ...obs, box: primarySubjectBox };
                    }
                    if (
                      !obs.isPrimary &&
                      otherBoxes.length === 1 &&
                      nonPrimaryCount <= 1
                    ) {
                      return { ...obs, box: otherBoxes[0]!.box };
                    }
                    return obs;
                  });
                })()
              : semantic.partialObservations;

          layer3 = {
            ...layer3,
            ...semantic,
            ...(anchoredPartialObs ? { partialObservations: anchoredPartialObs } : {}),
          };
          vlmFailuresInARow = 0;
        }
      } catch (error) {
        if (activeSignal.aborted) throw error;
        // Keep the scores from the other layers if one model fails on a photo.
        if (model === "jersey_ocr") {
          noteModelProblem("jersey_ocr", error);
          ocrFailuresInARow += 1;
          ocrFailed = true;
        } else {
          noteModelProblem(model, error);
          if (model === "vlm") {
            vlmFailuresInARow += 1;
            unread += 1;
            vlmError = error instanceof Error ? error.message : String(error);
          }
        }
      }

      if (model === "jersey_ocr" && ocrFailed) {
        return false;
      }

      if (model === "jersey_ocr" && !ocrResolved) {
        if (layer3 !== photo.layer3) {
          photo.layer3 = layer3;
          coordinator.markDirty(photo);
        }
        return true;
      }

      photo.layer3 = layer3;
      if (model === "vlm" || (model === "jersey_ocr" && ocrResolved)) {
        photo.matchedPlayers = matchPhotoPlayers(photo, roster, pipelineConfig.targetTeamName);
      }
      if (photo.layer2?.groupInteraction) {
        photo.layer2 = {
          ...photo.layer2,
          groupInteraction: fuseGroupSemanticsAndTeam(photo, {
            targetTeamName: pipelineConfig.targetTeamName,
            minSharpnessGate: portfolioConfig.minSharpnessGate,
          }),
        };
      }
      if (photo.layer2) {
        photo.panoramicAction = evaluatePanoramicAction(photo);
        photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode, cropAggressiveness);
      }
      photo.stageStatus = "layer3_scored";
      coordinator.markDirty(photo);
      reportPhotoProcessed(photo);
      return true;
    };

    // Separate dedicated per-phase queues decouple every stage's execution and completion:
    // - Capture, Pose, Player Sharp, Distinct, and Jersey OCR / Action each pull from their
    //   own `PhaseQueue` so completing (or pausing) Capture never stops or drops downstream work.
    // - Preview-carrying queues (`poseQueue`, `playerSharpQueue`) keep only a tiny inline Blob
    //   window in RAM and evict excess inline references to `PreviewPipelineStore` (LRU + IDB),
    //   so upstream stages never block on slower downstream models even on 10,000+ photo cards.
    // - Multi-producer queues (`distinctQueue`) track every upstream producer explicitly and
    //   close only once ALL upstream producers have finished and every queued chunk is drained.
    const focusChunkSize = computeFocusChunkSize(metricsPool.size);
    const poseQueue = createPreviewPhaseQueue("pose");
    const playerSharpQueue = createPreviewPhaseQueue("player_sharp");
    const distinctQueue = new PhaseQueue<PhotoRecord[]>({ name: "distinct" });
    const downstreamQueue = new PhaseQueue<PhotoRecord[]>({
      name: ocrEnabled ? "jersey_ocr" : "action",
    });

    const captureToPose = poseQueue.openProducer("capture");
    const captureToDistinct = distinctQueue.openProducer("capture");
    const poseToFocus = playerSharpQueue.openProducer("pose");
    const poseToDistinct = distinctQueue.openProducer("pose");
    const focusToDistinct = distinctQueue.openProducer("player_sharp");
    const distinctToDownstream = downstreamQueue.openProducer("distinct");

    const focusChunker = new FocusOutputChunker(
      workingPhotos,
      pipelineConfig.burstGapMs,
      pipelineConfig.burstHashSplitDistance,
    );

    const backfilledPoseIds = new Set<string>();
    const enqueueReadyCaptureWindows = (
      groupedWindows: readonly CaptureWindowGroupingResult[],
    ): void => {
      const nextPlannedPose = cachedPoses.length + captureChunker.expectedPoseTotal;
      for (const grouped of groupedWindows) {
        const reclaimed = grouped.reclaimedFromSkipped ?? 0;
        if (reclaimed > 0) {
          poseCounter.promoteGatedToQueued(reclaimed);
          for (const item of grouped.selected) {
            backfilledPoseIds.add(item.photo.id);
          }
        }
        const freshSelected = grouped.selected.length - reclaimed;
        if (freshSelected > 0) {
          poseCounter.addQueued(freshSelected);
        }
        poseCounter.addGatedDropped(grouped.skipped.length);
        // Unposed frames still participate in time/hash continuity and burst metadata.
        if (grouped.skipped.length > 0) {
          captureToDistinct.enqueue(grouped.skipped);
        }
        if (grouped.selected.length > 0) {
          captureToPose.enqueue(grouped.selected);
        }
      }
      poseCounter.setPlannedTotal(nextPlannedPose);
      focusCounter.setPlannedTotal(
        Math.max(focusCounter.queued, nextPlannedPose - getPoseWorkerDropped()),
      );
    };

    const captureJobs: Array<{ windowIndex: number; photo: PhotoRecord }> = [];
    for (const plan of captureChunker.windows) {
      for (const photo of plan.pendingCapturePhotos) {
        captureJobs.push({ windowIndex: plan.windowIndex, photo });
      }
    }
    const startedCaptureJobIds = new Set<string>();

    // Stage 1: Capture — reads files in bounded parallel lanes and groups each completed
    // window via CaptureOutputChunker into Pose-ready chunks in deterministic window order.
    const captureStage: PhaseStageSpec<
      { windowIndex: number; photo: PhotoRecord },
      PhotoChunkItem
    > = {
      id: "capture",
      source: partitionIntoChunks(captureJobs, 1),
      output: captureToPose,
      lanes: Math.max(1, Math.min(metricsPool.size * 2, captureJobs.length)),
      shouldStop: () => pauseController.isCapturePaused(),
      onBeforeStart: () => {
        // Emit any already-captured leading windows immediately so Pose starts on resume.
        enqueueReadyCaptureWindows(captureChunker.drainReadyWindows(syncOperatorEdits));
      },
      processChunk: async (chunk, ctx) => {
        const job = chunk.items[0]!;
        startedCaptureJobIds.add(job.photo.id);
        const { photo, windowIndex } = job;
        await ctx.waitToDispatch();
        let previewBlob: Blob | null = null;
        const asset = assetMap.get(photo.id);
        const fileBlob = asset ? await resolveAssetBlob(asset) : null;
        throwIfAborted(ctx.signal);
        if (asset && fileBlob) {
          await ctx.waitToDispatch();
          try {
            const res: MetricsWorkerAnalyzeSuccess = await metricsPool.analyzeFile({
              collectIdentity: params.collectIdentity,
              file: fileBlob,
              fileName: asset.fileName,
              relativePath: asset.relativePath,
              lastModified: photo.cameraLastModified ?? asset.lastModified,
              signal: ctx.signal,
            });
            throwIfAborted(ctx.signal);
            photo.fingerprint = res.fingerprint;
            if (params.collectIdentity) {
              photo.learningId = res.learningId;
              photo.identityError = res.identityError;
            }
            photo.exif = res.exif;
            photo.layer1 = res.layer1;
            photo.stageStatus = "layer1_passed";
            previewBlob = res.analysisBlob;
            coordinator.markDirty(photo);
            await previewStore.saveCapturedPreviews(
              photo.id,
              res.thumbnailBlob,
              res.analysisBlob,
            );
          } catch (err) {
            if (ctx.signal.aborted) throw err;
            photo.stageStatus = "error";
            coordinator.markDirty(photo);
          }
          throwIfAborted(ctx.signal);
          layer1Done += 1;
          reportPhotoProcessed(photo);
          emitPreDistinctProgress("capture", ctx.speedMeter.add(layer1Done));
        }

        const groupedWindows = captureChunker.recordPhoto(
          windowIndex,
          photo,
          previewBlob,
          syncOperatorEdits,
        );
        enqueueReadyCaptureWindows(groupedWindows);

        if (pauseController.isPaused()) await ctx.waitToDispatch();
        await coordinator.maybeFlushCheckpoints();
      },
      onAfterDrain: async (ctx) => {
        const deferred = captureJobs
          .filter((job) => !startedCaptureJobIds.has(job.photo.id))
          .map((job) => job.photo);
        let deferredIds: Set<string> | undefined;
        if (deferred.length > 0) {
          // Cached photos may be interleaved with unread jobs, even in later windows.
          deferredIds = new Set(deferred.map((photo) => photo.id));
          workingPhotos = workingPhotos.filter((photo) => !deferredIds!.has(photo.id));
          focusChunker.excludeDeferred(deferredIds);
          distinctChunker.setTotalPhotos(workingPhotos.length);
          progress = { ...progress, capturePaused: true };
          params.onCapturePaused?.(workingPhotos.map((photo) => ({ ...photo })));
        }
        enqueueReadyCaptureWindows(
          captureChunker.finishCapture(syncOperatorEdits, deferredIds),
        );
        captureToDistinct.close();
        captureToPose.close();
        captureDone = true;
        if (!resuming) {
          coordinator.meterFor("pose").reset();
          emitPreDistinctProgress("pose");
        }
        // Keep unread records in the saved session so Capture can resume after a reload.
        if (deferred.length > 0) await persistCheckpoint(deferred);
        throwIfAborted(ctx.signal);
      },
    };

    // Stage 2: Pose & Eyes — pulls Capture chunks from its dedicated `poseQueue`,
    // runs serialized WebGPU pose inference, and enqueues Player Sharp chunks without blocking.
    const poseChunker = new PoseOutputChunker(focusChunkSize);
    const poseStage: PhaseStageSpec<PhotoChunkItem, PhotoChunkItem> = {
      id: "pose",
      source: poseQueue,
      output: poseToFocus,
      lanes: 1,
      releaseChunk: (items) => previewStore.releaseChunkPreviews(items),
      processChunk: async (chunk, ctx) => {
        for (const item of chunk.items) {
          await ctx.waitToDispatch();
          const { photo } = item;
          const previewBlob = await previewStore.acquireItemPreview(item);
          throwIfAborted(ctx.signal);

          if (previewBlob) {
            try {
              const analysis: Layer2PoseAnalysis = await inferenceClient.runLayer2Pose(
                photo.id,
                previewBlob,
                pipelineConfig.poseModelId,
                ctx.signal,
                pipelineConfig.poseRefinementModelId,
              );
              throwIfAborted(ctx.signal);
              if (analysis.fallbackReason) noteModelProblem("pose", analysis.fallbackReason);
              applyLayer2PoseResult(photo, analysis);
              coordinator.markDirty(photo);
              reportPhotoProcessed(photo);
            } catch (err) {
              if (ctx.signal.aborted) throw err;
              // Non-fatal: keep Layer 1 metrics if a single frame fails pose inference.
              noteModelProblem("pose", err);
            }
          }
          throwIfAborted(ctx.signal);
          if (resuming) await waitForResuming(ctx.signal);
          if (!photo.layer2) {
            poseCounter.recordWorkerDropped(1);
            focusCounter.setPlannedTotal(
              Math.max(
                focusCounter.queued,
                poseCounter.plannedTotal - getPoseWorkerDropped(),
              ),
            );
          } else {
            poseCounter.recordKept(1);
            focusCounter.addQueued(1);
            if (photo.layer2.playerSharpnessChecked) {
              if (applyPlayerGate(photo)) focusCounter.recordKept(1);
              else focusCounter.recordWorkerDropped(1);
            }
          }
          emitPreDistinctProgress("pose", ctx.speedMeter.add(poseCounter.completed), true);
          if (pauseController.isPaused()) await ctx.waitToDispatch();

          if (!photo.layer2 || photo.layer2.playerSharpnessChecked) {
            if (!backfilledPoseIds.has(photo.id)) {
              poseToDistinct.enqueue([photo]);
            }
          } else {
            const readyFocusChunk = poseChunker.add(
              { photo, previewBlob },
              playerSharpQueue.hasWaitingConsumer,
            );
            if (readyFocusChunk) {
              await ctx.emit([...readyFocusChunk.items]);
            }
          }
        }

        // Flush any partial Pose group at chunk boundary when Player Sharp is waiting
        // or no next Capture chunk is queued yet, avoiding unnecessary idle gaps.
        if (
          poseChunker.bufferedCount > 0 &&
          (playerSharpQueue.hasWaitingConsumer || poseQueue.pendingCount === 0)
        ) {
          const flushed = poseChunker.flush();
          if (flushed) {
            await ctx.emit([...flushed.items]);
          }
        }
      },
      onAfterDrain: async (ctx) => {
        const trailing = poseChunker.flush();
        if (trailing) {
          await ctx.emit([...trailing.items]);
        }
        poseToDistinct.close();
        poseToFocus.close();
        throwIfAborted(ctx.signal);
        poseDone = true;
        if (!resuming) {
          coordinator.meterFor("player_sharp").reset();
          emitPreDistinctProgress("focus");
        }
      },
    };

    // Stage 3: Player Sharp — runs any resumed cached-pose focus chunks directly first
    // (without stalling Pose), then drains its dedicated `playerSharpQueue` across the CPU pool.
    const processFocusItems = async (
      items: readonly PhotoChunkItem[],
      activeSignal: AbortSignal,
      emitFocusOut: (photos: PhotoRecord[]) => Promise<void>,
      speedMeter = coordinator.meterFor("player_sharp"),
    ) => {
      let itemFailure: { error: unknown } | undefined;
      await Promise.allSettled(
        items.map(async (item) => {
          try {
            const { photo } = item;
            await waitToDispatch(activeSignal);
            const blob = await previewStore.acquireItemPreview(item);
            throwIfAborted(activeSignal);
            await evaluatePlayerSharpness(photo, blob, activeSignal);
            throwIfAborted(activeSignal);
            if (applyPlayerGate(photo)) focusCounter.recordKept(1);
            else focusCounter.recordWorkerDropped(1);
            coordinator.markDirty(photo);
            reportPhotoProcessed(photo);
            emitPreDistinctProgress("focus", speedMeter.add(focusCounter.completed));
          } catch (err) {
            if (!activeSignal.aborted) {
              itemFailure ??= { error: err };
            }
            throw err;
          }
        }),
      );
      if (itemFailure) throw itemFailure.error;
      throwIfAborted(activeSignal);

      const toDistinct = items
        .map((item) => item.photo)
        .filter((photo) => !backfilledPoseIds.has(photo.id));
      if (toDistinct.length > 0) {
        await emitFocusOut(toDistinct);
      }
      if (pauseController.isPaused()) await waitToDispatch(activeSignal);
      await coordinator.maybeFlushCheckpoints();
    };

    const playerSharpStage: PhaseStageSpec<PhotoChunkItem, PhotoRecord> = {
      id: "player_sharp",
      source: playerSharpQueue,
      output: focusToDistinct,
      lanes: 1,
      releaseChunk: (items) => previewStore.releaseChunkPreviews(items),
      onBeforeStart: async (ctx) => {
        const checked = cachedPoses.filter((p) => p.layer2?.playerSharpnessChecked);
        if (checked.length) await ctx.emit(checked);
        if (pendingCachedFocus.length > 0) {
          const cachedFocusChunks = partitionIntoChunks(pendingCachedFocus, focusChunkSize);
          for (const chunk of cachedFocusChunks) {
            throwIfAborted(ctx.signal);
            await processFocusItems(
              chunk.items.map((photo) => ({ photo, previewBlob: null })),
              ctx.signal,
              ctx.emit,
              ctx.speedMeter,
            );
          }
        }
      },
      processChunk: async (chunk, ctx) => {
        await processFocusItems(chunk.items, ctx.signal, ctx.emit, ctx.speedMeter);
      },
      onAfterDrain: async (ctx) => {
        focusToDistinct.close();
        throwIfAborted(ctx.signal);
        focusDone = true;
        if (!resuming) {
          emitPreDistinctProgress("focus");
        }
      },
    };

    const burstOperatorSignature = (p: PhotoRecord): string =>
      JSON.stringify([
        p.operatorDecision, p.starRating, p.manualJerseyNumber, p.manualPlayerName,
        p.panoramicOverride?.status, p.scoreboardOverride,
      ]);
    const burstPolicy = pipelineConfig.burstSelectionPolicy ?? "distinct-v1";
    const preBurstOperatorSigs = new Map<string, string>();
    const distinctGroups: PhotoRecord[][] = [];
    let previousEnd = -Infinity;
    let overlappingWindows = false;
    const countDistinct = (photo: PhotoRecord) => {
      if (!hasPreview(photo) || !photo.layer2 || photo.stageStatus === "rejected_blur") return;
      if (photo.stageStatus === "burst_duplicate") distinctDuplicates++;
      else distinctSurvivors++;
    };

    const processDistinctChunk = async (
      photos: PhotoRecord[],
      sceneEnded: boolean,
      activeSignal: AbortSignal,
      emitActionOut: (actionPhotos: PhotoRecord[]) => Promise<void>,
    ) => {
      await waitToDispatch(activeSignal);
      syncOperatorEdits(photos);
      for (const p of photos) preBurstOperatorSigs.set(p.id, burstOperatorSignature(p));
      const grouped = await computeClient.assignBursts({
        photos,
        burstGapMs: pipelineConfig.burstGapMs,
        burstHashSplitDistance: pipelineConfig.burstHashSplitDistance,
        maxSurvivorsPerSubBurst: pipelineConfig.maxSurvivorsPerSubBurst,
        burstSelectionPolicy: burstPolicy,
        minSharpnessGate: portfolioConfig.minSharpnessGate,
      });
      throwIfAborted(activeSignal);
      if (getEffectiveTimestampMs(grouped[0]!) - previousEnd <= pipelineConfig.burstGapMs) {
        overlappingWindows = true;
      }
      previousEnd = getEffectiveTimestampMs(grouped[grouped.length - 1]!);
      const chunkStartGroupIndex = distinctGroups.length;
      for (const result of grouped) {
        if (result.burstIndex === 0) distinctGroups.push([]);
        const photo = photoById.get(result.id)!;
        photo.burstId = burstIdForIndex(distinctGroups.length - 1);
        photo.burstIndex = result.burstIndex;
        photo.burstSize = result.burstSize;
        photo.isBurstLeader = result.isBurstLeader;
        photo.stageStatus = result.stageStatus;
        distinctGroups[distinctGroups.length - 1]!.push(photo);
        coordinator.markDirty(photo);
        queueLivePhoto(photo);
        countDistinct(photo);
      }
      const newGroups = distinctGroups.slice(chunkStartGroupIndex);
      const releasedDownstreamChunks = distinctChunker.addBurstGroups(newGroups, sceneEnded);
      for (const downstreamChunk of releasedDownstreamChunks) {
        if (ocrEnabled) {
          jerseyOcrStreamQueued += downstreamChunk.items.length;
        } else {
          actionStreamQueued += downstreamChunk.items.length;
        }
      }
      emitProgress({
        distinctCompleted: getDistinctCompleted(),
        distinctTotal: getDistinctTotal(),
        distinctSurvivors,
        distinctDuplicates,
        ...jerseyOcrStreamCounts(),
        ...actionStreamCounts(),
      });
      for (const downstreamChunk of releasedDownstreamChunks) {
        await emitActionOut([...downstreamChunk.items]);
      }
    };

    // Stage 4: Distinct — drains its dedicated multi-producer `distinctQueue` and
    // streams completed scene finalist chunks into the downstream phase's queue.
    const distinctStage: PhaseStageSpec<PhotoRecord, PhotoRecord> = {
      id: "distinct",
      source: distinctQueue,
      output: distinctToDownstream,
      lanes: 1,
      processChunk: async (chunk, ctx) => {
        for (const readyChunk of focusChunker.addChunks(chunk.items)) {
          await processDistinctChunk(
            readyChunk.photos,
            readyChunk.sceneEnded,
            ctx.signal,
            ctx.emit,
          );
        }
      },
      onAfterDrain: async (ctx) => {
        await ctx.waitToDispatch();
        emitProgress({
          phase: "grouping_bursts",
          ...poseAndFocusCounts(),
          ...jerseyOcrStreamCounts(),
          ...actionStreamCounts(),
          message: "Choosing distinct photos from each burst...",
        });
        for (const readyChunk of focusChunker.flushChunks()) {
          await processDistinctChunk(
            readyChunk.photos,
            readyChunk.sceneEnded,
            ctx.signal,
            ctx.emit,
          );
        }
        distinctToDownstream.close();
        distinctDone = true;
        const hasPendingDownstream = ocrEnabled
          ? jerseyOcrStreamQueued > jerseyOcrStreamCompleted + jerseyOcrStreamRetracted
          : actionStreamQueued > actionStreamCompleted + actionStreamRetracted;
        if (!resuming && hasPendingDownstream) {
          emitProgress({
            phase: activeGraphPhase(),
            ...poseAndFocusCounts(),
            distinctCompleted: getDistinctCompleted(),
            distinctTotal: getDistinctTotal(),
            distinctSurvivors,
            distinctDuplicates,
            ...jerseyOcrStreamCounts(),
            ...actionStreamCounts(),
            message: ocrEnabled
              ? withModelProblem(
                  `Fast jersey OCR: ${jerseyOcrStreamCompleted.toLocaleString()} / ${Math.max(jerseyOcrStreamCompleted, jerseyOcrStreamQueued - jerseyOcrStreamRetracted).toLocaleString()}`,
                  "jersey_ocr",
                )
              : withModelProblem(
                  `Scoring action and portraits: ${actionStreamCompleted.toLocaleString()} / ${Math.max(actionStreamCompleted, actionStreamQueued - actionStreamRetracted).toLocaleString()}`,
                  "siglip",
                ),
          });
        }
      },
    };

    const propagateIdentitiesForChunk = () => {
      syncOperatorEdits(workingPhotos);
      const propagated = propagateCrossFrameHockeyIdentities(
        workingPhotos,
        pipelineConfig,
        roster,
      );
      for (const propPhoto of propagated) {
        if (propPhoto.layer2?.groupInteraction) {
          propPhoto.layer2 = {
            ...propPhoto.layer2,
            groupInteraction: fuseGroupSemanticsAndTeam(propPhoto, {
              targetTeamName: pipelineConfig.targetTeamName,
              minSharpnessGate: portfolioConfig.minSharpnessGate,
            }),
          };
        }
        if (propPhoto.layer2) {
          propPhoto.autoCrop = computePhotoAutoCrop(
            propPhoto,
            enhanceCropMode,
            cropAggressiveness,
          );
        }
        coordinator.markDirty(propPhoto);
        reportPhotoProcessed(propPhoto);
      }
    };

    // Stage 5A (streamed): Fast Jersey OCR (Florence-2) — drains its dedicated queue
    // ahead of Action so players are identified early.
    const streamedJerseyOcrNode = createPreviewStageNode({
      id: "jersey_ocr",
      source: downstreamQueue,
      previewStore,
      prefetchBufferSize: 1,
      lanes: 1,
      processChunk: async (chunk, ctx) => {
        let chunkAnalyzedCount = 0;
        for (const item of chunk.items) {
          await ctx.waitToDispatch();
          const blob = item.previewBlob;
          item.previewBlob = null;
          if (
            ocrHasStopped() ||
            jerseyOcrAttemptedIds.has(item.photo.id) ||
            !needsJerseyRead(item.photo, portfolioConfig.minSharpnessGate)
          ) {
            jerseyOcrStreamRetracted += 1;
            emitProgress({
              ...(distinctDone ? { phase: "layer3_jersey_ocr" as const } : {}),
              ...jerseyOcrStreamCounts(),
            });
            continue;
          }
          jerseyOcrAttemptedIds.add(item.photo.id);
          const hadVlmAnalyzed = Boolean(item.photo.layer3?.vlmAnalyzed);
          const attempted = await analyzeWithModel(item.photo, "jersey_ocr", blob, ctx.signal);
          throwIfAborted(ctx.signal);
          if (attempted) {
            jerseyOcrStreamCompleted += 1;
            chunkAnalyzedCount += 1;
            if (!hadVlmAnalyzed && item.photo.layer3?.vlmAnalyzed) {
              jerseyOcrResolvedCount += 1;
            }
            const liveOcrTotal = Math.max(
              jerseyOcrStreamCompleted,
              jerseyOcrStreamQueued - jerseyOcrStreamRetracted,
            );
            emitProgress(
              {
                ...(distinctDone
                  ? {
                      phase: "layer3_jersey_ocr" as const,
                      message: withModelProblem(
                        `Fast jersey OCR: ${jerseyOcrStreamCompleted.toLocaleString()} / ${liveOcrTotal.toLocaleString()}`,
                        "jersey_ocr",
                      ),
                    }
                  : {}),
                ...jerseyOcrStreamCounts(),
                modelDownloadPercent: null,
                activeModelLabel: null,
              },
              distinctDone ? ctx.speedMeter.add(jerseyOcrStreamCompleted) : undefined,
            );
          } else {
            jerseyOcrStreamRetracted += 1;
            emitProgress({
              ...(distinctDone ? { phase: "layer3_jersey_ocr" as const } : {}),
              ...jerseyOcrStreamCounts(),
            });
          }
          if (pauseController.isPaused()) await ctx.waitToDispatch();
          await coordinator.maybeFlushCheckpoints();
        }
        if (chunkAnalyzedCount > 0) {
          propagateIdentitiesForChunk();
        }
      },
    });

    // Stage 5B (streamed when OCR is disabled): Action Scoring (SigLIP) — drains its
    // dedicated queue with 1-chunk-ahead preview prefetching.
    const streamedActionNode = createPreviewStageNode({
      id: "action",
      source: downstreamQueue,
      previewStore,
      prefetchBufferSize: 1,
      lanes: 1,
      processChunk: async (chunk, ctx) => {
        for (const item of chunk.items) {
          await ctx.waitToDispatch();
          const blob = item.previewBlob;
          item.previewBlob = null;
          if (item.photo.layer3?.siglipActionScore != null) continue;
          const hadActionScore = item.photo.layer3?.siglipActionScore != null;
          const attempted = await analyzeWithModel(item.photo, "siglip", blob, ctx.signal);
          throwIfAborted(ctx.signal);
          if (attempted) {
            actionStreamCompleted += 1;
            if (!hadActionScore && item.photo.layer3?.siglipActionScore != null) {
              layer3SurvivorsCount += 1;
            }
            const liveActionTotal = Math.max(
              actionStreamCompleted,
              actionStreamQueued - actionStreamRetracted,
            );
            emitProgress(
              {
                ...(distinctDone
                  ? {
                      phase: "layer3_siglip" as const,
                      message: withModelProblem(
                        `Scoring action and portraits: ${actionStreamCompleted.toLocaleString()} / ${liveActionTotal.toLocaleString()}`,
                        "siglip",
                      ),
                    }
                  : {}),
                ...actionStreamCounts(),
                modelDownloadPercent: null,
                activeModelLabel: null,
              },
              distinctDone ? ctx.speedMeter.add(actionStreamCompleted) : undefined,
            );
          } else {
            actionStreamRetracted += 1;
            emitProgress({
              ...(distinctDone ? { phase: "layer3_siglip" as const } : {}),
              ...actionStreamCounts(),
            });
          }
          if (pauseController.isPaused()) await ctx.waitToDispatch();
          await coordinator.maybeFlushCheckpoints();
        }
      },
    });

    await runPhaseGraph(
      [
        captureStage,
        poseStage,
        playerSharpStage,
        distinctStage,
        ocrEnabled ? streamedJerseyOcrNode : streamedActionNode,
      ],
      coordinator,
      {
        channels: [poseQueue, playerSharpQueue, distinctQueue, downstreamQueue],
      },
    );

    await waitToDispatch();
    await coordinator.flushCheckpoints();
    throwIfAborted(signal);

    // EXIF discovered during Capture can put a later window inside an earlier burst.
    // Rebuild boundaries only then, and reselect only changed groups or late edits.
    syncOperatorEdits(workingPhotos);
    const groups = overlappingWindows
      ? groupBursts(workingPhotos, pipelineConfig.burstGapMs, pipelineConfig.burstHashSplitDistance)
      : distinctGroups;
    let position = 0;
    distinctSurvivors = distinctDuplicates = 0;
    const reconciledSurvivorIds = new Set<string>();
    for (const [index, group] of groups.entries()) {
      const burstId = burstIdForIndex(index);
      const changed = group.some((p, i) =>
        backfilledPoseIds.has(p.id) ||
        p.burstId !== group[0]!.burstId || p.burstIndex !== i || p.burstSize !== group.length ||
        preBurstOperatorSigs.get(p.id) !== burstOperatorSignature(p),
      );
      if (changed) {
        applyBurstSelectionToGroup(
          group,
          burstId,
          pipelineConfig.maxSurvivorsPerSubBurst,
          burstPolicy,
          { minSharpnessGate: portfolioConfig.minSharpnessGate },
        );
      }
      for (const photo of group) {
        if (changed || photo.burstId !== burstId) coordinator.markDirty(photo);
        if (
          changed &&
          photo.stageStatus !== "burst_duplicate" &&
          photo.layer3?.siglipActionScore == null
        ) {
          reconciledSurvivorIds.add(photo.id);
        }
        photo.burstId = burstId;
        workingPhotos[position++] = photo;
        countDistinct(photo);
      }
    }
    const afterBursts = await rankWorkingPhotos();
    throwIfAborted(signal);
    for (let i = 0; i < afterBursts.photos.length; i += 1) {
      workingPhotos[i] = afterBursts.photos[i];
      photoById.set(afterBursts.photos[i].id, afterBursts.photos[i]);
    }
    layer3SurvivorsCount = workingPhotos.filter(
      (photo) =>
        hasPreview(photo) &&
        photo.layer2 !== null &&
        !isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) &&
        photo.stageStatus !== "burst_duplicate" &&
        photo.layer3?.siglipActionScore != null,
    ).length;
    publishRankedSnapshot(afterBursts);
    emitProgress({
      distinctCompleted: getDistinctCompleted(),
      distinctTotal: getDistinctCompleted(),
      distinctSurvivors,
      distinctDuplicates,
      ...jerseyOcrStreamCounts(),
      selectedCount: afterBursts.selectedPhotos.length,
      message: `Found ${workingPhotos.filter((p) => p.isBurstLeader).length.toLocaleString()} bursts`,
    });

    // -------------------------------------------------------------------------
    // LAYER 3: Distinct -> Fast Jersey OCR (Florence-2) -> Action Scoring (SigLIP)
    // -> VLM Fallback (Qwen3-VL)
    // Fast Jersey OCR runs ahead of Action so player identities resolve early and
    // provisional ranking already includes confirmed roster coverage before any
    // expensive VLM fallback is needed.
    // -------------------------------------------------------------------------
    const runModelPass = async (
      stageId: "action" | "jersey_ocr" | "jersey_finalists" | "jersey_recovery",
      model: SemanticModel,
      phase: "layer3_jersey_ocr" | "layer3_siglip" | "layer3_vlm" | "roster_recovery",
      chunks: readonly StageChunk<PhotoRecord>[],
      label: string,
      stillNeeded?: () => boolean,
      doneOffset = 0,
    ): Promise<number> => {
      const offset = Math.max(0, Math.floor(doneOffset));
      let total = offset + chunks.reduce((sum, chunk) => sum + chunk.items.length, 0);
      let done = offset;
      let stoppedEarly = false;
      const modelStopped = () =>
        (model === "vlm" && vlmHasStopped()) || (model === "jersey_ocr" && ocrHasStopped());
      const describe = (completed: number) =>
        withModelProblem(`${label}: ${completed.toLocaleString()} / ${total.toLocaleString()}`, model);
      const getLayer3Dropped = () => {
        if (model === "siglip") {
          return Math.max(0, distinctSurvivors - Math.max(total, layer3SurvivorsCount));
        }
        return Math.max(0, distinctSurvivors - layer3SurvivorsCount);
      };
      const report = (speed?: number) => {
        if (phase === "layer3_jersey_ocr") {
          emitProgress(
            {
              phase,
              jerseyOcrCompleted: done,
              jerseyOcrTotal: total,
              jerseyOcrPlannedTotal: total,
              jerseyOcrResolved: jerseyOcrResolvedCount,
              modelDownloadPercent: null,
              activeModelLabel: null,
              message: describe(done),
            },
            speed,
          );
          return;
        }
        emitProgress(
          {
            phase,
            layer3Completed: done,
            layer3Total: total,
            layer3PlannedTotal: total,
            layer3Survivors: layer3SurvivorsCount,
            layer3Dropped: getLayer3Dropped(),
            modelDownloadPercent: null,
            activeModelLabel: null,
            message: describe(done),
          },
          speed,
        );
      };

      const spec: PreviewPhaseStageSpec = {
        id: stageId,
        source: chunks,
        previewStore,
        prefetchBufferSize: 1,
        lanes: 1,
        shouldStop: () => stoppedEarly || modelStopped() || (stillNeeded ? !stillNeeded() : false),
        onBeforeStart: (ctx) => {
          ctx.speedMeter.reset();
          report();
        },
        processChunk: async (chunk, ctx) => {
          let chunkAnalyzedCount = 0;
          for (const item of chunk.items) {
            throwIfAborted(ctx.signal);
            if (modelStopped()) {
              if (model === "vlm") unread += total - done;
              stoppedEarly = true;
              break;
            }
            if (stillNeeded && !stillNeeded()) {
              stoppedEarly = true;
              break;
            }
            if (pauseController.isPaused()) {
              await ctx.waitToDispatch();
              report();
              if (stillNeeded && !stillNeeded()) {
                stoppedEarly = true;
                break;
              }
            }
            const blob = item.previewBlob;
            item.previewBlob = null;
            const hadActionScore = item.photo.layer3?.siglipActionScore != null;
            const hadVlmAnalyzed = Boolean(item.photo.layer3?.vlmAnalyzed);
            if (model === "jersey_ocr") {
              jerseyOcrAttemptedIds.add(item.photo.id);
            }
            const attempted = await analyzeWithModel(item.photo, model, blob, ctx.signal);
            throwIfAborted(ctx.signal);
            if (!attempted) {
              total -= 1;
              report();
              continue;
            }
            done += 1;
            chunkAnalyzedCount += 1;
            if (model === "siglip" && !hadActionScore && item.photo.layer3?.siglipActionScore != null) {
              layer3SurvivorsCount += 1;
            }
            if (model === "jersey_ocr" && !hadVlmAnalyzed && item.photo.layer3?.vlmAnalyzed) {
              jerseyOcrResolvedCount += 1;
            }
            report(ctx.speedMeter.add(done));
            if (pauseController.isPaused()) {
              await ctx.waitToDispatch();
              if (stillNeeded && !stillNeeded()) {
                stoppedEarly = true;
                break;
              }
            }
          }
          if ((model === "vlm" || model === "jersey_ocr") && chunkAnalyzedCount > 0) {
            propagateIdentitiesForChunk();
          }
          await coordinator.flushCheckpoints();
        },
        onAfterDrain: async () => {
          if (!stoppedEarly && modelStopped() && done < total) {
            if (model === "vlm") unread += total - done;
            stoppedEarly = true;
          }
          if (done < total) {
            total = done;
            report();
          }
          await coordinator.flushCheckpoints();
        },
      };

      await runPreviewPhaseStage(spec, coordinator);
      return done;
    };

    // Phase 5A: Trailing Fast Jersey OCR (Florence-2) — finishes any remaining
    // distinct survivors before Action scoring begins.
    if (ocrEnabled && !ocrHasStopped()) {
      const alreadyAttemptedOcrNonPicks = workingPhotos.filter(
        (photo) =>
          photo.operatorDecision !== "reject" &&
          photo.operatorDecision !== "pick" &&
          jerseyOcrAttemptedIds.has(photo.id),
      ).length;
      const jerseyOcrChunks = groupDistinctOutputsForJerseyOcr(
        workingPhotos,
        pipelineConfig,
        portfolioConfig,
        JERSEY_CHUNK_SIZE,
        jerseyOcrAttemptedIds.size > 0 || reconciledSurvivorIds.size > 0
          ? {
              alreadyAttemptedNonPicks: alreadyAttemptedOcrNonPicks,
              alreadyAttemptedIds: jerseyOcrAttemptedIds,
              priorityPhotoIds: reconciledSurvivorIds,
            }
          : undefined,
      );
      if (jerseyOcrChunks.length > 0) {
        await runModelPass(
          "jersey_ocr",
          "jersey_ocr",
          "layer3_jersey_ocr",
          jerseyOcrChunks,
          "Reading jersey numbers",
          undefined,
          jerseyOcrStreamCompleted,
        );
      } else if (jerseyOcrStreamCompleted > 0) {
        emitProgress({
          phase: "layer3_jersey_ocr",
          jerseyOcrCompleted: jerseyOcrStreamCompleted,
          jerseyOcrTotal: jerseyOcrStreamCompleted,
          jerseyOcrPlannedTotal: jerseyOcrStreamCompleted,
          jerseyOcrResolved: jerseyOcrResolvedCount,
          modelDownloadPercent: null,
          activeModelLabel: null,
          message: `Reading jersey numbers: ${jerseyOcrStreamCompleted.toLocaleString()} / ${jerseyOcrStreamCompleted.toLocaleString()}`,
        });
      }
      throwIfAborted(signal);
    }

    // Phase 5B: Action Scoring (SigLIP)
    const alreadyScoredNonPicks = workingPhotos.filter(
      (photo) =>
        photo.operatorDecision !== "reject" &&
        photo.operatorDecision !== "pick" &&
        photo.layer3?.siglipActionScore != null,
    ).length;
    const actionChunks = groupDistinctOutputsForAction(
      workingPhotos,
      pipelineConfig,
      portfolioConfig,
      ACTION_CHUNK_SIZE,
      actionStreamCompleted > 0 || reconciledSurvivorIds.size > 0
        ? { alreadyScoredNonPicks, priorityPhotoIds: reconciledSurvivorIds }
        : undefined,
    );

    const actionDoneOffset = Math.max(actionStreamCompleted, layer3SurvivorsCount);
    await runModelPass(
      "action",
      "siglip",
      "layer3_siglip",
      actionChunks,
      "Scoring action and portraits",
      undefined,
      actionDoneOffset,
    );
    throwIfAborted(signal);

    // Selective bounded hi-res ROI verification (`specs/panoramic-action.md` §8):
    // Verify joint shooter + goalie focus and optional red goal structure on top
    // panoramic candidates (capped at 150 per game, cancelable, on MetricsWorkerPool).
    const MAX_HIRES_VERIFY_PER_GAME = 150;
    const panoVerifyCandidates = workingPhotos
      .filter(
        (photo) =>
          photo.operatorDecision !== "reject" &&
          photo.panoramicAction?.isCandidate &&
          !photo.panoramicAction.hiResVerified &&
          (isActivePanoramicPhoto(photo) || (photo.panoramicAction.geomScore ?? 0) >= 0.45),
      )
      .sort(
        (a, b) =>
          (b.panoramicAction?.scoreBreakdown?.panoramicScore ?? b.panoramicAction?.geomScore ?? 0) -
          (a.panoramicAction?.scoreBreakdown?.panoramicScore ?? a.panoramicAction?.geomScore ?? 0),
      )
      .slice(0, MAX_HIRES_VERIFY_PER_GAME);

    if (panoVerifyCandidates.length > 0) {
      let panoVerified = 0;
      const panoTotal = panoVerifyCandidates.length;
      const reportPanoVerify = () =>
        emitProgress({
          phase: "layer3_siglip",
          layer3Completed: panoVerified,
          layer3Total: panoTotal,
          layer3PlannedTotal: panoTotal,
          layer3Survivors: layer3SurvivorsCount,
          layer3Dropped: Math.max(0, distinctSurvivors - layer3SurvivorsCount),
          modelDownloadPercent: null,
          activeModelLabel: null,
          message: `Verifying panoramic focus: ${panoVerified.toLocaleString()} / ${panoTotal.toLocaleString()}`,
        });
      reportPanoVerify();
      await runPhaseStage(
        {
          id: "panoramic_verify",
          source: partitionIntoChunks(panoVerifyCandidates, 1),
          lanes: Math.max(1, Math.min(metricsPool.size, panoTotal)),
          processChunk: async (chunk, ctx) => {
            for (const photo of chunk.items) {
              await ctx.waitToDispatch();
              const pano = photo.panoramicAction;
              if (!pano) {
                panoVerified += 1;
                reportPanoVerify();
                continue;
              }
              const asset = assetMap.get(photo.id);
              let originalBlob: Blob | undefined;
              if (asset) {
                try {
                  originalBlob = (await resolveAssetBlob(asset)) ?? undefined;
                } catch {
                  originalBlob = undefined;
                }
              }
              const fallbackPreview = originalBlob
                ? undefined
                : await previewStore.loadPreview(photo.id, photo.fileName);
              if (!originalBlob && !fallbackPreview) {
                panoVerified += 1;
                reportPanoVerify();
                continue;
              }
              const shooterCand = photo.layer2?.candidatePoses?.find(
                (c) => c.detectionIndex === pano.shooter?.detectionIndex,
              );
              const goalieCand = photo.layer2?.candidatePoses?.find(
                (c) => c.detectionIndex === pano.goalie?.detectionIndex,
              );
              try {
                const verified = await metricsPool.verifyPanoramicFocus({
                  photoId: photo.id,
                  file: originalBlob,
                  fileName: photo.fileName,
                  imageBlob: fallbackPreview ?? undefined,
                  shooterBox: pano.shooter?.box ?? null,
                  shooterKeypoints: shooterCand?.keypoints ?? null,
                  goalieBox: pano.goalie?.box ?? null,
                  goalieKeypoints: goalieCand?.keypoints ?? null,
                  maxDim: 2048,
                  signal: ctx.signal,
                });
                throwIfAborted(ctx.signal);
                photo.panoramicAction = {
                  ...pano,
                  hiResVerified: true,
                  shooter: pano.shooter
                    ? { ...pano.shooter, sharpnessHiRes: verified.shooterSharpnessHiRes }
                    : null,
                  goalie: pano.goalie
                    ? { ...pano.goalie, sharpnessHiRes: verified.goalieSharpnessHiRes }
                    : null,
                  goalStructure: verified.goalStructure ?? pano.goalStructure ?? null,
                };
                photo.panoramicAction = evaluatePanoramicAction(photo);
                if (photo.layer2) {
                  photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode, cropAggressiveness);
                }
                coordinator.markDirty(photo);
                reportPhotoProcessed(photo);
              } catch (err) {
                if (ctx.signal.aborted) throw err;
              }
              panoVerified += 1;
              reportPanoVerify();
            }
          },
        },
        coordinator,
      );
      await coordinator.flushCheckpoints();
    }

    const provisional = await rankWorkingPhotos();
    throwIfAborted(signal);
    for (const [index, ranked] of provisional.photos.entries()) {
      const photo = { ...ranked };
      workingPhotos[index] = photo;
      photoById.set(photo.id, photo);
    }
    publishRankedSnapshot(provisional);
    emitProgress({
      selectedCount: provisional.selectedPhotos.length,
      message: "Checking roster coverage in the provisional selection...",
    });

    // Check the small selection plus recovery reads, not the entire game on every frame.
    const selected = workingPhotos.filter((photo) => photo.selectedForGame);
    const evidence = [...selected];
    const missingCoverage = () => {
      syncOperatorEdits(evidence);
      const confirmed = new Set<string>();
      for (const photo of evidence) {
        if (photo.operatorDecision === "reject") continue;
        for (const player of photo.matchedPlayers) {
          if (isConfirmedMatch(photo, player)) {
            confirmed.add(normalizeJerseyNumber(player.jerseyNumber));
          }
        }
      }
      return provisional.rosterCoverage.filter((c) => !confirmed.has(c.player.jerseyNumber));
    };
    const needsCoverage = () => missingCoverage().length > 0;
    const limit = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
    // Fast Jersey OCR already ran ahead of Action; run Qwen3-VL only on selected
    // finalists that remain unresolved when roster coverage is still incomplete.
    const ambiguousFinalistChunks = needsCoverage()
      ? groupActionOutputsForJersey(
          selected,
          pipelineConfig,
          portfolioConfig,
          JERSEY_CHUNK_SIZE,
        )
      : [];
    const attempts = ambiguousFinalistChunks.length
      ? await runModelPass(
          "jersey_finalists",
          "vlm",
          "layer3_vlm",
          ambiguousFinalistChunks,
          "Checking selected jerseys",
          needsCoverage,
        )
      : 0;
    throwIfAborted(signal);

    // Anchor and other reserve frames share the remaining read budget. Never reload
    // pose or SigLIP after switching to the large jersey model.
    const recoveryLimit = Math.min(MAX_RECOVERY_PHOTOS, limit - attempts);
    if (
      pipelineConfig.enableRosterRecoveryPass &&
      recoveryLimit > 0 &&
      !vlmHasStopped() &&
      needsCoverage() &&
      selected.some((photo) => photo.operatorDecision === "auto")
    ) {
      syncOperatorEdits(workingPhotos);
      const recoveryChunks = groupRecoveryOutputsForJersey(
        workingPhotos,
        selected,
        missingCoverage(),
        roster,
        pipelineConfig,
        portfolioConfig,
        recoveryLimit,
        JERSEY_CHUNK_SIZE,
      );
      if (recoveryChunks.length) {
        for (const chunk of recoveryChunks) {
          evidence.push(...chunk.items);
        }
        await runModelPass(
          "jersey_recovery",
          "vlm",
          "roster_recovery",
          recoveryChunks,
          "Checking reserve jerseys",
          needsCoverage,
        );
      }
    }

    throwIfAborted(signal);
    syncOperatorEdits(workingPhotos);
    const propagatedAfterL3 = propagateCrossFrameHockeyIdentities(
      workingPhotos,
      pipelineConfig,
      roster,
    );
    if (propagatedAfterL3.length > 0) {
      for (const photo of propagatedAfterL3) {
        coordinator.markDirty(photo);
        reportPhotoProcessed(photo);
      }
      await persistCheckpoint(propagatedAfterL3);
    }

    // -------------------------------------------------------------------------
    // POSE IDENTITY LEARNING & INFERENCE PASS (Non-face, runs in ComputeWorker)
    // -------------------------------------------------------------------------
    throwIfAborted(signal);
    emitProgress({
      phase: "layer4_ranking",
      message: "Learning player poses and inferring unnumbered players...",
    });
    syncOperatorEdits(workingPhotos);
    const poseResult = await computeClient.learnAndInferPoses({
      photos: workingPhotos,
      targetTeamName: pipelineConfig.targetTeamName,
      roster,
    });
    throwIfAborted(signal);
    poseCorpusVersion = POSE_IDENTITY_VERSION;
    learnedPosePlayers = poseResult.corpus.prototypes.length;
    poseInferredCount = poseResult.inferredCount;

    if (poseResult.updatedPhotoIds.length > 0) {
      const updatedIdSet = new Set(poseResult.updatedPhotoIds);
      const changedBatch: PhotoRecord[] = [];
      for (const updated of poseResult.photos) {
        const existing = photoById.get(updated.id);
        if (existing && updatedIdSet.has(updated.id)) {
          Object.assign(existing, updated);
          changedBatch.push(existing);
          coordinator.markDirty(existing);
        }
      }
      if (changedBatch.length > 0) {
        await persistCheckpoint(changedBatch);
      }
    }

    // -------------------------------------------------------------------------
    // LAYER 4: Final Portfolio Ranking + Guaranteed Per-Player Quotas
    // -------------------------------------------------------------------------
    throwIfAborted(signal);
    for (const photo of workingPhotos) {
      const expectedMode = enhanceCropMode === "none" ? "none" : (photo.cropModeOverride ?? enhanceCropMode);
      if (
        photo.layer2 &&
        (!photo.autoCrop ||
          photo.autoCrop.mode !== expectedMode ||
          (photo.autoCrop.aggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS) !== cropAggressiveness)
      ) {
        photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode, cropAggressiveness);
      }
    }
    emitProgress({
      phase: "layer4_ranking",
      message: "Layer 4: optimizing top game portfolio with per-player quotas...",
    });

    const finalRanked = await rankWorkingPhotos();
    throwIfAborted(signal);

    await persistCheckpoint(finalRanked.photos, "complete");
    throwIfAborted(signal);
    publishRankedSnapshot(finalRanked);

    const metCount = finalRanked.rosterCoverage.filter((c) => c.status === "met").length;
    const totalRoster = finalRanked.rosterCoverage.length;
    const notice = coverageNotice(finalRanked.rosterCoverage);
    const problems = (["pose", "siglip"] as const)
      .map(describeModelProblem)
      .filter((text) => text.length > 0);
    if (vlmError && unread > 0) {
      problems.push(`Jersey numbers were not read on ${unread.toLocaleString()} photos: ${vlmError}`);
    }
    const jerseyProblem = problems.length > 0 ? `. ${problems.join(". ")}` : "";
    const poseSummary =
      learnedPosePlayers > 0 && poseInferredCount > 0
        ? ` · Pose ID inferred ${poseInferredCount} (${learnedPosePlayers} players learned)`
        : "";

    emitProgress({
      phase: "complete",
      selectedCount: finalRanked.selectedPhotos.length,
      modelDownloadPercent: null,
      activeModelLabel: null,
      message:
        totalRoster > 0
          ? `Ranked ${finalRanked.photos.length.toLocaleString()} photos · Selected ${finalRanked.selectedPhotos.length} (${metCount}/${totalRoster} players meet quotas)${poseSummary}${jerseyProblem} · ${notice}`
          : `Ranked ${finalRanked.photos.length.toLocaleString()} photos · Selected top ${finalRanked.selectedPhotos.length}${poseSummary}${jerseyProblem}`,
    });

    return finalRanked;
  } catch (error) {
    if (signal.aborted) {
      const pending = coordinator.takeDirtyPhotos();
      if (pending.length > 0) {
        await persistCheckpoint(pending, "idle");
      }
      // If the caller did not subscribe to synchronous onCancelPhotos, hand over
      // the ranked partial work so it can be reviewed and is not repeated next time.
      if (!onCancelPhotos) {
        const partialRanked = await rankWorkingPhotos().catch(() => null);
        if (partialRanked) publishRankedSnapshot(partialRanked);
      }
      throw new DOMException("Pipeline cancelled", "AbortError");
    }
    flushLivePhotos();
    throw error;
  } finally {
    clearLivePhotos();
    signal.removeEventListener("abort", onAbort);
    metricsPool.terminate();
    if (!signal.aborted) {
      await inferenceClient.unloadModels().catch(() => {});
    }
    inferenceClient.terminate();
  }
}

export async function resolvePhotoDisplayBlob(
  photo: PhotoRecord,
  kind: "thumbnail" | "preview",
  assetMap: Map<string, DiscoveredAsset> | null,
  memoryBlobs?: { thumbnails: Map<string, Blob>; previews: Map<string, Blob> },
): Promise<Blob | null> {
  const store = new PreviewPipelineStore({
    assetMap,
    memoryBlobs,
    persistToIdb: true,
  });
  return kind === "thumbnail"
    ? store.loadThumbnail(photo.id, photo.fileName)
    : store.loadPreview(photo.id, photo.fileName);
}

/** On reload, try only this file, without prompting for access or rescanning the card. */
async function readRestoredOriginal(photo: PhotoRecord): Promise<File | null> {
  let dir = await loadDirectoryHandle("source_dir");
  if (!dir || (await dir.queryPermission?.({ mode: "read" })) !== "granted") return null;
  const parts = photo.relativePath.split("/");
  const name = parts.pop();
  if (!name) return null;
  for (const part of parts) dir = await dir.getDirectoryHandle(part);
  const file = await (await dir.getFileHandle(name)).getFile();
  return isSameFile(photo, { fileSize: file.size, lastModified: file.lastModified }) ? file : null;
}

/** Only the active Loupe photo reads from the card. Never cache it as an analysis preview. */
export async function resolveLoupeOriginal(
  photo: PhotoRecord,
  assetMap: ReadonlyMap<string, DiscoveredAsset>,
): Promise<Blob | null> {
  const asset = assetMap.get(photo.id);
  if (!asset && assetMap.size > 0) return null;
  const file = asset ? await resolveAssetBlob(asset) : await readRestoredOriginal(photo);
  if (!file) return null;
  return extractDisplaySafeBlob(file, photo.fileName);
}
