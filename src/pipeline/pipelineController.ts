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
import { layer2Limit, MAX_RECOVERY_PHOTOS, SpeedMeter } from "../lib/timeForecast";
import {
  getSharedComputeWorkerClient,
  type ComputeWorkerClient,
} from "../lib/computeWorkerClient";
import { inspectPhotoContainer } from "../lib/canonContainer";
import {
  applyGroupSubjectSharpness,
  fuseGroupSemanticsAndTeam,
} from "../lib/groupInteraction";
import { orientEmbeddedJpeg } from "../lib/imageMetrics";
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
  loadAnalysisPreview,
  loadDirectoryHandle,
  loadPhotoThumbnail,
  saveAnalysisPreview,
  savePhotosBatch,
  savePhotoThumbnail,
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
  ChunkChannel,
  computeFocusChunkSize,
  DistinctOutputChunker,
  FocusOutputChunker,
  groupActionOutputsForJersey,
  groupDistinctOutputsForAction,
  groupRecoveryOutputsForJersey,
  JERSEY_CHUNK_SIZE,
  partitionIntoChunks,
  PoseOutputChunker,
  type CaptureWindowGroupingResult,
  type PhotoChunkItem,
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

async function resolveAssetBlob(asset: DiscoveredAsset): Promise<Blob | null> {
  if (asset.jpegFile) return asset.jpegFile;
  if (asset.jpegHandle) return asset.jpegHandle.getFile();
  if (asset.primaryFile) return asset.primaryFile;
  if (asset.primaryHandle) return asset.primaryHandle.getFile();
  if (asset.rawFile) return asset.rawFile;
  if (asset.rawHandle) return asset.rawHandle.getFile();
  return null;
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

  const saveThumbnail = async (photoId: string, blob: Blob) => {
    hooks?.memoryBlobs?.thumbnails.set(photoId, blob);
    if (persistToIdb) {
      await savePhotoThumbnail(photoId, blob).catch(() => {});
    }
  };

  const savePreview = async (photoId: string, blob: Blob) => {
    hooks?.memoryBlobs?.previews.set(photoId, blob);
    if (persistToIdb) {
      await saveAnalysisPreview(photoId, blob).catch(() => {});
    }
  };

  const loadPreview = async (photoId: string): Promise<Blob | null> => {
    const fromMem = hooks?.memoryBlobs?.previews.get(photoId);
    if (fromMem) return fromMem;
    if (persistToIdb) {
      const fromIdb = await loadAnalysisPreview(photoId).catch(() => null);
      if (fromIdb) return fromIdb;
    }
    const asset = assetMap.get(photoId);
    return asset ? resolveAssetBlob(asset) : null;
  };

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

  const captureSpeedMeter = new SpeedMeter();
  const poseSpeedMeter = new SpeedMeter();
  const focusSpeedMeter = new SpeedMeter();
  const layer3SpeedMeter = new SpeedMeter();
  const resetAllSpeedMeters = () => {
    captureSpeedMeter.reset();
    poseSpeedMeter.reset();
    focusSpeedMeter.reset();
    layer3SpeedMeter.reset();
  };
  const createdAtMs = Date.now();
  let poseCorpusVersion: number | undefined;
  let learnedPosePlayers: number | undefined;
  let poseInferredCount: number | undefined;
  const unflushedById = new Map<string, PhotoRecord>();
  const persistCheckpoint = async (batch: PhotoRecord[], phase = progress.phase) => {
    for (const photo of batch) {
      unflushedById.delete(photo.id);
    }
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
    if (unflushedById.size === 0) return;
    const pending = [...unflushedById.values()];
    unflushedById.clear();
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
          resetAllSpeedMeters();
          emitProgress({ phase, message });
          metricsPool.setPaused(false);
        });
      }
      await waitForResuming(activeSignal);
      throwIfAborted(activeSignal);
    }
  };

  try {
    if (signal.aborted) {
      onAbort();
      throw new DOMException("Pipeline cancelled", "AbortError");
    }

    // Models fall back to pixel estimates instead of failing a photo, so record every
    // fallback and error here; otherwise a broken model looks like a working one.
    type SemanticModel = "pose" | "siglip" | "vlm";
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

    let playerSharpSurvivors = 0;
    for (const photo of cachedPoses) {
      if (!photo.layer2?.playerSharpnessChecked) continue;
      const previousStatus = photo.stageStatus;
      if (applyPlayerGate(photo)) playerSharpSurvivors += 1;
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
    let layer2Done = cachedPoses.length;
    let layer2Total = cachedPoses.length + captureChunker.expectedPoseTotal;
    let poseFailures = 0;
    let playerSharpCompleted = initialCachedChecked;
    const getPlayerSharpTotal = () =>
      Math.max(playerSharpCompleted, layer2Total - poseFailures);
    const focusCounts = () => ({
      playerSharpTotal: getPlayerSharpTotal(),
      playerSharpCompleted,
      playerSharpSurvivors,
    });

    let captureDone = pendingLayer1.length === 0;
    let poseDone = captureDone && captureChunker.expectedPoseTotal === 0;

    const activePreDistinctPhase = (): PipelineProgress["phase"] => {
      if (!captureDone) return "scanning";
      if (!poseDone) return "layer2_pose";
      return "layer2_player_sharp";
    };

    const emitPreDistinctProgress = (
      stage: "capture" | "pose" | "focus",
      speed?: number,
      clearModelDownload = false,
    ) => {
      if (resuming) return;
      const phase = activePreDistinctPhase();
      const speedMatchesPhase =
        (phase === "scanning" && stage === "capture") ||
        (phase === "layer2_pose" && stage === "pose") ||
        (phase === "layer2_player_sharp" && stage === "focus");
      const psTotal = getPlayerSharpTotal();
      let message: string;
      if (phase === "scanning") {
        const downstreamActive =
          layer2Done > cachedPoses.length || playerSharpCompleted > initialCachedChecked;
        message = downstreamActive
          ? withModelProblem(
              `Read ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} · Pose ${layer2Done.toLocaleString()} / ${layer2Total.toLocaleString()} · Player sharp ${playerSharpCompleted.toLocaleString()} / ${psTotal.toLocaleString()}`,
              "pose",
            )
          : `Read ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} photos`;
      } else if (phase === "layer2_pose") {
        message = withModelProblem(
          `Layer 2 pose: ${layer2Done.toLocaleString()} / ${layer2Total.toLocaleString()} · Player sharp: ${playerSharpCompleted.toLocaleString()} / ${psTotal.toLocaleString()}`,
          "pose",
        );
      } else {
        message = `Player sharp: ${playerSharpCompleted.toLocaleString()} / ${psTotal.toLocaleString()} (${playerSharpSurvivors.toLocaleString()} kept)`;
      }
      emitProgress(
        {
          phase,
          layer1Completed: layer1Done,
          layer2Total,
          layer2Completed: layer2Done,
          ...focusCounts(),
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
      layer2Total,
      layer2Completed: layer2Done,
      ...focusCounts(),
      message: `Reading ${workingPhotos.length.toLocaleString()} photos...`,
    });

    captureSpeedMeter.reset();
    captureSpeedMeter.add(layer1Done);
    poseSpeedMeter.reset();
    focusSpeedMeter.reset();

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
    const vlmHasStopped = () => vlmFailuresInARow >= MAX_VLM_FAILURES;

    const analyzeWithModel = async (
      photo: PhotoRecord,
      model: SemanticModel,
      prefetchedBlob: Blob | null,
      activeSignal: AbortSignal,
    ) => {
      const previewBlob = prefetchedBlob ?? (await loadPreview(photo.id));
      throwIfAborted(activeSignal);
      syncOperatorEdits([photo]);
      if (!previewBlob || photo.operatorDecision === "reject") return false;
      if (model === "vlm" && !needsRead(photo)) return false;

      let layer3 = photo.layer3 ?? emptyLayer3;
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
        } else {
          const vlmAnchor = selectPanoramicVlmAnchor(photo);
          const semantic = await inferenceClient.runLayer3Vlm(
            {
              photoId: photo.id,
              imageBlob: previewBlob,
              jerseyCropBox: vlmAnchor?.box ?? photo.layer2?.jerseyCropBox ?? null,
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
          layer3 = { ...layer3, ...semantic };
          vlmFailuresInARow = 0;
        }
      } catch (error) {
        if (activeSignal.aborted) throw error;
        // Keep the scores from the other layers if one model fails on a photo.
        noteModelProblem(model, error);
        if (model === "vlm") {
          vlmFailuresInARow += 1;
          unread += 1;
          vlmError = error instanceof Error ? error.message : String(error);
        }
      }

      photo.layer3 = layer3;
      if (model === "vlm") {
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
      unflushedById.set(photo.id, photo);
      reportPhotoProcessed(photo);
      return true;
    };

    const initialScoredNonPicks = workingPhotos.filter(
      (photo) =>
        photo.operatorDecision !== "reject" &&
        photo.operatorDecision !== "pick" &&
        photo.layer3?.siglipActionScore != null,
    ).length;

    // Bounded channels connect Capture -> Pose -> Player Sharp with backpressure so
    // in-memory previewBlobs stay small even on 10,000+ photo cards. Downstream channels
    // (Focus -> Distinct -> Action) carry only lightweight PhotoRecord references (zero
    // blobs) so slow SigLIP loading or scoring never backpressure-stalls upstream stages.
    const captureToPoseChannel = new ChunkChannel<PhotoChunkItem[]>(2);
    const focusChunkSize = computeFocusChunkSize(metricsPool.size);
    const poseToFocusChannel = new ChunkChannel<PhotoChunkItem[]>(0);
    const focusToDistinctChannel = new ChunkChannel<PhotoRecord[]>(Number.MAX_SAFE_INTEGER);
    const distinctToActionChannel = new ChunkChannel<PhotoRecord[]>(Number.MAX_SAFE_INTEGER);
    const focusChunker = new FocusOutputChunker(
      workingPhotos,
      pipelineConfig.burstGapMs,
      pipelineConfig.burstHashSplitDistance,
    );
    const distinctChunker = new DistinctOutputChunker({
      totalPhotos: workingPhotos.length,
      pipelineConfig,
      portfolioConfig,
      alreadyScoredNonPicks: initialScoredNonPicks,
      chunkSize: ACTION_CHUNK_SIZE,
    });
    let actionStreamQueued = 0;
    let actionStreamCompleted = 0;
    const actionStreamCounts = () => {
      if (actionStreamQueued === 0 && actionStreamCompleted === 0) return {};
      const expectedActionTotal = Math.max(
        actionStreamQueued,
        actionStreamCompleted,
        Math.min(getPlayerSharpTotal(), Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates))),
      );
      return {
        layer3Completed: actionStreamCompleted,
        layer3Total: expectedActionTotal,
      };
    };

    const stageAbort = new AbortController();
    const forwardAbort = () => stageAbort.abort();
    signal.addEventListener("abort", forwardAbort, { once: true });
    const stageSignal = stageAbort.signal;

    let firstStageError: { error: unknown } | undefined;
    const failPreDistinct = (err: unknown) => {
      if (!firstStageError) firstStageError = { error: err };
      captureToPoseChannel.fail(err);
      poseToFocusChannel.fail(err);
      focusToDistinctChannel.fail(err);
      distinctToActionChannel.fail(err);
      stageAbort.abort();
    };

    const pendingCapturePushes: CaptureWindowGroupingResult[] = [];
    let capturePushDrain: Promise<void> | null = null;
    const drainCapturePushes = async () => {
      try {
        while (pendingCapturePushes.length > 0) {
          const { selected, skipped } = pendingCapturePushes.shift()!;
          // Unposed frames still participate in time/hash continuity and burst metadata.
          if (skipped.length) await focusToDistinctChannel.push(skipped, stageSignal);
          if (selected.length) await captureToPoseChannel.push(selected, stageSignal);
        }
      } finally {
        capturePushDrain = null;
      }
    };
    const pushReadyCaptureWindows = (
      groupedWindows: readonly CaptureWindowGroupingResult[],
    ): Promise<void> => {
      layer2Total = cachedPoses.length + captureChunker.expectedPoseTotal;
      for (const grouped of groupedWindows) {
        if (grouped.selected.length || grouped.skipped.length) pendingCapturePushes.push(grouped);
      }
      if (pendingCapturePushes.length > 0 && !capturePushDrain) {
        capturePushDrain = drainCapturePushes();
      }
      return capturePushDrain ?? Promise.resolve();
    };

    // Stage 1: Capture — reads files in bounded parallel lanes and groups each completed
    // window via CaptureOutputChunker into Pose-ready chunks in deterministic window order.
    const runCaptureStage = async () => {
      try {
        // Emit any already-captured leading windows immediately so Pose starts on resume.
        await pushReadyCaptureWindows(captureChunker.drainReadyWindows(syncOperatorEdits));

        const captureJobs: Array<{ windowIndex: number; photo: PhotoRecord }> = [];
        for (const plan of captureChunker.windows) {
          for (const photo of plan.pendingCapturePhotos) {
            captureJobs.push({ windowIndex: plan.windowIndex, photo });
          }
        }

        let cursor = 0;
        let laneFailure: { error: unknown } | undefined;
        const laneCount = Math.min(metricsPool.size * 2, captureJobs.length);
        const runCaptureLane = async () => {
          try {
            while (!laneFailure && !stageSignal.aborted && cursor < captureJobs.length) {
              if (pauseController.isCapturePaused()) break;
              const job = captureJobs[cursor++]!;
              const { photo, windowIndex } = job;
              await waitToDispatch(stageSignal);
              let previewBlob: Blob | null = null;
              const asset = assetMap.get(photo.id);
              const fileBlob = asset ? await resolveAssetBlob(asset) : null;
              throwIfAborted(stageSignal);
              if (asset && fileBlob) {
                await waitToDispatch(stageSignal);
                try {
                  const res: MetricsWorkerAnalyzeSuccess = await metricsPool.analyzeFile({
                    collectIdentity: params.collectIdentity,
                    file: fileBlob,
                    fileName: asset.fileName,
                    relativePath: asset.relativePath,
                    lastModified: photo.cameraLastModified ?? asset.lastModified,
                    signal: stageSignal,
                  });
                  throwIfAborted(stageSignal);
                  photo.fingerprint = res.fingerprint;
                  if (params.collectIdentity) {
                    photo.learningId = res.learningId;
                    photo.identityError = res.identityError;
                  }
                  photo.exif = res.exif;
                  photo.layer1 = res.layer1;
                  photo.stageStatus = "layer1_passed";
                  previewBlob = res.analysisBlob;
                  unflushedById.set(photo.id, photo);
                  await Promise.all([
                    saveThumbnail(photo.id, res.thumbnailBlob),
                    savePreview(photo.id, res.analysisBlob),
                  ]);
                } catch (err) {
                  if (stageSignal.aborted) throw err;
                  photo.stageStatus = "error";
                  unflushedById.set(photo.id, photo);
                }
                throwIfAborted(stageSignal);
                layer1Done += 1;
                reportPhotoProcessed(photo);
                emitPreDistinctProgress("capture", captureSpeedMeter.add(layer1Done));
              }

              const groupedWindows = captureChunker.recordPhoto(
                windowIndex,
                photo,
                previewBlob,
                syncOperatorEdits,
              );
              await pushReadyCaptureWindows(groupedWindows);

              if (pauseController.isPaused()) await waitToDispatch(stageSignal);
              if (unflushedById.size >= 12) {
                await persistCheckpoint([...unflushedById.values()]);
              }
            }
          } catch (error) {
            if (stageSignal.aborted) throw error;
            laneFailure ??= { error };
            failPreDistinct(error);
          }
        };

        if (laneCount > 0) {
          await Promise.allSettled(Array.from({ length: laneCount }, runCaptureLane));
        }
        if (laneFailure) throw laneFailure.error;
        throwIfAborted(stageSignal);

        const deferred = captureJobs.slice(cursor).map((job) => job.photo);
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
        captureDone = true;
        const trailing = pushReadyCaptureWindows(
          captureChunker.finishCapture(syncOperatorEdits, deferredIds),
        );
        if (!resuming) {
          poseSpeedMeter.reset();
          emitPreDistinctProgress("pose");
        }
        await trailing;
        throwIfAborted(stageSignal);
        captureToPoseChannel.close();
        // Keep unread records in the saved session so Capture can resume after a reload.
        if (deferred.length > 0) await persistCheckpoint(deferred);
      } catch (err) {
        failPreDistinct(err);
        throw err;
      }
    };

    // Stage 2: Pose & Eyes — pulls Capture chunks as they arrive, runs serialized WebGPU
    // pose inference, and groups outputs via PoseOutputChunker for Player Sharp.
    const runPoseStage = async () => {
      try {
        const poseChunker = new PoseOutputChunker(focusChunkSize);

        while (true) {
          const chunk = await captureToPoseChannel.pull(stageSignal);
          if (chunk === null) break;

          for (const item of chunk) {
            await waitToDispatch(stageSignal);
            const { photo } = item;
            const previewBlob = item.previewBlob ?? (await loadPreview(photo.id));
            item.previewBlob = null;
            throwIfAborted(stageSignal);

            if (previewBlob) {
              try {
                const analysis: Layer2PoseAnalysis = await inferenceClient.runLayer2Pose(
                  photo.id,
                  previewBlob,
                  pipelineConfig.poseModelId,
                  stageSignal,
                  pipelineConfig.poseRefinementModelId,
                );
                throwIfAborted(stageSignal);
                if (analysis.fallbackReason) noteModelProblem("pose", analysis.fallbackReason);
                applyLayer2PoseResult(photo, analysis);
                unflushedById.set(photo.id, photo);
                reportPhotoProcessed(photo);
              } catch (err) {
                if (stageSignal.aborted) throw err;
                // Non-fatal: keep Layer 1 metrics if a single frame fails pose inference.
                noteModelProblem("pose", err);
              }
            }
            throwIfAborted(stageSignal);
            if (resuming) await waitForResuming(stageSignal);
            layer2Done += 1;
            if (!photo.layer2) poseFailures += 1;
            emitPreDistinctProgress("pose", poseSpeedMeter.add(layer2Done), true);
            if (pauseController.isPaused()) await waitToDispatch(stageSignal);

            if (!photo.layer2 || photo.layer2.playerSharpnessChecked) {
              await focusToDistinctChannel.push([photo], stageSignal);
            } else {
              const readyFocusChunk = poseChunker.add(
                { photo, previewBlob },
                poseToFocusChannel.hasWaitingConsumer,
              );
              if (readyFocusChunk) {
                await poseToFocusChannel.push([...readyFocusChunk.items], stageSignal);
              }
            }
          }

          // Flush any partial Pose group at chunk boundary when Player Sharp is waiting
          // or no next Capture chunk is buffered yet, avoiding unnecessary idle gaps.
          if (
            poseChunker.bufferedCount > 0 &&
            (poseToFocusChannel.hasWaitingConsumer || captureToPoseChannel.bufferedCount === 0)
          ) {
            const flushed = poseChunker.flush();
            if (flushed) {
              await poseToFocusChannel.push([...flushed.items], stageSignal);
            }
          }
        }

        const trailing = poseChunker.flush();
        if (trailing) {
          await poseToFocusChannel.push([...trailing.items], stageSignal);
        }

        throwIfAborted(stageSignal);
        poseDone = true;
        poseToFocusChannel.close();
        if (!resuming) {
          focusSpeedMeter.reset();
          emitPreDistinctProgress("focus");
        }
      } catch (err) {
        failPreDistinct(err);
        throw err;
      }
    };

    // Stage 3: Player Sharp — runs any resumed cached-pose focus chunks directly first
    // (without stalling Pose), then pulls Pose chunks concurrently across the CPU pool.
    const runFocusStage = async () => {
      const processFocusChunk = async (chunk: readonly PhotoChunkItem[]) => {
        let itemFailure: { error: unknown } | undefined;
        await Promise.allSettled(
          chunk.map(async (item) => {
            try {
              const { photo } = item;
              await waitToDispatch(stageSignal);
              const blob = item.previewBlob ?? (await loadPreview(photo.id));
              item.previewBlob = null;
              throwIfAborted(stageSignal);
              await evaluatePlayerSharpness(photo, blob, stageSignal);
              throwIfAborted(stageSignal);
              if (applyPlayerGate(photo)) playerSharpSurvivors += 1;
              unflushedById.set(photo.id, photo);
              reportPhotoProcessed(photo);
              playerSharpCompleted += 1;
              emitPreDistinctProgress("focus", focusSpeedMeter.add(playerSharpCompleted));
            } catch (err) {
              if (!stageSignal.aborted) {
                itemFailure ??= { error: err };
                failPreDistinct(err);
              }
              throw err;
            }
          }),
        );
        if (itemFailure) throw itemFailure.error;
        throwIfAborted(stageSignal);

        await focusToDistinctChannel.push(chunk.map((item) => item.photo), stageSignal);
        if (pauseController.isPaused()) await waitToDispatch(stageSignal);
        if (unflushedById.size >= 12) {
          await persistCheckpoint([...unflushedById.values()]);
        }
      };

      try {
        const checked = cachedPoses.filter((p) => p.layer2?.playerSharpnessChecked);
        if (checked.length) await focusToDistinctChannel.push(checked, stageSignal);
        if (pendingCachedFocus.length > 0) {
          const cachedFocusChunks = partitionIntoChunks(pendingCachedFocus, focusChunkSize);
          for (const chunk of cachedFocusChunks) {
            throwIfAborted(stageSignal);
            await processFocusChunk(chunk.items.map((photo) => ({ photo, previewBlob: null })));
          }
        }

        while (true) {
          const chunk = await poseToFocusChannel.pull(stageSignal);
          if (chunk === null) break;
          await processFocusChunk(chunk);
        }
        focusToDistinctChannel.close();
      } catch (err) {
        failPreDistinct(err);
        throw err;
      }
    };

    const burstOperatorSignature = (p: PhotoRecord): string =>
      JSON.stringify([
        p.operatorDecision, p.starRating, p.manualJerseyNumber, p.manualPlayerName,
        p.panoramicOverride?.status,
      ]);
    const burstPolicy = pipelineConfig.burstSelectionPolicy ?? "distinct-v1";
    const preBurstOperatorSigs = new Map<string, string>();
    const distinctGroups: PhotoRecord[][] = [];
    let previousEnd = -Infinity;
    let overlappingWindows = false;
    let distinctCompleted = 0;
    let distinctSurvivors = 0;
    let distinctDuplicates = 0;
    const countDistinct = (photo: PhotoRecord) => {
      if (!hasPreview(photo) || !photo.layer2 || photo.stageStatus === "rejected_blur") return;
      if (photo.stageStatus === "burst_duplicate") distinctDuplicates++;
      else distinctSurvivors++;
    };

    const processDistinctChunk = async (photos: PhotoRecord[], sceneEnded = false) => {
      await waitToDispatch(stageSignal);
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
      throwIfAborted(stageSignal);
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
        unflushedById.set(photo.id, photo);
        queueLivePhoto(photo);
        countDistinct(photo);
      }
      distinctCompleted += grouped.length;
      const newGroups = distinctGroups.slice(chunkStartGroupIndex);
      const releasedActionChunks = distinctChunker.addBurstGroups(newGroups, sceneEnded);
      for (const actionChunk of releasedActionChunks) {
        actionStreamQueued += actionChunk.items.length;
      }
      emitProgress({
        distinctCompleted,
        distinctSurvivors,
        distinctDuplicates,
        ...actionStreamCounts(),
      });
      for (const actionChunk of releasedActionChunks) {
        await distinctToActionChannel.push([...actionChunk.items], stageSignal);
      }
    };

    const runDistinctStage = async () => {
      try {
        while (true) {
          const ready = await focusToDistinctChannel.pull(stageSignal);
          if (ready === null) break;
          for (const chunk of focusChunker.addChunks(ready)) {
            await processDistinctChunk(chunk.photos, chunk.sceneEnded);
          }
        }
        await waitToDispatch(stageSignal);
        emitProgress({
          phase: "grouping_bursts",
          ...focusCounts(),
          ...actionStreamCounts(),
          message: "Choosing distinct photos from each burst...",
        });
        for (const chunk of focusChunker.flushChunks()) {
          await processDistinctChunk(chunk.photos, chunk.sceneEnded);
        }
        distinctToActionChannel.close();
      } catch (err) {
        failPreDistinct(err);
        throw err;
      }
    };

    // Stage 5A (streamed): Action Scoring (SigLIP) — consumes completed scene chunks
    // released by Distinct as soon as a widely different new scene is detected, keeping
    // the pipeline flowing while Capture, Pose, Player Sharp, and Distinct continue.
    const runActionStage = async () => {
      try {
        while (true) {
          const chunk = await distinctToActionChannel.pull(stageSignal);
          if (chunk === null) break;
          const loaded = await Promise.all(
            chunk.map(async (photo) => ({
              photo,
              previewBlob: await loadPreview(photo.id),
            })),
          );
          for (const item of loaded) {
            await waitToDispatch(stageSignal);
            const blob = item.previewBlob;
            item.previewBlob = null;
            if (item.photo.layer3?.siglipActionScore != null) continue;
            const attempted = await analyzeWithModel(item.photo, "siglip", blob, stageSignal);
            throwIfAborted(stageSignal);
            if (attempted) {
              actionStreamCompleted += 1;
              emitProgress({
                ...actionStreamCounts(),
                modelDownloadPercent: null,
                activeModelLabel: null,
              });
            }
            if (pauseController.isPaused()) await waitToDispatch(stageSignal);
            if (unflushedById.size >= 12) {
              await persistCheckpoint([...unflushedById.values()]);
            }
          }
        }
      } catch (err) {
        failPreDistinct(err);
        throw err;
      }
    };

    try {
      const stageResults = await Promise.allSettled([
        runCaptureStage(),
        runPoseStage(),
        runFocusStage(),
        runDistinctStage(),
        runActionStage(),
      ]);
      if (firstStageError) throw firstStageError.error;
      const rejected = stageResults.find(
        (result): result is PromiseRejectedResult => result.status === "rejected",
      );
      if (rejected) throw rejected.reason;
    } finally {
      signal.removeEventListener("abort", forwardAbort);
    }

    await waitToDispatch();
    await persistCheckpoint([...unflushedById.values()]);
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
        if (changed || photo.burstId !== burstId) unflushedById.set(photo.id, photo);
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
    publishRankedSnapshot(afterBursts);
    emitProgress({
      distinctSurvivors,
      distinctDuplicates,
      selectedCount: afterBursts.selectedPhotos.length,
      message: `Found ${workingPhotos.filter((p) => p.isBurstLeader).length.toLocaleString()} bursts`,
    });

    // -------------------------------------------------------------------------
    // LAYER 3: Distinct -> Action Scoring (SigLIP) -> Jersey Reading (VLM)
    // Pose & SigLIP can stay co-resident in WebGPU memory while Distinct streams
    // scene chunks; after reconciliation, score the trailing scene / remaining
    // budget before switching to the large Qwen3-VL jersey reader.
    // -------------------------------------------------------------------------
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

    const runChunkedModelPass = async (
      model: SemanticModel,
      phase: "layer3_siglip" | "layer3_vlm" | "roster_recovery",
      chunks: readonly StageChunk<PhotoRecord>[],
      label: string,
      stillNeeded?: () => boolean,
      doneOffset = 0,
    ) => {
      const offset = Math.max(0, Math.floor(doneOffset));
      let total = offset + chunks.reduce((sum, chunk) => sum + chunk.items.length, 0);
      let done = offset;
      const describe = (completed: number) =>
        withModelProblem(`${label}: ${completed.toLocaleString()} / ${total.toLocaleString()}`, model);
      const report = (speed?: number) =>
        emitProgress(
          {
            phase,
            layer3Completed: done,
            layer3Total: total,
            modelDownloadPercent: null,
            activeModelLabel: null,
            message: describe(done),
          },
          speed,
        );
      layer3SpeedMeter.reset();
      report();
      if (total === offset) return 0;

      const prefetchChannel = new ChunkChannel<PhotoChunkItem[]>(1);
      const passAbort = new AbortController();
      const onPassAbort = () => passAbort.abort();
      signal.addEventListener("abort", onPassAbort, { once: true });
      const passSignal = passAbort.signal;
      let firstPassError: { error: unknown } | undefined;
      const failPass = (err: unknown) => {
        if (!firstPassError) firstPassError = { error: err };
        passAbort.abort();
        prefetchChannel.fail(err);
      };

      const prefetchTask = async () => {
        try {
          for (const chunk of chunks) {
            if (passSignal.aborted || signal.aborted) break;
            if (vlmHasStopped()) break;
            if (stillNeeded && !stillNeeded()) break;
            const loaded = await Promise.all(
              chunk.items.map(async (photo) => ({
                photo,
                previewBlob: await loadPreview(photo.id),
              })),
            );
            if (passSignal.aborted || signal.aborted || vlmHasStopped()) break;
            await prefetchChannel.push(loaded, passSignal);
          }
          prefetchChannel.close();
        } catch (err) {
          if (passSignal.aborted || signal.aborted) {
            prefetchChannel.close();
            return;
          }
          failPass(err);
          throw err;
        }
      };

      const consumeTask = async () => {
        const batch: PhotoRecord[] = [];
        let stoppedEarly = false;
        try {
          while (!stoppedEarly) {
            const items = await prefetchChannel.pull(passSignal);
            if (items === null) break;
            for (const item of items) {
              throwIfAborted(passSignal);
              if (vlmHasStopped()) {
                unread += total - done;
                stoppedEarly = true;
                break;
              }
              if (stillNeeded && !stillNeeded()) {
                stoppedEarly = true;
                break;
              }
              if (pauseController.isPaused()) {
                emitProgress({ phase: "paused", message: `Paused. ${describe(done)}` });
                flushUnflushedInBackground("paused");
                batch.length = 0;
                await pauseController.waitIfPaused(passSignal);
                layer3SpeedMeter.reset();
                report();
                if (stillNeeded && !stillNeeded()) {
                  stoppedEarly = true;
                  break;
                }
              }
              const blob = item.previewBlob;
              item.previewBlob = null;
              const attempted = await analyzeWithModel(item.photo, model, blob, passSignal);
              throwIfAborted(passSignal);
              if (!attempted) {
                total -= 1;
                report();
                continue;
              }
              done += 1;
              batch.push(item.photo);
              report(layer3SpeedMeter.add(done));
            }
            if (batch.length > 0) {
              await persistCheckpoint(batch.splice(0));
            }
          }
          if (!stoppedEarly && vlmHasStopped() && done < total) {
            unread += total - done;
            stoppedEarly = true;
          }
          if (stoppedEarly) {
            passAbort.abort();
            prefetchChannel.close();
          }
          throwIfAborted(signal);
          if (done < total) {
            total = done;
            report();
          }
          await persistCheckpoint(batch);
        } catch (err) {
          failPass(err);
          throw err;
        }
      };

      try {
        const passResults = await Promise.allSettled([prefetchTask(), consumeTask()]);
        if (firstPassError) throw firstPassError.error;
        const rejected = passResults.find(
          (result): result is PromiseRejectedResult => result.status === "rejected",
        );
        if (rejected) throw rejected.reason;
      } finally {
        signal.removeEventListener("abort", onPassAbort);
      }
      return done;
    };

    await runChunkedModelPass(
      "siglip",
      "layer3_siglip",
      actionChunks,
      "Scoring action and portraits",
      undefined,
      actionStreamCompleted,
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
      const verifyBatch: PhotoRecord[] = [];
      for (const photo of panoVerifyCandidates) {
        throwIfAborted(signal);
        if (pauseController.isPaused()) {
          await pauseController.waitIfPaused(signal);
        }
        const pano = photo.panoramicAction;
        if (!pano) continue;
        const asset = assetMap.get(photo.id);
        let originalBlob: Blob | undefined;
        if (asset) {
          try {
            originalBlob = (await resolveAssetBlob(asset)) ?? undefined;
          } catch {
            originalBlob = undefined;
          }
        }
        const fallbackPreview = originalBlob ? undefined : await loadPreview(photo.id);
        if (!originalBlob && !fallbackPreview) continue;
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
            signal,
          });
          throwIfAborted(signal);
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
          verifyBatch.push(photo);
          unflushedById.set(photo.id, photo);
          reportPhotoProcessed(photo);
        } catch (err) {
          if (signal.aborted) throw err;
        }
      }
      if (verifyBatch.length > 0) {
        await persistCheckpoint(verifyBatch);
      }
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
    const finalistChunks = needsCoverage()
      ? groupActionOutputsForJersey(
          selected,
          pipelineConfig,
          portfolioConfig,
          JERSEY_CHUNK_SIZE,
        )
      : [];
    const attempts = finalistChunks.length
      ? await runChunkedModelPass(
          "vlm",
          "layer3_vlm",
          finalistChunks,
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
        await runChunkedModelPass(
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
        unflushedById.set(photo.id, photo);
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
          unflushedById.set(existing.id, existing);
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
      if (unflushedById.size > 0) {
        const pending = [...unflushedById.values()];
        unflushedById.clear();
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
  if (kind === "thumbnail") {
    const mem = memoryBlobs?.thumbnails.get(photo.id);
    if (mem) return mem;
    const fromIdb = await loadPhotoThumbnail(photo.id).catch(() => null);
    if (fromIdb) return fromIdb;
  } else {
    const mem = memoryBlobs?.previews.get(photo.id);
    if (mem) return mem;
    const fromIdb = await loadAnalysisPreview(photo.id).catch(() => null);
    if (fromIdb) return fromIdb;
  }
  const asset = assetMap?.get(photo.id);
  if (!asset) return null;
  return resolveAssetBlob(asset);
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
  if (!file || !/\.cr[23]$/i.test(photo.fileName)) return file;

  const { previewBlob, previewHasOwnOrientation, exif } = await inspectPhotoContainer(
    file,
    photo.fileName,
  );
  if (previewBlob.type !== "image/jpeg") return null;
  return !previewHasOwnOrientation && exif.orientation > 1
    ? orientEmbeddedJpeg(previewBlob, exif.orientation)
    : previewBlob;
}
