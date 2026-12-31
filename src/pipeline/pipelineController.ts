import type {
  DiscoveredAsset,
  EnhanceCropMode,
  Layer2PoseAnalysis,
  Layer3SemanticAnalysis,
  MetricsWorkerAnalyzeSuccess,
  PhotoRecord,
  PipelineConfig,
  PipelineProgress,
  PortfolioConfig,
  RankedGameOutput,
  RosterPlayer,
  ScoringWeights,
} from "../types";
import { layer2Limit, MAX_RECOVERY_PHOTOS, SpeedMeter } from "../lib/timeForecast";
import {
  getSharedComputeWorkerClient,
  type ComputeWorkerClient,
} from "../lib/computeWorkerClient";
import { inspectPhotoContainer } from "../lib/canonContainer";
import { orientEmbeddedJpeg } from "../lib/imageMetrics";
import { livePhotoFields, type OperatorFields } from "../lib/operatorEdits";
import { hasPreview, isPhotoBlurry, isSameFile } from "../lib/photoAnalysis";
import { POSE_IDENTITY_VERSION } from "../lib/poseIdentity";
import { coverageNotice, isConfirmedMatch, normalizeJerseyNumber } from "../lib/roster";
import { applyBurstSelectionToGroup, scanFileList } from "../lib/sdScanner";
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
  selectBurstIdentityAnchorCandidates,
} from "./identityPropagation";
import {
  needsJerseyRead,
  selectLayer2Candidates,
  selectLayer3VlmCandidates,
  selectPreSiglipCandidates,
  selectRecoveryCandidates,
} from "./recoveryPlanner";
import {
  InferenceWorkerClient,
  MetricsWorkerPool,
  type WorkerLike,
} from "./workerClient";

export interface PauseController {
  isPaused: () => boolean;
  waitIfPaused: (signal: AbortSignal) => Promise<void>;
}

export function createPauseController(): {
  controller: PauseController;
  pause: () => void;
  resume: () => void;
} {
  let paused = false;
  let waiters: Array<() => void> = [];

  return {
    controller: {
      isPaused: () => paused,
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
  signal: AbortSignal;
  pauseController: PauseController;
  onProgress: (progress: PipelineProgress, photosPerSecond?: number) => void;
  onRankedSnapshot: (ranked: RankedGameOutput) => void;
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
    signal,
    pauseController,
    onProgress,
    onRankedSnapshot,
    onCancelPhotos,
    onPhotoProcessed,
    getOperatorFields,
    hooks,
  } = params;

  const persistToIdb = hooks?.persistToIndexedDb !== false;
  const startedAtMs = Date.now();
  const workingPhotos = params.photos.map((p) => ({ ...p }));
  const photoById = new Map<string, PhotoRecord>();
  for (const p of workingPhotos) {
    photoById.set(p.id, p);
  }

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

  const speedMeter = new SpeedMeter();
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
      totalPhotos: workingPhotos.length,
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
  const waitToDispatch = async () => {
    throwIfAborted(signal);
    if (pauseController.isPaused()) {
      flushUnflushedInBackground("paused");
      if (!resuming) {
        const { phase, message } = progress;
        metricsPool.setPaused(true);
        emitProgress({ phase: "paused", message: `Paused. ${message}` });
        resuming = pauseController.waitIfPaused(signal).then(() => {
          resuming = undefined;
          speedMeter.reset();
          emitProgress({ phase, message });
          metricsPool.setPaused(false);
        });
      }
      await resuming;
      throwIfAborted(signal);
    }
  };

  const runPhotoLanes = async (
    photos: PhotoRecord[],
    limit: number,
    checkpointEvery: number,
    process: (photo: PhotoRecord) => Promise<void>,
  ) => {
    let cursor = 0;
    let failure: { error: unknown } | undefined;
    const runLane = async () => {
      try {
        while (!failure && cursor < photos.length) {
          const photo = photos[cursor++];
          await waitToDispatch();
          await process(photo);
          throwIfAborted(signal);
          if (pauseController.isPaused()) await waitToDispatch();
          if (unflushedById.size >= checkpointEvery) {
            await persistCheckpoint([...unflushedById.values()]);
          }
        }
      } catch (error) {
        if (signal.aborted) throw error;
        // Stop admission, but don't tear down workers under another active lane.
        failure ??= { error };
      }
    };
    await Promise.all(Array.from({ length: Math.min(limit, photos.length) }, runLane));
    if (failure) throw failure.error;
    await waitToDispatch();
    await persistCheckpoint([...unflushedById.values()]);
    throwIfAborted(signal);
  };

  try {
    if (signal.aborted) {
      onAbort();
      throw new DOMException("Pipeline cancelled", "AbortError");
    }

    // -------------------------------------------------------------------------
    // Read previews and capture metadata without filtering on focus or bursts.
    // -------------------------------------------------------------------------
    emitProgress({
      phase: "scanning",
      message: `Reading ${workingPhotos.length.toLocaleString()} photos...`,
    });

    let layer1Done = workingPhotos.filter((p) => p.layer1 !== null).length;
    speedMeter.reset();
    speedMeter.add(layer1Done);
    const pendingLayer1 = workingPhotos.filter((p) => p.layer1 === null);

    // Keep at most one extra file per worker in read/cache I/O. A slow frame
    // no longer holds up the next checkpoint's worth of work.
    await runPhotoLanes(pendingLayer1, metricsPool.size * 2, 12, async (photo) => {
      const asset = assetMap.get(photo.id);
      if (!asset) return;
      const fileBlob = await resolveAssetBlob(asset);
      if (!fileBlob) return;
      await waitToDispatch();
      try {
        const res: MetricsWorkerAnalyzeSuccess = await metricsPool.analyzeFile({
          collectIdentity: params.collectIdentity,
          file: fileBlob,
          fileName: asset.fileName,
          relativePath: asset.relativePath,
          lastModified: photo.cameraLastModified ?? asset.lastModified,
          signal,
        });
        throwIfAborted(signal);
        photo.fingerprint = res.fingerprint;
        if (params.collectIdentity) {
          photo.learningId = res.learningId;
          photo.identityError = res.identityError;
        }
        photo.exif = res.exif;
        photo.layer1 = res.layer1;
        photo.stageStatus = "layer1_passed";
        unflushedById.set(photo.id, photo);
        await Promise.all([
          saveThumbnail(photo.id, res.thumbnailBlob),
          savePreview(photo.id, res.analysisBlob),
        ]);
      } catch (err) {
        if (signal.aborted) throw err;
        photo.stageStatus = "error";
        unflushedById.set(photo.id, photo);
      }
      throwIfAborted(signal);
      layer1Done += 1;
      onPhotoProcessed?.(photo);
      if (resuming) return;
      emitProgress(
        {
          layer1Completed: layer1Done,
          message: `Read ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} photos`,
        },
        speedMeter.add(layer1Done),
      );
    });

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
    // LAYER 2: WebGPU YOLOv8n-Pose (Frontal Face/Eyes + Skating Motion + Framing)
    // -------------------------------------------------------------------------
    const layer2Cap = layer2Limit(workingPhotos.length, pipelineConfig, portfolioConfig);
    syncOperatorEdits(workingPhotos);
    const layer2Candidates = selectLayer2Candidates(workingPhotos, layer2Cap);
    const pendingLayer2 = layer2Candidates.filter((p) => p.layer2 === null);

    // Resumed runs can have unchecked poses even outside the current pose budget.
    const cachedPoses = workingPhotos.filter((p) => hasPreview(p) && p.layer2 !== null);
    const pendingFocus = cachedPoses.filter((p) => !p.layer2?.playerSharpnessChecked);
    const applyPlayerGate = (photo: PhotoRecord) => {
      const blurry = isPhotoBlurry(photo, portfolioConfig.minSharpnessGate);
      photo.stageStatus = blurry ? "rejected_blur" : photo.layer3 ? "layer3_scored" : "layer2_scored";
      return !blurry;
    };
    let playerSharpTotal = cachedPoses.length + pendingLayer2.length;
    let playerSharpCompleted = cachedPoses.length - pendingFocus.length;
    let playerSharpSurvivors = 0;
    for (const photo of cachedPoses) {
      if (photo.layer2?.playerSharpnessChecked && applyPlayerGate(photo)) playerSharpSurvivors += 1;
    }
    const focusCounts = () => ({ playerSharpTotal, playerSharpCompleted, playerSharpSurvivors });
    let layer2Done = layer2Candidates.length - pendingLayer2.length;
    emitProgress({
      phase: "layer2_pose",
      layer1Completed: workingPhotos.length,
      layer2Total: layer2Candidates.length,
      layer2Completed: layer2Done,
      ...focusCounts(),
      message: `Layer 2: running WebGPU pose, eyes & framing on ${layer2Candidates.length.toLocaleString()} candidates...`,
    });

    const applyLayer2PoseResult = (
      photo: PhotoRecord,
      analysis: Layer2PoseAnalysis,
    ) => {
      photo.layer2 = analysis;
      photo.panoramicAction = evaluatePanoramicAction(photo);
      photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode);
      if (photo.stageStatus !== "layer3_scored") {
        photo.stageStatus = "layer2_scored";
      }
    };

    const evaluatePlayerSharpness = async (
      photo: PhotoRecord,
      previewBlob: Blob | null,
    ): Promise<void> => {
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
          const measured = await metricsPool.measurePlayerSharpness({
            photoId: photo.id,
            imageBlob: previewBlob,
            primarySubjectBox: l2.primarySubjectBox,
            eyeFocusBox: l2.eyeFocusBox,
            primaryKeypoints: l2.primaryKeypoints,
            eyesVisible: l2.eyesVisible,
            framingType: l2.framingType,
            signal,
          });
          throwIfAborted(signal);
          photo.layer2 = {
            ...l2,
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
          if (signal.aborted) throw err;
          photo.layer2 = { ...l2, playerSharpnessChecked: true };
        }
      } else {
        photo.layer2 = { ...l2, playerSharpnessChecked: true };
      }

      photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode);
    };

    speedMeter.reset();
    const reportFocus = () => {
      if (resuming) return;
      if (layer2Done < layer2Candidates.length) {
        emitProgress(focusCounts());
        return;
      }
      if (progress.phase !== "layer2_player_sharp") speedMeter.reset();
      emitProgress(
        {
          phase: "layer2_player_sharp",
          ...focusCounts(),
          message: `Player sharp: ${playerSharpCompleted.toLocaleString()} / ${playerSharpTotal.toLocaleString()} (${playerSharpSurvivors.toLocaleString()} kept)`,
        },
        speedMeter.add(playerSharpCompleted),
      );
    };
    const runPose = async (photo: PhotoRecord, previewBlob: Blob | null) => {
      await waitToDispatch();
      if (previewBlob) {
        try {
          const analysis: Layer2PoseAnalysis = await inferenceClient.runLayer2Pose(
            photo.id,
            previewBlob,
            pipelineConfig.poseModelId,
            signal,
            pipelineConfig.poseRefinementModelId,
          );
          throwIfAborted(signal);
          if (analysis.fallbackReason) noteModelProblem("pose", analysis.fallbackReason);
          applyLayer2PoseResult(photo, analysis);
          unflushedById.set(photo.id, photo);
          onPhotoProcessed?.(photo);
        } catch (err) {
          if (signal.aborted) throw err;
          // Non-fatal: keep Layer 1 metrics if a single frame fails pose inference
          noteModelProblem("pose", err);
        }
      }
      throwIfAborted(signal);
      if (resuming) await resuming;
      layer2Done += 1;
      if (!photo.layer2) playerSharpTotal -= 1;
      emitProgress(
        {
          layer2Completed: layer2Done,
          ...focusCounts(),
          modelDownloadPercent: null,
          activeModelLabel: null,
          message: withModelProblem(
            `Layer 2 pose: ${layer2Done.toLocaleString()} / ${layer2Candidates.length.toLocaleString()} · Player sharp: ${playerSharpCompleted.toLocaleString()} / ${playerSharpTotal.toLocaleString()}`,
            "pose",
          ),
        },
        speedMeter.add(layer2Done),
      );
      if (layer2Done === layer2Candidates.length) reportFocus();
    };

    // -------------------------------------------------------------------------
    // LAYER 2B: Player Sharp — Pose-Guided Subject Focus Verification
    // One preview per lane. Only pose calls are chained, in candidate order;
    // the next pose can run while the CPU pool measures the previous player.
    // -------------------------------------------------------------------------
    let poseTail = Promise.resolve();
    if (pendingLayer2.length === 0) reportFocus();
    await runPhotoLanes(
      [...pendingLayer2, ...pendingFocus],
      metricsPool.size + 1,
      20,
      async (photo) => {
        const preview = loadPreview(photo.id);
        if (!photo.layer2) {
          poseTail = Promise.all([poseTail, preview]).then(([, blob]) => runPose(photo, blob));
          await poseTail;
        }
        const blob = await preview;
        if (photo.layer2) {
          await waitToDispatch();
          await evaluatePlayerSharpness(photo, blob);
          throwIfAborted(signal);
          if (applyPlayerGate(photo)) playerSharpSurvivors += 1;
          unflushedById.set(photo.id, photo);
          onPhotoProcessed?.(photo);
          playerSharpCompleted += 1;
          reportFocus();
        }
      },
    );

    // Wait for every focus lane before comparing players within a burst.
    emitProgress({
      phase: "grouping_bursts",
      ...focusCounts(),
      message: "Choosing distinct photos from each burst...",
    });
    const burstOperatorSignature = (p: PhotoRecord): string =>
      `${p.operatorDecision}|${p.starRating}|${p.manualJerseyNumber ?? ""}|${p.manualPlayerName ?? ""}`;
    const burstPolicy = pipelineConfig.burstSelectionPolicy ?? "distinct-v1";
    syncOperatorEdits(workingPhotos);
    const preBurstOperatorSigs = new Map<string, string>();
    for (const p of workingPhotos) {
      preBurstOperatorSigs.set(p.id, burstOperatorSignature(p));
    }
    const withBursts = await computeClient.assignBursts({
      photos: workingPhotos,
      burstGapMs: pipelineConfig.burstGapMs,
      burstHashSplitDistance: pipelineConfig.burstHashSplitDistance,
      maxSurvivorsPerSubBurst: pipelineConfig.maxSurvivorsPerSubBurst,
      burstSelectionPolicy: burstPolicy,
      minSharpnessGate: portfolioConfig.minSharpnessGate,
    });
    throwIfAborted(signal);
    for (let i = 0; i < withBursts.length; i += 1) {
      workingPhotos[i] = withBursts[i];
      photoById.set(withBursts[i].id, withBursts[i]);
    }
    // Re-sync late operator edits made while the compute worker was running and
    // re-evaluate any affected burst groups so operator pins/rejects are respected.
    syncOperatorEdits(workingPhotos);
    const dirtyBurstIds = new Set<string>();
    for (const p of workingPhotos) {
      if (p.burstId && preBurstOperatorSigs.get(p.id) !== burstOperatorSignature(p)) {
        dirtyBurstIds.add(p.burstId);
      }
    }
    if (dirtyBurstIds.size > 0) {
      const dirtyGroups = new Map<string, PhotoRecord[]>();
      for (const p of workingPhotos) {
        if (p.burstId && dirtyBurstIds.has(p.burstId)) {
          let grp = dirtyGroups.get(p.burstId);
          if (!grp) {
            grp = [];
            dirtyGroups.set(p.burstId, grp);
          }
          grp.push(p);
        }
      }
      for (const [burstId, grp] of dirtyGroups) {
        grp.sort((a, b) => a.burstIndex - b.burstIndex);
        applyBurstSelectionToGroup(
          grp,
          burstId,
          pipelineConfig.maxSurvivorsPerSubBurst,
          burstPolicy,
          { minSharpnessGate: portfolioConfig.minSharpnessGate },
        );
      }
    }

    const afterBursts = await rankWorkingPhotos();
    throwIfAborted(signal);
    for (let i = 0; i < afterBursts.photos.length; i += 1) {
      workingPhotos[i] = afterBursts.photos[i];
      photoById.set(afterBursts.photos[i].id, afterBursts.photos[i]);
    }
    onRankedSnapshot(afterBursts);
    emitProgress({
      selectedCount: afterBursts.selectedPhotos.length,
      message: `Found ${workingPhotos.filter((p) => p.isBurstLeader).length.toLocaleString()} bursts`,
    });

    // -------------------------------------------------------------------------
    // LAYER 3: Score action before choosing which jerseys to read.
    // -------------------------------------------------------------------------
    const layer3Candidates = selectPreSiglipCandidates(
      workingPhotos.filter((p) =>
        p.operatorDecision === "pick" || (p.layer2 && p.stageStatus !== "burst_duplicate"),
      ),
      pipelineConfig.maxVlmCandidates,
      pipelineConfig.maxSurvivorsPerSubBurst,
      { minSharpnessGate: portfolioConfig.minSharpnessGate },
    );

    // Only one large model fits in memory, and loading one evicts the other. Each
    // model therefore handles every photo before the next model is loaded.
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

    const analyzeWithModel = async (photo: PhotoRecord, model: SemanticModel) => {
      const previewBlob = await loadPreview(photo.id);
      throwIfAborted(signal);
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
            signal,
          );
          throwIfAborted(signal);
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
            signal,
          );
          throwIfAborted(signal);
          layer3 = { ...layer3, ...semantic };
          vlmFailuresInARow = 0;
        }
      } catch (error) {
        if (signal.aborted) throw error;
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
      if (photo.layer2) {
        photo.panoramicAction = evaluatePanoramicAction(photo);
        photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode);
      }
      photo.stageStatus = "layer3_scored";
      unflushedById.set(photo.id, photo);
      onPhotoProcessed?.(photo);
      return true;
    };

    // A model that fails on several photos in a row does not work on this Mac, so the
    // run stops using it and says so instead of failing on every finalist.
    let vlmFailuresInARow = 0;
    let vlmError = "";
    let unread = 0;
    const vlmHasStopped = () => vlmFailuresInARow >= MAX_VLM_FAILURES;

    const runModelPass = async (
      model: SemanticModel,
      phase: "layer3_siglip" | "layer3_vlm" | "roster_recovery",
      candidates: readonly PhotoRecord[],
      label: string,
      stillNeeded?: () => boolean,
    ) => {
      let total = candidates.length;
      let done = 0;
      const describe = (done: number) =>
        withModelProblem(`${label}: ${done.toLocaleString()} / ${total.toLocaleString()}`, model);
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
      speedMeter.reset();
      const batch: PhotoRecord[] = [];
      report();

      for (const photo of candidates) {
        throwIfAborted(signal);
        if (vlmHasStopped()) {
          unread += total - done;
          break;
        }
        if (stillNeeded && !stillNeeded()) break;
        if (pauseController.isPaused()) {
          emitProgress({ phase: "paused", message: `Paused. ${describe(done)}` });
          flushUnflushedInBackground("paused");
          batch.length = 0;
          await pauseController.waitIfPaused(signal);
          speedMeter.reset();
          report();
          if (stillNeeded && !stillNeeded()) break;
        }
        const attempted = await analyzeWithModel(photo, model);
        throwIfAborted(signal);
        if (!attempted) {
          total -= 1;
          report();
          continue;
        }
        done += 1;
        batch.push(photo);
        if (batch.length >= 12) await persistCheckpoint(batch.splice(0));
        report(speedMeter.add(done));
      }
      throwIfAborted(signal);
      if (done < total) {
        total = done;
        report();
      }
      await persistCheckpoint(batch);
      return done;
    };

    const pendingAction = layer3Candidates.filter(
      (photo) =>
        photo.layer3?.siglipActionScore == null &&
        (!isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) || photo.operatorDecision === "pick"),
    );
    await runModelPass("siglip", "layer3_siglip", pendingAction, "Scoring action and portraits");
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
            photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode);
          }
          verifyBatch.push(photo);
          unflushedById.set(photo.id, photo);
          onPhotoProcessed?.(photo);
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
    onRankedSnapshot(provisional);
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
    const finalists = needsCoverage()
      ? selectLayer3VlmCandidates(
          selected.filter(needsRead),
          limit,
          pipelineConfig.maxSurvivorsPerSubBurst,
          portfolioConfig.minSharpnessGate,
        )
      : [];
    const attempts = finalists.length
      ? await runModelPass("vlm", "layer3_vlm", finalists, "Checking selected jerseys", needsCoverage)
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
      const reserves = workingPhotos.filter((photo) => !photo.selectedForGame && needsRead(photo));
      const anchors = selectBurstIdentityAnchorCandidates(
        [...selected, ...reserves],
        pipelineConfig.targetTeamName,
        roster,
        Math.min(40, recoveryLimit),
      ).filter((photo) => !photo.selectedForGame && needsRead(photo));
      const anchorIds = new Set(anchors.map((photo) => photo.id));
      const recovery = [
        ...anchors,
        ...selectRecoveryCandidates(
          reserves.filter((photo) => !anchorIds.has(photo.id)),
          missingCoverage(),
          recoveryLimit - anchors.length,
        ),
      ];
      if (recovery.length) {
        evidence.push(...recovery);
        await runModelPass("vlm", "roster_recovery", recovery, "Checking reserve jerseys", needsCoverage);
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
        onPhotoProcessed?.(photo);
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
      if (photo.layer2 && (!photo.autoCrop || photo.autoCrop.mode !== enhanceCropMode)) {
        photo.autoCrop = computePhotoAutoCrop(photo, enhanceCropMode);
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
    onRankedSnapshot(finalRanked);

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
        if (partialRanked) onRankedSnapshot(partialRanked);
      }
      throw new DOMException("Pipeline cancelled", "AbortError");
    }
    throw error;
  } finally {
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
