import type {
  DiscoveredAsset,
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
import { operatorFields, type OperatorFields } from "../lib/operatorEdits";
import { isPhotoBlurry, isPlayerBlurry, isSameFile } from "../lib/photoAnalysis";
import { POSE_IDENTITY_VERSION } from "../lib/poseIdentity";
import { scanFileList } from "../lib/sdScanner";
import { matchPhotoPlayers } from "../lib/teamJersey";
import {
  loadAnalysisPreview,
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
  selectLayer2Candidates,
  selectLayer3VlmCandidates,
  selectUnderQuotaRecoveryCandidates,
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
    return prev && isSameFile(prev, asset) ? prev : undefined;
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

  return { assets, assetMap, games, initialPhotos };
}

export async function discoverAssetsFromDirectory(
  dirHandle: FileSystemDirectoryHandle,
  sessionId: string,
  onProgress?: (count: number) => void,
  existingById?: Map<string, PhotoRecord>,
  computeClient: ComputeWorkerClient = getSharedComputeWorkerClient(),
): Promise<DiscoveryResult> {
  const assets = await computeClient.scanDirectory(dirHandle, onProgress);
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
    layer1Survivors: 0,
    burstDistinctCount: 0,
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
  sessionId: string;
  sourceName: string;
  photos: PhotoRecord[];
  assetMap: Map<string, DiscoveredAsset>;
  roster: RosterPlayer[];
  pipelineConfig: PipelineConfig;
  scoringWeights: ScoringWeights;
  portfolioConfig: PortfolioConfig;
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
   * The operator can favor, exclude, and assign photos during a run. The run works on
   * copies, so it reads the latest values here before it saves or ranks.
   */
  getOperatorFields?: (photoId: string) => OperatorFields | undefined;
  hooks?: PipelineRuntimeHooks;
}

function defaultCreateMetricsWorker(): WorkerLike {
  return new Worker(new URL("../workers/metricsWorker.ts", import.meta.url), {
    type: "module",
  }) as unknown as WorkerLike;
}

function defaultCreateInferenceWorker(): WorkerLike {
  return new Worker(new URL("../workers/inferenceWorker.ts", import.meta.url), {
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
    phase: "layer1_metrics",
    message: "Layer 1: measuring Canon EXIF, sharpness, and rink exposure...",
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
      if (latest) Object.assign(photo, operatorFields(latest));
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
    hooks?.createInferenceWorker ?? defaultCreateInferenceWorker,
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

  try {
    if (signal.aborted) {
      onAbort();
      throw new DOMException("Pipeline cancelled", "AbortError");
    }

    // -------------------------------------------------------------------------
    // LAYER 1: Fast Parallel Technical Metrics + Burst Deduplication
    // -------------------------------------------------------------------------
    emitProgress({
      phase: "layer1_metrics",
      message: `Layer 1: analyzing ${workingPhotos.length.toLocaleString()} frames across worker pool...`,
    });

    let layer1Done = workingPhotos.filter((p) => p.layer1 !== null).length;
    speedMeter.reset();
    speedMeter.add(layer1Done);
    const pendingLayer1 = workingPhotos.filter((p) => p.layer1 === null);
    const BATCH_SIZE = 12;

    for (let i = 0; i < pendingLayer1.length; i += BATCH_SIZE) {
      throwIfAborted(signal);
      if (pauseController.isPaused()) {
        emitProgress({ phase: "paused", message: "Paused during Layer 1 metrics" });
        flushUnflushedInBackground("paused");
        await pauseController.waitIfPaused(signal);
        speedMeter.reset();
        speedMeter.add(layer1Done);
        emitProgress({ phase: "layer1_metrics", message: "Resumed Layer 1 metrics..." });
      }

      const slice = pendingLayer1.slice(i, i + BATCH_SIZE);
      const completedBatch: PhotoRecord[] = [];

      await Promise.all(
        slice.map(async (photo) => {
          if (signal.aborted) return;
          const asset = assetMap.get(photo.id);
          if (!asset) return;
          const fileBlob = await resolveAssetBlob(asset);
          if (!fileBlob || signal.aborted) return;
          try {
            const res: MetricsWorkerAnalyzeSuccess = await metricsPool.analyzeFile({
              file: fileBlob,
              fileName: asset.fileName,
              relativePath: asset.relativePath,
              lastModified: photo.cameraLastModified ?? asset.lastModified,
              minSharpnessGate: portfolioConfig.minSharpnessGate,
              signal,
            });
            if (signal.aborted) return;
            photo.fingerprint = res.fingerprint;
            photo.exif = res.exif;
            photo.layer1 = res.layer1;
            photo.stageStatus = res.layer1.isBlurry ? "rejected_blur" : "layer1_passed";
            layer1Done += 1;
            completedBatch.push(photo);
            unflushedById.set(photo.id, photo);
            await Promise.all([
              saveThumbnail(photo.id, res.thumbnailBlob),
              savePreview(photo.id, res.analysisBlob),
            ]);
            if (!signal.aborted) onPhotoProcessed?.(photo);
          } catch {
            if (signal.aborted) return;
            photo.stageStatus = "error";
            layer1Done += 1;
            completedBatch.push(photo);
            unflushedById.set(photo.id, photo);
            onPhotoProcessed?.(photo);
          }
        }),
      );

      throwIfAborted(signal);
      await persistCheckpoint(completedBatch);
      const survivors = workingPhotos.filter(
        (p) => p.layer1 !== null && !isPhotoBlurry(p),
      ).length;
      emitProgress(
        {
          layer1Completed: layer1Done,
          layer1Survivors: survivors,
          message: `Layer 1: ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} frames analyzed (${survivors.toLocaleString()} sharp)`,
        },
        speedMeter.add(layer1Done),
      );
    }

    // Assign Canon continuous-burst clusters & select sub-burst leaders off the main thread
    throwIfAborted(signal);
    const withBursts = await computeClient.assignBursts({
      photos: workingPhotos,
      burstGapMs: pipelineConfig.burstGapMs,
      burstHashSplitDistance: pipelineConfig.burstHashSplitDistance,
      maxSurvivorsPerSubBurst: pipelineConfig.maxSurvivorsPerSubBurst,
    });
    throwIfAborted(signal);
    for (let i = 0; i < withBursts.length; i += 1) {
      workingPhotos[i] = withBursts[i];
      photoById.set(withBursts[i].id, withBursts[i]);
    }

    const burstDistinctCount = workingPhotos.filter(
      (p) => p.isBurstLeader && p.layer1 !== null && !isPhotoBlurry(p),
    ).length;
    const layer1Survivors = workingPhotos.filter(
      (p) => p.layer1 !== null && !isPhotoBlurry(p),
    ).length;

    const afterL1 = await rankWorkingPhotos();
    throwIfAborted(signal);
    for (let i = 0; i < afterL1.photos.length; i += 1) {
      workingPhotos[i] = afterL1.photos[i];
      photoById.set(afterL1.photos[i].id, afterL1.photos[i]);
    }
    onRankedSnapshot(afterL1);

    emitProgress({
      layer1Completed: workingPhotos.length,
      layer1Survivors,
      burstDistinctCount,
      selectedCount: afterL1.selectedPhotos.length,
      message: `Layer 1 complete: ${layer1Survivors.toLocaleString()} sharp frames across ${burstDistinctCount.toLocaleString()} bursts`,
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
    const layer2Candidates = selectLayer2Candidates(
      workingPhotos,
      layer2Cap,
      pipelineConfig.maxSurvivorsPerSubBurst,
    );
    const pendingLayer2 = layer2Candidates.filter((p) => p.layer2 === null);

    let layer2Done = layer2Candidates.length - pendingLayer2.length;
    emitProgress({
      phase: "layer2_pose",
      layer2Total: layer2Candidates.length,
      layer2Completed: layer2Done,
      message: `Layer 2: running WebGPU pose, eyes & framing on ${layer2Candidates.length.toLocaleString()} sharp candidates...`,
    });

    const applyLayer2PoseResult = (
      photo: PhotoRecord,
      analysis: Layer2PoseAnalysis,
    ) => {
      photo.layer2 = analysis;
      if (photo.stageStatus !== "layer3_scored") {
        photo.stageStatus = "layer2_scored";
      }
    };

    const evaluateAndGatePlayerSharpness = async (
      photo: PhotoRecord,
      previewBlob: Blob | null,
    ): Promise<boolean> => {
      const l2 = photo.layer2;
      if (!l2) return false;

      if (
        !l2.playerSharpnessChecked &&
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
            subjectFocusRatio: measured.subjectFocusRatio,
            playerFocusQuality: measured.playerFocusQuality,
            playerSharpnessChecked: true,
          };
        } catch (err) {
          if (signal.aborted) throw err;
          photo.layer2 = { ...l2, playerSharpnessChecked: true };
        }
      } else if (!l2.playerSharpnessChecked) {
        photo.layer2 = { ...l2, playerSharpnessChecked: true };
      }

      const playerBlurry = isPlayerBlurry(photo, portfolioConfig.minSharpnessGate);
      if (playerBlurry) {
        photo.stageStatus = "rejected_blur";
        return false;
      }
      if (photo.stageStatus !== "layer3_scored") {
        photo.stageStatus = "layer2_scored";
      }
      return true;
    };

    speedMeter.reset();
    const l2Batch: PhotoRecord[] = [];
    for (const candidate of pendingLayer2) {
      throwIfAborted(signal);
      if (pauseController.isPaused()) {
        emitProgress({ phase: "paused", message: "Paused during Layer 2 pose analysis" });
        flushUnflushedInBackground("paused");
        l2Batch.length = 0;
        await pauseController.waitIfPaused(signal);
        speedMeter.reset();
        emitProgress({ phase: "layer2_pose", message: "Resumed Layer 2 pose analysis..." });
      }

      const photo = photoById.get(candidate.id) ?? candidate;
      const previewBlob = await loadPreview(photo.id);
      throwIfAborted(signal);
      if (previewBlob) {
        try {
          const analysis: Layer2PoseAnalysis = await inferenceClient.runLayer2Pose(
            photo.id,
            previewBlob,
            pipelineConfig.poseModelId,
            signal,
          );
          throwIfAborted(signal);
          if (analysis.fallbackReason) noteModelProblem("pose", analysis.fallbackReason);
          applyLayer2PoseResult(photo, analysis);
          l2Batch.push(photo);
          unflushedById.set(photo.id, photo);
          onPhotoProcessed?.(photo);
        } catch (err) {
          if (signal.aborted) throw err;
          // Non-fatal: keep Layer 1 metrics if a single frame fails pose inference
          noteModelProblem("pose", err);
        }
      }
      throwIfAborted(signal);
      layer2Done += 1;
      if (l2Batch.length >= 20) {
        await persistCheckpoint(l2Batch.splice(0, l2Batch.length));
      }
      emitProgress(
        {
          layer2Completed: layer2Done,
          modelDownloadPercent: null,
          activeModelLabel: null,
          message: withModelProblem(
            `Layer 2 pose: ${layer2Done.toLocaleString()} / ${layer2Candidates.length.toLocaleString()}`,
            "pose",
          ),
        },
        speedMeter.add(layer2Done),
      );
    }
    throwIfAborted(signal);
    await persistCheckpoint(l2Batch);

    const afterL2 = await rankWorkingPhotos();
    throwIfAborted(signal);
    for (let i = 0; i < afterL2.photos.length; i += 1) {
      workingPhotos[i] = afterL2.photos[i];
      photoById.set(afterL2.photos[i].id, afterL2.photos[i]);
    }
    onRankedSnapshot(afterL2);
    emitProgress({
      selectedCount: afterL2.selectedPhotos.length,
    });

    // -------------------------------------------------------------------------
    // LAYER 2B: Player Sharp — Pose-Guided Subject Focus Verification
    // Ensures the detected player itself (not the rink background) is sharp.
    // -------------------------------------------------------------------------
    const playerSharpCandidates = workingPhotos.filter(
      (p) => p.layer1 !== null && !p.layer1.isBlurry && p.layer2 !== null,
    );
    const pendingPlayerSharp = playerSharpCandidates.filter(
      (p) => !p.layer2?.playerSharpnessChecked,
    );
    let playerSharpCompleted =
      playerSharpCandidates.length - pendingPlayerSharp.length;
    let playerSharpSurvivors = playerSharpCandidates.filter(
      (p) =>
        p.layer2?.playerSharpnessChecked &&
        !isPlayerBlurry(p, portfolioConfig.minSharpnessGate),
    ).length;

    emitProgress({
      phase: "layer2_player_sharp",
      playerSharpTotal: playerSharpCandidates.length,
      playerSharpCompleted,
      playerSharpSurvivors,
      message: `Player sharp: verifying focus on ${playerSharpCandidates.length.toLocaleString()} detected players...`,
    });

    speedMeter.reset();
    let psCursor = 0;
    const psBatch: PhotoRecord[] = [];
    const playerSharpWorkerCount = Math.min(
      4,
      Math.max(1, pendingPlayerSharp.length),
    );

    const runPlayerSharpWorker = async () => {
      while (true) {
        throwIfAborted(signal);
        if (pauseController.isPaused()) {
          emitProgress({ phase: "paused", message: "Paused during Player Sharp verification" });
          flushUnflushedInBackground("paused");
          psBatch.length = 0;
          await pauseController.waitIfPaused(signal);
          speedMeter.reset();
          emitProgress({ phase: "layer2_player_sharp", message: "Resumed Player Sharp verification..." });
        }

        const idx = psCursor;
        if (idx >= pendingPlayerSharp.length) break;
        psCursor += 1;

        const candidate = pendingPlayerSharp[idx]!;
        const photo = photoById.get(candidate.id) ?? candidate;
        const previewBlob = await loadPreview(photo.id);
        throwIfAborted(signal);

        const isSharpPlayer = await evaluateAndGatePlayerSharpness(photo, previewBlob);
        throwIfAborted(signal);

        if (isSharpPlayer) {
          playerSharpSurvivors += 1;
        }
        playerSharpCompleted += 1;
        psBatch.push(photo);
        unflushedById.set(photo.id, photo);
        onPhotoProcessed?.(photo);

        if (psBatch.length >= 25) {
          const toFlush = psBatch.splice(0, psBatch.length);
          await persistCheckpoint(toFlush);
        }

        emitProgress(
          {
            phase: "layer2_player_sharp",
            playerSharpTotal: playerSharpCandidates.length,
            playerSharpCompleted,
            playerSharpSurvivors,
            message: `Player sharp: ${playerSharpCompleted.toLocaleString()} / ${playerSharpCandidates.length.toLocaleString()} (${playerSharpSurvivors.toLocaleString()} sharp players)`,
          },
          speedMeter.add(playerSharpCompleted),
        );
      }
    };

    if (pendingPlayerSharp.length > 0) {
      await Promise.all(
        Array.from({ length: playerSharpWorkerCount }, () => runPlayerSharpWorker()),
      );
    }
    throwIfAborted(signal);
    await persistCheckpoint(psBatch);

    const afterPlayerSharp = await rankWorkingPhotos();
    throwIfAborted(signal);
    for (let i = 0; i < afterPlayerSharp.photos.length; i += 1) {
      workingPhotos[i] = afterPlayerSharp.photos[i];
      photoById.set(afterPlayerSharp.photos[i].id, afterPlayerSharp.photos[i]);
    }
    onRankedSnapshot(afterPlayerSharp);
    emitProgress({
      playerSharpTotal: playerSharpCandidates.length,
      playerSharpCompleted: playerSharpCandidates.length,
      playerSharpSurvivors,
      selectedCount: afterPlayerSharp.selectedPhotos.length,
      message: `Player sharp complete: ${playerSharpSurvivors.toLocaleString()} / ${playerSharpCandidates.length.toLocaleString()} players in sharp focus`,
    });

    // -------------------------------------------------------------------------
    // LAYER 3: WebGPU SigLIP-2 Zero-Shot + VLM Jersey OCR & Editorial Coolness
    // -------------------------------------------------------------------------
    const layer3Candidates = selectLayer3VlmCandidates(
      workingPhotos,
      pipelineConfig.maxVlmCandidates,
      pipelineConfig.maxSurvivorsPerSubBurst,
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

    const needsModel = (photo: PhotoRecord, model: SemanticModel) => {
      if (
        model !== "pose" &&
        isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) &&
        photo.operatorDecision !== "pick"
      ) {
        return false;
      }
      return model === "pose"
        ? !photo.layer2
        : model === "siglip"
          ? (photo.layer3?.siglipActionScore ?? null) === null
          : !photo.layer3?.vlmAnalyzed;
    };

    const analyzeWithModel = async (photo: PhotoRecord, model: SemanticModel) => {
      const previewBlob = await loadPreview(photo.id);
      throwIfAborted(signal);
      if (!previewBlob) return;

      if (model === "pose") {
        try {
          const analysis = await inferenceClient.runLayer2Pose(
            photo.id,
            previewBlob,
            pipelineConfig.poseModelId,
            signal,
          );
          throwIfAborted(signal);
          if (analysis.fallbackReason) noteModelProblem("pose", analysis.fallbackReason);
          applyLayer2PoseResult(photo, analysis);
          await evaluateAndGatePlayerSharpness(photo, previewBlob);
          throwIfAborted(signal);
          unflushedById.set(photo.id, photo);
          onPhotoProcessed?.(photo);
        } catch (err) {
          if (signal.aborted) throw err;
          noteModelProblem("pose", err);
        }
        return;
      }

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
          const semantic = await inferenceClient.runLayer3Vlm(
            {
              photoId: photo.id,
              imageBlob: previewBlob,
              jerseyCropBox: photo.layer2?.jerseyCropBox ?? null,
              gameJersey: photo.teamJersey
                ? { team: photo.teamJersey, mainPlayer: photo.layer2?.jerseyColor ?? null }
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
          vlmError = error instanceof Error ? error.message : String(error);
        }
      }

      photo.layer3 = layer3;
      photo.matchedPlayers = matchPhotoPlayers(photo, roster, pipelineConfig.targetTeamName);
      photo.stageStatus = "layer3_scored";
      unflushedById.set(photo.id, photo);
      onPhotoProcessed?.(photo);
    };

    // A model that fails on several photos in a row does not work on this Mac, so the
    // run stops using it and says so instead of failing on every finalist.
    let vlmFailuresInARow = 0;
    let vlmError = "";
    const vlmHasStopped = () => vlmFailuresInARow >= MAX_VLM_FAILURES;

    const runModelPass = async (
      model: SemanticModel,
      phase: "layer3_siglip" | "layer3_vlm" | "roster_recovery",
      candidates: readonly PhotoRecord[],
      label: string,
    ) => {
      const total = candidates.length;
      const describe = (done: number) =>
        withModelProblem(`${label}: ${done.toLocaleString()} / ${total.toLocaleString()}`, model);
      const counts = (done: number) =>
        phase !== "roster_recovery"
          ? { layer3Completed: done, layer3Total: total }
          : model === "siglip"
            ? { recoveryActionLeft: total - done }
            : model === "vlm"
              ? { recoveryActionLeft: 0, recoveryJerseyLeft: total - done }
              : { recoveryActionLeft: total, recoveryJerseyLeft: total };
      speedMeter.reset();
      const batch: PhotoRecord[] = [];
      const pending = candidates.filter((c) => needsModel(photoById.get(c.id) ?? c, model));
      let done = total - pending.length;
      emitProgress({ phase, ...counts(done), message: describe(done) });

      for (const candidate of pending) {
        throwIfAborted(signal);
        if (model === "vlm" && vlmHasStopped()) break;
        if (pauseController.isPaused()) {
          emitProgress({ phase: "paused", message: `Paused. ${describe(done)}` });
          flushUnflushedInBackground("paused");
          batch.length = 0;
          await pauseController.waitIfPaused(signal);
          speedMeter.reset();
          emitProgress({ phase, message: describe(done) });
        }
        const photo = photoById.get(candidate.id) ?? candidate;
        await analyzeWithModel(photo, model);
        throwIfAborted(signal);
        done += 1;
        batch.push(photo);
        if (batch.length >= 12) await persistCheckpoint(batch.splice(0));
        emitProgress(
          {
            phase,
            ...counts(done),
            modelDownloadPercent: null,
            activeModelLabel: null,
            message: describe(done),
          },
          speedMeter.add(done),
        );
      }
      throwIfAborted(signal);
      await persistCheckpoint(batch);
    };

    await runModelPass("siglip", "layer3_siglip", layer3Candidates, "Scoring action and portraits");
    await runModelPass("vlm", "layer3_vlm", layer3Candidates, "Reading jersey numbers");

    // Burst-anchor VLM pass + cross-frame identity propagation:
    // Forward-facing hockey skaters have no front chest numbers, and goalies rarely show backs.
    throwIfAborted(signal);
    if (!vlmHasStopped()) {
      const anchorCandidates = selectBurstIdentityAnchorCandidates(
        workingPhotos,
        pipelineConfig.targetTeamName,
        roster,
      );
      if (anchorCandidates.length > 0) {
        await runModelPass(
          "vlm",
          "layer3_vlm",
          anchorCandidates,
          "Reading burst anchor jerseys",
        );
      }
    }
    throwIfAborted(signal);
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
    // ROSTER RECOVERY PASS: Ensure every 14UAA player gets >= 1 (ideally 2+)
    // -------------------------------------------------------------------------
    throwIfAborted(signal);
    if (pipelineConfig.enableRosterRecoveryPass && roster.length > 0 && !vlmHasStopped()) {
      const recovery = selectUnderQuotaRecoveryCandidates({
        photos: workingPhotos,
        roster,
        idealPerPlayer: portfolioConfig.preferredMinPerPlayer,
        minimums: portfolioConfig,
        maxRecoveryBatch: MAX_RECOVERY_PHOTOS,
      });

      if (recovery.recoveryCandidates.length > 0) {
        emitProgress({
          phase: "roster_recovery",
          message: `Roster recovery: scanning ${recovery.recoveryCandidates.length} extra sharp frames for ${recovery.missingPlayers.length + recovery.underIdealPlayers.length} underrepresented players...`,
        });

        for (const model of ["pose", "siglip", "vlm"] as const) {
          await runModelPass(
            model,
            "roster_recovery",
            recovery.recoveryCandidates,
            {
              pose: "Roster recovery, finding poses",
              siglip: "Roster recovery, scoring action",
              vlm: "Roster recovery, reading jerseys",
            }[model],
          );
        }

        throwIfAborted(signal);
        const propagatedAfterRecovery = propagateCrossFrameHockeyIdentities(
          workingPhotos,
          pipelineConfig,
          roster,
        );
        if (propagatedAfterRecovery.length > 0) {
          for (const photo of propagatedAfterRecovery) {
            unflushedById.set(photo.id, photo);
            onPhotoProcessed?.(photo);
          }
          await persistCheckpoint(propagatedAfterRecovery);
        }
      }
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
    emitProgress({
      phase: "layer4_ranking",
      message: "Layer 4: optimizing top game portfolio with per-player quotas...",
    });

    const finalRanked = await rankWorkingPhotos();
    throwIfAborted(signal);

    await persistCheckpoint(finalRanked.photos, "complete");
    onRankedSnapshot(finalRanked);

    const metCount = finalRanked.rosterCoverage.filter((c) => c.status === "met").length;
    const totalRoster = finalRanked.rosterCoverage.length;
    const unread = layer3Candidates.filter(
      (c) => !photoById.get(c.id)?.layer3?.vlmAnalyzed,
    ).length;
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
          ? `Ranked ${finalRanked.photos.length.toLocaleString()} photos · Selected ${finalRanked.selectedPhotos.length} (${metCount}/${totalRoster} players have enough photos)${poseSummary}${jerseyProblem}`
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
  assetMap: Map<string, DiscoveredAsset>,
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
  const asset = assetMap.get(photo.id);
  if (!asset) return null;
  return resolveAssetBlob(asset);
}
