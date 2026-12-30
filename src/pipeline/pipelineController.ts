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
import { assignBursts, scanDirectoryHandle, scanFileList } from "../lib/sdScanner";
import { scoreAndRankAllPhotos } from "../lib/portfolioRanker";
import { resolvePhotoPlayers } from "../lib/roster";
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
          if (signal.aborted) {
            onAbort();
            return;
          }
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

  const games = detectGameSessions(
    assets.map((asset) => ({
      id: asset.id,
      fileName: asset.fileName,
      relativePath: asset.relativePath,
      lastModified: asset.lastModified,
      sizeBytes: asset.fileSize,
    })),
  );

  const initialPhotos = assets.map((asset) => {
    const prev = existingById?.get(asset.id);
    if (
      prev &&
      prev.fileSize === asset.fileSize &&
      prev.lastModified === asset.lastModified
    ) {
      return { ...prev, sessionId };
    }
    return buildInitialPhotoRecord(asset, sessionId);
  });

  return { assets, assetMap, games, initialPhotos };
}

export async function discoverAssetsFromDirectory(
  dirHandle: FileSystemDirectoryHandle,
  sessionId: string,
  onProgress?: (count: number) => void,
  existingById?: Map<string, PhotoRecord>,
): Promise<DiscoveryResult> {
  const assets = await scanDirectoryHandle(dirHandle, onProgress);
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
    layer3Completed: 0,
    layer3Total: 0,
    selectedCount: 0,
    modelDownloadPercent: null,
    activeModelLabel: null,
    startedAtMs: null,
    elapsedMs: 0,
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

  const createdAtMs = Date.now();
  const persistCheckpoint = async (batch: PhotoRecord[]) => {
    if (!persistToIdb || batch.length === 0) return;
    await savePhotosBatch(batch).catch(() => {});
    await saveSessionMeta({
      id: sessionId,
      name: sourceName,
      sourceFolderName: sourceName,
      totalPhotos: workingPhotos.length,
      selectedCount: workingPhotos.filter((p) => p.selectedForGame).length,
      phase: progress.phase,
      createdAtMs,
      updatedAtMs: Date.now(),
    }).catch(() => {});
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

  try {
    // -------------------------------------------------------------------------
    // LAYER 1: Fast Parallel Technical Metrics + Burst Deduplication
    // -------------------------------------------------------------------------
    emitProgress({
      phase: "layer1_metrics",
      message: `Layer 1: analyzing ${workingPhotos.length.toLocaleString()} frames across worker pool...`,
    });

    const layer1Start = Date.now();
    let layer1Done = workingPhotos.filter((p) => p.layer1 !== null).length;
    const pendingLayer1 = workingPhotos.filter((p) => p.layer1 === null);
    const BATCH_SIZE = 12;

    for (let i = 0; i < pendingLayer1.length; i += BATCH_SIZE) {
      throwIfAborted(signal);
      if (pauseController.isPaused()) {
        emitProgress({ phase: "paused", message: "Paused during Layer 1 metrics" });
        await pauseController.waitIfPaused(signal);
        emitProgress({ phase: "layer1_metrics", message: "Resumed Layer 1 metrics..." });
      }

      const slice = pendingLayer1.slice(i, i + BATCH_SIZE);
      const completedBatch: PhotoRecord[] = [];

      await Promise.all(
        slice.map(async (photo) => {
          const asset = assetMap.get(photo.id);
          if (!asset) return;
          const fileBlob = await resolveAssetBlob(asset);
          if (!fileBlob) return;
          try {
            const res: MetricsWorkerAnalyzeSuccess = await metricsPool.analyzeFile({
              file: fileBlob,
              fileName: asset.fileName,
              relativePath: asset.relativePath,
              lastModified: asset.lastModified,
              minSharpnessGate: portfolioConfig.minSharpnessGate,
            });
            photo.fingerprint = res.fingerprint;
            photo.exif = res.exif;
            photo.layer1 = res.layer1;
            photo.stageStatus = res.layer1.isBlurry ? "rejected_blur" : "layer1_passed";
            await Promise.all([
              saveThumbnail(photo.id, res.thumbnailBlob),
              savePreview(photo.id, res.analysisBlob),
            ]);
          } catch {
            photo.stageStatus = "error";
          } finally {
            layer1Done += 1;
            completedBatch.push(photo);
          }
        }),
      );

      await persistCheckpoint(completedBatch);
      const elapsedSec = Math.max(0.1, (Date.now() - layer1Start) / 1000);
      const survivors = workingPhotos.filter(
        (p) => p.layer1 !== null && !p.layer1.isBlurry,
      ).length;
      emitProgress(
        {
          layer1Completed: layer1Done,
          layer1Survivors: survivors,
          message: `Layer 1: ${layer1Done.toLocaleString()} / ${workingPhotos.length.toLocaleString()} frames analyzed (${survivors.toLocaleString()} sharp)`,
        },
        layer1Done / elapsedSec,
      );
    }

    // Assign Canon continuous-burst clusters & select sub-burst leaders
    const withBursts = assignBursts(
      workingPhotos,
      pipelineConfig.burstGapMs,
      pipelineConfig.burstHashSplitDistance,
      pipelineConfig.maxSurvivorsPerSubBurst,
    );
    for (let i = 0; i < withBursts.length; i += 1) {
      workingPhotos[i] = withBursts[i];
      photoById.set(withBursts[i].id, withBursts[i]);
    }

    const burstDistinctCount = workingPhotos.filter(
      (p) => p.isBurstLeader && p.layer1 !== null && !p.layer1.isBlurry,
    ).length;
    const layer1Survivors = workingPhotos.filter(
      (p) => p.layer1 !== null && !p.layer1.isBlurry,
    ).length;

    const afterL1 = scoreAndRankAllPhotos(
      workingPhotos,
      scoringWeights,
      roster,
      portfolioConfig,
      pipelineConfig.targetTeamName,
    );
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

    // -------------------------------------------------------------------------
    // LAYER 2: WebGPU YOLOv8n-Pose (Frontal Face/Eyes + Skating Motion + Framing)
    // -------------------------------------------------------------------------
    const layer2Cap = Math.min(
      workingPhotos.length,
      Math.max(pipelineConfig.maxVlmCandidates * 3, portfolioConfig.targetCount * 6),
    );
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

    const layer2Start = Date.now();
    const l2Batch: PhotoRecord[] = [];
    for (const candidate of pendingLayer2) {
      throwIfAborted(signal);
      if (pauseController.isPaused()) {
        emitProgress({ phase: "paused", message: "Paused during Layer 2 pose analysis" });
        await pauseController.waitIfPaused(signal);
        emitProgress({ phase: "layer2_pose", message: "Resumed Layer 2 pose analysis..." });
      }

      const photo = photoById.get(candidate.id) ?? candidate;
      const previewBlob = await loadPreview(photo.id);
      if (previewBlob) {
        try {
          const analysis: Layer2PoseAnalysis = await inferenceClient.runLayer2Pose(
            photo.id,
            previewBlob,
            pipelineConfig.poseModelId,
          );
          photo.layer2 = analysis;
          if (photo.stageStatus !== "layer3_scored") {
            photo.stageStatus = "layer2_scored";
          }
          l2Batch.push(photo);
        } catch {
          // Non-fatal: keep Layer 1 metrics if a single frame fails pose inference
        }
      }
      layer2Done += 1;
      if (l2Batch.length >= 20) {
        await persistCheckpoint(l2Batch.splice(0, l2Batch.length));
      }
      const elapsedSec = Math.max(0.1, (Date.now() - layer2Start) / 1000);
      emitProgress(
        {
          layer2Completed: layer2Done,
          modelDownloadPercent: null,
          activeModelLabel: null,
          message: `Layer 2 pose: ${layer2Done.toLocaleString()} / ${layer2Candidates.length.toLocaleString()}`,
        },
        layer2Done / elapsedSec,
      );
    }
    await persistCheckpoint(l2Batch);

    const afterL2 = scoreAndRankAllPhotos(
      workingPhotos,
      scoringWeights,
      roster,
      portfolioConfig,
      pipelineConfig.targetTeamName,
    );
    for (let i = 0; i < afterL2.photos.length; i += 1) {
      workingPhotos[i] = afterL2.photos[i];
      photoById.set(afterL2.photos[i].id, afterL2.photos[i]);
    }
    onRankedSnapshot(afterL2);

    // -------------------------------------------------------------------------
    // LAYER 3: WebGPU SigLIP-2 Zero-Shot + VLM Jersey OCR & Editorial Coolness
    // -------------------------------------------------------------------------
    const layer3Candidates = selectLayer3VlmCandidates(
      workingPhotos,
      pipelineConfig.maxVlmCandidates,
      pipelineConfig.maxSurvivorsPerSubBurst,
    );
    const runVlm = pipelineConfig.inferenceMode !== "webgpu_fast";

    let layer3Done = 0;
    emitProgress({
      phase: "layer3_siglip",
      layer3Total: layer3Candidates.length,
      layer3Completed: 0,
      message: `Layer 3: semantic action, portrait & jersey analysis on ${layer3Candidates.length.toLocaleString()} finalists...`,
    });

    const layer3Start = Date.now();
    const l3Batch: PhotoRecord[] = [];
    const analyzeSemanticCandidate = async (photo: PhotoRecord, phaseLabel: "layer3_siglip" | "layer3_vlm" | "roster_recovery") => {
      const previewBlob = await loadPreview(photo.id);
      if (!previewBlob) return;

      let existingLayer3: Layer3SemanticAnalysis = photo.layer3 ?? {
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

      if (existingLayer3.siglipActionScore === null) {
        try {
          const siglip = await inferenceClient.runLayer3Siglip(
            photo.id,
            previewBlob,
            pipelineConfig.siglipModelId,
          );
          existingLayer3 = {
            ...existingLayer3,
            siglipActionScore: siglip.siglipActionScore,
            siglipPortraitScore: siglip.siglipPortraitScore,
            siglipFramingScore: siglip.siglipFramingScore,
          };
        } catch {
          // Continue to VLM or pose-only fallback
        }
      }

      if (runVlm && !existingLayer3.vlmAnalyzed) {
        emitProgress({ phase: phaseLabel === "layer3_siglip" ? "layer3_vlm" : phaseLabel });
        try {
          const vlm = await inferenceClient.runLayer3Vlm({
            photoId: photo.id,
            imageBlob: previewBlob,
            jerseyCropBox: photo.layer2?.jerseyCropBox ?? null,
            config: pipelineConfig,
            rosterHint: roster,
          });
          existingLayer3 = {
            ...existingLayer3,
            ...vlm,
          };
        } catch {
          // Preserve SigLIP + Layer 2 scores if VLM inference errors
        }
      }

      photo.layer3 = existingLayer3;
      photo.matchedPlayers = resolvePhotoPlayers(
        existingLayer3.detectedPlayers,
        roster,
        pipelineConfig.targetTeamName,
        photo.manualJerseyNumber,
        photo.manualPlayerName,
      );
      photo.stageStatus = "layer3_scored";
      l3Batch.push(photo);
    };

    for (const candidate of layer3Candidates) {
      throwIfAborted(signal);
      if (pauseController.isPaused()) {
        emitProgress({ phase: "paused", message: "Paused during Layer 3 semantic ranking" });
        await pauseController.waitIfPaused(signal);
      }
      const photo = photoById.get(candidate.id) ?? candidate;
      await analyzeSemanticCandidate(photo, "layer3_siglip");
      layer3Done += 1;
      if (l3Batch.length >= 12) {
        await persistCheckpoint(l3Batch.splice(0, l3Batch.length));
      }
      const elapsedSec = Math.max(0.1, (Date.now() - layer3Start) / 1000);
      emitProgress(
        {
          layer3Completed: layer3Done,
          modelDownloadPercent: null,
          activeModelLabel: null,
          message: `Layer 3 semantic: ${layer3Done.toLocaleString()} / ${layer3Candidates.length.toLocaleString()}`,
        },
        layer3Done / elapsedSec,
      );
    }
    await persistCheckpoint(l3Batch);

    // -------------------------------------------------------------------------
    // ROSTER RECOVERY PASS: Ensure every 14UAA player gets >= 1 (ideally 2+)
    // -------------------------------------------------------------------------
    if (pipelineConfig.enableRosterRecoveryPass && roster.length > 0 && runVlm) {
      const recovery = selectUnderQuotaRecoveryCandidates({
        photos: workingPhotos,
        roster,
        idealPerPlayer: portfolioConfig.preferredMinPerPlayer,
        maxRecoveryBatch: 60,
      });

      if (recovery.recoveryCandidates.length > 0) {
        emitProgress({
          phase: "roster_recovery",
          message: `Roster recovery: scanning ${recovery.recoveryCandidates.length} extra sharp frames for ${recovery.missingPlayers.length + recovery.underIdealPlayers.length} underrepresented players...`,
        });

        for (const candidate of recovery.recoveryCandidates) {
          throwIfAborted(signal);
          if (pauseController.isPaused()) {
            emitProgress({ phase: "paused", message: "Paused during roster recovery" });
            await pauseController.waitIfPaused(signal);
          }
          const photo = photoById.get(candidate.id) ?? candidate;
          if (!photo.layer2) {
            const previewBlob = await loadPreview(photo.id);
            if (previewBlob) {
              try {
                photo.layer2 = await inferenceClient.runLayer2Pose(
                  photo.id,
                  previewBlob,
                  pipelineConfig.poseModelId,
                );
              } catch {
                // ignore single-frame recovery failure
              }
            }
          }
          await analyzeSemanticCandidate(photo, "roster_recovery");
        }
        await persistCheckpoint(l3Batch);
      }
    }

    // -------------------------------------------------------------------------
    // LAYER 4: Final Portfolio Ranking + Guaranteed Per-Player Quotas
    // -------------------------------------------------------------------------
    emitProgress({
      phase: "layer4_ranking",
      message: "Layer 4: optimizing top game portfolio with per-player quotas...",
    });

    const finalRanked = scoreAndRankAllPhotos(
      workingPhotos,
      scoringWeights,
      roster,
      portfolioConfig,
      pipelineConfig.targetTeamName,
    );

    await persistCheckpoint(finalRanked.photos);
    onRankedSnapshot(finalRanked);

    const metCount = finalRanked.rosterCoverage.filter((c) => c.status === "met").length;
    const totalRoster = finalRanked.rosterCoverage.length;

    emitProgress({
      phase: "complete",
      selectedCount: finalRanked.selectedPhotos.length,
      modelDownloadPercent: null,
      activeModelLabel: null,
      message:
        totalRoster > 0
          ? `Ranked ${finalRanked.photos.length.toLocaleString()} photos · Selected ${finalRanked.selectedPhotos.length} (${metCount}/${totalRoster} players hit ${portfolioConfig.preferredMinPerPlayer}+ goal)`
          : `Ranked ${finalRanked.photos.length.toLocaleString()} photos · Selected top ${finalRanked.selectedPhotos.length}`,
    });

    return finalRanked;
  } finally {
    metricsPool.terminate();
    await inferenceClient.unloadModels().catch(() => {});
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
