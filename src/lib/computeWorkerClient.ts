import {
  DEFAULT_CROP_AGGRESSIVENESS,
  type BackgroundBlurMode,
  type BurstSelectionPolicy,
  type CompactRankedGameOutput,
  type ComputeWorkerRequest,
  type ComputeWorkerResponse,
  type CropAggressiveness,
  type DiscoveredAsset,
  type EnhanceCropMode,
  type EnhancementPreviewOptions,
  type ExportEdits,
  type FullResolutionImage,
  type GroupInteractionAnalysis,
  type PhotoRecord,
  type PortfolioConfig,
  type RankedGameOutput,
  type RosterPlayer,
  type SaveProgress,
  type SaveSummary,
  type ScoringWeights,
} from "../types";
import type { DetectedGameSession } from "../pipeline/gameSessions";
import type { WorkerLike } from "../pipeline/workerClient";
import { handleComputeWorkerRequest } from "../workers/computeWorker";
import { resolveBlurSubject } from "./backgroundBlur";
import { shadowGuardEyeBox, type EnhancedPreviewResult } from "./enhancePicks";
import { buildSmartCropInput, computePhotoAutoCrop } from "./smartCrop";
import { isRawFileName } from "./rawFormats";
import { rawFileIdentity } from "./photoAnalysis";

type PreviewParams = EnhancementPreviewOptions & { blob: Blob };

interface ProgressCallbacks {
  onScanProgress?: (count: number) => void;
}

interface SaveOptions {
  photos: PhotoRecord[];
  signal: AbortSignal;
  onProgress: (progress: SaveProgress) => void;
}

/** Folder name for a game: its start time in UTC, so it is the same on every computer. */
export const gameFolderName = (startTimeMs: number): string =>
  new Date(startTimeMs).toISOString().slice(0, 19).replace("T", "_").replaceAll(":", "-");

function gameExportFolders(
  picks: readonly PhotoRecord[],
  games: readonly DetectedGameSession[],
): ReadonlyMap<string, string> | undefined {
  if (games.length < 2) return;
  const pickIds = new Set(picks.map((photo) => photo.id));
  const folders = new Map<string, string>();
  let gameCount = 0;
  for (const game of games) {
    const ids = [...game.photoIds].filter((id) => pickIds.has(id));
    if (ids.length === 0) continue;
    gameCount++;
    const folder = gameFolderName(game.startTimeMs);
    for (const id of ids) folders.set(id, folder);
  }
  return gameCount > 1 ? folders : undefined;
}

// Each full-size decode needs a bitmap, a canvas and a pixel buffer.
function enhancementConcurrency(): number {
  const device = globalThis.navigator;
  const cores = device?.hardwareConcurrency ?? 2;
  const memory = device && "deviceMemory" in device ? device.deviceMemory : undefined;
  if (cores < 2 || (typeof memory === "number" && memory <= 2)) return 1;
  if (cores >= 6 && typeof memory === "number" && memory > 4) return 3;
  return 2;
}

interface PendingRequest extends ProgressCallbacks {
  resolve: (response: ComputeWorkerResponse) => void;
  reject: (err: Error) => void;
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
 * portfolio scoring/ranking, and saving photo metadata in a Dedicated Web Worker
 * with transparent fallback in workerless test environments (e.g. Node/Vitest)
 * or when non-cloneable test handles are passed.
 */
function reattachGroupKeypoints(
  patchGroup: GroupInteractionAnalysis,
  originalGroup: GroupInteractionAnalysis | null | undefined,
): GroupInteractionAnalysis {
  if (!originalGroup) return patchGroup;
  const kpBySubjectId = new Map<string, GroupInteractionAnalysis["subjects"][number]["keypoints"]>();
  for (const subject of originalGroup.subjects) {
    kpBySubjectId.set(subject.subjectId, subject.keypoints);
  }
  if (originalGroup.excludedSubjects) {
    for (const subject of originalGroup.excludedSubjects) {
      kpBySubjectId.set(subject.subjectId, subject.keypoints);
    }
  }
  return {
    ...patchGroup,
    subjects: patchGroup.subjects.map((subject) => ({
      ...subject,
      keypoints: kpBySubjectId.get(subject.subjectId) ?? subject.keypoints,
    })),
    ...(patchGroup.excludedSubjects
      ? {
          excludedSubjects: patchGroup.excludedSubjects.map((subject) => ({
            ...subject,
            keypoints: kpBySubjectId.get(subject.subjectId) ?? subject.keypoints,
          })),
        }
      : {}),
  };
}

export function applyCompactRankedOutput(
  inputPhotos: readonly PhotoRecord[],
  compact: CompactRankedGameOutput,
): RankedGameOutput {
  const inputById = new Map<string, PhotoRecord>();
  for (const photo of inputPhotos) inputById.set(photo.id, photo);

  const mergedById = new Map<string, PhotoRecord>();
  const photos: PhotoRecord[] = [];

  for (const patch of compact.patches) {
    const base = inputById.get(patch.id);
    if (!base) continue;

    let layer2 = base.layer2;
    if ("groupInteraction" in patch && base.layer2) {
      const nextGroup = patch.groupInteraction
        ? reattachGroupKeypoints(patch.groupInteraction, base.layer2.groupInteraction)
        : patch.groupInteraction;
      layer2 = {
        ...base.layer2,
        groupInteraction: nextGroup,
      };
    }

    const merged: PhotoRecord = {
      ...base,
      layer2,
      ...(patch.matchedPlayers !== undefined ? { matchedPlayers: patch.matchedPlayers } : {}),
      sharpnessSubScore: patch.sharpnessSubScore,
      faceEyeSubScore: patch.faceEyeSubScore,
      movementSubScore: patch.movementSubScore,
      framingSubScore: patch.framingSubScore,
      editorialSubScore: patch.editorialSubScore,
      finalScore: patch.finalScore,
      globalRank: patch.globalRank,
      selectedForGame: patch.selectedForGame,
      selectionRank: patch.selectionRank,
      selectionReason: patch.selectionReason,
      ...("scoreboardAnchor" in patch ? { scoreboardAnchor: patch.scoreboardAnchor } : {}),
      ...("scoreboardBacktrack" in patch ? { scoreboardBacktrack: patch.scoreboardBacktrack } : {}),
      ...("panoramicAction" in patch ? { panoramicAction: patch.panoramicAction } : {}),
      ...("personalization" in patch ? { personalization: patch.personalization } : {}),
    };
    photos.push(merged);
    mergedById.set(merged.id, merged);
  }

  const selectedPhotos: PhotoRecord[] = [];
  for (const id of compact.selectedIds) {
    const photo = mergedById.get(id);
    if (photo) selectedPhotos.push(photo);
  }

  return {
    photos,
    selectedPhotos,
    rosterCoverage: compact.rosterCoverage,
    underrepresentedPlayers: compact.underrepresentedPlayers,
    ...(compact.learningComparison ? { learningComparison: compact.learningComparison } : {}),
  };
}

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

  // Latest-wins coalescing for interactive Loupe enhancement previews
  private enhancePreviewInFlight = false;
  private latestQueuedEnhancePreview: {
    params: PreviewParams;
    resolve: (result: EnhancedPreviewResult | null) => void;
    reject: (err: Error) => void;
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
      if (!entry) {
        if ("bitmap" in msg) msg.bitmap.close();
        return;
      }

      if (msg.type === "scan_progress") {
        entry.onScanProgress?.(msg.count);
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
    callbacks?: ProgressCallbacks,
  ): Promise<T> {
    const responses: ComputeWorkerResponse[] = [];
    await handleComputeWorkerRequest(request, (msg) => {
      if (msg.type === "scan_progress") {
        callbacks?.onScanProgress?.(msg.count);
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
    callbacks?: ProgressCallbacks,
  ): Promise<T> {
    const requestId = `c_${this.nextId++}`;
    const request = buildRequest(requestId);
    const worker = this.ensureWorker();
    if (!worker) {
      if ((request.type === "render_preview" || request.type === "decode_original") && typeof document !== "undefined") {
        throw new Error("Image preview decoding requires a Web Worker.");
      }
      return this.runDirect<T>(request, callbacks);
    }

    return new Promise<T>((resolve, reject) => {
      this.pending.set(requestId, {
        resolve: resolve as (response: ComputeWorkerResponse) => void,
        reject,
        ...callbacks,
      });
      try {
        worker.postMessage(request);
      } catch (err) {
        this.pending.delete(requestId);
        // Handle non-cloneable test mocks gracefully without failing callers
        if (
          err instanceof Error &&
          request.type !== "render_preview" &&
          request.type !== "decode_original" &&
          (err.name === "DataCloneError" || /could not be cloned/i.test(err.message))
        ) {
          void this.runDirect<T>(request, callbacks).then(resolve, reject);
          return;
        }
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  }

  async renderPreview(file: Blob, fileName: string, sourceKey: string, maxDim?: number, persistToIdb = true): Promise<Blob | null> {
    const pathname = globalThis.location?.pathname ?? "/";
    const cacheKey = JSON.stringify(["rendered-jpeg-v1", pathname, sourceKey, maxDim ?? "original"]);
    const result = await this.send<Extract<ComputeWorkerResponse, { type: "render_preview_result" }>>(
      (requestId) => ({ type: "render_preview", requestId, file, fileName, cacheKey, pathname, maxDim, persistToIdb }),
    );
    return result.blob;
  }

  async decodeOriginal(file: Blob, fileName: string): Promise<FullResolutionImage> {
    const { bitmap, width, height, previewBlob } = await this.send<
      Extract<ComputeWorkerResponse, { type: "decode_original_result" }>
    >((requestId) => ({ type: "decode_original", requestId, file, fileName }));
    return { bitmap, width, height, previewBlob };
  }

  async scanDirectory(
    dirHandle: FileSystemDirectoryHandle,
    onProgress?: (count: number) => void,
    verifyCached?: Extract<ComputeWorkerRequest, { type: "scan_directory" }>["verifyCached"],
  ): Promise<DiscoveredAsset[]> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "scan_directory_result" }>
    >(
      (requestId) => ({
        type: "scan_directory",
        requestId,
        dirHandle,
        verifyCached,
      }),
      { onScanProgress: onProgress },
    );
    return res.assets;
  }

  async assignBursts(params: {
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
    gameGroups?: string[][];
  }): Promise<RankedGameOutput> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "score_and_rank_result" }>
    >((requestId) => ({
      type: "score_and_rank",
      requestId,
      ...params,
    }));
    return applyCompactRankedOutput(params.photos, res.ranked);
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
    gameGroups?: string[][];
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

  async enhancePreview(params: PreviewParams): Promise<EnhancedPreviewResult> {
    const res = await this.send<
      Extract<ComputeWorkerResponse, { type: "enhance_preview_result" }>
    >((requestId) => ({
      type: "enhance_preview",
      requestId,
      ...params,
      cropRect: params.cropRect ?? null,
    }));
    return {
      bitmap: res.bitmap,
      width: res.width,
      height: res.height,
      metrics: res.metrics,
    };
  }

  /**
   * Coalesced latest-wins enhancement preview for rapid Loupe navigation.
   * Superseded queued requests resolve immediately with `null` so only the
   * most recent photo/crop runs after the active worker job finishes.
   */
  enhancePreviewLatest(params: PreviewParams): Promise<EnhancedPreviewResult | null> {
    if (this.disposed) {
      return Promise.reject(new Error("ComputeWorkerClient has been terminated"));
    }
    if (!this.enhancePreviewInFlight) {
      this.enhancePreviewInFlight = true;
      return this.enhancePreview(params).finally(() => {
        this.enhancePreviewInFlight = false;
        this.flushLatestQueuedEnhancePreview();
      });
    }

    return new Promise<EnhancedPreviewResult | null>((resolve, reject) => {
      if (this.latestQueuedEnhancePreview) {
        this.latestQueuedEnhancePreview.resolve(null);
      }
      this.latestQueuedEnhancePreview = { params, resolve, reject };
    });
  }

  private flushLatestQueuedEnhancePreview(): void {
    if (this.disposed || this.enhancePreviewInFlight || !this.latestQueuedEnhancePreview) {
      return;
    }
    const next = this.latestQueuedEnhancePreview;
    this.latestQueuedEnhancePreview = null;
    this.enhancePreviewInFlight = true;
    void this.enhancePreview(next.params)
      .then(
        (result) => next.resolve(result),
        (err) => next.reject(err instanceof Error ? err : new Error(String(err))),
      )
      .finally(() => {
        this.enhancePreviewInFlight = false;
        this.flushLatestQueuedEnhancePreview();
      });
  }

  async enhancePicks({
    photos,
    assetMap,
    destination,
    games = [],
    sourceDirectory,
    cropMode = "original",
    cropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
    backgroundBlur = "off",
    organizePanoramicSubfolders,
    gameFolderOf,
    onSaved,
    signal,
    onProgress,
  }: SaveOptions & {
    assetMap: ReadonlyMap<string, DiscoveredAsset>;
    destination: FileSystemDirectoryHandle;
    games?: readonly DetectedGameSession[];
    sourceDirectory?: FileSystemDirectoryHandle;
    cropMode?: EnhanceCropMode;
    cropAggressiveness?: CropAggressiveness;
    backgroundBlur?: BackgroundBlurMode;
    organizePanoramicSubfolders?: boolean;
    /** Puts every photo in this folder, also when all photos are from one game. */
    gameFolderOf?: (photo: PhotoRecord) => string;
    /** `file` is the path below the destination folder. */
    onSaved?: (photo: PhotoRecord, file: string, edits: ExportEdits) => void;
  }): Promise<SaveSummary> {
    signal.throwIfAborted();
    const picks = photos;
    const folders = gameExportFolders(picks, games);
    const directories = new Map<string, Promise<FileSystemDirectoryHandle>>();
    const getGameDirectory = (name: string) => {
      let directory = directories.get(name);
      if (!directory) {
        directory = destination.getDirectoryHandle(name, { create: true }).then(async (dir) => {
          if (sourceDirectory && (await sourceDirectory.resolve(dir)) !== null) {
            throw new Error("Choose an output folder outside the source folder.");
          }
          return dir;
        });
        directories.set(name, directory);
      }
      return directory;
    };
    const summary: SaveSummary = {
      enhancedFolder: destination.name, saved: 0, cropped: 0, panoramic: 0, unchanged: 0, skippedNoJpeg: 0,
      skippedOtherEdits: 0, failedFiles: [], stopped: false, error: null,
    };
    let next = 0;
    let consecutiveFailures = 0;

    // Pull only after the previous JPEG has been encoded and closed on disk.
    const runLane = async (client: ComputeWorkerClient) => {
      while (next < picks.length && !signal.aborted && !summary.stopped && !this.disposed) {
        const photo = picks[next++];
        try {
          const asset = assetMap.get(photo.id);
          const rawOriginal = asset?.rawHandle ?? asset?.rawFile;
          const original = rawOriginal ?? asset?.primaryHandle ?? asset?.primaryFile;
          if (!asset || !original) throw new Error("Original not found. Reopen the source folder.");
          const folder = gameFolderOf?.(photo) ?? (folders && (folders.get(photo.id) ?? "Unknown game"));
          const target = folder ? await getGameDirectory(folder) : destination;
          const identity = rawOriginal ? rawFileIdentity(asset) : asset;
          if (!identity) {
            throw new Error("RAW source metadata missing. Reopen the source folder.");
          }
          const blurSubject = resolveBlurSubject(photo, backgroundBlur);
          const crop =
            cropMode !== "none" && !photo.disableAutoCrop
              ? buildSmartCropInput(photo, cropMode, cropAggressiveness)
              : undefined;
          const cropDecision = crop && isRawFileName(original.name)
            ? computePhotoAutoCrop(photo, cropMode, cropAggressiveness)
            : undefined;
          const res = await client.send<
            Extract<ComputeWorkerResponse, { type: "enhance_pick_result" }>
          >((requestId) => ({
            type: "enhance_pick",
            requestId,
            destination: target,
            ...(organizePanoramicSubfolders !== undefined ? { organizePanoramicSubfolders } : {}),
            source: {
              original,
              fileSize: identity.fileSize,
              lastModified: identity.lastModified,
              rank: photo.selectionRank ?? photo.globalRank,
              eyeBox: shadowGuardEyeBox(photo.layer2),
              ...(crop ? { crop } : {}),
              ...(cropDecision ? { cropDecision } : {}),
              ...(blurSubject ? { blurSubject } : {}),
            },
          }));
          summary.saved++;
          if (res.cropped) summary.cropped = (summary.cropped ?? 0) + 1;
          if (res.panoramic) summary.panoramic = (summary.panoramic ?? 0) + 1;
          consecutiveFailures = 0;
          onSaved?.(photo, folder ? `${folder}/${res.file}` : res.file, res.edits);
        } catch (error) {
          summary.failedFiles.push(photo.fileName);
          summary.error = error instanceof Error ? error.message : String(error);
          if (++consecutiveFailures >= 3) summary.stopped = true;
        }
        onProgress({
          completed: summary.saved + summary.failedFiles.length,
          total: picks.length, currentFile: photo.fileName, enhancedFolder: destination.name,
        });
      }
    };

    if (!picks.length) return summary;
    const hasRaw = picks.some((photo) => {
      const asset = assetMap.get(photo.id);
      return asset?.rawHandle || asset?.rawFile || isRawFileName(asset?.fileName ?? photo.fileName);
    });
    const workerAvailable = !!this.ensureWorker();
    const count = workerAvailable ? Math.min(picks.length, hasRaw ? 1 : enhancementConcurrency()) : 1;
    // Terminating the RAW export worker releases the decoder's full-resolution WASM memory.
    const first = hasRaw && workerAvailable ? new ComputeWorkerClient(this.createWorker) : this;
    const extra = Array.from({ length: count - 1 }, () => new ComputeWorkerClient(this.createWorker));
    try {
      await Promise.all([first, ...extra].map(runLane));
      summary.stopped ||= next < picks.length;
      return summary;
    } finally {
      for (const client of extra) client.terminate();
      if (first !== this) first.terminate();
    }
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
    if (this.latestQueuedEnhancePreview) {
      this.latestQueuedEnhancePreview.reject(err);
      this.latestQueuedEnhancePreview = null;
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
let previewEnhancementWorkerClient: ComputeWorkerClient | null = null;

export function getSharedComputeWorkerClient(): ComputeWorkerClient {
  if (!sharedComputeWorkerClient) {
    sharedComputeWorkerClient = new ComputeWorkerClient();
  }
  return sharedComputeWorkerClient;
}

/**
 * Dedicated lazy compute worker for Loupe enhancement previews so scrubbing
 * through photos never waits behind directory scans, ranking, or metadata saves.
 */
export function getPreviewEnhancementWorkerClient(): ComputeWorkerClient {
  if (!previewEnhancementWorkerClient) {
    previewEnhancementWorkerClient = new ComputeWorkerClient();
  }
  return previewEnhancementWorkerClient;
}
