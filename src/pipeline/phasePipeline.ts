import { isRawFileName } from "../lib/rawFormats";
import { isSameFile, rawFileIdentity } from "../lib/photoAnalysis";
import { getSharedComputeWorkerClient } from "../lib/computeWorkerClient";
import {
  loadAnalysisPreview,
  loadPhotoThumbnail,
  saveAnalysisPreview,
  savePhotoPreviews,
  savePhotoThumbnail,
} from "../lib/storage";
import { SpeedMeter } from "../lib/timeForecast";
import type { DiscoveredAsset, PhotoRecord } from "../types";
import type { PauseController } from "./pipelineController";
import {
  ChunkChannel,
  type PhotoChunkItem,
  type StageChunk,
} from "./stageChunks";

// IndexedDB holds every image; these are only for handoff between nearby stages.
export const MAX_MEMORY_THUMBNAILS = 256;
export const MAX_MEMORY_PREVIEWS = 24;

export type PhaseId =
  | "capture"
  | "pose"
  | "player_sharp"
  | "hockey_detect"
  | "burst_identity"
  | "distinct"
  | "action"
  | "panoramic_verify";

export interface MemoryBlobCache {
  thumbnails: Map<string, Blob>;
  previews: Map<string, Blob>;
}

export interface PhaseCounterInit {
  queued?: number;
  completed?: number;
  kept?: number;
  workerDropped?: number;
  gatedDropped?: number;
  plannedTotal?: number;
}

export interface PhaseCounterSnapshot {
  readonly queued: number;
  readonly completed: number;
  readonly kept: number;
  readonly dropped: number;
  readonly workerDropped: number;
  readonly gatedDropped: number;
  readonly plannedTotal: number;
}

/**
 * Invariant-enforcing progress counter shared by every pipeline phase.
 *
 * Guarantees at every snapshot:
 *  - `completed === kept + workerDropped`
 *  - `completed <= queued`
 *  - `dropped === gatedDropped + workerDropped`
 *  - `plannedTotal >= queued`
 */
export class PhaseCounter {
  private queuedCount = 0;
  private keptCount = 0;
  private workerDroppedCount = 0;
  private gatedDroppedCount = 0;
  private plannedCount = 0;

  constructor(initial?: PhaseCounterInit) {
    if (initial) this.reset(initial);
  }

  reset(next: PhaseCounterInit): void {
    const kept = Math.max(0, Math.floor(next.kept ?? 0));
    const workerDropped = Math.max(
      0,
      Math.floor(
        next.workerDropped ?? Math.max(0, (next.completed ?? kept) - kept),
      ),
    );
    const completed = kept + workerDropped;
    const queued = Math.max(completed, Math.floor(next.queued ?? completed));
    const gatedDropped = Math.max(0, Math.floor(next.gatedDropped ?? 0));
    const plannedTotal = Math.max(
      queued,
      Math.floor(next.plannedTotal ?? queued),
    );

    this.keptCount = kept;
    this.workerDroppedCount = workerDropped;
    this.queuedCount = queued;
    this.gatedDroppedCount = gatedDropped;
    this.plannedCount = plannedTotal;
  }

  addQueued(count: number): void {
    if (count <= 0) return;
    this.queuedCount += Math.floor(count);
    if (this.plannedCount < this.queuedCount) {
      this.plannedCount = this.queuedCount;
    }
  }

  addGatedDropped(count: number): void {
    if (count <= 0) return;
    this.gatedDroppedCount += Math.floor(count);
  }

  /**
   * Moves an already-queued item that was skipped before execution (for example,
   * an operator-rejected photo) out of `queued` and into `gatedDropped`.
   */
  retractQueuedToGated(count = 1): void {
    if (count <= 0) return;
    const delta = Math.min(
      Math.floor(count),
      Math.max(0, this.queuedCount - this.completed),
    );
    this.queuedCount -= delta;
    this.gatedDroppedCount += delta;
  }

  /**
   * Moves previously gated-out items back into `queued` (for example, when Capture
   * pauses early and reclaims Pose quota for already-captured skipped photos).
   */
  promoteGatedToQueued(count: number): void {
    if (count <= 0) return;
    const delta = Math.floor(count);
    this.gatedDroppedCount = Math.max(0, this.gatedDroppedCount - delta);
    this.queuedCount += delta;
    if (this.plannedCount < this.queuedCount) {
      this.plannedCount = this.queuedCount;
    }
  }

  recordKept(count = 1): void {
    if (count <= 0) return;
    const delta = Math.floor(count);
    this.keptCount += delta;
    if (this.queuedCount < this.completed) {
      this.queuedCount = this.completed;
    }
    if (this.plannedCount < this.queuedCount) {
      this.plannedCount = this.queuedCount;
    }
  }

  recordWorkerDropped(count = 1): void {
    if (count <= 0) return;
    const delta = Math.floor(count);
    this.workerDroppedCount += delta;
    if (this.queuedCount < this.completed) {
      this.queuedCount = this.completed;
    }
    if (this.plannedCount < this.queuedCount) {
      this.plannedCount = this.queuedCount;
    }
  }

  setPlannedTotal(plannedTotal: number): void {
    this.plannedCount = Math.max(this.queuedCount, Math.floor(plannedTotal));
  }

  get completed(): number {
    return this.keptCount + this.workerDroppedCount;
  }

  get queued(): number {
    return this.queuedCount;
  }

  get kept(): number {
    return this.keptCount;
  }

  get dropped(): number {
    return this.gatedDroppedCount + this.workerDroppedCount;
  }

  get plannedTotal(): number {
    return Math.max(this.plannedCount, this.queuedCount);
  }

  snapshot(): PhaseCounterSnapshot {
    const completed = this.completed;
    const queued = Math.max(this.queuedCount, completed);
    return {
      queued,
      completed,
      kept: this.keptCount,
      dropped: this.gatedDroppedCount + this.workerDroppedCount,
      workerDropped: this.workerDroppedCount,
      gatedDropped: this.gatedDroppedCount,
      plannedTotal: Math.max(this.plannedCount, queued),
    };
  }
}

export function createAbortError(message = "Pipeline cancelled"): Error {
  return typeof DOMException !== "undefined"
    ? new DOMException(message, "AbortError")
    : Object.assign(new Error(message), { name: "AbortError" });
}

export function throwIfSignalAborted(signal?: AbortSignal): void {
  if (signal?.aborted) {
    throw createAbortError();
  }
}

export async function resolveAssetBlob(
  asset: DiscoveredAsset,
): Promise<Blob | null> {
  if (asset.jpegFile) return asset.jpegFile;
  if (!asset.jpegHandle && asset.primaryFile) return asset.primaryFile;
  const primary = asset.jpegHandle ?? asset.primaryHandle;
  if (!primary && asset.rawFile) return asset.rawFile;
  const handle = primary ?? asset.rawHandle;
  if (!handle) return null;
  const file = await handle.getFile();
  const identity = primary ? (asset.primaryReadFailed ? undefined : asset) : rawFileIdentity(asset);
  if (!identity || !isSameFile(identity, { fileSize: file.size, lastModified: file.lastModified })) {
    throw new Error("Original missing or changed. Reopen the source folder.");
  }
  return file;
}

/**
 * Extracts a browser/worker-decodable image blob from an original file.
 * Standard JPEGs/PNGs/WebPs return directly; RAW containers
 * extract and EXIF-orient their embedded JPEG preview so callers never pass
 * raw camera container bytes into `<img>` or `createImageBitmap`.
 */
export async function extractDisplaySafeBlob(
  file: Blob,
  fileName: string,
  sourceIdentity?: string,
): Promise<Blob | null> {
  if (!isRawFileName(fileName)) return file;
  const sourceKey = sourceIdentity ?? JSON.stringify([fileName, file.size, file instanceof File ? file.lastModified : null]);
  return getSharedComputeWorkerClient().renderPreview(file, fileName, sourceKey);
}

export function readLruBlob(
  map: Map<string, Blob> | undefined,
  key: string,
): Blob | undefined {
  if (!map) return undefined;
  const blob = map.get(key);
  if (!blob) return undefined;
  map.delete(key);
  map.set(key, blob);
  return blob;
}

export function writeLruBlob(
  map: Map<string, Blob> | undefined,
  key: string,
  blob: Blob,
  maxEntries?: number,
): void {
  if (!map) return;
  if (map.has(key)) map.delete(key);
  map.set(key, blob);
  if (maxEntries !== undefined && maxEntries > 0) {
    while (map.size > maxEntries) {
      const oldestKey = map.keys().next().value;
      if (oldestKey === undefined) break;
      map.delete(oldestKey);
    }
  }
}

export interface PreviewPipelineStoreOptions {
  assetMap: ReadonlyMap<string, DiscoveredAsset> | null;
  memoryBlobs?: MemoryBlobCache;
  persistToIdb: boolean;
  maxThumbnails?: number;
  maxPreviews?: number;
}

/**
 * Centralizes preview & thumbnail persistence, bounded in-memory LRU caching,
 * single-use chunk handoff (`acquireItemPreview` / `releaseChunkPreviews`), and
 * container-safe fallback extraction across all pipeline stages and UI views.
 */
export class PreviewPipelineStore {
  private readonly assetMap: ReadonlyMap<string, DiscoveredAsset> | null;
  private readonly memoryBlobs?: MemoryBlobCache;
  private readonly persistToIdb: boolean;
  private readonly maxThumbnails?: number;
  private readonly maxPreviews?: number;

  constructor(options: PreviewPipelineStoreOptions) {
    this.assetMap = options.assetMap;
    this.memoryBlobs = options.memoryBlobs;
    this.persistToIdb = options.persistToIdb;
    // Bound in-memory caches when backed by IndexedDB so 10,000-photo sessions stay lean,
    // while keeping purely in-memory test sessions (`persistToIdb === false`) lossless.
    this.maxThumbnails = options.persistToIdb
      ? (options.maxThumbnails ?? MAX_MEMORY_THUMBNAILS)
      : options.maxThumbnails;
    this.maxPreviews = options.persistToIdb
      ? (options.maxPreviews ?? MAX_MEMORY_PREVIEWS)
      : options.maxPreviews;
  }

  async saveThumbnail(photoId: string, blob: Blob): Promise<void> {
    writeLruBlob(this.memoryBlobs?.thumbnails, photoId, blob, this.maxThumbnails);
    if (this.persistToIdb) {
      await savePhotoThumbnail(photoId, blob).catch(() => {});
    }
  }

  async savePreview(photoId: string, blob: Blob): Promise<void> {
    writeLruBlob(this.memoryBlobs?.previews, photoId, blob, this.maxPreviews);
    if (this.persistToIdb) {
      await saveAnalysisPreview(photoId, blob).catch(() => {});
    }
  }

  async saveCapturedPreviews(
    photoId: string,
    thumbnailBlob: Blob,
    previewBlob: Blob,
  ): Promise<void> {
    writeLruBlob(
      this.memoryBlobs?.thumbnails,
      photoId,
      thumbnailBlob,
      this.maxThumbnails,
    );
    writeLruBlob(
      this.memoryBlobs?.previews,
      photoId,
      previewBlob,
      this.maxPreviews,
    );
    if (this.persistToIdb) {
      await savePhotoPreviews(photoId, thumbnailBlob, previewBlob).catch(() => {});
    }
  }

  async loadThumbnail(photoId: string, fileNameHint?: string): Promise<Blob | null> {
    const fromMem = readLruBlob(this.memoryBlobs?.thumbnails, photoId);
    if (fromMem) return fromMem;
    if (this.persistToIdb) {
      const fromIdb = await loadPhotoThumbnail(photoId).catch(() => null);
      if (fromIdb) {
        writeLruBlob(
          this.memoryBlobs?.thumbnails,
          photoId,
          fromIdb,
          this.maxThumbnails,
        );
        return fromIdb;
      }
    }
    const fromPreview = readLruBlob(this.memoryBlobs?.previews, photoId);
    if (fromPreview) return fromPreview;
    return this.loadFallbackFromAsset(photoId, fileNameHint);
  }

  async loadPreview(photoId: string, fileNameHint?: string): Promise<Blob | null> {
    const fromMem = readLruBlob(this.memoryBlobs?.previews, photoId);
    if (fromMem) return fromMem;
    if (this.persistToIdb) {
      const fromIdb = await loadAnalysisPreview(photoId).catch(() => null);
      if (fromIdb) {
        writeLruBlob(
          this.memoryBlobs?.previews,
          photoId,
          fromIdb,
          this.maxPreviews,
        );
        return fromIdb;
      }
    }
    return this.loadFallbackFromAsset(photoId, fileNameHint);
  }

  /**
   * Atomically claims `item.previewBlob` (clearing the chunk slot reference immediately
   * so GC can reclaim the buffer right after stage inference) or loads it on demand.
   */
  async acquireItemPreview(item: PhotoChunkItem): Promise<Blob | null> {
    const inline = item.previewBlob;
    item.previewBlob = null;
    if (inline) return inline;
    return this.loadPreview(item.photo.id, item.photo.fileName);
  }

  releaseChunkPreviews(items: readonly PhotoChunkItem[]): void {
    for (const item of items) {
      item.previewBlob = null;
    }
  }

  private async loadFallbackFromAsset(
    photoId: string,
    fileNameHint?: string,
  ): Promise<Blob | null> {
    const asset = this.assetMap?.get(photoId);
    if (!asset) return null;
    const raw = await resolveAssetBlob(asset);
    if (!raw) return null;
    const sourceKey = JSON.stringify([asset.relativePath, asset.fileSize, asset.lastModified]);
    return getSharedComputeWorkerClient().renderPreview(
      raw, fileNameHint ?? asset.fileName, sourceKey, 768, this.persistToIdb,
    );
  }
}

export interface PhaseQueueOptions<T> {
  readonly name?: string;
  /**
   * Optional hook invoked when a chunk is queued into the buffer (not handed directly
   * to a waiting consumer). Used by preview queues to clear inline `previewBlob`
   * references beyond a small in-memory window so deep queues stay memory-bounded
   * while `PreviewPipelineStore` reloads blobs on demand.
   */
  readonly onBufferItem?: (value: T, bufferedChunkCount: number) => void;
  /** Optional cleanup hook invoked for buffered items discarded on fatal failure. */
  readonly onDiscardItem?: (value: T) => void;
}

export interface PhaseChunkOutput<T> {
  push(value: T, signal?: AbortSignal): Promise<void>;
  close(): void;
  fail(err: unknown): void;
}

export interface PhaseQueueProducer<T> extends PhaseChunkOutput<T> {
  readonly name: string;
  readonly isClosed: boolean;
  enqueue(value: T): void;
}

interface PendingQueuePuller<T> {
  resolve: (value: T | null) => void;
  reject: (err: unknown) => void;
  cleanup?: () => void;
}

export const MAX_INLINE_PREVIEW_CHUNKS = 2;

/**
 * Dedicated per-phase FIFO work queue with non-blocking enqueue and explicit
 * multi-producer completion tracking.
 *
 * Each downstream phase owns its own `PhaseQueue`. Upstream phases open a
 * `PhaseQueueProducer` handle via `openProducer()` and enqueue work without
 * stalling on downstream throughput. The queue only signals EOF (`null`) after
 * EVERY registered producer has closed AND every enqueued chunk has been drained.
 */
export class PhaseQueue<T> {
  readonly name: string;
  private readonly buffer: T[] = [];
  private readonly pullers: PendingQueuePuller<T>[] = [];
  private readonly openProducers = new Set<PhaseQueueProducer<T>>();
  private readonly onBufferItem?: (value: T, bufferedChunkCount: number) => void;
  private readonly onDiscardItem?: (value: T) => void;
  private hasOpenedProducer = false;
  private closed = false;
  private failed = false;
  private failureError: unknown = null;
  private enqueuedTotal = 0;
  private dequeuedTotal = 0;

  constructor(options: PhaseQueueOptions<T> = {}) {
    this.name = options.name ?? "phase_queue";
    this.onBufferItem = options.onBufferItem;
    this.onDiscardItem = options.onDiscardItem;
  }

  get pendingCount(): number {
    return this.buffer.length;
  }

  get bufferedCount(): number {
    return this.buffer.length;
  }

  get openProducerCount(): number {
    return this.openProducers.size;
  }

  get hasWaitingConsumer(): boolean {
    return this.pullers.length > 0;
  }

  get isClosed(): boolean {
    return this.closed;
  }

  get isDrained(): boolean {
    return this.closed && this.buffer.length === 0;
  }

  get enqueuedCount(): number {
    return this.enqueuedTotal;
  }

  get dequeuedCount(): number {
    return this.dequeuedTotal;
  }

  openProducer(producerName = `${this.name}:producer`): PhaseQueueProducer<T> {
    if (this.failed) {
      throw this.failureError instanceof Error
        ? this.failureError
        : new Error(`PhaseQueue "${this.name}" has failed`);
    }
    if (this.closed) {
      throw new Error(`Cannot open producer "${producerName}" on closed PhaseQueue "${this.name}"`);
    }
    let producerClosed = false;
    const producer: PhaseQueueProducer<T> = {
      name: producerName,
      get isClosed() {
        return producerClosed;
      },
      enqueue: (value: T) => {
        if (this.failed) throw this.failureError;
        if (producerClosed) {
          throw new Error(
            `Cannot enqueue on closed producer "${producerName}" for PhaseQueue "${this.name}"`,
          );
        }
        this.enqueueInternal(value);
      },
      push: (value: T, signal?: AbortSignal) => {
        if (this.failed) return Promise.reject(this.failureError);
        if (signal?.aborted) return Promise.reject(createAbortError());
        try {
          producer.enqueue(value);
          return Promise.resolve();
        } catch (err) {
          return Promise.reject(err);
        }
      },
      close: () => {
        if (producerClosed) return;
        producerClosed = true;
        this.openProducers.delete(producer);
        if (this.openProducers.size === 0) {
          this.closeInternal();
        }
      },
      fail: (err: unknown) => {
        producerClosed = true;
        this.openProducers.delete(producer);
        this.fail(err);
      },
    };
    this.hasOpenedProducer = true;
    this.openProducers.add(producer);
    return producer;
  }

  pull(signal?: AbortSignal): Promise<T | null> {
    if (this.failed) return Promise.reject(this.failureError);
    if (signal?.aborted) return Promise.reject(createAbortError());

    if (this.buffer.length > 0) {
      const value = this.buffer.shift()!;
      this.dequeuedTotal += 1;
      return Promise.resolve(value);
    }

    if (this.closed) return Promise.resolve(null);

    return new Promise<T | null>((resolve, reject) => {
      const entry: PendingQueuePuller<T> = { resolve, reject };
      if (signal) {
        const onAbort = () => {
          const idx = this.pullers.indexOf(entry);
          if (idx >= 0) this.pullers.splice(idx, 1);
          reject(createAbortError());
        };
        entry.cleanup = () => signal.removeEventListener("abort", onAbort);
        signal.addEventListener("abort", onAbort, { once: true });
      }
      this.pullers.push(entry);
    });
  }

  /** Closes a queue directly when it has no open producers remaining. */
  close(): void {
    if (this.openProducers.size > 0) return;
    this.closeInternal();
  }

  fail(err: unknown): void {
    if (this.failed) return;
    this.failed = true;
    this.failureError = err;
    this.closed = true;
    this.openProducers.clear();
    if (this.onDiscardItem) {
      while (this.buffer.length > 0) {
        this.onDiscardItem(this.buffer.shift()!);
      }
    } else {
      this.buffer.length = 0;
    }
    while (this.pullers.length > 0) {
      const puller = this.pullers.shift()!;
      puller.cleanup?.();
      puller.reject(err);
    }
  }

  private enqueueInternal(value: T): void {
    this.enqueuedTotal += 1;
    const puller = this.pullers.shift();
    if (puller) {
      puller.cleanup?.();
      this.dequeuedTotal += 1;
      puller.resolve(value);
      return;
    }
    this.onBufferItem?.(value, this.buffer.length + 1);
    this.buffer.push(value);
  }

  private closeInternal(): void {
    if (this.closed || this.failed) return;
    if (this.hasOpenedProducer && this.openProducers.size > 0) return;
    this.closed = true;
    while (this.pullers.length > 0) {
      const puller = this.pullers.shift()!;
      puller.cleanup?.();
      puller.resolve(null);
    }
  }
}

/**
 * Creates a dedicated `PhaseQueue` for preview-bearing chunks (`PhotoChunkItem[]`).
 * Keeps up to `maxInlineChunks` chunks with inline `previewBlob`s for zero-overhead
 * hot handoff and releases inline blobs on deeper backlog chunks so `PreviewPipelineStore`
 * reloads them lazily from memory LRU / IndexedDB without stalling upstream phases.
 */
export function createPreviewPhaseQueue(
  name: string,
  maxInlineChunks = MAX_INLINE_PREVIEW_CHUNKS,
): PhaseQueue<PhotoChunkItem[]> {
  return new PhaseQueue<PhotoChunkItem[]>({
    name,
    onBufferItem: (chunk, bufferedChunkCount) => {
      if (bufferedChunkCount > maxInlineChunks) {
        for (const item of chunk) {
          item.previewBlob = null;
        }
      }
    },
    onDiscardItem: (chunk) => {
      for (const item of chunk) {
        item.previewBlob = null;
      }
    },
  });
}

export type ChunkSource<T> =
  | PhaseQueue<T[]>
  | ChunkChannel<T[]>
  | readonly StageChunk<T>[];

export function createChunkPuller<T>(
  source: ChunkSource<T>,
  signal: AbortSignal,
): () => Promise<StageChunk<T> | null> {
  if (source instanceof PhaseQueue || source instanceof ChunkChannel) {
    let nextIndex = 0;
    return async () => {
      const items = await source.pull(signal);
      if (items === null) return null;
      return { index: nextIndex++, items };
    };
  }
  let cursor = 0;
  return async () => {
    throwIfSignalAborted(signal);
    if (cursor >= source.length) return null;
    return source[cursor++]!;
  };
}

export interface PhaseCoordinatorOptions {
  signal: AbortSignal;
  pauseController: PauseController;
  waitToDispatch: (activeSignal?: AbortSignal) => Promise<void>;
  checkpointBatchSize?: number;
  persistBatch?: (photos: PhotoRecord[]) => Promise<void>;
}

export class PhaseCoordinator {
  readonly signal: AbortSignal;
  readonly pauseController: PauseController;
  private readonly dispatchGate: (activeSignal?: AbortSignal) => Promise<void>;
  private readonly checkpointBatchSize: number;
  private readonly persistBatch?: (photos: PhotoRecord[]) => Promise<void>;
  private readonly meters = new Map<PhaseId, SpeedMeter>();
  private readonly pendingCheckpoints = new Map<string, PhotoRecord>();

  constructor(options: PhaseCoordinatorOptions) {
    this.signal = options.signal;
    this.pauseController = options.pauseController;
    this.dispatchGate = options.waitToDispatch;
    this.checkpointBatchSize = Math.max(1, options.checkpointBatchSize ?? 12);
    this.persistBatch = options.persistBatch;
  }

  meterFor(phaseId: PhaseId): SpeedMeter {
    let meter = this.meters.get(phaseId);
    if (!meter) {
      meter = new SpeedMeter();
      this.meters.set(phaseId, meter);
    }
    return meter;
  }

  resetAllMeters(): void {
    for (const meter of this.meters.values()) {
      meter.reset();
    }
  }

  waitToDispatch(activeSignal: AbortSignal = this.signal): Promise<void> {
    return this.dispatchGate(activeSignal);
  }

  markDirty(photo: PhotoRecord): void {
    this.pendingCheckpoints.set(photo.id, photo);
  }

  get dirtyCount(): number {
    return this.pendingCheckpoints.size;
  }

  takeDirtyPhotos(): PhotoRecord[] {
    if (this.pendingCheckpoints.size === 0) return [];
    const batch = [...this.pendingCheckpoints.values()];
    this.pendingCheckpoints.clear();
    return batch;
  }

  clearDirty(photos: readonly PhotoRecord[]): void {
    for (const photo of photos) {
      this.pendingCheckpoints.delete(photo.id);
    }
  }

  async maybeFlushCheckpoints(): Promise<void> {
    if (
      !this.persistBatch ||
      this.pendingCheckpoints.size < this.checkpointBatchSize
    ) {
      return;
    }
    const batch = this.takeDirtyPhotos();
    await this.persistBatch(batch);
  }

  async flushCheckpoints(): Promise<void> {
    if (!this.persistBatch || this.pendingCheckpoints.size === 0) return;
    const batch = this.takeDirtyPhotos();
    await this.persistBatch(batch);
  }
}

export interface PhaseStageRuntime<TOut = never> {
  readonly id: PhaseId;
  readonly signal: AbortSignal;
  readonly speedMeter: SpeedMeter;
  readonly coordinator: PhaseCoordinator;
  waitToDispatch: () => Promise<void>;
  emit: (items: TOut[]) => Promise<void>;
}

export interface PhaseStageSpec<TIn, TOut = never> {
  readonly id: PhaseId;
  readonly source: ChunkSource<TIn>;
  readonly output?: PhaseChunkOutput<TOut[]>;
  readonly lanes?: number;
  readonly shouldStop?: () => boolean;
  readonly releaseChunk?: (items: readonly TIn[]) => void;
  readonly onBeforeStart?: (ctx: PhaseStageRuntime<TOut>) => Promise<void> | void;
  readonly processChunk: (
    chunk: StageChunk<TIn>,
    ctx: PhaseStageRuntime<TOut>,
    laneIndex: number,
  ) => Promise<void>;
  readonly onAfterDrain?: (ctx: PhaseStageRuntime<TOut>) => Promise<void> | void;
}

/**
 * Executes a single pipeline phase with bounded worker lanes, deterministic chunk pulling,
 * pause/abort coordination, automatic chunk cleanup, and output channel closing.
 */
export async function runPhaseStage<TIn, TOut = never>(
  spec: PhaseStageSpec<TIn, TOut>,
  coordinator: PhaseCoordinator,
  stageSignal: AbortSignal = coordinator.signal,
): Promise<void> {
  const speedMeter = coordinator.meterFor(spec.id);
  const emit = async (items: TOut[]) => {
    if (!spec.output || items.length === 0) return;
    await spec.output.push(items, stageSignal);
  };
  const runtime: PhaseStageRuntime<TOut> = {
    id: spec.id,
    signal: stageSignal,
    speedMeter,
    coordinator,
    waitToDispatch: () => coordinator.waitToDispatch(stageSignal),
    emit,
  };

  try {
    throwIfSignalAborted(stageSignal);
    await spec.onBeforeStart?.(runtime);
    throwIfSignalAborted(stageSignal);

    const pullNext = createChunkPuller(spec.source, stageSignal);
    const laneCount = Math.max(1, Math.floor(spec.lanes ?? 1));
    let laneFailure: { error: unknown } | undefined;

    const runLane = async (laneIndex: number) => {
      try {
        while (!laneFailure && !stageSignal.aborted) {
          if (spec.shouldStop?.()) break;
          const chunk = await pullNext();
          if (chunk === null) break;
          try {
            if (spec.shouldStop?.()) break;
            await spec.processChunk(chunk, runtime, laneIndex);
          } finally {
            spec.releaseChunk?.(chunk.items);
          }
        }
      } catch (err) {
        if (stageSignal.aborted) throw err;
        laneFailure ??= { error: err };
        spec.output?.fail(err);
        throw err;
      }
    };

    if (laneCount === 1) {
      await runLane(0);
    } else {
      const settled = await Promise.allSettled(
        Array.from({ length: laneCount }, (_, idx) => runLane(idx)),
      );
      if (laneFailure) throw laneFailure.error;
      const rejected = settled.find(
        (res): res is PromiseRejectedResult => res.status === "rejected",
      );
      if (rejected) throw rejected.reason;
    }

    throwIfSignalAborted(stageSignal);
    await spec.onAfterDrain?.(runtime);
    throwIfSignalAborted(stageSignal);
    await coordinator.maybeFlushCheckpoints();
    spec.output?.close();
  } catch (err) {
    spec.output?.fail(err);
    throw err;
  }
}

export interface FailSafeChannel {
  fail: (err: unknown) => void;
}

export interface PhaseGraphRunner {
  readonly id: PhaseId;
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  readonly source?: ChunkSource<any>;
  readonly output?: FailSafeChannel;
  run: (coordinator: PhaseCoordinator, signal: AbortSignal) => Promise<void>;
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type PhaseGraphNode = PhaseStageSpec<any, any> | PhaseGraphRunner;

function isPhaseGraphRunner(node: PhaseGraphNode): node is PhaseGraphRunner {
  return typeof (node as PhaseGraphRunner).run === "function";
}

export interface PhaseGraphOptions {
  /** Additional inter-stage channels to fail immediately if any stage throws. */
  channels?: readonly FailSafeChannel[];
}

/**
 * Runs a concurrent pipeline graph of stages connected by `ChunkChannel`s, propagating
 * the first failure or cancellation immediately across every channel and stage in the graph.
 */
export async function runPhaseGraph(
  stages: readonly PhaseGraphNode[],
  coordinator: PhaseCoordinator,
  options?: PhaseGraphOptions,
): Promise<void> {
  if (stages.length === 0) return;
  throwIfSignalAborted(coordinator.signal);

  const graphAbort = new AbortController();
  const forwardAbort = () => graphAbort.abort();
  coordinator.signal.addEventListener("abort", forwardAbort, { once: true });

  const allChannels = new Set<FailSafeChannel>(options?.channels ?? []);
  for (const stage of stages) {
    if (stage.source instanceof PhaseQueue || stage.source instanceof ChunkChannel) {
      allChannels.add(stage.source);
    }
    if (stage.output) {
      allChannels.add(stage.output);
    }
  }

  let firstError: { error: unknown } | undefined;
  const failGraph = (err: unknown) => {
    if (!firstError) firstError = { error: err };
    for (const channel of allChannels) {
      channel.fail(err);
    }
    graphAbort.abort();
  };

  try {
    const results = await Promise.allSettled(
      stages.map(async (stage) => {
        try {
          if (isPhaseGraphRunner(stage)) {
            await stage.run(coordinator, graphAbort.signal);
          } else {
            await runPhaseStage(stage, coordinator, graphAbort.signal);
          }
        } catch (err) {
          if (!coordinator.signal.aborted) {
            failGraph(err);
          }
          throw err;
        }
      }),
    );

    if (coordinator.signal.aborted) {
      throw createAbortError();
    }
    if (firstError) {
      throw firstError.error;
    }
    const rejected = results.find(
      (res): res is PromiseRejectedResult => res.status === "rejected",
    );
    if (rejected) {
      throw rejected.reason;
    }
  } finally {
    coordinator.signal.removeEventListener("abort", forwardAbort);
  }
}

export interface PreviewPhaseStageSpec<TOut = never> {
  readonly id: PhaseId;
  readonly source: ChunkSource<PhotoRecord>;
  readonly previewStore: PreviewPipelineStore;
  readonly prefetchBufferSize?: number;
  readonly output?: PhaseChunkOutput<TOut[]>;
  readonly lanes?: number;
  readonly shouldStop?: () => boolean;
  readonly onBeforeStart?: (ctx: PhaseStageRuntime<TOut>) => Promise<void> | void;
  readonly processChunk: (
    chunk: StageChunk<PhotoChunkItem>,
    ctx: PhaseStageRuntime<TOut>,
    laneIndex: number,
  ) => Promise<void>;
  readonly onAfterDrain?: (ctx: PhaseStageRuntime<TOut>) => Promise<void> | void;
}

/**
 * Specialized phase runner for preview-consuming stages (streamed & trailing Action,
 * Jersey finalists, Jersey recovery). Overlaps 1-chunk-ahead preview loading from
 * `PreviewPipelineStore` with consumer execution and releases all buffered `Blob`s
 * cleanly on completion, early exit (`shouldStop`), or cancellation.
 */
export async function runPreviewPhaseStage<TOut = never>(
  spec: PreviewPhaseStageSpec<TOut>,
  coordinator: PhaseCoordinator,
  stageSignal: AbortSignal = coordinator.signal,
): Promise<void> {
  throwIfSignalAborted(stageSignal);
  const bufferSize = Math.max(0, Math.floor(spec.prefetchBufferSize ?? 1));
  const prefetchChannel = new ChunkChannel<PhotoChunkItem[]>(bufferSize);

  const prefetchAbort = new AbortController();
  let stoppedEarly = false;
  const stopPrefetchEarly = () => {
    if (stoppedEarly) return;
    stoppedEarly = true;
    prefetchAbort.abort();
    prefetchChannel.close();
  };

  const forwardStageAbort = () => prefetchAbort.abort();
  stageSignal.addEventListener("abort", forwardStageAbort, { once: true });

  let openStartGate!: () => void;
  const startGate = new Promise<void>((resolve) => {
    openStartGate = resolve;
  });

  let firstPassError: { error: unknown } | undefined;
  const failPass = (err: unknown) => {
    if (!firstPassError) firstPassError = { error: err };
    openStartGate();
    prefetchAbort.abort();
    prefetchChannel.fail(err);
    spec.output?.fail(err);
  };

  const drainBufferedPreviews = async () => {
    prefetchChannel.close();
    while (true) {
      const leftover = await prefetchChannel.pull().catch(() => null);
      if (leftover === null) break;
      spec.previewStore.releaseChunkPreviews(leftover);
    }
  };

  const producePreviews = async () => {
    const pullSource = createChunkPuller(spec.source, prefetchAbort.signal);
    try {
      await startGate;
      while (!prefetchAbort.signal.aborted && !stageSignal.aborted) {
        if (spec.shouldStop?.()) {
          stopPrefetchEarly();
          break;
        }
        const chunk = await pullSource();
        if (chunk === null) break;
        if (spec.shouldStop?.() || prefetchAbort.signal.aborted) {
          stopPrefetchEarly();
          break;
        }
        const loaded: PhotoChunkItem[] = await Promise.all(
          chunk.items.map(async (photo) => ({
            photo,
            previewBlob: await spec.previewStore.loadPreview(
              photo.id,
              photo.fileName,
            ),
          })),
        );
        if (
          stoppedEarly ||
          prefetchAbort.signal.aborted ||
          stageSignal.aborted ||
          spec.shouldStop?.()
        ) {
          spec.previewStore.releaseChunkPreviews(loaded);
          stopPrefetchEarly();
          break;
        }
        await prefetchChannel.push(loaded, prefetchAbort.signal);
      }
      prefetchChannel.close();
    } catch (err) {
      if (stoppedEarly || stageSignal.aborted) {
        prefetchChannel.close();
        return;
      }
      failPass(err);
      throw err;
    }
  };

  const consumePreviews = async () => {
    try {
      await runPhaseStage(
        {
          id: spec.id,
          source: prefetchChannel,
          output: spec.output,
          lanes: spec.lanes,
          shouldStop: () => {
            if (spec.shouldStop?.()) {
              stopPrefetchEarly();
              return true;
            }
            return false;
          },
          releaseChunk: (items) => {
            spec.previewStore.releaseChunkPreviews(items);
            if (spec.shouldStop?.()) {
              stopPrefetchEarly();
            }
          },
          onBeforeStart: async (ctx) => {
            await spec.onBeforeStart?.(ctx);
            openStartGate();
          },
          processChunk: spec.processChunk,
          onAfterDrain: spec.onAfterDrain,
        },
        coordinator,
        stageSignal,
      );
      stopPrefetchEarly();
    } catch (err) {
      if (!stageSignal.aborted) {
        failPass(err);
      } else {
        prefetchAbort.abort();
      }
      throw err;
    }
  };

  try {
    const settled = await Promise.allSettled([
      producePreviews(),
      consumePreviews(),
    ]);
    await drainBufferedPreviews();
    throwIfSignalAborted(stageSignal);
    if (firstPassError) throw firstPassError.error;
    const rejected = settled.find(
      (res): res is PromiseRejectedResult => res.status === "rejected",
    );
    if (rejected) throw rejected.reason;
  } finally {
    stageSignal.removeEventListener("abort", forwardStageAbort);
  }
}

/**
 * Adapts a `PreviewPhaseStageSpec` into a `PhaseGraphRunner` node so preview-prefetched
 * stages (such as streamed Action) participate directly inside `runPhaseGraph`.
 */
export function createPreviewStageNode<TOut = never>(
  spec: PreviewPhaseStageSpec<TOut>,
): PhaseGraphRunner {
  return {
    id: spec.id,
    source: spec.source as ChunkSource<unknown>,
    output: spec.output as FailSafeChannel | undefined,
    run: (coordinator, signal) => runPreviewPhaseStage(spec, coordinator, signal),
  };
}

