import { hasPreview, isPhotoBlurry } from "../lib/photoAnalysis";
import type {
  PhotoRecord,
  PipelineConfig,
  PortfolioConfig,
  RosterCoverageSummary,
  RosterPlayer,
} from "../types";
import { selectBurstIdentityAnchorCandidates } from "./identityPropagation";
import {
  needsJerseyRead,
  selectLayer2Candidates,
  selectLayer3VlmCandidates,
  selectPreSiglipCandidates,
  selectRecoveryCandidates,
} from "./recoveryPlanner";

export const CAPTURE_CHUNK_SIZE = 12;
export const ACTION_CHUNK_SIZE = 12;
export const JERSEY_CHUNK_SIZE = 4;

export interface PhotoChunkItem {
  photo: PhotoRecord;
  previewBlob: Blob | null;
}

export interface StageChunk<T = PhotoChunkItem> {
  readonly index: number;
  readonly items: readonly T[];
}

function createAbortError(message = "Pipeline cancelled"): Error {
  return typeof DOMException !== "undefined"
    ? new DOMException(message, "AbortError")
    : Object.assign(new Error(message), { name: "AbortError" });
}

interface PendingPuller<T> {
  resolve: (value: T | null) => void;
  reject: (err: unknown) => void;
  cleanup?: () => void;
}

interface PendingPusher<T> {
  value: T;
  resolve: () => void;
  reject: (err: unknown) => void;
  cleanup?: () => void;
}

/**
 * Bounded async channel for passing chunks between concurrent pipeline stages.
 * Supports `maxBuffered === 0` (direct handoff / rendezvous) as well as bounded buffering,
 * consumer-demand inspection (`hasWaitingConsumer`), abort cancellation, and error propagation.
 */
export class ChunkChannel<T> {
  private readonly buffer: T[] = [];
  private readonly pullers: PendingPuller<T>[] = [];
  private readonly pushers: PendingPusher<T>[] = [];
  private closed = false;
  private failed = false;
  private failureError: unknown = null;

  constructor(private readonly maxBuffered: number) {
    if (maxBuffered < 0 || !Number.isFinite(maxBuffered)) {
      throw new RangeError("ChunkChannel maxBuffered must be a non-negative finite number");
    }
  }

  get hasWaitingConsumer(): boolean {
    return this.pullers.length > 0;
  }

  get bufferedCount(): number {
    return this.buffer.length;
  }

  get isClosed(): boolean {
    return this.closed;
  }

  push(value: T, signal?: AbortSignal): Promise<void> {
    if (this.failed) return Promise.reject(this.failureError);
    if (this.closed) return Promise.resolve();
    if (signal?.aborted) return Promise.reject(createAbortError());

    const puller = this.pullers.shift();
    if (puller) {
      puller.cleanup?.();
      puller.resolve(value);
      return Promise.resolve();
    }

    if (this.buffer.length < this.maxBuffered) {
      this.buffer.push(value);
      return Promise.resolve();
    }

    return new Promise<void>((resolve, reject) => {
      const entry: PendingPusher<T> = { value, resolve, reject };
      if (signal) {
        const onAbort = () => {
          const idx = this.pushers.indexOf(entry);
          if (idx >= 0) this.pushers.splice(idx, 1);
          reject(createAbortError());
        };
        entry.cleanup = () => signal.removeEventListener("abort", onAbort);
        signal.addEventListener("abort", onAbort, { once: true });
      }
      this.pushers.push(entry);
    });
  }

  pull(signal?: AbortSignal): Promise<T | null> {
    if (this.buffer.length > 0) {
      const value = this.buffer.shift()!;
      this.promoteNextPusher();
      return Promise.resolve(value);
    }

    if (this.pushers.length > 0) {
      const pusher = this.pushers.shift()!;
      pusher.cleanup?.();
      pusher.resolve();
      return Promise.resolve(pusher.value);
    }

    if (this.failed) return Promise.reject(this.failureError);
    if (this.closed) return Promise.resolve(null);
    if (signal?.aborted) return Promise.reject(createAbortError());

    return new Promise<T | null>((resolve, reject) => {
      const entry: PendingPuller<T> = { resolve, reject };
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

  close(): void {
    if (this.closed || this.failed) return;
    this.closed = true;
    while (this.pullers.length > 0) {
      const puller = this.pullers.shift()!;
      puller.cleanup?.();
      puller.resolve(null);
    }
    while (this.pushers.length > 0) {
      const pusher = this.pushers.shift()!;
      pusher.cleanup?.();
      pusher.resolve();
    }
  }

  fail(error: unknown): void {
    if (this.failed) return;
    this.failed = true;
    this.closed = true;
    this.failureError = error;
    this.buffer.length = 0;
    while (this.pullers.length > 0) {
      const puller = this.pullers.shift()!;
      puller.cleanup?.();
      puller.reject(error);
    }
    while (this.pushers.length > 0) {
      const pusher = this.pushers.shift()!;
      pusher.cleanup?.();
      pusher.reject(error);
    }
  }

  private promoteNextPusher(): void {
    while (this.buffer.length < this.maxBuffered && this.pushers.length > 0) {
      const pusher = this.pushers.shift()!;
      pusher.cleanup?.();
      this.buffer.push(pusher.value);
      pusher.resolve();
    }
  }
}

/**
 * Splits items into deterministic contiguous chunks of size `chunkSize`.
 */
export function partitionIntoChunks<T>(
  items: readonly T[],
  chunkSize: number,
): StageChunk<T>[] {
  const size = Math.max(1, Math.floor(chunkSize));
  const chunks: StageChunk<T>[] = [];
  for (let start = 0; start < items.length; start += size) {
    chunks.push({
      index: chunks.length,
      items: items.slice(start, start + size),
    });
  }
  return chunks;
}

/**
 * Allocates `totalBudget` across windows proportionally to each window's size using
 * cumulative rounding so the quotas sum exactly to `Math.min(totalBudget, totalItems)`
 * and stay deterministic across runs.
 */
export function allocateProportionalQuotas(
  windowSizes: readonly number[],
  totalBudget: number,
): number[] {
  const totalItems = windowSizes.reduce((sum, n) => sum + Math.max(0, n), 0);
  const clampedBudget = Math.max(0, Math.min(Math.floor(totalBudget), totalItems));
  if (totalItems === 0 || clampedBudget === 0) {
    return windowSizes.map(() => 0);
  }
  const quotas: number[] = [];
  let cumulativeItems = 0;
  let allocated = 0;
  for (const rawSize of windowSizes) {
    const size = Math.max(0, rawSize);
    cumulativeItems += size;
    const target = Math.round((clampedBudget * cumulativeItems) / totalItems);
    const quota = Math.max(0, Math.min(size, target - allocated));
    quotas.push(quota);
    allocated += quota;
  }
  return quotas;
}

export interface CaptureWindowPlan {
  readonly windowIndex: number;
  readonly photos: readonly PhotoRecord[];
  readonly baseNonPickQuota: number;
  readonly initialPickCount: number;
  readonly needsCapture: boolean;
}

export interface CaptureWindowGroupingResult {
  readonly windowIndex: number;
  readonly selected: PhotoChunkItem[];
  readonly expectedPoseTotal: number;
}

/**
 * Phase 1 (Capture) -> Phase 2 (Pose & Eyes) output grouper.
 *
 * Groups Capture outputs into deterministic contiguous windows (`CAPTURE_CHUNK_SIZE`)
 * and applies per-window proportional `layer2Cap` candidate selection as soon as all
 * photos in a window finish Capture. Operator `"pick"` photos always advance, unused
 * quota from unreadable/rejected photos rolls forward to subsequent windows, and
 * `previewBlob`s are passed directly to Pose without waiting for the rest of Capture.
 */
export class CaptureOutputChunker {
  readonly windows: readonly CaptureWindowPlan[];
  readonly plannedPoseCount: number;
  private readonly windowSlots: Map<string, PhotoChunkItem>[];
  private readonly windowRemaining: number[];
  private readonly windowClosed: boolean[];
  private carryOverNonPickQuota = 0;
  private emittedCount = 0;

  constructor(
    alreadyCapturedUnposed: readonly PhotoRecord[],
    pendingCapture: readonly PhotoRecord[],
    remainingPoseBudget: number,
    chunkSize = CAPTURE_CHUNK_SIZE,
  ) {
    const clampedBudget = Math.max(0, Math.floor(remainingPoseBudget));
    const cachedGroups = partitionIntoChunks(alreadyCapturedUnposed, chunkSize);
    const pendingGroups = partitionIntoChunks(pendingCapture, chunkSize);

    const allPhotos = [...alreadyCapturedUnposed, ...pendingCapture];
    const knownPicks = allPhotos.filter((p) => p.operatorDecision === "pick").length;
    const nonPickBudget = Math.max(0, clampedBudget - knownPicks);

    const rawWindows: Array<{ photos: readonly PhotoRecord[]; needsCapture: boolean }> = [
      ...cachedGroups.map((g) => ({ photos: g.items, needsCapture: false })),
      ...pendingGroups.map((g) => ({ photos: g.items, needsCapture: true })),
    ];

    const nonPickSizes = rawWindows.map(
      (w) => w.photos.filter((p) => p.operatorDecision !== "pick").length,
    );
    const nonPickQuotas = allocateProportionalQuotas(nonPickSizes, nonPickBudget);

    this.windows = rawWindows.map((w, windowIndex) => ({
      windowIndex,
      photos: w.photos,
      baseNonPickQuota: nonPickQuotas[windowIndex] ?? 0,
      initialPickCount: w.photos.filter((p) => p.operatorDecision === "pick").length,
      needsCapture: w.needsCapture,
    }));

    this.plannedPoseCount = Math.min(allPhotos.length, Math.max(clampedBudget, knownPicks));
    this.windowSlots = this.windows.map(() => new Map<string, PhotoChunkItem>());
    this.windowRemaining = this.windows.map((w) => w.photos.length);
    this.windowClosed = this.windows.map(() => false);
  }

  get expectedPoseTotal(): number {
    let remainingCapacity = 0;
    let remainingPlanned = 0;
    for (let i = 0; i < this.windows.length; i += 1) {
      if (this.windowClosed[i]) continue;
      const plan = this.windows[i]!;
      remainingCapacity += plan.photos.length;
      remainingPlanned += plan.baseNonPickQuota + plan.initialPickCount;
    }
    return (
      this.emittedCount +
      Math.min(remainingCapacity, remainingPlanned + this.carryOverNonPickQuota)
    );
  }

  /**
   * Records a completed Capture result (or cached Layer 1 photo) in its window.
   * Returns the Pose-ready chunk as soon as every photo in that window has arrived,
   * or `null` while other photos in the same window are still in flight.
   */
  recordPhoto(
    windowIndex: number,
    photo: PhotoRecord,
    previewBlob: Blob | null,
    syncOperatorEdits?: (photos: PhotoRecord[]) => void,
  ): CaptureWindowGroupingResult | null {
    if (this.windowClosed[windowIndex]) return null;
    this.windowSlots[windowIndex]!.set(photo.id, { photo, previewBlob });
    this.windowRemaining[windowIndex]! -= 1;
    if (this.windowRemaining[windowIndex]! > 0) return null;
    return this.finalizeWindow(windowIndex, syncOperatorEdits);
  }

  /**
   * Finalizes a window once all of its photos have completed Capture (or been loaded from cache).
   * Selects candidates using `selectLayer2Candidates`, preserving picks and carrying unused
   * non-pick quota forward if any frame failed Capture or was rejected by the operator.
   */
  finalizeWindow(
    windowIndex: number,
    syncOperatorEdits?: (photos: PhotoRecord[]) => void,
  ): CaptureWindowGroupingResult {
    const plan = this.windows[windowIndex]!;
    this.windowClosed[windowIndex] = true;
    const slotMap = this.windowSlots[windowIndex]!;

    const orderedPhotos: PhotoRecord[] = [];
    for (const original of plan.photos) {
      const recorded = slotMap.get(original.id);
      if (recorded) orderedPhotos.push(recorded.photo);
    }

    syncOperatorEdits?.(orderedPhotos);

    const eligiblePicks = orderedPhotos.filter(
      (p) => p.operatorDecision === "pick" && hasPreview(p),
    );
    const eligibleNonPicks = orderedPhotos.filter(
      (p) => p.operatorDecision !== "pick" && p.operatorDecision !== "reject" && hasPreview(p),
    );

    const availableNonPickQuota = plan.baseNonPickQuota + this.carryOverNonPickQuota;
    const usedNonPickQuota = Math.min(eligibleNonPicks.length, availableNonPickQuota);
    this.carryOverNonPickQuota = Math.max(0, availableNonPickQuota - usedNonPickQuota);

    const windowCap = eligiblePicks.length + usedNonPickQuota;
    const chosenPhotos =
      windowCap > 0 ? selectLayer2Candidates(orderedPhotos, windowCap) : [];
    const selected: PhotoChunkItem[] = chosenPhotos.map((photo) => ({
      photo,
      previewBlob: slotMap.get(photo.id)?.previewBlob ?? null,
    }));

    // Release previewBlob references for photos that are not advancing to Pose.
    slotMap.clear();
    this.emittedCount += selected.length;

    return {
      windowIndex,
      selected,
      expectedPoseTotal: this.expectedPoseTotal,
    };
  }
}

/**
 * Computes the Pose -> Player Sharp chunk size for a CPU worker pool of width `workerCount`.
 * Sized so Player Sharp runs multiple frames concurrently on CPU while keeping peak
 * in-flight previews strictly bounded (`<= workerCount + 1` with rendezvous handoff).
 */
export function computeFocusChunkSize(workerCount: number): number {
  const workers = Math.max(1, Math.floor(workerCount));
  return Math.max(1, Math.floor((workers + 1) / 2));
}

/**
 * Phase 2 (Pose & Eyes) -> Phase 3 (Player Sharp) output grouper.
 *
 * Collects successfully posed `{ photo, previewBlob }` items and groups them into
 * CPU-pool-sized chunks for Player Sharp. Flushes immediately when Player Sharp is
 * waiting idle (`channel.hasWaitingConsumer`) for zero startup latency, or when a
 * full chunk accumulates, or on explicit boundary flushes.
 */
export class PoseOutputChunker {
  private readonly pending: PhotoChunkItem[] = [];
  private nextChunkIndex = 0;

  constructor(private readonly chunkSize: number) {
    if (chunkSize < 1 || !Number.isFinite(chunkSize)) {
      throw new RangeError("PoseOutputChunker chunkSize must be >= 1");
    }
  }

  get bufferedCount(): number {
    return this.pending.length;
  }

  /**
   * Adds a posed photo to the current output group. Returns a ready chunk when the
   * group hits `chunkSize` or when Player Sharp is idle and waiting for work.
   */
  add(
    item: PhotoChunkItem,
    consumerWaiting = false,
  ): StageChunk<PhotoChunkItem> | null {
    if (!item.photo.layer2 || item.photo.layer2.playerSharpnessChecked) {
      return null;
    }
    this.pending.push(item);
    if (this.pending.length >= this.chunkSize || consumerWaiting) {
      return this.flush();
    }
    return null;
  }

  /**
   * Flushes any remaining posed photos into a final chunk, or returns `null` if empty.
   */
  flush(): StageChunk<PhotoChunkItem> | null {
    if (this.pending.length === 0) return null;
    const items = this.pending.splice(0, this.pending.length);
    return {
      index: this.nextChunkIndex++,
      items,
    };
  }
}

/**
 * Phase 4 (Distinct) -> Phase 5A (Action Scoring / SigLIP) output grouper.
 *
 * Selects burst survivors and picks eligible for SigLIP scoring and partitions them
 * into consumable chunks (`ACTION_CHUNK_SIZE`) for overlapped preview prefetching.
 */
export function groupDistinctOutputsForAction(
  photos: readonly PhotoRecord[],
  pipelineConfig: PipelineConfig,
  portfolioConfig: PortfolioConfig,
  chunkSize = ACTION_CHUNK_SIZE,
): StageChunk<PhotoRecord>[] {
  const layer3Candidates = selectPreSiglipCandidates(
    photos.filter(
      (p) => p.operatorDecision === "pick" || (p.layer2 && p.stageStatus !== "burst_duplicate"),
    ),
    pipelineConfig.maxVlmCandidates,
    pipelineConfig.maxSurvivorsPerSubBurst,
    { minSharpnessGate: portfolioConfig.minSharpnessGate },
  );

  const pendingAction = layer3Candidates.filter(
    (photo) =>
      photo.layer3?.siglipActionScore == null &&
      (!isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) || photo.operatorDecision === "pick"),
  );

  return partitionIntoChunks(pendingAction, chunkSize);
}

/**
 * Phase 5A (Action Scoring / Provisional Ranking) -> Phase 5B (Jersey Reading / VLM) output grouper.
 *
 * Selects finalists needing jersey reads and groups them into small chunks (`JERSEY_CHUNK_SIZE`)
 * so preview prefetch overlaps with VLM while allowing fast early exit once roster coverage is met.
 */
export function groupActionOutputsForJersey(
  selectedPhotos: readonly PhotoRecord[],
  pipelineConfig: PipelineConfig,
  portfolioConfig: PortfolioConfig,
  chunkSize = JERSEY_CHUNK_SIZE,
): StageChunk<PhotoRecord>[] {
  const limit = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
  const needsRead = (photo: PhotoRecord) =>
    needsJerseyRead(photo, portfolioConfig.minSharpnessGate);

  const finalists = selectLayer3VlmCandidates(
    selectedPhotos.filter(needsRead),
    limit,
    pipelineConfig.maxSurvivorsPerSubBurst,
    portfolioConfig.minSharpnessGate,
  );

  return partitionIntoChunks(finalists, chunkSize);
}

/**
 * Groups burst-identity anchors and temporally spread reserve candidates into small chunks
 * (`JERSEY_CHUNK_SIZE`) for the Layer 3B roster recovery pass.
 */
export function groupRecoveryOutputsForJersey(
  workingPhotos: readonly PhotoRecord[],
  selectedPhotos: readonly PhotoRecord[],
  missingCoverage: readonly RosterCoverageSummary[],
  roster: readonly RosterPlayer[],
  pipelineConfig: PipelineConfig,
  portfolioConfig: PortfolioConfig,
  recoveryLimit: number,
  chunkSize = JERSEY_CHUNK_SIZE,
): StageChunk<PhotoRecord>[] {
  if (recoveryLimit <= 0) return [];
  const needsRead = (photo: PhotoRecord) =>
    needsJerseyRead(photo, portfolioConfig.minSharpnessGate);

  const reserves = workingPhotos.filter((photo) => !photo.selectedForGame && needsRead(photo));
  const anchors = selectBurstIdentityAnchorCandidates(
    [...selectedPhotos, ...reserves],
    pipelineConfig.targetTeamName,
    roster,
    Math.min(40, recoveryLimit),
  ).filter((photo) => !photo.selectedForGame && needsRead(photo));

  const anchorIds = new Set(anchors.map((photo) => photo.id));
  const recovery = [
    ...anchors,
    ...selectRecoveryCandidates(
      reserves.filter((photo) => !anchorIds.has(photo.id)),
      missingCoverage,
      recoveryLimit - anchors.length,
    ),
  ];

  return partitionIntoChunks(recovery, chunkSize);
}
