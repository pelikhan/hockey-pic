import { hammingDistanceHex } from "../lib/imageMetrics";
import { hasPreview, isPhotoBlurry } from "../lib/photoAnalysis";
import { getEffectiveTimestampMs } from "../lib/sdScanner";
import { orderCapturePhotos } from "../lib/captureTime";
import { describeBurstBoundary, type BurstConfig } from "../lib/burstReconstruction";
import {
  DEFAULT_PIPELINE_CONFIG,
  type PhotoRecord,
  type PipelineConfig,
  type PortfolioConfig,
  type RosterCoverageSummary,
  type RosterPlayer,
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
const DISTINCT_WINDOW_MS = 10_000;
export const DISTINCT_SCENE_GAP_MS = 10_000;
export const DISTINCT_SCENE_SWATCH_DISTANCE = 120;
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
    // Deliver any already-enqueued pushers before terminating pullers with null so
    // an overlapping close() never silently discards an in-flight stage chunk.
    while (this.pushers.length > 0) {
      const pusher = this.pushers.shift()!;
      pusher.cleanup?.();
      this.buffer.push(pusher.value);
      pusher.resolve();
    }
    while (this.buffer.length > 0 && this.pullers.length > 0) {
      const puller = this.pullers.shift()!;
      puller.cleanup?.();
      puller.resolve(this.buffer.shift()!);
    }
    while (this.pullers.length > 0) {
      const puller = this.pullers.shift()!;
      puller.cleanup?.();
      puller.resolve(null);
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
  readonly pendingCapturePhotos: readonly PhotoRecord[];
  readonly baseNonPickQuota: number;
  readonly alreadyPosedNonPicks: number;
  readonly unposedPickCount: number;
  readonly unposedNonPickCapacity: number;
  readonly needsCapture: boolean;
}

export interface CaptureWindowGroupingResult {
  readonly windowIndex: number;
  readonly selected: PhotoChunkItem[];
  readonly skipped: PhotoRecord[];
  readonly expectedPoseTotal: number;
  /** Number of items in `selected` promoted from previously skipped captured photos. */
  readonly reclaimedFromSkipped?: number;
}

const isCachedPose = (photo: PhotoRecord) => hasPreview(photo) && photo.layer2 !== null;

/**
 * Phase 1 (Capture) -> Phase 2 (Pose & Eyes) output grouper.
 *
 * Groups the full game-ordered photo list into deterministic contiguous windows
 * (`CAPTURE_CHUNK_SIZE`) and applies per-window proportional `layer2Cap` candidate
 * selection strictly in ascending window order. Already-posed photos subtract from
 * their own window's quota so resumed runs do not starve uncaptured windows or spend
 * budget on previously rejected losers; operator `"pick"` photos always advance;
 * `"reject"` photos are excluded from quota sizing; and unused quota rolls forward
 * deterministically across windows.
 */
export class CaptureOutputChunker {
  readonly windows: readonly CaptureWindowPlan[];
  readonly plannedPoseCount: number;
  private readonly windowSlots: Map<string, PhotoChunkItem>[];
  private readonly windowSkipped: PhotoRecord[][];
  private readonly windowRemaining: number[];
  private readonly windowClosed: boolean[];
  private nextWindowToFinalize = 0;
  private carryOverNonPickQuota = 0;
  private emittedCount = 0;

  constructor(
    allPhotos: readonly PhotoRecord[],
    totalPoseBudget: number,
    chunkSize = CAPTURE_CHUNK_SIZE,
  ) {
    const clampedBudget = Math.max(0, Math.floor(totalPoseBudget));
    const rawWindows = partitionIntoChunks(allPhotos, chunkSize).map((g) => g.items);

    const knownPicks = allPhotos.filter((p) => p.operatorDecision === "pick").length;
    const nonPickBudget = Math.max(0, clampedBudget - knownPicks);

    // Size per-window quotas against eligible non-picks only (excluding operator rejects).
    const nonPickSizes = rawWindows.map(
      (photos) =>
        photos.filter((p) => p.operatorDecision !== "pick" && p.operatorDecision !== "reject")
          .length,
    );
    const nonPickQuotas = allocateProportionalQuotas(nonPickSizes, nonPickBudget);

    this.windows = rawWindows.map((photos, windowIndex) => {
      const pendingCapturePhotos = photos.filter((p) => p.layer1 === null);
      const alreadyPosedNonPicks = photos.filter(
        (p) =>
          isCachedPose(p) && p.operatorDecision !== "pick" && p.operatorDecision !== "reject",
      ).length;
      const unposedCandidate = (p: PhotoRecord) =>
        !isCachedPose(p) && (p.layer1 === null || hasPreview(p));
      const unposedPickCount = photos.filter(
        (p) => unposedCandidate(p) && p.operatorDecision === "pick",
      ).length;
      const unposedNonPickCapacity = photos.filter(
        (p) =>
          unposedCandidate(p) &&
          p.operatorDecision !== "pick" &&
          p.operatorDecision !== "reject",
      ).length;

      return {
        windowIndex,
        photos,
        pendingCapturePhotos,
        baseNonPickQuota: nonPickQuotas[windowIndex] ?? 0,
        alreadyPosedNonPicks,
        unposedPickCount,
        unposedNonPickCapacity,
        needsCapture: pendingCapturePhotos.length > 0,
      };
    });

    this.windowSlots = this.windows.map((plan) => {
      const slots = new Map<string, PhotoChunkItem>();
      for (const photo of plan.photos) {
        if (photo.layer1 !== null && !isCachedPose(photo)) {
          slots.set(photo.id, { photo, previewBlob: null });
        }
      }
      return slots;
    });
    this.windowSkipped = this.windows.map(() => []);
    this.windowRemaining = this.windows.map((w) => w.pendingCapturePhotos.length);
    this.windowClosed = this.windows.map(() => false);
    this.plannedPoseCount = this.expectedPoseTotal;
  }

  get expectedPoseTotal(): number {
    let simCarry = this.carryOverNonPickQuota;
    let expectedRemaining = 0;
    for (let i = 0; i < this.windows.length; i += 1) {
      if (this.windowClosed[i]) continue;
      const plan = this.windows[i]!;
      const netNonPick = Math.max(
        0,
        plan.baseNonPickQuota - plan.alreadyPosedNonPicks + simCarry,
      );
      const usedNonPick = Math.min(plan.unposedNonPickCapacity, netNonPick);
      simCarry = Math.max(0, netNonPick - usedNonPick);
      expectedRemaining += plan.unposedPickCount + usedNonPick;
    }
    return this.emittedCount + expectedRemaining;
  }

  /**
   * Finalizes all consecutive ready windows starting at `nextWindowToFinalize` in
   * strict ascending `windowIndex` order so carry-over quota and candidate selection
   * stay deterministic regardless of Capture lane completion order.
   */
  drainReadyWindows(
    syncOperatorEdits?: (photos: PhotoRecord[]) => void,
  ): CaptureWindowGroupingResult[] {
    const results: CaptureWindowGroupingResult[] = [];
    while (
      this.nextWindowToFinalize < this.windows.length &&
      (this.windowClosed[this.nextWindowToFinalize] ||
        this.windowRemaining[this.nextWindowToFinalize] === 0)
    ) {
      if (!this.windowClosed[this.nextWindowToFinalize]) {
        results.push(this.finalizeWindow(this.nextWindowToFinalize, syncOperatorEdits));
      }
      this.nextWindowToFinalize += 1;
    }
    return results;
  }

  /** No more reads are in flight. Flush partial windows and any later cached previews. */
  finishCapture(
    syncOperatorEdits?: (photos: PhotoRecord[]) => void,
    deferredIds?: ReadonlySet<string>,
  ): CaptureWindowGroupingResult[] {
    if (deferredIds && deferredIds.size > 0) {
      // When Capture pauses early, reclaim non-pick pose quota (and deferred unposed pick
      // slots) reserved for unread windows so the captured subset gets its full Pose share.
      let reclaimed = 0;
      for (let i = this.nextWindowToFinalize; i < this.windows.length; i += 1) {
        if (this.windowClosed[i]) continue;
        const plan = this.windows[i]!;
        const slots = this.windowSlots[i]!;
        for (const photo of plan.photos) {
          if (deferredIds.has(photo.id) && !isCachedPose(photo) && photo.operatorDecision === "pick") {
            reclaimed += 1;
          }
        }
        const hasRemainingWork = plan.photos.some(
          (photo) => !deferredIds.has(photo.id) && slots.has(photo.id),
        );
        if (!hasRemainingWork) {
          reclaimed += Math.max(0, plan.baseNonPickQuota - plan.alreadyPosedNonPicks);
          this.windowClosed[i] = true;
          slots.clear();
        }
      }
      this.carryOverNonPickQuota += reclaimed;
    }
    this.windowRemaining.fill(0, this.nextWindowToFinalize);
    const results = this.drainReadyWindows(syncOperatorEdits);

    // If Capture paused after earlier windows already finalized with smaller full-card
    // quotas, redistribute leftover reclaimed Pose quota across their skipped photos so
    // Pose & Eyes does not stop short on the captured subset.
    if (deferredIds && deferredIds.size > 0 && this.carryOverNonPickQuota > 0) {
      const candidatesByWindow: Array<{
        windowIndex: number;
        eligiblePicks: PhotoRecord[];
        eligibleNonPicks: PhotoRecord[];
      }> = [];
      for (let i = 0; i < this.windows.length; i += 1) {
        const skipped = this.windowSkipped[i];
        if (!skipped || skipped.length === 0) continue;
        syncOperatorEdits?.(skipped);
        const eligiblePicks = skipped.filter(
          (p) => !isCachedPose(p) && hasPreview(p) && p.operatorDecision === "pick",
        );
        const eligibleNonPicks = skipped.filter(
          (p) =>
            !isCachedPose(p) &&
            hasPreview(p) &&
            p.operatorDecision !== "pick" &&
            p.operatorDecision !== "reject",
        );
        if (eligiblePicks.length > 0 || eligibleNonPicks.length > 0) {
          candidatesByWindow.push({ windowIndex: i, eligiblePicks, eligibleNonPicks });
        }
      }

      if (candidatesByWindow.length > 0) {
        const quotas = allocateProportionalQuotas(
          candidatesByWindow.map((entry) => entry.eligibleNonPicks.length),
          this.carryOverNonPickQuota,
        );
        const backfillSelections: Array<{ windowIndex: number; selected: PhotoChunkItem[] }> = [];
        for (let idx = 0; idx < candidatesByWindow.length; idx += 1) {
          const { windowIndex, eligiblePicks, eligibleNonPicks } = candidatesByWindow[idx]!;
          const extraNonPickQuota = quotas[idx] ?? 0;
          const cap = eligiblePicks.length + extraNonPickQuota;
          if (cap <= 0) continue;
          const pool = eligiblePicks.length > 0
            ? [...eligiblePicks, ...eligibleNonPicks]
            : eligibleNonPicks;
          const chosenPhotos = selectLayer2Candidates(pool, cap);
          if (chosenPhotos.length === 0) continue;
          const chosen = new Set(chosenPhotos);
          this.windowSkipped[windowIndex] = this.windowSkipped[windowIndex]!.filter(
            (photo) => !chosen.has(photo),
          );
          const usedNonPick = chosenPhotos.filter((p) => p.operatorDecision !== "pick").length;
          this.carryOverNonPickQuota = Math.max(0, this.carryOverNonPickQuota - usedNonPick);
          this.emittedCount += chosenPhotos.length;
          backfillSelections.push({
            windowIndex,
            selected: chosenPhotos.map((photo) => ({ photo, previewBlob: null })),
          });
        }

        const expectedPoseTotal = this.expectedPoseTotal;
        for (const entry of backfillSelections) {
          results.push({
            windowIndex: entry.windowIndex,
            selected: entry.selected,
            skipped: [],
            expectedPoseTotal,
            reclaimedFromSkipped: entry.selected.length,
          });
        }
      }
    }

    return results;
  }

  /**
   * Records a completed Capture result in its window and returns any windows that are
   * now ready to finalize in ascending window order.
   */
  recordPhoto(
    windowIndex: number,
    photo: PhotoRecord,
    previewBlob: Blob | null,
    syncOperatorEdits?: (photos: PhotoRecord[]) => void,
  ): CaptureWindowGroupingResult[] {
    if (this.windowClosed[windowIndex]) return [];
    this.windowSlots[windowIndex]!.set(photo.id, { photo, previewBlob });
    this.windowRemaining[windowIndex] = Math.max(0, this.windowRemaining[windowIndex]! - 1);
    return this.drainReadyWindows(syncOperatorEdits);
  }

  /**
   * Finalizes a window once all of its photos have completed Capture (or been loaded from cache).
   * Selects unposed candidates using `selectLayer2Candidates`, preserving picks, honoring
   * already-posed slots in the window, and carrying unused non-pick quota forward.
   */
  finalizeWindow(
    windowIndex: number,
    syncOperatorEdits?: (photos: PhotoRecord[]) => void,
  ): CaptureWindowGroupingResult {
    const plan = this.windows[windowIndex]!;
    this.windowClosed[windowIndex] = true;
    const slotMap = this.windowSlots[windowIndex]!;

    const orderedUnposed: PhotoRecord[] = [];
    for (const original of plan.photos) {
      const recorded = slotMap.get(original.id);
      if (recorded && !isCachedPose(recorded.photo)) {
        orderedUnposed.push(recorded.photo);
      }
    }

    syncOperatorEdits?.(orderedUnposed);

    const eligiblePicks = orderedUnposed.filter(
      (p) => p.operatorDecision === "pick" && hasPreview(p),
    );
    const eligibleNonPicks = orderedUnposed.filter(
      (p) => p.operatorDecision !== "pick" && p.operatorDecision !== "reject" && hasPreview(p),
    );

    // Subtract already-posed non-picks (which may exceed baseNonPickQuota if this window
    // absorbed carry-over in a prior run) before adding current carry-over.
    const deficit = plan.baseNonPickQuota - plan.alreadyPosedNonPicks;
    const availableNonPickQuota = Math.max(0, deficit + this.carryOverNonPickQuota);
    const usedNonPickQuota = Math.min(eligibleNonPicks.length, availableNonPickQuota);
    this.carryOverNonPickQuota = Math.max(0, availableNonPickQuota - usedNonPickQuota);

    const windowCap = eligiblePicks.length + usedNonPickQuota;
    const chosenPhotos =
      windowCap > 0 ? selectLayer2Candidates(orderedUnposed, windowCap) : [];
    const selected: PhotoChunkItem[] = chosenPhotos.map((photo) => ({
      photo,
      previewBlob: slotMap.get(photo.id)?.previewBlob ?? null,
    }));
    const chosen = new Set(chosenPhotos);

    // Release previewBlob references for photos that are not advancing to Pose.
    slotMap.clear();
    this.emittedCount += selected.length;
    const skipped = orderedUnposed.filter((photo) => !chosen.has(photo));
    this.windowSkipped[windowIndex] = skipped;

    return {
      windowIndex,
      selected,
      skipped,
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

function parseHexRgb(hex: string | undefined): [number, number, number] | null {
  if (!hex || hex.length !== 7 || hex[0] !== "#") return null;
  const r = Number.parseInt(hex.slice(1, 3), 16);
  const g = Number.parseInt(hex.slice(3, 5), 16);
  const b = Number.parseInt(hex.slice(5, 7), 16);
  if (Number.isNaN(r) || Number.isNaN(g) || Number.isNaN(b)) return null;
  return [r, g, b];
}

function swatchRgbDistance(a: string | undefined, b: string | undefined): number | null {
  const rgbA = parseHexRgb(a);
  const rgbB = parseHexRgb(b);
  if (!rgbA || !rgbB) return null;
  return Math.hypot(rgbA[0] - rgbB[0], rgbA[1] - rgbB[1], rgbA[2] - rgbB[2]);
}

function hasValidDHash(photo: PhotoRecord): boolean {
  const hash = photo.layer1?.dHashHex;
  return typeof hash === "string" && hash.length === 16;
}

/**
 * Detects when two photos are visually wide enough apart to mark a new scene:
 *  - perceptual dHash Hamming distance exceeding `burstHashSplitDistance`, OR
 *  - moderate dHash shift paired with a large foreground color swatch change, OR
 *  - a temporal break (`sceneGapMs`) paired with a noticeable dHash shift.
 */
export function isWideSceneTransition(
  prev: PhotoRecord,
  curr: PhotoRecord,
  burstHashSplitDistance = DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
  sceneGapMs = DISTINCT_SCENE_GAP_MS,
): boolean {
  if (!hasValidDHash(prev) || !hasValidDHash(curr)) return false;
  const hashThreshold = Math.max(1, Math.floor(burstHashSplitDistance));
  const dHashDist = hammingDistanceHex(prev.layer1!.dHashHex, curr.layer1!.dHashHex);
  if (dHashDist > hashThreshold) return true;

  const swatchDHashFloor = Math.max(12, Math.round(hashThreshold * 0.72));
  if (dHashDist >= swatchDHashFloor) {
    const colorDist = swatchRgbDistance(
      prev.layer1?.dominantSwatchHex,
      curr.layer1?.dominantSwatchHex,
    );
    if (colorDist !== null && colorDist >= DISTINCT_SCENE_SWATCH_DISTANCE) {
      return true;
    }
  }

  const deltaMs = Math.abs(getEffectiveTimestampMs(curr) - getEffectiveTimestampMs(prev));
  const gapDHashFloor = Math.max(10, Math.round(hashThreshold * 0.5));
  return deltaMs >= sceneGapMs && dHashDist >= gapDHashFloor;
}

export interface FocusChunk {
  readonly photos: PhotoRecord[];
  /** True when the next ordered photo after this chunk starts a widely different scene. */
  readonly sceneEnded: boolean;
}

/** Reorder parallel completions before advancing the capture-time window. */
export class FocusOutputChunker {
  private readonly ready = new Set<PhotoRecord>();
  private ordered: PhotoRecord[];
  private start = 0;
  private cursor = 0;
  private lastGap = 0;
  private lastGapIsScene = false;

  constructor(
    photos: readonly PhotoRecord[],
    private readonly burstGapMs: number,
    private readonly burstHashSplitDistance = DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
    private readonly burstConfig: BurstConfig = {},
  ) {
    this.ordered = orderCapturePhotos(photos);
  }

  /** Unread jobs cannot have advanced the cursor, but can precede cached results. */
  excludeDeferred(ids: ReadonlySet<string>): void {
    this.ordered = this.ordered.filter((photo) => !ids.has(photo.id));
  }

  addChunks(photos: readonly PhotoRecord[]): FocusChunk[] {
    for (const photo of photos) this.ready.add(photo);
    const chunks: FocusChunk[] = [];
    while (this.cursor < this.ordered.length && this.ready.delete(this.ordered[this.cursor]!)) {
      const curr = this.ordered[this.cursor]!;
      const time = getEffectiveTimestampMs(curr);
      let sceneGap = false;
      if (this.cursor > this.start) {
        const prev = this.ordered[this.cursor - 1]!;
        const boundary = describeBurstBoundary(prev, curr, {
          ...this.burstConfig,
          burstGapMs: this.burstGapMs,
          maxHashDistance: this.burstHashSplitDistance,
        });
        sceneGap = !boundary.sameBurst && isWideSceneTransition(prev, curr, this.burstHashSplitDistance);
        if (!boundary.sameBurst) {
          this.lastGap = this.cursor;
          this.lastGapIsScene = sceneGap;
        }
      }
      // Carry the entire trailing burst forward, even if it spans the window edge.
      if (
        this.lastGap > this.start &&
        (Math.abs(time - getEffectiveTimestampMs(this.ordered[this.start]!)) >= DISTINCT_WINDOW_MS ||
          (sceneGap && this.lastGap - this.start >= CAPTURE_CHUNK_SIZE))
      ) {
        chunks.push({
          photos: this.ordered.slice(this.start, this.lastGap),
          sceneEnded: this.lastGapIsScene,
        });
        this.start = this.lastGap;
        this.lastGapIsScene = false;
      }
      this.cursor++;
    }
    return chunks;
  }

  add(photos: readonly PhotoRecord[]): PhotoRecord[][] {
    return this.addChunks(photos).map((chunk) => chunk.photos);
  }

  flushChunks(): FocusChunk[] {
    // Pausing Capture can unblock cached results without another focus completion.
    const chunks = this.addChunks([]);
    if (this.cursor !== this.ordered.length) throw new Error("Incomplete Player Sharp output");
    if (this.start < this.cursor) {
      chunks.push({ photos: this.ordered.slice(this.start), sceneEnded: false });
    }
    this.start = this.cursor;
    return chunks;
  }

  flush(): PhotoRecord[][] {
    return this.flushChunks().map((chunk) => chunk.photos);
  }
}

export interface DistinctOutputChunkerOptions {
  totalPhotos: number;
  pipelineConfig: PipelineConfig;
  portfolioConfig: PortfolioConfig;
  alreadyScoredNonPicks?: number;
  chunkSize?: number;
  sceneGapMs?: number;
}

/**
 * Phase 4 (Distinct) -> Phase 5A (Action Scoring / SigLIP) streaming scene chunker.
 *
 * Buffers completed Distinct burst groups for the current scene and releases
 * Action-ready survivor chunks as soon as incoming photos indicate a widely
 * different new scene, allocating proportional Action budget with automatic
 * carry-over so early scenes cannot starve later scenes.
 */
export class DistinctOutputChunker {
  private totalPhotos: number;
  private readonly pipelineConfig: PipelineConfig;
  private readonly portfolioConfig: PortfolioConfig;
  private readonly chunkSize: number;
  private readonly sceneGapMs: number;
  private readonly remainingNonPickBudget: number;
  private processedPhotos = 0;
  private assignedNonPicks = 0;
  private skippedDistinctSurvivors = 0;
  private nextChunkIndex = 0;
  private scenesReleasedCount = 0;
  private readonly emittedIds = new Set<string>();
  private scenePhotos: PhotoRecord[] = [];
  private sceneAnchor: PhotoRecord | null = null;
  private lastScenePhoto: PhotoRecord | null = null;

  constructor(options: DistinctOutputChunkerOptions) {
    this.totalPhotos = Math.max(0, Math.floor(options.totalPhotos));
    this.pipelineConfig = options.pipelineConfig;
    this.portfolioConfig = options.portfolioConfig;
    this.chunkSize = Math.max(1, Math.floor(options.chunkSize ?? ACTION_CHUNK_SIZE));
    this.sceneGapMs = options.sceneGapMs ?? DISTINCT_SCENE_GAP_MS;
    const maxCandidates = Math.max(0, Math.floor(options.pipelineConfig.maxVlmCandidates));
    const alreadyScored = Math.max(0, Math.floor(options.alreadyScoredNonPicks ?? 0));
    this.remainingNonPickBudget = Math.max(0, maxCandidates - alreadyScored);
  }

  get bufferedPhotoCount(): number {
    return this.scenePhotos.length;
  }

  get releasedCount(): number {
    return this.emittedIds.size;
  }

  get releasedNonPickCount(): number {
    return this.assignedNonPicks;
  }

  /** Distinct survivors in finalized scenes that did not advance to Action scoring. */
  get skippedSurvivorCount(): number {
    return this.skippedDistinctSurvivors;
  }

  get scenesReleased(): number {
    return this.scenesReleasedCount;
  }

  setTotalPhotos(totalPhotos: number): void {
    this.totalPhotos = Math.max(this.processedPhotos, Math.floor(totalPhotos));
  }

  /**
   * Adds chronological burst groups produced by Distinct. Whenever a group starts a
   * widely different scene from either the previous photo or the current scene anchor
   * (or when `sceneEnded` indicates the next upstream photo already broke the scene),
   * the completed prior scene is finalized and released as Action chunks.
   */
  addBurstGroups(
    groups: readonly (readonly PhotoRecord[])[],
    sceneEnded = false,
  ): StageChunk<PhotoRecord>[] {
    const emitted: StageChunk<PhotoRecord>[] = [];
    for (const group of groups) {
      if (group.length === 0) continue;
      const firstHashed = group.find(hasValidDHash) ?? group[0]!;
      if (this.scenePhotos.length > 0 && hasValidDHash(firstHashed)) {
        const hashDist = this.pipelineConfig.burstHashSplitDistance;
        const isNewScene =
          (this.lastScenePhoto !== null &&
            isWideSceneTransition(this.lastScenePhoto, firstHashed, hashDist, this.sceneGapMs)) ||
          (this.sceneAnchor !== null &&
            this.sceneAnchor !== this.lastScenePhoto &&
            isWideSceneTransition(this.sceneAnchor, firstHashed, hashDist, this.sceneGapMs));
        if (isNewScene) {
          emitted.push(...this.finalizeCurrentScene());
        }
      }
      for (const photo of group) {
        this.scenePhotos.push(photo);
        if (hasValidDHash(photo)) {
          if (this.sceneAnchor === null) this.sceneAnchor = photo;
          this.lastScenePhoto = photo;
        }
      }
    }
    if (sceneEnded && this.scenePhotos.length > 0) {
      emitted.push(...this.finalizeCurrentScene());
    }
    return emitted;
  }

  /** Finalizes any remaining open scene into Action chunks. */
  flush(): StageChunk<PhotoRecord>[] {
    return this.finalizeCurrentScene();
  }

  private finalizeCurrentScene(): StageChunk<PhotoRecord>[] {
    if (this.scenePhotos.length === 0) return [];
    const scene = this.scenePhotos.splice(0, this.scenePhotos.length);
    this.sceneAnchor = null;
    this.lastScenePhoto = null;
    this.processedPhotos += scene.length;
    this.scenesReleasedCount += 1;

    const effectiveTotal = Math.max(this.totalPhotos, this.processedPhotos);
    const cumulativeTarget =
      effectiveTotal > 0
        ? Math.min(
            this.remainingNonPickBudget,
            Math.round((this.remainingNonPickBudget * this.processedPhotos) / effectiveTotal),
          )
        : this.remainingNonPickBudget;
    const nonPickBudget = Math.max(0, cumulativeTarget - this.assignedNonPicks);

    const isUnscoredDistinctSurvivor = (photo: PhotoRecord) =>
      hasPreview(photo) &&
      photo.layer2 != null &&
      !isPhotoBlurry(photo, this.portfolioConfig.minSharpnessGate) &&
      photo.stageStatus !== "burst_duplicate" &&
      photo.layer3 == null;

    const eligible = scene.filter(
      (photo) =>
        !this.emittedIds.has(photo.id) &&
        photo.layer3?.siglipActionScore == null &&
        (photo.operatorDecision === "pick" ||
          (photo.layer2 != null && photo.stageStatus !== "burst_duplicate")),
    );
    if (eligible.length === 0) {
      this.skippedDistinctSurvivors += scene.filter(isUnscoredDistinctSurvivor).length;
      return [];
    }

    const pickCount = eligible.filter((photo) => photo.operatorDecision === "pick").length;
    const sceneCap = pickCount + nonPickBudget;
    if (sceneCap === 0) {
      this.skippedDistinctSurvivors += scene.filter(isUnscoredDistinctSurvivor).length;
      return [];
    }

    const selected = selectPreSiglipCandidates(
      eligible,
      sceneCap,
      this.pipelineConfig.maxSurvivorsPerSubBurst,
      { minSharpnessGate: this.portfolioConfig.minSharpnessGate },
    ).filter(
      (photo) =>
        photo.layer3?.siglipActionScore == null &&
        (!isPhotoBlurry(photo, this.portfolioConfig.minSharpnessGate) ||
          photo.operatorDecision === "pick"),
    );
    const selectedIds = new Set(selected.map((photo) => photo.id));
    this.skippedDistinctSurvivors += scene.filter(
      (photo) => isUnscoredDistinctSurvivor(photo) && !selectedIds.has(photo.id),
    ).length;
    if (selected.length === 0) return [];

    for (const photo of selected) {
      this.emittedIds.add(photo.id);
      if (photo.operatorDecision !== "pick") {
        this.assignedNonPicks += 1;
      }
    }

    const chunks: StageChunk<PhotoRecord>[] = [];
    for (let i = 0; i < selected.length; i += this.chunkSize) {
      chunks.push({
        index: this.nextChunkIndex++,
        items: selected.slice(i, i + this.chunkSize),
      });
    }
    return chunks;
  }
}

export interface GroupDistinctActionOptions {
  /** Non-pick photos already scored by SigLIP (e.g. streamed scenes), deducted from remaining non-pick budget. */
  alreadyScoredNonPicks?: number;
  /** Newly promoted survivor IDs (e.g. late EXIF or operator reconciliation) that should still be scored. */
  priorityPhotoIds?: ReadonlySet<string>;
}

/**
 * Phase 3 (Player Sharp) -> Phase 4 (Action Scoring / SigLIP) output grouper.
 *
 * Selects sharp Layer-2-scored photos and operator picks across complete bursts
 * BEFORE Distinct deduplication so burst inference can process intact bursts.
 */
export function groupPlayerSharpOutputsForAction(
  photos: readonly PhotoRecord[],
  pipelineConfig: PipelineConfig,
  portfolioConfig: PortfolioConfig,
  chunkSize = ACTION_CHUNK_SIZE,
  options?: GroupDistinctActionOptions,
): StageChunk<PhotoRecord>[] {
  const eligible = photos.filter(
    (p) =>
      p.operatorDecision === "pick" ||
      (p.operatorDecision !== "reject" &&
        p.layer2 != null &&
        !isPhotoBlurry(p, portfolioConfig.minSharpnessGate)),
  );
  const layer3Candidates = selectPreSiglipCandidates(
    eligible,
    pipelineConfig.maxVlmCandidates,
    pipelineConfig.maxSurvivorsPerSubBurst,
    { minSharpnessGate: portfolioConfig.minSharpnessGate },
  );

  const isPendingSharpOrPick = (photo: PhotoRecord) =>
    photo.layer3?.siglipActionScore == null &&
    !photo.layer3?.burstActionScreened &&
    (!isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) || photo.operatorDecision === "pick");

  if (!options || ((options.alreadyScoredNonPicks ?? 0) === 0 && !options.priorityPhotoIds?.size)) {
    return partitionIntoChunks(layer3Candidates.filter(isPendingSharpOrPick), chunkSize);
  }

  const maxCandidates = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
  const alreadyScoredNonPicks = Math.max(0, Math.floor(options.alreadyScoredNonPicks ?? 0));
  let remainingNonPickBudget = Math.max(0, maxCandidates - alreadyScoredNonPicks);
  const priorityIds = options.priorityPhotoIds;

  const selected: PhotoRecord[] = [];
  const selectedIds = new Set<string>();

  for (const photo of layer3Candidates) {
    if (!isPendingSharpOrPick(photo)) continue;
    const isPriority =
      photo.operatorDecision === "pick" || (priorityIds?.has(photo.id) ?? false);
    if (isPriority) {
      selected.push(photo);
      selectedIds.add(photo.id);
    } else if (remainingNonPickBudget > 0) {
      selected.push(photo);
      selectedIds.add(photo.id);
      remainingNonPickBudget -= 1;
    }
  }

  if (priorityIds && priorityIds.size > 0) {
    for (const photo of eligible) {
      if (selectedIds.has(photo.id) || !priorityIds.has(photo.id)) continue;
      if (photo.operatorDecision === "reject" || !isPendingSharpOrPick(photo)) continue;
      if (photo.layer2 != null && photo.layer2.playerCount === 0 && photo.operatorDecision !== "pick") {
        continue;
      }
      selected.push(photo);
      selectedIds.add(photo.id);
    }
  }

  return partitionIntoChunks(selected, chunkSize);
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
  options?: GroupDistinctActionOptions,
): StageChunk<PhotoRecord>[] {
  const eligible = photos.filter(
    (p) => p.operatorDecision === "pick" || (p.layer2 && p.stageStatus !== "burst_duplicate"),
  );
  const layer3Candidates = selectPreSiglipCandidates(
    eligible,
    pipelineConfig.maxVlmCandidates,
    pipelineConfig.maxSurvivorsPerSubBurst,
    { minSharpnessGate: portfolioConfig.minSharpnessGate },
  );

  const isPendingSharpOrPick = (photo: PhotoRecord) =>
    photo.layer3?.siglipActionScore == null &&
    (!isPhotoBlurry(photo, portfolioConfig.minSharpnessGate) || photo.operatorDecision === "pick");

  if (!options || ((options.alreadyScoredNonPicks ?? 0) === 0 && !options.priorityPhotoIds?.size)) {
    return partitionIntoChunks(layer3Candidates.filter(isPendingSharpOrPick), chunkSize);
  }

  const maxCandidates = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
  const alreadyScoredNonPicks = Math.max(0, Math.floor(options.alreadyScoredNonPicks ?? 0));
  let remainingNonPickBudget = Math.max(0, maxCandidates - alreadyScoredNonPicks);
  const priorityIds = options.priorityPhotoIds;

  const selected: PhotoRecord[] = [];
  const selectedIds = new Set<string>();

  for (const photo of layer3Candidates) {
    if (!isPendingSharpOrPick(photo)) continue;
    const isPriority =
      photo.operatorDecision === "pick" || (priorityIds?.has(photo.id) ?? false);
    if (isPriority) {
      selected.push(photo);
      selectedIds.add(photo.id);
    } else if (remainingNonPickBudget > 0) {
      selected.push(photo);
      selectedIds.add(photo.id);
      remainingNonPickBudget -= 1;
    }
  }

  // Ensure any priority reconciled survivor outside the initial candidate list is also scored.
  if (priorityIds && priorityIds.size > 0) {
    for (const photo of eligible) {
      if (selectedIds.has(photo.id) || !priorityIds.has(photo.id)) continue;
      if (photo.operatorDecision === "reject" || !isPendingSharpOrPick(photo)) continue;
      if (photo.layer2 != null && photo.layer2.playerCount === 0 && photo.operatorDecision !== "pick") {
        continue;
      }
      selected.push(photo);
      selectedIds.add(photo.id);
    }
  }

  return partitionIntoChunks(selected, chunkSize);
}

export interface GroupDistinctJerseyOcrOptions {
  /** Number of non-pick photos already attempted by streamed Jersey OCR. */
  alreadyAttemptedNonPicks?: number;
  /** Photo IDs already attempted by streamed Jersey OCR (including unresolved frames). */
  alreadyAttemptedIds?: ReadonlySet<string>;
  /** Reconciled burst survivor IDs that should be prioritized ahead of the general budget. */
  priorityPhotoIds?: ReadonlySet<string>;
}

/**
 * Phase 5B (Jersey OCR / Florence-2) uses the Distinct candidates after Action.
 *
 * Selects sharp, posed, non-duplicate candidates that still need a jersey read and groups them
 * into small chunks (`JERSEY_CHUNK_SIZE`) before provisional ranking.
 */
export function groupDistinctOutputsForJerseyOcr(
  photos: readonly PhotoRecord[],
  pipelineConfig: PipelineConfig,
  portfolioConfig: PortfolioConfig,
  chunkSize = JERSEY_CHUNK_SIZE,
  options?: GroupDistinctJerseyOcrOptions,
): StageChunk<PhotoRecord>[] {
  const eligible = photos.filter(
    (p) => p.operatorDecision === "pick" || (p.layer2 && p.stageStatus !== "burst_duplicate"),
  );
  const candidates = selectPreSiglipCandidates(
    eligible,
    pipelineConfig.maxVlmCandidates,
    pipelineConfig.maxSurvivorsPerSubBurst,
    { minSharpnessGate: portfolioConfig.minSharpnessGate },
  );

  const isPendingJerseyOcr = (photo: PhotoRecord) =>
    !options?.alreadyAttemptedIds?.has(photo.id) &&
    needsJerseyRead(photo, portfolioConfig.minSharpnessGate);

  if (
    !options ||
    ((options.alreadyAttemptedNonPicks ?? 0) === 0 &&
      !options.alreadyAttemptedIds?.size &&
      !options.priorityPhotoIds?.size)
  ) {
    return partitionIntoChunks(candidates.filter(isPendingJerseyOcr), chunkSize);
  }

  const maxCandidates = Math.max(0, Math.floor(pipelineConfig.maxVlmCandidates));
  const alreadyAttemptedNonPicks = Math.max(0, Math.floor(options.alreadyAttemptedNonPicks ?? 0));
  let remainingNonPickBudget = Math.max(0, maxCandidates - alreadyAttemptedNonPicks);
  const priorityIds = options.priorityPhotoIds;

  const selected: PhotoRecord[] = [];
  const selectedIds = new Set<string>();

  for (const photo of candidates) {
    if (!isPendingJerseyOcr(photo)) continue;
    const isPriority =
      photo.operatorDecision === "pick" || (priorityIds?.has(photo.id) ?? false);
    if (isPriority) {
      selected.push(photo);
      selectedIds.add(photo.id);
    } else if (remainingNonPickBudget > 0) {
      selected.push(photo);
      selectedIds.add(photo.id);
      remainingNonPickBudget -= 1;
    }
  }

  if (priorityIds && priorityIds.size > 0) {
    for (const photo of eligible) {
      if (selectedIds.has(photo.id) || !priorityIds.has(photo.id)) continue;
      if (photo.operatorDecision === "reject" || !isPendingJerseyOcr(photo)) continue;
      if (photo.layer2 != null && photo.layer2.playerCount === 0 && photo.operatorDecision !== "pick") {
        continue;
      }
      selected.push(photo);
      selectedIds.add(photo.id);
    }
  }

  return partitionIntoChunks(selected, chunkSize);
}

/**
 * Phase 5B (Jersey OCR / Provisional Ranking) -> Phase 5C (Jersey Reading / VLM) output grouper.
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
  const missingConfirmedJerseys = new Set(
    missingCoverage
      .map((entry) => entry.player.jerseyNumber.trim().replace(/^#\s*/, "").replace(/^0+(?=\d)/, ""))
      .filter(Boolean),
  );
  const anchors = selectBurstIdentityAnchorCandidates(
    [...selectedPhotos, ...reserves],
    pipelineConfig.targetTeamName,
    roster,
    Math.min(40, recoveryLimit),
    missingConfirmedJerseys,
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

export {
  type ChunkSource,
  createAbortError,
  createChunkPuller,
  createPreviewPhaseQueue,
  createPreviewStageNode,
  extractDisplaySafeBlob,
  type FailSafeChannel,
  MAX_INLINE_PREVIEW_CHUNKS,
  MAX_MEMORY_PREVIEWS,
  MAX_MEMORY_THUMBNAILS,
  type MemoryBlobCache,
  type PhaseChunkOutput,
  PhaseCoordinator,
  type PhaseCoordinatorOptions,
  PhaseCounter,
  type PhaseCounterInit,
  type PhaseCounterSnapshot,
  type PhaseGraphNode,
  type PhaseGraphOptions,
  type PhaseGraphRunner,
  type PhaseId,
  PhaseQueue,
  type PhaseQueueOptions,
  type PhaseQueueProducer,
  type PhaseStageRuntime,
  type PhaseStageSpec,
  type PreviewPhaseStageSpec,
  PreviewPipelineStore,
  type PreviewPipelineStoreOptions,
  readLruBlob,
  resolveAssetBlob,
  runPhaseGraph,
  runPhaseStage,
  runPreviewPhaseStage,
  throwIfSignalAborted,
  writeLruBlob,
} from "./phasePipeline";

