import type { PhotoRecord, PipelineProgress } from "../types";

export const FUNNEL_STEPS = [
  "captured",
  "sharp",
  "distinct",
  "pose",
  "jersey",
  "selected",
] as const;
export type FunnelStepId = (typeof FUNNEL_STEPS)[number];
export type DroppableStepId = Exclude<FunnelStepId, "captured">;

export interface FunnelStep {
  id: FunnelStepId;
  /** Photos still in the running after this step. Null until the step has a result. */
  kept: number | null;
  dropped: number | null;
  /** Photos processed so far, for steps that report progress. */
  done: number | null;
  total: number | null;
  status: "done" | "current" | "upcoming";
}

/**
 * The last step a photo survived, as an index into `FUNNEL_STEPS`. A selected photo
 * survived all of them, even if it was too low in the queue for a later model to check.
 */
export function funnelDepth(photo: PhotoRecord): number {
  if (photo.selectedForGame) return 5;
  if (photo.stageStatus === "error" || !photo.layer1 || photo.layer1.isBlurry) return 0;
  if (photo.layer3) return 4;
  if (photo.layer2) return 3;
  return photo.stageStatus === "burst_duplicate" ? 1 : 2;
}

/** True when the photo left the funnel at `step`. */
export function droppedAt(photo: PhotoRecord, step: DroppableStepId): boolean {
  if (photo.stageStatus === "discovered") return false;
  return funnelDepth(photo) === FUNNEL_STEPS.indexOf(step) - 1;
}

/** Index of the step in progress. Works while paused, when the phase is not reported. */
export function currentStepIndex(p: PipelineProgress): number {
  switch (p.phase) {
    case "complete":
      return FUNNEL_STEPS.length;
    case "layer4_ranking":
      return 5;
    case "scanning":
      return 0;
    case "layer1_metrics":
      return 1;
    case "layer2_pose":
      return 3;
    case "layer3_siglip":
    case "layer3_vlm":
    case "roster_recovery":
      return 4;
    default:
      if (p.layer3Total > 0) return 4;
      if (p.layer2Total > 0) return 3;
      return p.layer1Completed > 0 ? 1 : 0;
  }
}

export function summarizeFunnel(
  photos: readonly PhotoRecord[],
  p: PipelineProgress,
): FunnelStep[] {
  const reached = new Array<number>(FUNNEL_STEPS.length).fill(0);
  for (const photo of photos) {
    if (photo.stageStatus === "discovered") continue;
    const depth = funnelDepth(photo);
    for (let i = 0; i <= depth; i += 1) reached[i]! += 1;
  }
  const current = currentStepIndex(p);
  const captured = Math.max(p.totalDiscovered, photos.length);

  return FUNNEL_STEPS.map((id, i) => {
    const status = i < current ? "done" : i === current ? "current" : "upcoming";
    const base = { id, status, done: null, total: null } as const;
    if (id === "captured") return { ...base, kept: captured, dropped: null };
    if (id === "sharp") {
      const progress = { done: p.layer1Completed, total: captured };
      // Photo records only change between layers, so live counts come from progress.
      if (status === "current") {
        return {
          ...base,
          ...progress,
          kept: p.layer1Survivors,
          dropped: p.layer1Completed - p.layer1Survivors,
        };
      }
      return status === "done"
        ? { ...base, ...progress, kept: reached[1]!, dropped: reached[0]! - reached[1]! }
        : { ...base, kept: null, dropped: null };
    }
    const progress =
      id === "pose" && p.layer2Total > 0
        ? { done: p.layer2Completed, total: p.layer2Total }
        : id === "jersey" && p.layer3Total > 0
          ? { done: p.layer3Completed, total: p.layer3Total }
          : null;
    return status === "done"
      ? { ...base, ...progress, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
      : { ...base, ...progress, kept: null, dropped: null };
  });
}

export interface TimelineBucket {
  startMs: number;
  captured: number;
  sharp: number;
  selected: number;
}

const MAX_GAME_SPAN_MS = 12 * 60 * 60 * 1000;

/** Null when the photos have no usable time range, or cover more than one game day. */
export function bucketByCaptureTime(
  photos: readonly PhotoRecord[],
  count: number,
): TimelineBucket[] | null {
  const time = (p: PhotoRecord) => p.exif.captureTimeMs ?? p.lastModified;
  let start = Infinity;
  let end = -Infinity;
  for (const photo of photos) {
    start = Math.min(start, time(photo));
    end = Math.max(end, time(photo));
  }
  const span = end - start;
  if (!(span > 0) || span > MAX_GAME_SPAN_MS) return null;
  const buckets = Array.from({ length: count }, (_, i) => ({
    startMs: start + (span * i) / count,
    captured: 0,
    sharp: 0,
    selected: 0,
  }));
  for (const photo of photos) {
    const bucket = buckets[Math.min(count - 1, Math.floor(((time(photo) - start) / span) * count))]!;
    bucket.captured += 1;
    if (photo.layer1 && !photo.layer1.isBlurry) bucket.sharp += 1;
    if (photo.selectedForGame) bucket.selected += 1;
  }
  return buckets;
}
