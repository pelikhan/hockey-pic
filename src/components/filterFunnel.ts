import { hasPreview, isPhotoBlurry, measuredPlayerSharpness } from "../lib/photoAnalysis";
import type { PhotoRecord, PipelineProgress } from "../types";

export const FUNNEL_STEPS = [
  "captured",
  "pose",
  "player_sharp",
  "distinct",
  "jersey",
  "selected",
] as const;
export type FunnelStepId = (typeof FUNNEL_STEPS)[number];
export type DroppableStepId = Exclude<FunnelStepId, "captured">;

export const FUNNEL_LABELS: Record<FunnelStepId, string> = {
  captured: "Captured",
  pose: "Pose & Eyes",
  player_sharp: "Player Sharp",
  distinct: "Distinct",
  jersey: "Action & Jersey",
  selected: "Selected",
};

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
  if (!hasPreview(photo) || !photo.layer2) return 0;
  if (isPhotoBlurry(photo)) return 1;
  if (photo.stageStatus === "burst_duplicate") return 2;
  if (photo.layer3) return 4;
  return 3;
}

/** Includes photos that continued on to later steps. */
export function keptAt(photo: PhotoRecord, step: FunnelStepId): boolean {
  return step === "captured" ||
    (photo.stageStatus !== "discovered" && funnelDepth(photo) >= FUNNEL_STEPS.indexOf(step));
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
    case "layer2_pose":
      return 1;
    case "layer2_player_sharp":
      return 2;
    case "grouping_bursts":
      return 3;
    case "layer3_siglip":
    case "layer3_vlm":
    case "roster_recovery":
      return 4;
    default:
      if (!p.capturePaused && p.layer1Completed < p.totalDiscovered) return 0;
      if (p.layer2Completed < p.layer2Total) return 1;
      if (p.playerSharpTotal > 0 && p.playerSharpCompleted < p.playerSharpTotal) return 2;
      if (
        p.distinctCompleted > 0 &&
        p.distinctCompleted < (p.capturePaused ? p.layer1Completed : p.totalDiscovered)
      ) {
        return 3;
      }
      if (p.layer3Total > 0) return 4;
      if (p.playerSharpTotal > 0) return 2;
      return p.layer2Total > 0 ? 1 : 0;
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
  const captured = p.capturePaused ? p.layer1Completed : Math.max(p.totalDiscovered, photos.length);
  // The first ranked snapshot arrives after grouping. Until then, the gallery
  // may still contain only the original, unprocessed photo records.
  if (p.phase === "layer2_player_sharp" || p.phase === "grouping_bursts") {
    reached[0] = p.layer1Completed;
    reached[1] = p.playerSharpTotal;
    reached[2] = p.playerSharpSurvivors;
  }

  return FUNNEL_STEPS.map((id, i) => {
    let status: "done" | "current" | "upcoming" =
      i < current ? "done" : i === current ? "current" : "upcoming";
    // Downstream stages can be active while earlier stages still have work.
    if (status === "upcoming") {
      if (id === "pose" && p.layer2Total > 0 && p.layer2Completed > 0) {
        status = "current";
      } else if (id === "player_sharp" && p.playerSharpTotal > 0 && p.playerSharpCompleted > 0) {
        status = "current";
      } else if (id === "distinct" && p.distinctCompleted > 0) {
        status = "current";
      } else if (
        id === "jersey" &&
        p.layer3Total > 0 &&
        (p.layer3Completed > 0 || (p.phase !== "idle" && p.phase !== "error"))
      ) {
        status = "current";
      }
    }
    const base = { id, status, done: null, total: null } as const;
    if (id === "captured") {
      const reading = !p.capturePaused && (p.phase === "scanning" || p.phase === "paused");
      return { ...base, kept: captured, dropped: null, done: reading ? p.layer1Completed : null, total: captured };
    }
    if (id === "distinct" && status === "current" && p.distinctCompleted > 0) {
      return {
        ...base,
        done: p.distinctCompleted,
        total: captured,
        kept: p.distinctSurvivors,
        dropped: p.distinctDuplicates,
      };
    }
    if (id === "player_sharp") {
      const progress =
        p.playerSharpTotal > 0
          ? { done: p.playerSharpCompleted, total: p.playerSharpTotal }
          : null;
      if (status === "current" && progress) {
        return {
          ...base,
          ...progress,
          kept: p.playerSharpSurvivors,
          dropped: p.playerSharpCompleted - p.playerSharpSurvivors,
        };
      }
      return status === "done"
        ? { ...base, ...progress, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
        : { ...base, ...progress, kept: null, dropped: null };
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

/** Includes `startMs` and excludes `endMs`. */
export interface TimeRange {
  startMs: number;
  endMs: number;
}

export const captureTime = (photo: PhotoRecord): number =>
  photo.exif.captureTimeMs ?? photo.lastModified;

export interface TimelineBucket extends TimeRange {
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
  let start = Infinity;
  let end = -Infinity;
  for (const photo of photos) {
    start = Math.min(start, captureTime(photo));
    end = Math.max(end, captureTime(photo));
  }
  const span = end - start;
  if (!(span > 0) || span > MAX_GAME_SPAN_MS) return null;
  // Times are whole milliseconds, so rounding up keeps each photo in the slot that counts it.
  const edge = (i: number) => start + Math.ceil((span * i) / count);
  const buckets = Array.from({ length: count }, (_, i) => ({
    startMs: edge(i),
    endMs: i === count - 1 ? end + 1 : edge(i + 1),
    captured: 0,
    sharp: 0,
    selected: 0,
  }));
  for (const photo of photos) {
    const slot = Math.floor(((captureTime(photo) - start) * count) / span);
    const bucket = buckets[Math.min(count - 1, slot)]!;
    bucket.captured += 1;
    if (measuredPlayerSharpness(photo) !== null && !isPhotoBlurry(photo)) bucket.sharp += 1;
    if (photo.selectedForGame) bucket.selected += 1;
  }
  return buckets;
}
