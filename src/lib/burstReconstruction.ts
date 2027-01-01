import {
  compatibleCameraTimes,
  elapsedCaptureTime,
  hasPreciseCaptureTime,
  orderCapturePhotos,
  resolveCaptureTime,
  type CaptureTimePhoto,
} from "./captureTime";
import { hammingDistanceHex } from "./imageMetrics";

export interface BurstPhoto extends CaptureTimePhoto {
  id: string;
  relativePath: string;
  layer1?: { dHashHex?: string } | null;
}

export interface BurstConfig {
  mode?: "timestamp" | "adaptive";
  burstGapMs?: number;
  maxHashDistance?: number;
  cadenceMultiplier?: number;
  minimumBurstGapMs?: number;
  maximumBurstGapMs?: number;
  useVisualAmbiguity?: boolean;
}

export interface BurstBoundary {
  sameBurst: boolean;
  reason: string;
  uncertain: boolean;
}

function median(values: readonly number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

export function estimateCaptureCadence(photos: readonly BurstPhoto[]): number | null {
  const sorted = orderCapturePhotos(photos);
  const gaps: number[] = [];
  for (let i = 1; i < sorted.length; i++) {
    const a = sorted[i - 1]!, b = sorted[i]!;
    if (!hasPreciseCaptureTime(a) || !hasPreciseCaptureTime(b)) continue;
    const gap = elapsedCaptureTime(a, b);
    if (gap !== null && gap >= 40 && gap <= 400) gaps.push(gap);
  }
  if (gaps.length < 3) return null;
  const center = median(gaps)!;
  const filtered = gaps.filter((gap) => gap <= center * 2);
  return filtered.length >= 3 ? median(filtered) : null;
}

function adjacentFileNumbers(a: BurstPhoto, b: BurstPhoto): boolean {
  const parse = (photo: BurstPhoto) => /^(.*?)(\d+)(?:\.[^.]+)?$/i.exec(photo.fileName ?? photo.relativePath.split("/").pop() ?? "");
  const left = parse(a), right = parse(b);
  if (!left || !right || left[1]!.toLowerCase() !== right[1]!.toLowerCase() ||
      left[2]!.length !== right[2]!.length) return false;
  const first = Number(left[2]), second = Number(right[2]);
  const rollover = 10 ** left[2]!.length;
  const difference = (second - first + rollover) % rollover;
  return difference > 0 && difference <= 2;
}

export function describeBurstBoundary(
  previous: BurstPhoto,
  current: BurstPhoto,
  config: BurstConfig = {},
  cadenceMs: number | null = null,
): BurstBoundary {
  const mode = config.mode ?? "timestamp";
  const gap = elapsedCaptureTime(previous, current);
  if (!compatibleCameraTimes(previous, current)) return { sameBurst: false, reason: "incompatible_camera", uncertain: true };
  if (gap === null || gap < 0) return { sameBurst: false, reason: "missing_time", uncertain: true };
  const threshold = mode === "adaptive" && cadenceMs !== null
    ? Math.max(config.minimumBurstGapMs ?? 150, Math.min(config.maximumBurstGapMs ?? 600, cadenceMs * (config.cadenceMultiplier ?? 2.5)))
    : config.burstGapMs ?? 800;
  const precise = hasPreciseCaptureTime(previous) && hasPreciseCaptureTime(current);
  if (precise) {
    return { sameBurst: gap <= threshold, reason: gap <= threshold ? "continuous_time" : "time_gap", uncertain: false };
  }

  const a = resolveCaptureTime(previous), b = resolveCaptureTime(current);
  const bothCamera = [a, b].every((time) => time.source === "exif_original" || time.source === "exif_digitized" || time.source === "xmp_original");
  if (bothCamera && gap <= 1000 && adjacentFileNumbers(previous, current)) {
    return { sameBurst: true, reason: "coarse_camera_time", uncertain: true };
  }
  if (gap === 0 && (a.source === "filesystem" || b.source === "filesystem" ||
      a.source === "preserved_original" || b.source === "preserved_original")) {
    return { sameBurst: false, reason: "ambiguous_file_time", uncertain: true };
  }
  if (gap > threshold) return { sameBurst: false, reason: "time_gap", uncertain: !precise };
  const left = previous.layer1?.dHashHex, right = current.layer1?.dHashHex;
  if (config.useVisualAmbiguity !== false &&
      left?.length === 16 && right?.length === 16 &&
      hammingDistanceHex(left, right) > (config.maxHashDistance ?? 18)) {
    return { sameBurst: false, reason: "visual_change", uncertain: true };
  }
  return { sameBurst: true, reason: "ambiguous_time", uncertain: true };
}

export function reconstructBursts<T extends BurstPhoto>(
  photos: readonly T[],
  config: BurstConfig = {},
): T[][] {
  const sorted = orderCapturePhotos(photos);
  const cadence = config.mode === "adaptive" ? estimateCaptureCadence(sorted) : null;
  const groups: T[][] = [];
  for (const photo of sorted) {
    const current = groups[groups.length - 1];
    const localCadence = config.mode === "adaptive" && current
      ? estimateCaptureCadence(current.slice(-12)) ?? cadence : cadence;
    if (current && describeBurstBoundary(current[current.length - 1]!, photo, config, localCadence).sameBurst) {
      current.push(photo);
    } else {
      groups.push([photo]);
    }
  }
  return groups;
}

export interface CaptureBurst {
  id: string;
  photoIds: string[];
  startTimeMs: number | null;
  endTimeMs: number | null;
  durationMs: number | null;
  frameCount: number;
  medianIntervalMs: number | null;
  estimatedFps: number | null;
  timingConfidence: "high" | "uncertain";
  boundaryReason: string;
  uncertainBoundary: boolean;
}

export function describeCaptureBursts<T extends BurstPhoto>(
  photos: readonly T[], config: BurstConfig = {},
): CaptureBurst[] {
  const groups = reconstructBursts(photos, config);
  const cadence = config.mode === "adaptive" ? estimateCaptureCadence(photos) : null;
  return groups.map((group, index) => {
    const first = group[0]!, last = group[group.length - 1]!;
    const startTimeMs = resolveCaptureTime(first).timestampMs;
    const endTimeMs = resolveCaptureTime(last).timestampMs;
    const intervals: number[] = [];
    let uncertain = false;
    for (let i = 1; i < group.length; i++) {
      const gap = elapsedCaptureTime(group[i - 1]!, group[i]!);
      if (gap !== null && gap > 0) intervals.push(gap);
      const local = config.mode === "adaptive" ? estimateCaptureCadence(group.slice(Math.max(0, i - 12), i)) ?? cadence : cadence;
      uncertain ||= describeBurstBoundary(group[i - 1]!, group[i]!, config, local).uncertain;
    }
    const previous = groups[index - 1];
    const previousCadence = config.mode === "adaptive" && previous
      ? estimateCaptureCadence(previous.slice(-12)) ?? cadence : cadence;
    const boundary = previous
      ? describeBurstBoundary(previous[previous.length - 1]!, first, config, previousCadence)
      : { sameBurst: false, reason: "start", uncertain: false };
    const medianIntervalMs = median(intervals);
    return {
      id: `burst_${String(index + 1).padStart(4, "0")}`,
      photoIds: group.map((photo) => photo.id),
      startTimeMs, endTimeMs,
      durationMs: startTimeMs !== null && endTimeMs !== null ? endTimeMs - startTimeMs : null,
      frameCount: group.length,
      medianIntervalMs,
      estimatedFps: medianIntervalMs ? 1000 / medianIntervalMs : null,
      timingConfidence: uncertain || !group.every(hasPreciseCaptureTime) ? "uncertain" : "high",
      boundaryReason: boundary.reason,
      uncertainBoundary: boundary.uncertain,
    };
  });
}
