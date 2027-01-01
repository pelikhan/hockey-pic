import type { CaptureTime, ExifMetadata } from "../types";

export interface CaptureTimePhoto {
  id?: string;
  relativePath?: string;
  fileName?: string;
  lastModified?: number;
  cameraLastModified?: number;
  exif?: Partial<Pick<ExifMetadata, "captureTimeMs" | "captureTime" | "cameraModel">> | null;
}

export function resolveCaptureTime(photo: CaptureTimePhoto): CaptureTime {
  if (photo.exif?.captureTime?.timestampMs != null) return photo.exif.captureTime;
  const cached = photo.exif?.captureTimeMs;
  if (cached != null && Number.isFinite(cached)) {
    return { timestampMs: cached, source: "unknown", precisionMs: null, confidence: "unknown" };
  }
  const fallback = photo.cameraLastModified ?? photo.lastModified;
  return fallback != null && Number.isFinite(fallback)
    ? { timestampMs: fallback, source: "filesystem", precisionMs: null, confidence: "low" }
    : { timestampMs: null, source: "unknown", precisionMs: null, confidence: "unknown" };
}

const collator = new Intl.Collator("en", { numeric: true, sensitivity: "base" });

export function compareCaptureOrder(a: CaptureTimePhoto, b: CaptureTimePhoto): number {
  const ta = resolveCaptureTime(a).timestampMs;
  const tb = resolveCaptureTime(b).timestampMs;
  if (ta !== null && tb !== null && ta !== tb) return ta - tb;
  if (ta === null && tb !== null) return 1;
  if (ta !== null && tb === null) return -1;
  const pathA = a.relativePath ?? a.fileName ?? "";
  const pathB = b.relativePath ?? b.fileName ?? "";
  const idA = a.id ?? "", idB = b.id ?? "";
  return collator.compare(pathA, pathB) ||
    (pathA < pathB ? -1 : pathA > pathB ? 1 : 0) ||
    (idA < idB ? -1 : idA > idB ? 1 : 0);
}

/** Resolve the common camera filename rollover within equal-time runs. */
export function orderCapturePhotos<T extends CaptureTimePhoto>(photos: readonly T[]): T[] {
  const sorted = [...photos].sort(compareCaptureOrder);
  for (let start = 0; start < sorted.length;) {
    const time = resolveCaptureTime(sorted[start]!).timestampMs;
    let end = start + 1;
    while (end < sorted.length && resolveCaptureTime(sorted[end]!).timestampMs === time) end++;
    const run = sorted.slice(start, end);
    const names = run.map((photo) => /^(.*?)(\d{4})(?:\.[^.]+)?$/i.exec(photo.fileName ?? photo.relativePath?.split("/").pop() ?? ""));
    if (time !== null && names.length > 1 && names.every((name) => name && name[1] === names[0]![1])) {
      const numbers = names.map((name) => Number(name![2]));
      const low = numbers.reduce((a, b) => Math.min(a, b), Infinity);
      const high = numbers.reduce((a, b) => Math.max(a, b), -Infinity);
      if (low < 100 && high >= 9900 && run.every((photo) => compatibleCameraTimes(run[0]!, photo))) {
        const rotated = [...run.filter((_, i) => numbers[i]! >= 9900), ...run.filter((_, i) => numbers[i]! < 9900)];
        rotated.forEach((photo, index) => { sorted[start + index] = photo; });
      }
    }
    start = end;
  }
  return sorted;
}

export function compatibleCameraTimes(a: CaptureTimePhoto, b: CaptureTimePhoto): boolean {
  const modelA = a.exif?.cameraModel;
  const modelB = b.exif?.cameraModel;
  if (modelA && modelB && modelA !== modelB) return false;
  const ta = resolveCaptureTime(a);
  const tb = resolveCaptureTime(b);
  const camera = (t: CaptureTime) =>
    t.source === "exif_original" || t.source === "exif_digitized" || t.source === "xmp_original";
  return !(camera(ta) && camera(tb) && (ta.utcOffsetMinutes === undefined) !== (tb.utcOffsetMinutes === undefined));
}

export function elapsedCaptureTime(a: CaptureTimePhoto, b: CaptureTimePhoto): number | null {
  const ta = resolveCaptureTime(a).timestampMs;
  const tb = resolveCaptureTime(b).timestampMs;
  return ta === null || tb === null || !compatibleCameraTimes(a, b) ? null : tb - ta;
}

export function hasPreciseCaptureTime(photo: CaptureTimePhoto): boolean {
  const time = resolveCaptureTime(photo);
  return time.timestampMs !== null && time.precisionMs !== null &&
    time.precisionMs <= 100 && (time.confidence === "high" || time.confidence === "medium");
}
