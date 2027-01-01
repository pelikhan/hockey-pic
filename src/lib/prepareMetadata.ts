import type { CaptureTime, PhotoRecord } from "../types";
import { inspectPhotoContainer } from "./canonContainer";
import {
  addXmpCaptureEvidence,
  hasOtherAppEdits,
  hasPreservedCaptureProperties,
  readPreservedCaptureTime,
  readXmpDates,
  type XmpDateProperties,
} from "./xmpCaptureTime";

/** Returns null rather than replacing another application's metadata. */
export async function prepareMetadataPacket(
  photo: PhotoRecord,
  file: Blob,
  packet: string,
  existingPackets: readonly string[],
): Promise<{ packet: string; captureTime?: CaptureTime } | null> {
  if (existingPackets.some(hasOtherAppEdits)) return null;
  const dates: XmpDateProperties = {};
  let preserved: CaptureTime | null = null;
  for (const existing of existingPackets) {
    for (const [key, value] of Object.entries(readXmpDates(existing, true))) {
      const name = key as keyof XmpDateProperties;
      if (dates[name] !== undefined && dates[name] !== value) {
        throw new Error(`Conflicting XMP ${name} values`);
      }
      dates[name] = value;
    }
    const candidate = readPreservedCaptureTime(existing, true);
    if (!candidate && hasPreservedCaptureProperties(existing)) {
      throw new Error("Invalid preserved capture time in XMP.");
    }
    if (preserved && candidate && JSON.stringify(preserved) !== JSON.stringify(candidate)) {
      throw new Error("Conflicting preserved capture timestamps");
    }
    preserved ??= candidate;
  }
  const inspection = await inspectPhotoContainer(file, photo.fileName);
  const existingCapture = inspection.exif.captureTime;
  const reliableCapture = existingCapture && existingCapture.source !== "exif_datetime";
  const fileModified = file instanceof File ? file.lastModified : photo.lastModified;
  const originalModified = photo.cameraLastModified ?? fileModified;
  const timeToPreserve = preserved ?? (reliableCapture ? null : existingCapture ?? {
    timestampMs: originalModified,
    source: "filesystem" as const,
    precisionMs: null,
    confidence: "low" as const,
  });
  const captureTime: CaptureTime | undefined = timeToPreserve ? {
    timestampMs: timeToPreserve.timestampMs,
    source: "preserved_original",
    preservedSource: timeToPreserve.preservedSource ?? timeToPreserve.source,
    precisionMs: timeToPreserve.precisionMs,
    confidence: "low",
    originalFileModifiedTimeMs: timeToPreserve.originalFileModifiedTimeMs ?? originalModified,
  } : existingCapture;
  return {
    packet: addXmpCaptureEvidence(packet, dates, timeToPreserve, originalModified),
    ...(captureTime ? { captureTime } : {}),
  };
}
