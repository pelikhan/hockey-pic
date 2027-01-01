import type { DiscoveredAsset } from "../types";
import { rawFileIdentity } from "./photoAnalysis";
import type { PhotoWorkspace } from "./workspace";

export const LOW_SPACE_BYTES = 10_000_000_000;
export const DRIVE_CHECK_MS = 15_000;

export function photoUsage(assets: Iterable<DiscoveredAsset>) {
  let bytes = 0;
  let files = 0;
  let photos = 0;
  let incomplete = false;
  for (const asset of assets) {
    photos++;
    if ((!asset.primaryFile && !asset.primaryHandle) || asset.primaryReadFailed) incomplete = true;
    else {
      files++;
      bytes += asset.fileSize;
    }
    if (asset.rawFileName && asset.rawFileName !== asset.fileName) {
      const raw = rawFileIdentity(asset);
      if (!raw) incomplete = true;
      else {
        files++;
        bytes += raw.fileSize;
      }
    }
  }
  return { photos, files, bytes, incomplete };
}

export function formatSpace(bytes: number): string {
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let unit = 0;
  while (bytes >= 1000 && unit < units.length - 1) {
    bytes /= 1000;
    unit++;
  }
  // Do not round 9.999 GB up to the warning threshold.
  const value = Math.floor(bytes * 100) / 100;
  return `${value.toLocaleString("en-US")} ${units[unit]}`;
}

/** The browser storage quota is unrelated to the volume containing the picked folder. */
export async function readDriveSpace({ id, data }: PhotoWorkspace): Promise<number | null> {
  let file: File;
  try {
    file = await (await data.getFileHandle("drive-space.json")).getFile();
  } catch (error) {
    if (error instanceof DOMException && error.name === "NotFoundError") return null;
    throw error;
  }
  if (file.size > 1024) throw new Error("Invalid drive space reading.");
  const reading = JSON.parse(await file.text());
  if (reading?.workspaceId !== id || !Number.isSafeInteger(reading.checkedAt) ||
      !Number.isSafeInteger(reading.freeBytes) || reading.freeBytes < 0) {
    throw new Error("Invalid drive space reading.");
  }
  const age = Date.now() - reading.checkedAt;
  return age >= 0 && age < 3 * DRIVE_CHECK_MS ? reading.freeBytes : null;
}
