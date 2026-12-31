import type {
  DiscoveredAsset,
  PhotoRecord,
  SavedFile,
  SaveProgress,
  SaveSummary,
} from "../types";
import {
  generateXmpPacket,
  inspectJpegHeaderFromBlob,
  updateJpegMetadataInPlace,
} from "./exporter";
import { isSameFile } from "./photoAnalysis";
import { prepareFinderTags } from "./finderTags";

const MAX_FAILURES_IN_A_ROW = 3;

const STRUCTURE_PREFIXES = new Set(["xmlns", "xml", "x", "rdf"]);
/** What cameras write themselves. Replacing these loses no edits. */
const CAMERA_PROPERTIES = new Set([
  "xmp:Rating",
  "xmp:CreatorTool",
  "xmp:CreateDate",
  "xmp:ModifyDate",
  "xmp:MetadataDate",
]);

/** Saving replaces the whole XMP packet, which would delete the edits of another app. */
export function hasOtherAppEdits(xmp: string): boolean {
  if (xmp.includes('x:xmptk="Hockey Pic Studio')) return false;
  return Array.from(xmp.matchAll(/[<\s]([\w-]+):([\w-]+)/g)).some(
    ([, prefix, name]) =>
      !STRUCTURE_PREFIXES.has(prefix!) && !CAMERA_PROPERTIES.has(`${prefix}:${name}`),
  );
}

/** The selection, plus photos saved earlier whose files still say that they are selected. */
export const photosToSave = (photos: readonly PhotoRecord[]): PhotoRecord[] =>
  photos.filter((p) => p.selectedForGame || p.cameraLastModified !== undefined);

type FileResult = "saved" | "unchanged" | "otherEdits";

async function saveFile(
  photo: PhotoRecord,
  asset: DiscoveredAsset,
  handle: FileSystemFileHandle,
): Promise<{ result: FileResult; savedFile: SavedFile | null }> {
  const file = await handle.getFile();
  // Another card can have a photo with the same path.
  if (!isSameFile({ fileSize: file.size, lastModified: file.lastModified }, asset)) {
    throw new Error("The file changed after the folder was opened. Open the folder again.");
  }
  const header = await inspectJpegHeaderFromBlob(file);
  if (!header.ok) throw new Error("The file is not a readable JPEG.");
  const decoder = new TextDecoder();
  const hasEdits = header.layout.existingXmpSegments.some(({ xmlOffset, segEnd }) =>
    hasOtherAppEdits(decoder.decode(header.headerBytes.subarray(xmlOffset, segEnd))),
  );
  if (hasEdits) return { result: "otherEdits", savedFile: null };

  const update = await updateJpegMetadataInPlace(handle, generateXmpPacket(photo, true));
  if (update.strategy === "unsupported") {
    throw new Error("The metadata does not fit in this file.");
  }
  const after = await handle.getFile();
  return {
    result: update.modified ? "saved" : "unchanged",
    savedFile: { photoId: photo.id, fileSize: after.size, lastModified: after.lastModified },
  };
}

/**
 * Writes ratings, player names and ranks into the original JPEGs. It never creates,
 * renames or copies a photo, and never changes the image data. The browser replaces each
 * file only when it is complete, so stopping cannot damage a photo.
 */
export async function saveMetadataToOriginals({
  photos,
  assetMap,
  sourceDir,
  signal,
  onProgress,
}: {
  photos: readonly PhotoRecord[];
  assetMap: ReadonlyMap<string, DiscoveredAsset>;
  sourceDir?: FileSystemDirectoryHandle;
  signal?: AbortSignal;
  onProgress?: (progress: SaveProgress, savedFile: SavedFile | null) => void;
}): Promise<SaveSummary> {
  const summary: SaveSummary = {
    saved: 0,
    unchanged: 0,
    skippedNoJpeg: 0,
    skippedOtherEdits: 0,
    failedFiles: [],
    stopped: false,
    error: null,
  };
  let failuresInARow = 0;
  const finder = sourceDir && await prepareFinderTags(sourceDir, photos, assetMap);

  for (const [index, photo] of photos.entries()) {
    if (signal?.aborted) {
      summary.stopped = true;
      break;
    }
    const asset = assetMap.get(photo.id);
    let savedFile: SavedFile | null = null;
    if (asset && !asset.jpegHandle) {
      summary.skippedNoJpeg += 1;
    } else {
      try {
        if (!asset?.jpegHandle) throw new Error("The original file was not found.");
        if (finder?.skipped.has(asset.relativePath)) {
          summary.finderError = "Skipped files whose Finder tags could not be read. Check Terminal.";
          throw new Error(summary.finderError);
        }
        const outcome = await saveFile(photo, asset, asset.jpegHandle);
        savedFile = outcome.savedFile;
        if (savedFile) finder?.record(savedFile);
        if (outcome.result === "otherEdits") summary.skippedOtherEdits += 1;
        else summary[outcome.result] += 1;
        failuresInARow = 0;
      } catch (err) {
        summary.failedFiles.push(photo.fileName);
        failuresInARow += 1;
        if (failuresInARow === MAX_FAILURES_IN_A_ROW) {
          const detail = err instanceof Error ? err.message : String(err);
          summary.error = `Several files in a row could not be written. Check that the card is inserted, unlocked, and not full. (${detail})`;
          break;
        }
      }
    }
    onProgress?.(
      { completed: index + 1, total: photos.length, currentFile: photo.fileName },
      savedFile,
    );
  }
  if (finder) {
    try {
      summary.finderTagged = await finder.finish();
    } catch (err) {
      summary.finderError = `Could not confirm Finder tags. ${err instanceof Error ? err.message : String(err)}`;
    }
  }
  return summary;
}
