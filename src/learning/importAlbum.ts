import { inspectPhotoContainer } from "../lib/canonContainer";
import { decodeAndMeasureBlob } from "../lib/imageMetrics";
import { shouldSkipEntryName } from "../lib/sdScanner";
import type { HistoricalObservation, PhotoFeatures } from "./contracts";
import { photoIdentity } from "./identity";

interface ImportOptions {
  source: HistoricalObservation["source"];
  gameId?: string;
  originalPhotoId?: string;
  known: Set<string>;
  signal: AbortSignal;
  extract: (preview: Blob, edited: boolean) => Promise<PhotoFeatures>;
  save: (observation: HistoricalObservation, features: PhotoFeatures, thumbnail: Blob) => Promise<void>;
  progress: (done: number, total: number, duplicates: number) => void;
}

interface AlbumEntry {
  folder: string;
  handle: FileSystemFileHandle;
}

/** Unlike the SD scanner, never collapse potential exports by matching stems. */
async function collect(
  dir: FileSystemDirectoryHandle,
  folder: string,
  signal: AbortSignal,
  entries: AlbumEntry[],
) {
  signal.throwIfAborted();
  const children = typeof dir.values === "function" ? dir.values() : dir.entries();
  for await (const entry of children) {
    signal.throwIfAborted();
    const handle = Array.isArray(entry) ? entry[1] : entry;
    if (shouldSkipEntryName(handle.name)) continue;
    if (handle.kind === "directory") {
      await collect(handle, `${folder}/${handle.name}`, signal, entries);
    } else if (/\.(jpe?g|cr[23]|png|webp|heic|heif)$/i.test(handle.name)) {
      entries.push({ folder, handle });
    }
  }
}

export async function importAlbum(dir: FileSystemDirectoryHandle, options: ImportOptions): Promise<void> {
  const { source, originalPhotoId, known, signal, extract, save, progress } = options;
  const entries: AlbumEntry[] = [];
  await collect(dir, dir.name, signal, entries);
  signal.throwIfAborted();
  const derivative = source === "edited_export" || source === "published_export";
  if (originalPhotoId !== undefined) {
    if (!derivative || entries.length !== 1) {
      throw new Error("An original photo ID can only be linked to a single exported photo.");
    }
    if (!/^photo-v1-(jpeg|cr2|cr3|file)-[0-9a-f]{64}$/.test(originalPhotoId)) {
      throw new Error("Invalid original photo ID.");
    }
  }
  // Deterministic first occurrence for a copied photo that appears in multiple folders.
  entries.sort((a, b) => a.folder.localeCompare(b.folder) || a.handle.name.localeCompare(b.handle.name));
  let duplicates = 0;
  progress(0, entries.length, duplicates);
  for (const [index, { folder, handle }] of entries.entries()) {
    signal.throwIfAborted();
    const file = await handle.getFile();
    const photoId = await photoIdentity(file, handle.name);
    signal.throwIfAborted();
    if (originalPhotoId === photoId) throw new Error("A derivative cannot be its own original.");
    if (known.has(photoId)) {
      duplicates++;
    } else {
      const inspection = await inspectPhotoContainer(file, handle.name);
      const { analysisBlob, thumbnailBlob } = await decodeAndMeasureBlob(
        inspection.previewBlob, inspection.exif, !inspection.previewHasOwnOrientation,
      );
      signal.throwIfAborted();
      const features = await extract(analysisBlob, derivative);
      signal.throwIfAborted();
      const observation: HistoricalObservation = {
        photoId,
        gameId: options.gameId?.trim() || folder,
        source,
        label: "positive",
        importedAt: new Date().toISOString(),
        featureVersion: features.featureVersion,
        ...(originalPhotoId && { originalPhotoId }),
      };
      await save(observation, {
        ...features,
        photoId,
        provenance: { ...features.provenance, editedDerivative: derivative },
      }, thumbnailBlob);
      known.add(photoId);
    }
    progress(index + 1, entries.length, duplicates);
  }
}
