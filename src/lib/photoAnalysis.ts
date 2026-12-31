import type { DiscoveredAsset, PhotoRecord, SavedFile } from "../types";

export const isProcessed = (photo: PhotoRecord): boolean => photo.stageStatus !== "discovered";

/** Removes everything the filters found. The operator's decisions and assignments stay. */
export function clearAnalysis(photo: PhotoRecord): PhotoRecord {
  return {
    ...photo,
    stageStatus: "discovered",
    burstId: photo.id,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    layer1: null,
    layer2: null,
    layer3: null,
    matchedPlayers: [],
    sharpnessSubScore: 0,
    faceEyeSubScore: 0,
    movementSubScore: 0,
    framingSubScore: 0,
    editorialSubScore: 0,
    finalScore: 0,
    globalRank: 0,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  };
}

type FileIdentity = Pick<PhotoRecord, "fileSize" | "lastModified">;

/** Memory cards store file times less precisely, so the time can shift a little on reinsert. */
const FILE_TIME_TOLERANCE_MS = 2000;

export const isSameFile = (a: FileIdentity, b: FileIdentity): boolean =>
  a.fileSize === b.fileSize &&
  Math.abs(a.lastModified - b.lastModified) <= FILE_TIME_TOLERANCE_MS;

/** Keeps a photo linked to its file, whose size and time changed when metadata was saved. */
export function withSavedFile(photo: PhotoRecord, file: SavedFile): PhotoRecord {
  const cameraLastModified = photo.cameraLastModified ?? photo.lastModified;
  return {
    ...photo,
    cameraLastModified,
    fileSize: file.fileSize,
    lastModified: file.lastModified,
    exif: { ...photo.exif, captureTimeMs: photo.exif.captureTimeMs ?? cameraLastModified },
  };
}

/** File snapshots taken before the save can no longer be read. The handles still work. */
export function assetAfterSave(asset: DiscoveredAsset, file: SavedFile): DiscoveredAsset {
  return {
    ...asset,
    jpegFile: undefined,
    primaryFile: undefined,
    fileSize: file.fileSize,
    lastModified: file.lastModified,
  };
}

/** Finds the original file of each photo. Another card can reuse the same file names. */
export function matchPhotoFiles(
  photos: readonly PhotoRecord[],
  assets: ReadonlyMap<string, DiscoveredAsset>,
): Map<string, DiscoveredAsset> {
  const files = new Map<string, DiscoveredAsset>();
  for (const photo of photos) {
    const asset = assets.get(photo.id);
    if (asset && isSameFile(asset, photo)) files.set(photo.id, asset);
  }
  return files;
}

/**
 * During a run the ranked list is updated only between stages. This adds the results
 * that a photo already had when the operator opened it from the latest results.
 */
export function withLatestAnalysis(ranked: PhotoRecord, latest: PhotoRecord | undefined): PhotoRecord {
  if (!latest) return ranked;
  const usesLatestJersey = !ranked.layer3?.vlmAnalyzed && latest.layer3 !== null;
  return {
    ...ranked,
    exif: ranked.layer1 ? ranked.exif : latest.exif,
    layer1: ranked.layer1 ?? latest.layer1,
    layer2: ranked.layer2 ?? latest.layer2,
    layer3: usesLatestJersey ? latest.layer3 : ranked.layer3,
    matchedPlayers: usesLatestJersey ? latest.matchedPlayers : ranked.matchedPlayers,
  };
}
