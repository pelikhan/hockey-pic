import type { DiscoveredAsset, PhotoRecord, SavedFile } from "../types";

export const isProcessed = (photo: PhotoRecord): boolean => photo.stageStatus !== "discovered";

/** Keep the frame score when pose pixels are unavailable, including on resumed sessions. */
export function effectiveExposureScore(photo: PhotoRecord): number | null {
  const frame = photo.layer1?.exposureScore;
  if (frame === undefined) return null;
  const player = photo.layer2?.playerExposureScore;
  if (player == null || !Number.isFinite(player)) return frame;
  // Good lighting in one region shouldn't cancel lost detail in the other.
  return 0.7 * Math.min(frame, player) + 0.3 * Math.max(frame, player);
}

/**
 * Best available 0..100 player sharpness score: prefers Layer 2's pose-masked
 * subject sharpness once pose detection has run, falling back to Layer 1's
 * initial sharpness when pose data or pixel measurements aren't available.
 */
export function effectivePlayerSharpness(photo: PhotoRecord): number | null {
  const framedSharp = photo.layer2?.playerSharpnessScore;
  if (typeof framedSharp === "number" && Number.isFinite(framedSharp)) {
    return framedSharp;
  }
  const poseSharp = photo.layer2?.subjectSharpnessScore;
  if (typeof poseSharp === "number" && Number.isFinite(poseSharp)) {
    return poseSharp;
  }
  return photo.layer1 ? photo.layer1.sharpnessScore : null;
}

/**
 * Player-to-background sharpness ratio (>1 = shallow-DOF player isolation,
 * <1 = back-focused background sharper than player), preferring Layer 2's
 * pose-localized measurement when present.
 */
export function effectiveBackgroundBlurRatio(photo: PhotoRecord): number | null {
  const focusRatio = photo.layer2?.subjectFocusRatio;
  if (typeof focusRatio === "number" && Number.isFinite(focusRatio)) {
    return focusRatio;
  }
  const poseRatio = photo.layer2?.subjectBackgroundBlurRatio;
  if (typeof poseRatio === "number" && Number.isFinite(poseRatio)) {
    return poseRatio;
  }
  return photo.layer1 ? photo.layer1.backgroundBlurRatio : null;
}

/**
 * True when the secondary Player Sharp phase (using pose geometry) found that
 * the detected player itself is blurry or back-focused on the background.
 */
export function isPlayerBlurry(
  photo: PhotoRecord,
  minSharpnessGate?: number,
): boolean {
  const l2 = photo.layer2;
  if (!l2) return false;
  if (l2.playerFocusQuality === "blurry") return true;
  if (l2.playerFocusQuality === "back_focused") {
    const backFocusThreshold = Math.max(50, (minSharpnessGate ?? 44) + 6);
    const playerSharp = l2.playerSharpnessScore ?? l2.subjectSharpnessScore;
    if (playerSharp == null || playerSharp < backFocusThreshold) {
      return true;
    }
  }
  if (photo.stageStatus === "rejected_blur" && photo.layer1?.isBlurry !== true) {
    return true;
  }
  if (minSharpnessGate !== undefined) {
    const hasPlayerMeasure =
      (typeof l2.playerSharpnessScore === "number" && Number.isFinite(l2.playerSharpnessScore)) ||
      (typeof l2.subjectSharpnessScore === "number" && Number.isFinite(l2.subjectSharpnessScore));
    if (hasPlayerMeasure) {
      const sharp = effectivePlayerSharpness(photo);
      if (sharp !== null && sharp < minSharpnessGate) {
        return true;
      }
    }
  }
  return false;
}

/**
 * True when a photo failed sharpness gating at Layer 1 OR after the secondary
 * Player Sharp phase re-measured sharpness directly on the detected player pose.
 */
export function isPhotoBlurry(
  photo: PhotoRecord,
  minSharpnessGate?: number,
): boolean {
  if (
    photo.stageStatus === "rejected_blur" ||
    photo.layer1?.isBlurry === true ||
    isPlayerBlurry(photo, minSharpnessGate)
  ) {
    return true;
  }
  if (minSharpnessGate !== undefined) {
    const sharp = effectivePlayerSharpness(photo);
    if (sharp !== null && sharp < minSharpnessGate) {
      return true;
    }
  }
  return false;
}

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
    poseInference: undefined,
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
