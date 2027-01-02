import type { DiscoveredAsset, PhotoRecord, SavedFile } from "../types";

export const isProcessed = (photo: PhotoRecord): boolean => photo.stageStatus !== "discovered";
export const hasPreview = (photo: PhotoRecord): boolean => !!photo.layer1 && photo.stageStatus !== "error";

export function captureFields(
  result: Pick<PhotoRecord, "fingerprint" | "exif" | "layer1" | "learningId" | "identityError">,
  collectIdentity = false,
) {
  return {
    fingerprint: result.fingerprint,
    exif: result.exif,
    layer1: result.layer1,
    stageStatus: "layer1_passed" as const,
    ...(collectIdentity && { learningId: result.learningId, identityError: result.identityError }),
  };
}

export function hasOperatorEdits(photo: PhotoRecord): boolean {
  return (
    photo.operatorDecision !== "auto" ||
    photo.humanReview !== undefined ||
    photo.reviewReconsider === true ||
    photo.reviewNote !== undefined ||
    Boolean(photo.operatorBlurry) ||
    Boolean(photo.operatorWrongTeam) ||
    photo.starRating !== 0 ||
    photo.manualJerseyNumber !== null ||
    photo.manualPlayerName !== null ||
    Boolean(photo.disableAutoCrop) ||
    (photo.cropAdjustment !== undefined && photo.cropAdjustment !== 0) ||
    photo.cropModeOverride !== undefined ||
    Boolean(photo.disableGroupAutoCrop) ||
    photo.panoramicOverride !== undefined ||
    photo.scoreboardOverride !== undefined ||
    photo.manualGroupCategory !== undefined ||
    (photo.manualExcludedSubjectIds !== undefined && photo.manualExcludedSubjectIds.length > 0) ||
    photo.manualPrimarySubjectId !== undefined ||
    Boolean(photo.exceptionalGroup)
  );
}

export const hasResettableData = (photo: PhotoRecord): boolean =>
  isProcessed(photo) || hasOperatorEdits(photo);

/** Keep the frame score when pose pixels are unavailable, including on resumed sessions. */
export function effectiveExposureScore(photo: PhotoRecord): number | null {
  const frame = photo.layer1?.exposureScore;
  if (frame === undefined) return null;
  const player = photo.layer2?.playerExposureScore;
  if (player == null || !Number.isFinite(player)) return frame;
  // Good lighting in one region shouldn't cancel lost detail in the other.
  return 0.7 * Math.min(frame, player) + 0.3 * Math.max(frame, player);
}

/** Layer 2 focus, preferring the framed player over the pose mask. */
export function measuredPlayerSharpness(photo: PhotoRecord): number | null {
  const framedSharp = photo.layer2?.playerSharpnessScore;
  if (typeof framedSharp === "number" && Number.isFinite(framedSharp)) {
    return framedSharp;
  }
  const poseSharp = photo.layer2?.subjectSharpnessScore;
  if (typeof poseSharp === "number" && Number.isFinite(poseSharp)) {
    return poseSharp;
  }
  return null;
}

/**
 * True when the secondary Player Sharp phase (using pose geometry) found that
 * the detected player itself is blurry or back-focused on the background.
 */
export function isPhotoBlurry(
  photo: PhotoRecord,
  minSharpnessGate?: number,
): boolean {
  const sharp = measuredPlayerSharpness(photo);
  // When running again with a different gate, recheck the cached measurement.
  if (photo.stageStatus === "rejected_blur" && (minSharpnessGate === undefined || sharp === null)) return true;
  const l2 = photo.layer2;
  if (!l2) return false;
  if (l2.playerFocusQuality === "blurry") return true;
  if (l2.playerFocusQuality === "back_focused") {
    const backFocusThreshold = Math.max(50, (minSharpnessGate ?? 44) + 6);
    if (sharp === null || sharp < backFocusThreshold) {
      return true;
    }
  }
  return minSharpnessGate !== undefined && sharp !== null && sharp < minSharpnessGate;
}

/** Clears all filter results and operator data so the photo starts fresh. */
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
    autoCrop: null,
    panoramicAction: null,
    panoramicOverride: undefined,
    scoreboardAnchor: null,
    scoreboardBacktrack: null,
    scoreboardOverride: undefined,
    matchedPlayers: [],
    burstIdentity: undefined,
    poseInference: undefined,
    personalization: undefined,
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    humanReview: undefined,
    reviewNote: undefined,
    reviewReconsider: undefined,
    burstChoice: undefined,
    operatorBlurry: undefined,
    operatorWrongTeam: undefined,
    disableAutoCrop: undefined,
    cropAdjustment: undefined,
    cropModeOverride: undefined,
    disableGroupAutoCrop: undefined,
    manualGroupCategory: undefined,
    manualExcludedSubjectIds: undefined,
    manualPrimarySubjectId: undefined,
    exceptionalGroup: undefined,
    starRating: 0,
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

export function rawFileIdentity(asset: DiscoveredAsset): FileIdentity | undefined {
  const fileSize = asset.rawFileSize ?? asset.rawFile?.size;
  const lastModified = asset.rawLastModified ?? asset.rawFile?.lastModified;
  if (fileSize !== undefined && lastModified !== undefined) return { fileSize, lastModified };
  if (asset.rawFileName === asset.fileName && !asset.primaryReadFailed) return asset;
}

export function savedFileFields(
  photo: PhotoRecord,
  file: Pick<SavedFile, "fileSize" | "lastModified" | "captureTime">,
  cameraLastModified = photo.cameraLastModified ?? photo.lastModified,
) {
  return {
    cameraLastModified,
    fileSize: file.fileSize,
    lastModified: file.lastModified,
    exif: {
      ...photo.exif,
      captureTimeMs: file.captureTime?.timestampMs ?? photo.exif.captureTimeMs,
      ...(file.captureTime ? { captureTime: file.captureTime } : {}),
    },
  };
}

/** Keeps a photo linked to its file, whose size and time changed when metadata was saved. */
export function withSavedFile(photo: PhotoRecord, file: SavedFile): PhotoRecord {
  return { ...photo, ...savedFileFields(photo, file) };
}

/** Finds the original file of each photo. Another card can reuse the same file names. */
export function matchPhotoFiles(
  photos: readonly PhotoRecord[],
  assets: ReadonlyMap<string, DiscoveredAsset>,
): Map<string, DiscoveredAsset> {
  const files = new Map<string, DiscoveredAsset>();
  for (const photo of photos) {
    const asset = assets.get(photo.id);
    if (asset?.cachedIdentityMismatch) continue;
    if (asset && isSameFile(asset, photo)) files.set(photo.id, asset);
  }
  return files;
}

/**
 * The ranked list refreshes in batches. This adds results that a photo already
 * had when the operator opened it from the latest results.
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
