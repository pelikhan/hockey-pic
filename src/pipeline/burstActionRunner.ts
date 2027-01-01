import {
  composeMosaicRgb,
  planBurstWindows,
  type RgbImageBuffer,
} from "../lib/burstMosaic";
import {
  computeWindowPeakMoment,
  isWindowSafetyHazard,
  scoreAdaptiveRefinementTriggers,
  type AdaptiveRefinementTriggerScores,
  type WindowEvidence,
} from "../lib/burstInferenceStrategy";
import type { PhotoRecord } from "../types";
import type { SiglipZeroShotScores } from "../lib/inferenceStack";

const DEFAULT_MAX_DECODE_DIM = 512;
const DEFAULT_REFINEMENT_BUDGET = 0.1;

function canComposeMosaicInBrowser(): boolean {
  return (
    typeof createImageBitmap === "function" &&
    typeof OffscreenCanvas !== "undefined"
  );
}

async function decodeBlobToBoundedRgb(
  blob: Blob,
  maxDim = DEFAULT_MAX_DECODE_DIM,
): Promise<RgbImageBuffer | null> {
  if (!canComposeMosaicInBrowser()) return null;
  let bitmap: ImageBitmap | null = null;
  try {
    bitmap = await createImageBitmap(blob);
    const scale = Math.min(1, maxDim / Math.max(1, bitmap.width, bitmap.height));
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(bitmap, 0, 0, width, height);
    const rgba = ctx.getImageData(0, 0, width, height).data;
    const data = new Uint8ClampedArray(width * height * 3);
    for (let src = 0, dst = 0; src < rgba.length; src += 4, dst += 3) {
      data[dst] = rgba[src]!;
      data[dst + 1] = rgba[src + 1]!;
      data[dst + 2] = rgba[src + 2]!;
    }
    return { width, height, data };
  } catch {
    return null;
  } finally {
    bitmap?.close();
  }
}

async function encodeRgbToJpegBlob(rgb: RgbImageBuffer): Promise<Blob | null> {
  if (typeof OffscreenCanvas === "undefined") return null;
  try {
    const canvas = new OffscreenCanvas(rgb.width, rgb.height);
    const ctx = canvas.getContext("2d");
    if (!ctx) return null;
    const imageData = ctx.createImageData(rgb.width, rgb.height);
    const out = imageData.data;
    for (let src = 0, dst = 0; src < rgb.data.length; src += 3, dst += 4) {
      out[dst] = rgb.data[src]!;
      out[dst + 1] = rgb.data[src + 1]!;
      out[dst + 2] = rgb.data[src + 2]!;
      out[dst + 3] = 255;
    }
    ctx.putImageData(imageData, 0, 0);
    return await canvas.convertToBlob({ type: "image/jpeg", quality: 0.88 });
  } catch {
    return null;
  }
}

export interface BurstActionRunnerOptions {
  photos: readonly PhotoRecord[];
  loadPreview: (photo: PhotoRecord) => Promise<Blob | null>;
  runSiglipBlob: (
    requestPhotoId: string,
    blob: Blob,
    signal: AbortSignal,
  ) => Promise<SiglipZeroShotScores>;
  onPhotoResult: (
    photo: PhotoRecord,
    scores: SiglipZeroShotScores | null,
    burstScreened: boolean,
  ) => Promise<void> | void;
  onInferenceError?: (error: unknown) => void;
  refinementBudgetFraction?: number;
  signal: AbortSignal;
  waitIfPaused?: () => Promise<void>;
  /** Optional codec overrides for testing outside a browser canvas environment. */
  decodeRgb?: (blob: Blob) => Promise<RgbImageBuffer | null>;
  encodeJpeg?: (rgb: RgbImageBuffer) => Promise<Blob | null>;
}

/**
 * Executes burst-aware Action scoring (SigLIP-2) BEFORE Distinct deduplication.
 *
 * For multi-frame bursts in browser environments, uses `mosaic-adaptive-10`
 * (2x2 subject-normalized mosaic screening + selective individual refinement)
 * while preserving the window-level evidence invariant (unrefined frames are
 * marked `burstActionScreened` and never receive a global mosaic score directly).
 * Falls back cleanly to individual scoring for single-frame bursts or when
 * browser canvas APIs cannot decode the preview blobs.
 */
export async function runBurstAwareActionPass(
  options: BurstActionRunnerOptions,
): Promise<{
  processedCount: number;
  mosaicExecutions: number;
  individualExecutions: number;
}> {
  const {
    photos,
    loadPreview,
    runSiglipBlob,
    onPhotoResult,
    onInferenceError,
    signal,
    waitIfPaused,
    decodeRgb = decodeBlobToBoundedRgb,
    encodeJpeg = encodeRgbToJpegBlob,
  } = options;
  const budgetFraction = Math.max(
    0,
    Math.min(1, options.refinementBudgetFraction ?? DEFAULT_REFINEMENT_BUDGET),
  );

  const safeRunSiglip = async (
    requestPhotoId: string,
    blob: Blob,
  ): Promise<SiglipZeroShotScores | null> => {
    try {
      return await runSiglipBlob(requestPhotoId, blob, signal);
    } catch (error) {
      if (signal.aborted || (error instanceof Error && error.name === "AbortError")) {
        throw error;
      }
      onInferenceError?.(error);
      return null;
    }
  };

  // Group eligible photos by burstId while preserving chronological order.
  const burstOrder: string[] = [];
  const burstsById = new Map<string, PhotoRecord[]>();
  for (const photo of photos) {
    const key = photo.burstId || photo.id;
    let list = burstsById.get(key);
    if (!list) {
      list = [];
      burstsById.set(key, list);
      burstOrder.push(key);
    }
    list.push(photo);
  }

  let processedCount = 0;
  let mosaicExecutions = 0;
  let individualExecutions = 0;
  const browserMosaicCapable =
    Boolean(options.decodeRgb && options.encodeJpeg) || canComposeMosaicInBrowser();

  const runIndividualForBurst = async (
    burstPhotos: readonly PhotoRecord[],
    preloadedBlobs?: ReadonlyMap<string, Blob>,
  ): Promise<void> => {
    for (const photo of burstPhotos) {
      if (signal.aborted) return;
      if (waitIfPaused) await waitIfPaused();
      const blob = preloadedBlobs?.get(photo.id) ?? (await loadPreview(photo));
      if (signal.aborted) return;
      if (!blob) continue;
      const scores = await safeRunSiglip(photo.id, blob);
      if (signal.aborted) return;
      if (scores) individualExecutions += 1;
      processedCount += 1;
      await onPhotoResult(photo, scores, false);
    }
  };

  for (const burstId of burstOrder) {
    if (signal.aborted) break;
    const burstPhotos = burstsById.get(burstId)!;
    if (!browserMosaicCapable || burstPhotos.length < 2) {
      await runIndividualForBurst(burstPhotos);
      continue;
    }

    // Load and decode this single burst's previews (bounded to one burst at a time).
    const blobsById = new Map<string, Blob>();
    const rgbById = new Map<string, RgbImageBuffer>();
    let decodeFailed = false;
    for (const photo of burstPhotos) {
      if (signal.aborted) return { processedCount, mosaicExecutions, individualExecutions };
      const blob = await loadPreview(photo);
      if (!blob) continue;
      blobsById.set(photo.id, blob);
      const rgb = await decodeRgb(blob);
      if (!rgb) {
        decodeFailed = true;
        break;
      }
      rgbById.set(photo.id, rgb);
    }

    const decodablePhotos = burstPhotos.filter((p) => rgbById.has(p.id));
    if (decodeFailed || decodablePhotos.length < 2) {
      await runIndividualForBurst(burstPhotos, blobsById);
      continue;
    }

    // 1. Screen chronological 2x2 subject-normalized mosaic windows.
    const windows = planBurstWindows(decodablePhotos, {
      burstId,
      gridCols: 2,
      gridRows: 2,
      stride: 4,
      useSubjectCrops: true,
    });
    const windowEvidenceById = new Map<string, WindowEvidence>();
    const singleWindowIndividualScores = new Map<string, SiglipZeroShotScores>();

    const makeWindowEvidence = (
      win: (typeof windows)[number],
      scores: SiglipZeroShotScores,
    ): WindowEvidence => ({
      windowId: win.windowId,
      burstId: win.burstId,
      frameIds: win.frameIds,
      gridCols: win.gridCols,
      gridRows: win.gridRows,
      filledSlots: win.filledSlots,
      totalSlots: win.totalSlots,
      incompleteGrid: win.incompleteGrid,
      scores,
      peakMomentScore: computeWindowPeakMoment(scores),
      hasSafetyHazard: isWindowSafetyHazard(scores),
    });

    for (const win of windows) {
      if (signal.aborted) return { processedCount, mosaicExecutions, individualExecutions };
      if (waitIfPaused) await waitIfPaused();

      if (win.frameIds.length === 1) {
        const onlyPhoto = decodablePhotos.find((p) => p.id === win.frameIds[0]!);
        const onlyBlob = onlyPhoto ? blobsById.get(onlyPhoto.id) : null;
        if (onlyPhoto && onlyBlob) {
          const scores = await safeRunSiglip(onlyPhoto.id, onlyBlob);
          if (scores) {
            individualExecutions += 1;
            singleWindowIndividualScores.set(onlyPhoto.id, scores);
            windowEvidenceById.set(win.windowId, makeWindowEvidence(win, scores));
          }
        }
        continue;
      }

      const composed = composeMosaicRgb(win, rgbById, { canvasPx: 512 });
      const mosaicBlob = await encodeJpeg(composed.image);
      if (!mosaicBlob) {
        await runIndividualForBurst(burstPhotos, blobsById);
        decodablePhotos.length = 0;
        break;
      }
      const winScores = await safeRunSiglip(win.windowId, mosaicBlob);
      if (winScores) {
        mosaicExecutions += 1;
        windowEvidenceById.set(win.windowId, makeWindowEvidence(win, winScores));
      }
    }

    if (decodablePhotos.length === 0) continue;

    // 2. Score adaptive refinement triggers and refine the top budget + mandatory frames.
    const triggers: AdaptiveRefinementTriggerScores[] = [];
    for (const win of windows) {
      const ev = windowEvidenceById.get(win.windowId);
      if (!ev) continue;
      triggers.push(...scoreAdaptiveRefinementTriggers(decodablePhotos, win, ev));
    }
    const budgetCount = Math.max(1, Math.ceil(decodablePhotos.length * budgetFraction));
    const refineIds = new Set<string>();
    const sortedTriggers = [...triggers].sort(
      (a, b) => b.priorityScore - a.priorityScore || a.photoId.localeCompare(b.photoId),
    );
    for (const trig of sortedTriggers) {
      if (trig.safetyOrOperatorProtected) {
        refineIds.add(trig.photoId);
      } else if (refineIds.size < budgetCount) {
        refineIds.add(trig.photoId);
      }
    }

    for (const photo of decodablePhotos) {
      if (signal.aborted) return { processedCount, mosaicExecutions, individualExecutions };
      const existingSingle = singleWindowIndividualScores.get(photo.id);
      if (existingSingle) {
        processedCount += 1;
        await onPhotoResult(photo, existingSingle, false);
        continue;
      }
      if (refineIds.has(photo.id)) {
        if (waitIfPaused) await waitIfPaused();
        const blob = blobsById.get(photo.id);
        if (!blob) continue;
        const scores = await safeRunSiglip(photo.id, blob);
        if (scores) individualExecutions += 1;
        processedCount += 1;
        await onPhotoResult(photo, scores, false);
      } else {
        // Window-screened only: never assign global mosaic scores directly to individual frames.
        processedCount += 1;
        await onPhotoResult(photo, null, true);
      }
    }
  }

  return { processedCount, mosaicExecutions, individualExecutions };
}
