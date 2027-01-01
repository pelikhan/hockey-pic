import type { ComputeWorkerRequest, ComputeWorkerResponse } from "../types";
import { assignBursts, scanDirectoryHandle } from "../lib/sdScanner";
import { scoreAndRankAllPhotos } from "../lib/portfolioRanker";
import { runPoseLearningAndInference } from "../lib/poseIdentity";
import { saveMetadataToOriginals } from "../lib/metadataSave";
import { createEnhancedPreview, enhancePick } from "../lib/enhancePicks";
import { isSameFile } from "../lib/photoAnalysis";
import { photoIdentity } from "../learning/identity";

const activeSaves = new Map<string, AbortController>();

/**
 * Dedicated background compute worker keeping directory scanning (14k+ SD card files),
 * burst clustering, portfolio ranking/re-ranking, preview enhancement, and saving JPEG
 * metadata completely off the UI main thread so sliders, scrolling, and keyboard culling
 * stay 60fps snappy.
 */
export async function handleComputeWorkerRequest(
  request: ComputeWorkerRequest,
  emit: (response: ComputeWorkerResponse, transfer?: Transferable[]) => void,
): Promise<void> {
  try {
    switch (request.type) {
      case "scan_directory": {
        let lastEmittedCount = 0;
        let lastEmitAt = 0;
        const assets = await scanDirectoryHandle(request.dirHandle, (count) => {
          const now = Date.now();
          if (count - lastEmittedCount >= 64 || now - lastEmitAt >= 60) {
            lastEmittedCount = count;
            lastEmitAt = now;
            emit({
              type: "scan_progress",
              requestId: request.requestId,
              count,
            });
          }
        });
        if (request.verifyCached?.size) {
          for (const asset of assets) {
            const previous = request.verifyCached.get(asset.id);
            if (!previous?.learningId || !isSameFile(previous, asset)) continue;
            const file = asset.primaryFile ?? await asset.primaryHandle?.getFile();
            if (!file || await photoIdentity(file, asset.fileName) !== previous.learningId) {
              asset.cachedIdentityMismatch = true;
            }
          }
        }
        emit({
          type: "scan_directory_result",
          requestId: request.requestId,
          ok: true,
          assets,
        });
        return;
      }

      case "assign_bursts": {
        const photos = assignBursts(
          request.photos,
          request.burstGapMs,
          request.burstHashSplitDistance,
          request.maxSurvivorsPerSubBurst,
          request.burstSelectionPolicy,
          request.minSharpnessGate !== undefined
            ? { minSharpnessGate: request.minSharpnessGate }
            : undefined,
          {
            mode: request.burstDetectionMode,
            cadenceMultiplier: request.cadenceMultiplier,
            minimumBurstGapMs: request.minimumBurstGapMs,
            maximumBurstGapMs: request.maximumBurstGapMs,
          },
        );
        emit({
          type: "assign_bursts_result",
          requestId: request.requestId,
          ok: true,
          photos,
        });
        return;
      }

      case "score_and_rank": {
        const ranked = scoreAndRankAllPhotos(
          request.photos,
          request.weights,
          request.roster,
          request.portfolioConfig,
          request.targetTeamName,
        );
        emit({
          type: "score_and_rank_result",
          requestId: request.requestId,
          ok: true,
          ranked,
        });
        return;
      }

      case "learn_and_infer_poses": {
        const result = runPoseLearningAndInference(
          request.photos,
          request.targetTeamName,
          request.roster,
        );
        emit({
          type: "learn_and_infer_poses_result",
          requestId: request.requestId,
          ok: true,
          photos: result.photos,
          updatedPhotoIds: result.updatedPhotoIds,
          corpus: result.corpus,
          inferredCount: result.inferredCount,
        });
        return;
      }

      case "enhance_pick": {
        const result = await enhancePick(
          request.source,
          request.destination,
          request.organizePanoramicSubfolders !== undefined
            ? { organizePanoramicSubfolders: request.organizePanoramicSubfolders }
            : undefined,
        );
        emit({
          type: "enhance_pick_result",
          requestId: request.requestId,
          ok: true,
          cropped: result.cropped,
          panoramic: result.panoramic,
        });
        return;
      }

      case "enhance_preview": {
        const result = await createEnhancedPreview(request.blob, request);
        emit(
          {
            type: "enhance_preview_result",
            requestId: request.requestId,
            ok: true,
            bitmap: result.bitmap,
            width: result.width,
            height: result.height,
            metrics: result.metrics,
          },
          [result.bitmap],
        );
        return;
      }

      case "save_metadata": {
        const { requestId } = request;
        const controller = new AbortController();
        activeSaves.set(requestId, controller);
        try {
          const assetMap = new Map(request.assets.map((asset) => [asset.id, asset]));
          const summary = await saveMetadataToOriginals({
            photos: request.photos,
            assetMap,
            signal: controller.signal,
            onProgress: (progress, savedFile) =>
              emit({ type: "save_progress", requestId, progress, savedFile }),
          });
          emit({ type: "save_metadata_result", requestId, ok: true, summary });
        } finally {
          activeSaves.delete(requestId);
        }
        return;
      }

      case "cancel_save":
        activeSaves.get(request.requestId)?.abort();
        return;

      default: {
        const exhaustive: never = request;
        const unknownReq = exhaustive as { requestId?: string };
        emit({
          type: "compute_error",
          requestId: unknownReq.requestId ?? "unknown",
          ok: false,
          error: "Unsupported compute worker request type.",
        });
      }
    }
  } catch (err) {
    emit({
      type: "compute_error",
      requestId: request.requestId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
}

const workerGlobal = globalThis as unknown as {
  postMessage?: (message: ComputeWorkerResponse, transfer?: Transferable[]) => void;
  addEventListener?: (
    type: "message",
    listener: (event: MessageEvent<ComputeWorkerRequest>) => void,
  ) => void;
  document?: unknown;
};

if (
  typeof workerGlobal.addEventListener === "function" &&
  typeof workerGlobal.postMessage === "function" &&
  typeof workerGlobal.document === "undefined"
) {
  let queue: Promise<void> = Promise.resolve();

  workerGlobal.addEventListener(
    "message",
    (event: MessageEvent<ComputeWorkerRequest>) => {
      const request = event.data;
      if (!request || typeof request !== "object" || !("type" in request)) {
        return;
      }
      if (request.type === "cancel_save") {
        // Must not wait in the queue behind the save that it stops.
        activeSaves.get(request.requestId)?.abort();
        return;
      }
      queue = queue.then(() =>
        handleComputeWorkerRequest(request, (response, transfer) => {
          if (transfer?.length) {
            workerGlobal.postMessage?.(response, transfer);
          } else {
            workerGlobal.postMessage?.(response);
          }
        }),
      );
    },
  );
}
