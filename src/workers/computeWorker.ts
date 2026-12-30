import type {
  ComputeWorkerRequest,
  ComputeWorkerResponse,
  DiscoveredAsset,
} from "../types";
import { assignBursts, scanDirectoryHandle } from "../lib/sdScanner";
import { scoreAndRankAllPhotos } from "../lib/portfolioRanker";
import { exportPhotosToFinder } from "../lib/exporter";
import { loadAnalysisPreview } from "../lib/storage";

/**
 * Dedicated background compute worker keeping directory scanning (14k+ SD card files),
 * burst clustering, portfolio ranking/re-ranking, and Finder XMP JPEG export completely
 * off the UI main thread so sliders, scrolling, and keyboard culling stay 60fps snappy.
 */
export async function handleComputeWorkerRequest(
  request: ComputeWorkerRequest,
  emit: (response: ComputeWorkerResponse) => void,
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

      case "export_finder": {
        const assetMap = new Map<string, DiscoveredAsset>();
        for (const asset of request.assets) {
          assetMap.set(asset.id, asset);
        }
        const summary = await exportPhotosToFinder({
          targetDirHandle: request.targetDirHandle,
          sourceDirHandle: request.sourceDirHandle ?? null,
          photos: request.photos,
          assetMap,
          getFallbackPreviewBlob: (photoId) =>
            loadAnalysisPreview(photoId).catch(() => null),
          options: request.options,
          onProgress: (done, total, currentFile) => {
            emit({
              type: "export_progress",
              requestId: request.requestId,
              done,
              total,
              currentFile,
            });
          },
        });
        emit({
          type: "export_finder_result",
          requestId: request.requestId,
          ok: true,
          summary,
        });
        return;
      }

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
  postMessage?: (message: ComputeWorkerResponse) => void;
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
      queue = queue.then(() =>
        handleComputeWorkerRequest(request, (response) => {
          workerGlobal.postMessage?.(response);
        }),
      );
    },
  );
}
