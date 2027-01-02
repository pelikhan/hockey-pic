import type {
  CompactRankedGameOutput,
  ComputeWorkerRequest,
  ComputeWorkerResponse,
  GroupInteractionAnalysis,
  PhotoRecord,
  RankedGameOutput,
  RankedPhotoPatch,
} from "../types";
import { assignBursts, scanDirectoryHandle } from "../lib/sdScanner";
import { scoreAndRankAllPhotos, scoreAndRankGames } from "../lib/portfolioRanker";
import { createEnhancedPreview, enhancePick } from "../lib/enhancePicks";
import { isSameFile } from "../lib/photoAnalysis";
import { photoIdentity } from "../learning/identity";
import { renderJpegPreview } from "../lib/renderPreview";
import { renderFullResolutionImage } from "../lib/fullResolutionImage";
import type { WorkerExecutionServiceHandlers } from "../grpc";
import { tryHandleGrpcWorkerConnect } from "./grpcWorkerBridge";

function stripGroupKeypoints(group: GroupInteractionAnalysis): GroupInteractionAnalysis {
  return {
    ...group,
    subjects: group.subjects.map((subject) => ({ ...subject, keypoints: [] })),
    ...(group.excludedSubjects
      ? { excludedSubjects: group.excludedSubjects.map((subject) => ({ ...subject, keypoints: [] })) }
      : {}),
  };
}

function compactRankedOutput(
  ranked: RankedGameOutput,
  inputPhotos: readonly PhotoRecord[],
): CompactRankedGameOutput {
  const inputById = new Map<string, PhotoRecord>();
  for (const photo of inputPhotos) inputById.set(photo.id, photo);

  const patches: RankedPhotoPatch[] = ranked.photos.map((photo) => {
    const original = inputById.get(photo.id);
    const patch: RankedPhotoPatch = {
      id: photo.id,
      sharpnessSubScore: photo.sharpnessSubScore,
      faceEyeSubScore: photo.faceEyeSubScore,
      movementSubScore: photo.movementSubScore,
      framingSubScore: photo.framingSubScore,
      editorialSubScore: photo.editorialSubScore,
      finalScore: photo.finalScore,
      globalRank: photo.globalRank,
      selectedForGame: photo.selectedForGame,
      selectionRank: photo.selectionRank,
      selectionReason: photo.selectionReason,
    };
    if (photo.matchedPlayers.length > 0 || (original && original.matchedPlayers.length > 0)) {
      patch.matchedPlayers = photo.matchedPlayers;
    }
    if (photo.scoreboardAnchor !== undefined || original?.scoreboardAnchor !== undefined) {
      patch.scoreboardAnchor = photo.scoreboardAnchor;
    }
    if (photo.scoreboardBacktrack !== undefined || original?.scoreboardBacktrack !== undefined) {
      patch.scoreboardBacktrack = photo.scoreboardBacktrack;
    }
    if (photo.panoramicAction !== undefined || original?.panoramicAction !== undefined) {
      patch.panoramicAction = photo.panoramicAction;
    }
    if (photo.personalization !== undefined || original?.personalization !== undefined) {
      patch.personalization = photo.personalization;
    }
    const nextGroup = photo.layer2?.groupInteraction;
    const prevGroup = original?.layer2?.groupInteraction;
    if (nextGroup !== prevGroup) {
      patch.groupInteraction = nextGroup ? stripGroupKeypoints(nextGroup) : nextGroup;
    }
    return patch;
  });

  return {
    patches,
    selectedIds: ranked.selectedPhotos.map((p) => p.id),
    rosterCoverage: ranked.rosterCoverage,
    underrepresentedPlayers: ranked.underrepresentedPlayers,
    ...(ranked.learningComparison ? { learningComparison: ranked.learningComparison } : {}),
  };
}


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
      case "decode_original": {
        const image = await renderFullResolutionImage(request.file, request.fileName);
        try {
          emit({ type: "decode_original_result", requestId: request.requestId, ok: true, ...image }, [image.bitmap]);
        } catch (error) {
          image.bitmap.close();
          throw error;
        }
        return;
      }
      case "render_preview": {
        const blob = await renderJpegPreview(
          request.file, request.fileName, request.cacheKey, request.pathname, request.maxDim, request.persistToIdb,
        );
        emit({ type: "render_preview_result", requestId: request.requestId, ok: true, blob });
        return;
      }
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
            const file = asset.primaryFile ?? await asset.primaryHandle?.getFile().catch(() => null);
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
        const ranked = request.gameGroups && request.gameGroups.length > 1
          ? scoreAndRankGames(
            request.photos,
            request.gameGroups,
            request.weights,
            request.roster,
            request.portfolioConfig,
            request.targetTeamName,
          )
          : scoreAndRankAllPhotos(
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
          ranked: compactRankedOutput(ranked, request.photos),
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
          ...result,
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

export function createComputeGrpcHandlers(): WorkerExecutionServiceHandlers {
  return {
    assignBursts: (req) => ({
      photos: assignBursts(
        req.photos,
        req.burstGapMs,
        req.burstHashSplitDistance,
        req.maxSurvivorsPerSubBurst,
        req.burstSelectionPolicy,
        req.minSharpnessGate !== undefined
          ? { minSharpnessGate: req.minSharpnessGate }
          : undefined,
        {
          mode: req.burstDetectionMode,
          cadenceMultiplier: req.cadenceMultiplier,
          minimumBurstGapMs: req.minimumBurstGapMs,
          maximumBurstGapMs: req.maximumBurstGapMs,
        },
      ),
    }),
    scoreAndRank: (req) => ({
      ranked:
        req.gameGroups && req.gameGroups.length > 1
          ? scoreAndRankGames(
              req.photos,
              req.gameGroups,
              req.weights,
              req.roster,
              req.portfolioConfig,
              req.targetTeamName,
            )
          : scoreAndRankAllPhotos(
              req.photos,
              req.weights,
              req.roster,
              req.portfolioConfig,
              req.targetTeamName,
            ),
    }),
    heartbeat: (req) => ({
      sentAtMs: req.sentAtMs,
      receivedAtMs: Date.now(),
      kind: "WORKER_KIND_COMPUTE",
    }),
  };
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
      if (tryHandleGrpcWorkerConnect(event.data, createComputeGrpcHandlers())) {
        return;
      }
      const request = event.data;
      if (!request || typeof request !== "object" || !("type" in request)) {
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
