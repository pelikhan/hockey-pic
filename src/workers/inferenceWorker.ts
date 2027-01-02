import type {
  InferenceWorkerRequest,
  InferenceWorkerResponse,
} from "../types";
import {
  probeWebGpuCapabilities,
  type ModelProgressCallback,
  runHockeyDetection,
  runJerseyReads,
  runPoseInference,
  runSiglipEmbeddings,
  runSiglipZeroShot,
  unloadAllModels,
} from "../lib/inferenceStack";
import { JerseyReaderUnavailableError } from "../lib/jerseyReaderError";
import { GrpcError, GrpcStatusCode, type WorkerExecutionServiceHandlers } from "../grpc";
import { tryHandleGrpcWorkerConnect } from "./grpcWorkerBridge";

/**
 * Handles a single `InferenceWorkerRequest` and emits typed `InferenceWorkerResponse`
 * events (including streaming `model_progress` updates).
 */
export async function handleInferenceWorkerRequest(
  request: InferenceWorkerRequest,
  emit: (response: InferenceWorkerResponse) => void,
): Promise<void> {
  const onProgress: ModelProgressCallback = (modelId, percent, statusText, load, fileProgress) => {
    emit({
      type: "model_progress",
      modelId,
      percent,
      statusText,
      load,
      fileProgress,
    });
  };

  try {
    switch (request.type) {
      case "check_capabilities": {
        const capabilities = await probeWebGpuCapabilities();
        emit({
          type: "capabilities_result",
          requestId: request.requestId,
          ok: true,
          capabilities,
        });
        return;
      }

      case "run_layer2_pose": {
        const analysis = await runPoseInference(
          request.imageBlob,
          request.poseModelId,
          onProgress,
          false,
          request.poseRefinementModelId,
        );
        emit({
          type: "layer2_pose_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          analysis,
        });
        return;
      }

      case "run_siglip_embeddings": {
        const result = await runSiglipEmbeddings(request, onProgress);
        emit({
          type: "siglip_embeddings_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          result,
        });
        return;
      }

      case "run_layer3_siglip": {
        const scores = await runSiglipZeroShot(
          request.imageBlob,
          request.siglipModelId,
          onProgress,
        );
        emit({
          type: "layer3_siglip_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          siglipActionScore: scores.siglipActionScore,
          siglipPortraitScore: scores.siglipPortraitScore,
          siglipFramingScore: scores.siglipFramingScore,
          ...(scores.siglipMoments ? { siglipMoments: scores.siglipMoments } : {}),
          ...(scores.siglipGroup ? { siglipGroup: scores.siglipGroup } : {}),
          ...(scores.siglipPromptVersion !== undefined
            ? { siglipPromptVersion: scores.siglipPromptVersion }
            : {}),
          siglipFallbackReason: scores.siglipFallbackReason,
        });
        return;
      }

      case "run_jersey_reads": {
        const reads = await runJerseyReads(
          request.imageBlob,
          request.originalBlob ?? null,
          request.modelId,
          request.targets,
          onProgress,
        );
        emit({
          type: "jersey_reads_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          reads,
        });
        return;
      }

      case "run_hockey_detect": {
        const detections = await runHockeyDetection(request.imageBlob, request.model, onProgress);
        emit({
          type: "hockey_detect_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          detections,
        });
        return;
      }

      case "unload_models": {
        await unloadAllModels();
        emit({
          type: "unload_result",
          requestId: request.requestId,
          ok: true,
        });
        return;
      }

      default: {
        const exhaustive: never = request;
        const unknownReq = exhaustive as { requestId?: string };
        emit({
          type: "worker_error",
          requestId: unknownReq.requestId ?? "unknown",
          ok: false,
          error: `Unsupported inference worker request type.`,
        });
      }
    }
  } catch (err) {
    const photoId = "photoId" in request ? request.photoId : undefined;
    emit({
      type: "worker_error",
      requestId: request.requestId,
      ...(photoId !== undefined ? { photoId } : {}),
      ok: false,
      error: err instanceof Error ? err.message : String(err),
      ...(err instanceof JerseyReaderUnavailableError ? { jerseyReaderFailure: err.kind } : {}),
    });
  }
}

export function createInferenceGrpcHandlers(): WorkerExecutionServiceHandlers {
  return {
    runPoseInference: async (req, writer, _ctx, attachments) => {
      const imageBlob = attachments?.imageBlob as Blob | undefined;
      if (!imageBlob) {
        throw new GrpcError(GrpcStatusCode.INVALID_ARGUMENT, "Missing attached imageBlob");
      }
      const analysis = await runPoseInference(
        imageBlob,
        req.poseModelId,
        (modelId, percent, statusText, load, fileProgress) => {
          writer.send({
            kind: "progress",
            photoId: req.photoId,
            modelId,
            percent,
            statusText,
            ...(load ? { load } : {}),
            ...(fileProgress ? { fileProgress } : {}),
          });
        },
        false,
        req.poseRefinementModelId,
      );
      writer.send({
        kind: "pose_result",
        photoId: req.photoId,
        analysis,
      });
    },
    runSiglipInference: async (req, writer, _ctx, attachments) => {
      const imageBlob = attachments?.imageBlob as Blob | undefined;
      if (!imageBlob) {
        throw new GrpcError(GrpcStatusCode.INVALID_ARGUMENT, "Missing attached imageBlob");
      }
      const scores = await runSiglipZeroShot(
        imageBlob,
        req.siglipModelId,
        (modelId, percent, statusText, load, fileProgress) => {
          writer.send({
            kind: "progress",
            photoId: req.photoId,
            modelId,
            percent,
            statusText,
            ...(load ? { load } : {}),
            ...(fileProgress ? { fileProgress } : {}),
          });
        },
      );
      writer.send({
        kind: "siglip_result",
        photoId: req.photoId,
        siglipActionScore: scores.siglipActionScore,
        siglipPortraitScore: scores.siglipPortraitScore,
        siglipFramingScore: scores.siglipFramingScore,
        ...(scores.siglipMoments ? { siglipMoments: scores.siglipMoments } : {}),
        ...(scores.siglipGroup ? { siglipGroup: scores.siglipGroup } : {}),
        ...(scores.siglipPromptVersion !== undefined
          ? { siglipPromptVersion: scores.siglipPromptVersion }
          : {}),
        siglipFallbackReason: scores.siglipFallbackReason,
      });
    },
    heartbeat: (req) => ({
      sentAtMs: req.sentAtMs,
      receivedAtMs: Date.now(),
      kind: "WORKER_KIND_INFERENCE",
    }),
  };
}

// Bind DedicatedWorkerGlobalScope listener when running inside a Web Worker
const workerGlobal = globalThis as unknown as {
  postMessage?: (message: InferenceWorkerResponse) => void;
  addEventListener?: (
    type: "message",
    listener: (event: MessageEvent<InferenceWorkerRequest>) => void,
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
    (event: MessageEvent<InferenceWorkerRequest>) => {
      if (tryHandleGrpcWorkerConnect(event.data, createInferenceGrpcHandlers())) {
        return;
      }
      const request = event.data;
      if (!request || typeof request !== "object" || !("type" in request)) {
        return;
      }
      queue = queue.then(() =>
        handleInferenceWorkerRequest(request, (response) => {
          workerGlobal.postMessage?.(response);
        }),
      );
    },
  );
}
