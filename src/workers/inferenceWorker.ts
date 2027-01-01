import type {
  InferenceWorkerRequest,
  InferenceWorkerResponse,
} from "../types";
import {
  probeWebGpuCapabilities,
  runJerseyOcrInference,
  runPoseInference,
  runSiglipEmbeddings,
  runSiglipZeroShot,
  runVlmInference,
  unloadAllModels,
} from "../lib/inferenceStack";

/**
 * Handles a single `InferenceWorkerRequest` and emits typed `InferenceWorkerResponse`
 * events (including streaming `model_progress` updates).
 */
export async function handleInferenceWorkerRequest(
  request: InferenceWorkerRequest,
  emit: (response: InferenceWorkerResponse) => void,
): Promise<void> {
  const onProgress = (modelId: string, percent: number, statusText: string) => {
    emit({
      type: "model_progress",
      modelId,
      percent,
      statusText,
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
          request.primarySubjectBox,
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
          ...(scores.playerAppearance
            ? { playerAppearance: scores.playerAppearance }
            : {}),
          ...(scores.siglipPromptVersion !== undefined
            ? { siglipPromptVersion: scores.siglipPromptVersion }
            : {}),
          siglipFallbackReason: scores.siglipFallbackReason,
        });
        return;
      }

      case "run_layer3_jersey_ocr": {
        const result = await runJerseyOcrInference(
          request.imageBlob,
          request.jerseyCropBox,
          request.gameJersey,
          request.config,
          request.rosterHint,
          onProgress,
          request.primaryKeypoints,
          request.primarySubjectBox,
        );
        emit({
          type: "layer3_jersey_ocr_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          result,
        });
        return;
      }

      case "run_layer3_vlm": {
        const semantic = await runVlmInference(
          request.imageBlob,
          request.jerseyCropBox,
          request.gameJersey,
          request.config,
          request.rosterHint,
          onProgress,
          request.primaryKeypoints,
          request.primarySubjectBox,
        );
        emit({
          type: "layer3_vlm_result",
          requestId: request.requestId,
          photoId: request.photoId,
          ok: true,
          semantic,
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
    });
  }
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
