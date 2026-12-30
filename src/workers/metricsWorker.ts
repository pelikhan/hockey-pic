import type {
  MetricsWorkerRequest,
  MetricsWorkerResponse,
} from "../types.ts";
import {
  computeFastFingerprint,
  inspectPhotoContainer,
} from "../lib/canonContainer.ts";
import { decodeAndMeasureBlob } from "../lib/imageMetrics.ts";

export async function handleMetricsWorkerRequest(
  request: MetricsWorkerRequest,
): Promise<MetricsWorkerResponse> {
  try {
    const [fingerprint, inspection] = await Promise.all([
      computeFastFingerprint(
        request.file,
        request.relativePath,
        request.lastModified,
      ),
      inspectPhotoContainer(request.file, request.fileName),
    ]);

    const applyOuterOrientation =
      !inspection.previewHasOwnOrientation && inspection.exif.orientation > 1;

    const { layer1, thumbnailBlob, analysisBlob } = await decodeAndMeasureBlob(
      inspection.previewBlob,
      inspection.exif,
      applyOuterOrientation,
      request.minSharpnessGate,
      request.thumbnailMaxDim ?? 320,
      request.analysisMaxDim ?? 768,
    );

    const exif = { ...inspection.exif };
    if (exif.width === null) exif.width = layer1.width;
    if (exif.height === null) exif.height = layer1.height;

    return {
      type: "analyze_result",
      requestId: request.requestId,
      ok: true,
      fingerprint,
      containerKind: inspection.kind,
      exif,
      layer1,
      thumbnailBlob,
      analysisBlob,
    };
  } catch (err) {
    return {
      type: "analyze_result",
      requestId: request.requestId,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

const workerScope =
  typeof self !== "undefined"
    ? (self as unknown as DedicatedWorkerGlobalScope)
    : null;

if (
  workerScope &&
  typeof workerScope.postMessage === "function" &&
  typeof document === "undefined"
) {
  workerScope.addEventListener(
    "message",
    (event: MessageEvent<MetricsWorkerRequest>) => {
      const data = event.data;
      if (!data || data.type !== "analyze_file") {
        return;
      }
      void handleMetricsWorkerRequest(data).then((response) => {
        workerScope.postMessage(response);
      });
    },
  );
}
