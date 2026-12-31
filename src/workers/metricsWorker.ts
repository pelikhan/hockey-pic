import type {
  MetricsWorkerRequest,
  MetricsWorkerResponse,
} from "../types.ts";
import {
  computeFastFingerprint,
  inspectPhotoContainer,
} from "../lib/canonContainer.ts";
import {
  decodeAndMeasureBlob,
  decodeBlobToRgba,
} from "../lib/imageMetrics.ts";
import { evaluatePlayerSharpnessOnRgba } from "../lib/poseScoring.ts";
import { photoIdentity } from "../learning/identity";

export async function handleMetricsWorkerRequest(
  request: MetricsWorkerRequest,
): Promise<MetricsWorkerResponse> {
  if (request.type === "measure_player_sharpness") {
    try {
      const { rgba, width, height } = await decodeBlobToRgba(
        request.imageBlob,
        request.maxDim ?? 1024,
      );
      const allGroupBoxes =
        request.groupSubjects && request.groupSubjects.length >= 2
          ? request.groupSubjects.map((s) => s.box)
          : undefined;
      const evaluation = evaluatePlayerSharpnessOnRgba(
        rgba,
        width,
        height,
        request.primarySubjectBox,
        request.eyeFocusBox,
        request.primaryKeypoints,
        request.eyesVisible,
        request.framingType,
        allGroupBoxes,
      );
      const groupSubjectSharpness =
        request.groupSubjects && request.groupSubjects.length >= 2
          ? request.groupSubjects.map((subject, idx) => {
              const ev =
                idx === 0
                  ? evaluation
                  : evaluatePlayerSharpnessOnRgba(
                      rgba,
                      width,
                      height,
                      subject.box,
                      subject.eyeFocusBox,
                      subject.keypoints,
                      subject.eyesVisible,
                      subject.framingType,
                      allGroupBoxes,
                    );
              return {
                subjectId: subject.subjectId,
                sharpness: {
                  playerSharpnessScore: ev.playerSharpnessScore ?? null,
                  headSharpnessScore: ev.headSharpnessScore ?? null,
                  eyeDetailScore: ev.eyeDetailScore ?? null,
                  torsoSharpnessScore: ev.torsoSharpnessScore ?? null,
                  subjectSharpnessScore: ev.subjectSharpnessScore ?? null,
                  subjectFocusRatio: ev.subjectFocusRatio ?? null,
                  subjectBackgroundBlurRatio: ev.subjectBackgroundBlurRatio ?? null,
                  playerFocusQuality: ev.playerFocusQuality ?? null,
                  sharpnessChecked: true,
                },
              };
            })
          : undefined;
      return {
        type: "player_sharpness_result",
        requestId: request.requestId,
        photoId: request.photoId,
        ok: true,
        ...evaluation,
        ...(groupSubjectSharpness ? { groupSubjectSharpness } : {}),
      };
    } catch (err) {
      return {
        type: "player_sharpness_result",
        requestId: request.requestId,
        photoId: request.photoId,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  try {
    const [fingerprint, inspection, identity] = await Promise.all([
      computeFastFingerprint(
        request.file,
        request.relativePath,
        request.lastModified,
      ),
      inspectPhotoContainer(request.file, request.fileName),
      request.collectIdentity
        ? photoIdentity(request.file, request.fileName).then(
            (learningId) => ({ learningId }),
            (error: unknown) => ({ identityError: String(error) }),
          )
        : undefined,
    ]);

    const applyOuterOrientation =
      !inspection.previewHasOwnOrientation && inspection.exif.orientation > 1;

    const { layer1, thumbnailBlob, analysisBlob } = await decodeAndMeasureBlob(
      inspection.previewBlob,
      inspection.exif,
      applyOuterOrientation,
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
      ...identity,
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
      if (
        !data ||
        (data.type !== "analyze_file" && data.type !== "measure_player_sharpness")
      ) {
        return;
      }
      void handleMetricsWorkerRequest(data).then((response) => {
        workerScope.postMessage(response);
      });
    },
  );
}
