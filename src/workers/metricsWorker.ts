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
import { detectRedGoalStructureNearAnchor } from "../lib/panoramicDetection.ts";
import { photoIdentity } from "../learning/identity";
import { GrpcError, GrpcStatusCode, type WorkerExecutionServiceHandlers } from "../grpc";
import { tryHandleGrpcWorkerConnect } from "./grpcWorkerBridge";

export async function handleMetricsWorkerRequest(
  request: MetricsWorkerRequest,
): Promise<MetricsWorkerResponse> {
  if (request.type === "verify_panoramic_focus") {
    try {
      let previewBlob = request.imageBlob ?? null;
      let outerOrientation = 1;
      if (!previewBlob && request.file) {
        const inspection = await inspectPhotoContainer(
          request.file,
          request.fileName ?? "panoramic.jpg",
        );
        previewBlob = inspection.previewBlob;
        if (!inspection.previewHasOwnOrientation && inspection.exif.orientation > 1) {
          outerOrientation = inspection.exif.orientation;
        }
      }
      if (!previewBlob) {
        throw new Error("Missing image source for panoramic focus verification");
      }
      const { rgba, width, height } = await decodeBlobToRgba(
        previewBlob,
        request.maxDim ?? 2048,
        outerOrientation,
      );
      const shooterEval = request.shooterBox
        ? evaluatePlayerSharpnessOnRgba(
            rgba,
            width,
            height,
            request.shooterBox,
            null,
            request.shooterKeypoints ?? [],
            false,
            "whole_body",
          )
        : null;
      const goalieEval = request.goalieBox
        ? evaluatePlayerSharpnessOnRgba(
            rgba,
            width,
            height,
            request.goalieBox,
            null,
            request.goalieKeypoints ?? [],
            false,
            "whole_body",
          )
        : null;
      const playDirection: 1 | -1 =
        request.shooterBox && request.goalieBox
          ? (request.goalieBox.x1 + request.goalieBox.x2) * 0.5 >=
            (request.shooterBox.x1 + request.shooterBox.x2) * 0.5
            ? 1
            : -1
          : 1;
      const goalStructure = request.goalieBox
        ? detectRedGoalStructureNearAnchor(rgba, width, height, request.goalieBox, playDirection)
        : null;
      return {
        type: "panoramic_focus_result",
        requestId: request.requestId,
        photoId: request.photoId,
        ok: true,
        shooterSharpnessHiRes:
          shooterEval?.playerSharpnessScore ?? shooterEval?.subjectSharpnessScore ?? null,
        goalieSharpnessHiRes:
          goalieEval?.playerSharpnessScore ?? goalieEval?.subjectSharpnessScore ?? null,
        goalStructure,
        measuredWidth: width,
        measuredHeight: height,
      };
    } catch (err) {
      return {
        type: "panoramic_focus_result",
        requestId: request.requestId,
        photoId: request.photoId,
        ok: false,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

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

export function createMetricsGrpcHandlers(): WorkerExecutionServiceHandlers {
  return {
    analyzePhoto: async (req, _ctx, attachments) => {
      const file = attachments?.file as Blob | undefined;
      if (!file) {
        throw new GrpcError(GrpcStatusCode.INVALID_ARGUMENT, "Missing attached photo file blob");
      }
      const res = await handleMetricsWorkerRequest({
        type: "analyze_file",
        requestId: `grpc_${req.photoId}`,
        file,
        fileName: req.fileName,
        relativePath: req.relativePath,
        lastModified: req.lastModified,
        collectIdentity: req.collectIdentity,
        thumbnailMaxDim: req.thumbnailMaxDim,
        analysisMaxDim: req.analysisMaxDim,
      });
      if (!res.ok || res.type !== "analyze_result") {
        throw new GrpcError(
          GrpcStatusCode.INTERNAL,
          res.ok ? "Unexpected metrics response" : res.error,
        );
      }
      const { type: _t, requestId: _r, ok: _o, thumbnailBlob, analysisBlob, ...rest } = res;
      return {
        payload: {
          photoId: req.photoId,
          ...rest,
          thumbnailBlob,
          analysisBlob,
        },
        attachments: { thumbnailBlob, analysisBlob },
      };
    },
    measurePlayerSharpness: async (req, _ctx, attachments) => {
      const imageBlob = attachments?.imageBlob as Blob | undefined;
      if (!imageBlob) {
        throw new GrpcError(GrpcStatusCode.INVALID_ARGUMENT, "Missing attached imageBlob");
      }
      const res = await handleMetricsWorkerRequest({
        type: "measure_player_sharpness",
        requestId: `grpc_ps_${req.photoId}`,
        imageBlob,
        ...req,
      });
      if (!res.ok || res.type !== "player_sharpness_result") {
        throw new GrpcError(
          GrpcStatusCode.INTERNAL,
          res.ok ? "Unexpected player sharpness response" : res.error,
        );
      }
      const { type: _t, requestId: _r, ok: _o, ...rest } = res;
      return rest;
    },
    verifyPanoramicFocus: async (req, _ctx, attachments) => {
      const file = attachments?.file as Blob | undefined;
      const imageBlob = attachments?.imageBlob as Blob | undefined;
      const res = await handleMetricsWorkerRequest({
        type: "verify_panoramic_focus",
        requestId: `grpc_pf_${req.photoId}`,
        ...(file ? { file } : {}),
        ...(imageBlob ? { imageBlob } : {}),
        ...req,
      });
      if (!res.ok || res.type !== "panoramic_focus_result") {
        throw new GrpcError(
          GrpcStatusCode.INTERNAL,
          res.ok ? "Unexpected panoramic focus response" : res.error,
        );
      }
      const { type: _t, requestId: _r, ok: _o, ...rest } = res;
      return rest;
    },
    heartbeat: (req) => ({
      sentAtMs: req.sentAtMs,
      receivedAtMs: Date.now(),
      kind: "WORKER_KIND_METRICS",
    }),
  };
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
      if (tryHandleGrpcWorkerConnect(event.data, createMetricsGrpcHandlers())) {
        return;
      }
      const data = event.data;
      if (
        !data ||
        (data.type !== "analyze_file" &&
          data.type !== "measure_player_sharpness" &&
          data.type !== "verify_panoramic_focus")
      ) {
        return;
      }
      void handleMetricsWorkerRequest(data).then((response) => {
        workerScope.postMessage(response);
      });
    },
  );
}
