import { InferenceWorkerClient, MetricsWorkerPool, type WorkerLike } from "./workerClient";
import type {
  BoundingBoxNormalized,
  ModelLoadDiagnostic,
  PhotoRecord,
  PipelineConfig,
  RankedGameOutput,
} from "../types";

export interface DoctorCheck {
  id: string;
  state: "checking" | "passed" | "failed" | "not tested";
  detail?: string;
}

interface DoctorCheckOptions {
  result: RankedGameOutput;
  previews: ReadonlyMap<string, Blob>;
  config: PipelineConfig;
  signal: AbortSignal;
  onCheck: (check: DoctorCheck) => void;
  onProgress: (modelId: string, percent: number, status: string, load?: ModelLoadDiagnostic) => void;
}

/** Exercises the same worker requests, without the ranking funnel's candidate gates. */
export async function runDoctorChecks({
  result, previews, config, signal, onCheck, onProgress,
}: DoctorCheckOptions): Promise<void> {
  const report = (id: string, state: DoctorCheck["state"], detail?: string) =>
    onCheck({ id, state, detail });
  const photos = result.photos.filter(photo => previews.has(photo.id));
  const sample = photos.find(photo => photo.layer2?.primarySubjectBox && !photo.layer2.fallbackReason) ?? photos[0];
  const imageBlob = sample && previews.get(sample.id);
  const hasPose = (photo: PhotoRecord) => photo.layer2 !== null && !photo.layer2.fallbackReason;
  const captureCount = result.photos.filter(photo => photo.layer1 !== null).length;
  report("capture", captureCount === result.photos.length && captureCount > 0 ? "passed" : "failed",
    `${captureCount} of ${result.photos.length} photos decoded.`);
  report("distinct", "passed",
    `${new Set(result.photos.map(photo => photo.burstId)).size} burst groups built by the pipeline.`);
  report("ranking", "passed", `${result.photos.length} photos ranked by the pipeline.`);

  const focus = photos.find(photo => hasPose(photo) && photo.layer2?.playerSharpnessChecked && Number.isFinite(photo.layer2.playerSharpnessScore));
  const action = photos.find(photo => photo.layer3?.siglipActionScore != null && !photo.layer3.siglipFallbackReason);
  const panorama = photos.find(photo => photo.panoramicAction?.hiResVerified);
  const inference = new InferenceWorkerClient(undefined, onProgress);
  let metrics: MetricsWorkerPool | undefined;
  const getMetrics = () => metrics ??= new MetricsWorkerPool(() =>
    new Worker(new URL("../workers/metricsWorker.ts", import.meta.url), { type: "module" }) as unknown as WorkerLike, 1);

  const probe = async (id: string, run: (photo: PhotoRecord, blob: Blob) => Promise<string>) => {
    signal.throwIfAborted();
    if (!sample || !imageBlob) {
      report(id, "not tested", "No photo preview could be decoded.");
      return;
    }
    report(id, "checking");
    try {
      const detail = await run(sample, imageBlob);
      signal.throwIfAborted();
      report(id, "passed", detail);
    } catch (error) {
      signal.throwIfAborted();
      report(id, "failed", error instanceof Error ? error.message : String(error));
    }
  };
  const box: BoundingBoxNormalized = sample?.layer2?.primarySubjectBox ?? { x1: 0.15, y1: 0.1, x2: 0.85, y2: 0.9 };

  try {
    if (photos.some(hasPose)) report("pose", "passed", "Pose inference ran in the pipeline.");
    else await probe("pose", async (photo, blob) => {
      const pose = await inference.runLayer2Pose(photo.id, blob, config.poseModelId, signal, config.poseRefinementModelId);
      if (pose.fallbackReason) throw new Error(pose.fallbackReason);
      return `Worker probe completed; detected ${pose.playerCount} players.`;
    });
    if (focus) report("sharp", "passed", "A player focus score was measured in the pipeline.");
    else await probe("sharp", async (photo, blob) => {
      const measured = await getMetrics().measurePlayerSharpness({
        photoId: photo.id, imageBlob: blob, primarySubjectBox: box, eyeFocusBox: null,
        primaryKeypoints: photo.layer2?.primaryKeypoints ?? [], eyesVisible: false, framingType: "whole_body", signal,
      });
      if (!Number.isFinite(measured.playerSharpnessScore ?? measured.subjectSharpnessScore)) {
        throw new Error("The focus worker did not return a score for the test crop.");
      }
      return "Focus worker measured a test crop.";
    });
    if (action) report("action", "passed", "The pipeline produced model scores without pixel fallback.");
    else await probe("action", async (photo, blob) => {
      const scores = await inference.runLayer3Siglip(photo.id, blob, config.siglipModelId, signal);
      if (scores.siglipFallbackReason) throw new Error(scores.siglipFallbackReason);
      if (!Number.isFinite(scores.siglipActionScore)) throw new Error("The worker did not return an action score.");
      return "Worker probe produced an action score.";
    });
    if (panorama) report("panoramic_verify", "passed", "Focus verification ran in the pipeline.");
    else await probe("panoramic_verify", async (photo, blob) => {
      const verified = await getMetrics().verifyPanoramicFocus({ photoId: photo.id, imageBlob: blob, shooterBox: box, goalieBox: null, signal });
      return `Focus worker processed a ${verified.measuredWidth} × ${verified.measuredHeight} test frame.`;
    });
  } finally {
    metrics?.terminate();
    inference.terminate();
  }
}
