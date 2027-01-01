import { groupRecoveryOutputsForJersey } from "./stageChunks";
import { InferenceWorkerClient, MetricsWorkerPool, type WorkerLike } from "./workerClient";
import type {
  BoundingBoxNormalized,
  ModelLoadDiagnostic,
  PhotoRecord,
  PipelineConfig,
  PortfolioConfig,
  RankedGameOutput,
  RosterPlayer,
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
  portfolio: PortfolioConfig;
  roster: RosterPlayer[];
  phases: Partial<Record<"jersey_ocr" | "jersey_finalists" | "jersey_recovery", number>>;
  signal: AbortSignal;
  onCheck: (check: DoctorCheck) => void;
  onProgress: (modelId: string, percent: number, status: string, load?: ModelLoadDiagnostic) => void;
}

/** Exercises the same worker requests, without the ranking funnel's candidate gates. */
export async function runDoctorChecks({
  result, previews, config, portfolio, roster, phases, signal, onCheck, onProgress,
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
  const reads = photos.find(photo => photo.layer3?.vlmAnalyzed && photo.layer3.modelUsed === config.vlmModelId);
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
    const jerseyInput = (photo: PhotoRecord, blob: Blob) => ({
      photoId: photo.id, imageBlob: blob, jerseyCropBox: box, primarySubjectBox: box,
      primaryKeypoints: photo.layer2?.primaryKeypoints,
      gameJersey: null, config, rosterHint: roster,
    });
    if (!config.jerseyOcrModelId?.trim()) report("jersey_ocr", "not tested", "Disabled in Studio settings.");
    else if (photos.some(photo => photo.layer3?.vlmAnalyzed && photo.layer3.modelUsed === config.jerseyOcrModelId)) {
      report("jersey_ocr", "passed", "The OCR model resolved a jersey in the pipeline.");
    }
    else await probe("jersey_ocr", async (photo, blob) => {
      const ocr = await inference.runLayer3JerseyOcr({
        ...jerseyInput(photo, blob),
        // Florence can read the supplied subject box directly without a jersey-color gate.
        jerseyCropBox: /florence/i.test(config.jerseyOcrModelId ?? "") ? null : box,
      }, signal);
      if (!ocr.inferenceRan) throw new Error(`OCR did not run on the test crop${ocr.escalationReason ? ` (${ocr.escalationReason})` : ""}.`);
      return ocr.resolved ? "Worker probe resolved a jersey." : "Worker probe completed; no confident jersey match.";
    });
    if (reads && phases.jersey_finalists) report("jersey_finalists", "passed", "The jersey reader returned a result in the pipeline.");
    else if (reads) report("jersey_finalists", "passed", "The shared jersey reader returned a result during roster recovery.");
    else await probe("jersey_finalists", async (photo, blob) => {
      const semantic = await inference.runLayer3Vlm(jerseyInput(photo, blob), signal);
      if (!semantic.vlmAnalyzed || !semantic.modelUsed) throw new Error("The jersey reader did not return an analysis.");
      return "The jersey reader processed a test crop.";
    });

    if (!config.enableRosterRecoveryPass) report("jersey_recovery", "not tested", "Disabled in Studio settings.");
    else if (reads && phases.jersey_recovery && !phases.jersey_finalists) report("jersey_recovery", "passed", "The jersey reader returned a reserve result in the pipeline.");
    else if (!sample || !result.rosterCoverage.length) report("jersey_recovery", "not tested", "Needs a decoded photo and a team roster.");
    else {
      const coverage = { ...result.rosterCoverage[0]!, selectedCount: 0, missingBody: 1 };
      const reserve = {
        ...sample,
        layer3: null,
        layer2: sample.layer2
          ? { ...sample.layer2, playerCount: Math.max(2, sample.layer2.playerCount) }
          : null,
        operatorDecision: "pick" as const,
        manualJerseyNumber: null,
        manualPlayerName: null,
        matchedPlayers: [],
        selectedForGame: false,
      };
      if (!reserve.layer2) report("jersey_recovery", "not tested", "Needs pose data for the test reserve.");
      else {
        const chunks = groupRecoveryOutputsForJersey([reserve], [], [coverage], roster, config, portfolio, 1);
        report("jersey_recovery", chunks.some(chunk => chunk.items.length === 1) ? "passed" : "failed",
          chunks.length ? "The recovery planner picked a test reserve for an uncovered player." : "The recovery planner did not pick the test reserve.");
      }
    }
  } finally {
    metrics?.terminate();
    inference.terminate();
  }
}
