#!/usr/bin/env node
/**
 * Offline Layer 1 + Layer 2 + optional Layer 3 SigLIP v2 + Layer 4 ranking
 * evaluator for Hockey Pic Studio.
 *
 * Runs the production scoring and funnel functions in `src/lib/` and
 * `src/pipeline/recoveryPlanner.ts` over a stratified local photo set and
 * prints aggregate metrics (blur gate rate, sharpness correlations, shot-type
 * distributions, pre-SigLIP survival by pose archetype, and moment separation).
 */

import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  collectImageFiles,
  decodeLocalImage,
  formatMarkdownTable,
  formatNumber,
  median,
  parseCliArgs,
  pearsonCorrelation,
  registerSrcTsHooks,
  stratifiedSample,
} from "./eval-lib.mjs";

function printUsage() {
  console.log(`Usage:
  node scripts/eval-ranking.mjs --dir /path/to/photos [options]

Options:
  --dir <path>             Root directory of local hockey photos (required)
  --limit <n>              Stratified photo count (default: 200)
  --max-dim <px>           Preview longest-edge size (default: 768)
  --pose-model <id>        Stage-1 pose model (default: DEFAULT_PIPELINE_CONFIG.poseModelId)
  --refine <id|none>       Stage-2 ViTPose model or "none" (default: DEFAULT_PIPELINE_CONFIG.poseRefinementModelId)
  --dtype <d>              Model dtype (default: fp16)
  --siglip                 Also run Stage 3A SigLIP-2 v2 zero-shot scoring
  --min-sharpness <n>      Override minSharpnessGate (default: 44)
  --target-count <n>       Override portfolio targetCount (default: 200)
  --json <path>            Write aggregate JSON report (omits file paths)
  --help                   Show this help text
`);
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    limit: "200",
    "max-dim": "768",
    dtype: "fp16",
    siglip: false,
  });

  if (args.help || !args.dir) {
    printUsage();
    process.exit(args.help ? 0 : 1);
  }

  registerSrcTsHooks();
  const [
    transformers,
    types,
    imageMetrics,
    inferenceStack,
    poseScoring,
    vitposeHelpers,
    sdScanner,
    recoveryPlanner,
    portfolioRanker,
    photoAnalysis,
  ] = await Promise.all([
    import("@huggingface/transformers"),
    import("../src/types.ts"),
    import("../src/lib/imageMetrics.ts"),
    import("../src/lib/inferenceStack.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/vitposeRefinement.ts"),
    import("../src/lib/sdScanner.ts"),
    import("../src/pipeline/recoveryPlanner.ts"),
    import("../src/lib/portfolioRanker.ts"),
    import("../src/lib/photoAnalysis.ts"),
  ]);

  const { AutoModel, AutoModelForPoseEstimation, AutoProcessor } = transformers;
  const limit = Math.max(1, Number(args.limit) || 200);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const dtype = String(args.dtype || "fp16");
  const poseModelId = String(args["pose-model"] || types.DEFAULT_PIPELINE_CONFIG.poseModelId);
  const rawRefine = args.refine ?? types.DEFAULT_PIPELINE_CONFIG.poseRefinementModelId;
  const refineModelId =
    rawRefine && String(rawRefine).toLowerCase() !== "none" ? String(rawRefine) : null;
  const runSiglip = Boolean(args.siglip);

  const portfolioConfig = {
    ...types.DEFAULT_PORTFOLIO_CONFIG,
    minSharpnessGate:
      args["min-sharpness"] != null
        ? Number(args["min-sharpness"])
        : types.DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate,
    targetCount:
      args["target-count"] != null
        ? Number(args["target-count"])
        : types.DEFAULT_PORTFOLIO_CONFIG.targetCount,
  };

  const allFiles = collectImageFiles(String(args.dir));
  const sampled = stratifiedSample(allFiles, limit, String(args.dir));
  if (sampled.length === 0) {
    console.error("No image files found under the specified directory.");
    process.exit(1);
  }

  console.log(
    `Evaluating ${sampled.length} stratified photos (from ${allFiles.length} total, pose=${poseModelId}, refine=${refineModelId ?? "none"}, siglip=${runSiglip})...`,
  );

  const poseProcessor = await AutoProcessor.from_pretrained(poseModelId);
  const poseModel = await AutoModel.from_pretrained(poseModelId, { dtype });

  let vitProcessor = null;
  let vitModel = null;
  if (refineModelId) {
    vitProcessor = await AutoProcessor.from_pretrained(refineModelId);
    vitModel = await AutoModelForPoseEstimation.from_pretrained(refineModelId, { dtype });
  }

  const photos = [];
  for (let i = 0; i < sampled.length; i++) {
    const filePath = sampled[i];
    const decoded = await decodeLocalImage(filePath, maxDim);
    const id = `eval_${String(i + 1).padStart(5, "0")}`;
    const ext = path.extname(filePath);
    const exif = {
      captureTimestampMs: decoded.mtimeMs,
      iso: null,
      exposureTimeSec: null,
      fNumber: null,
      focalLengthMm: null,
      orientation: 1,
      cameraModel: null,
      lensModel: null,
    };

    const layer1 = imageMetrics.computeLayer1MetricsFromRgba(
      decoded.rgba,
      decoded.width,
      decoded.height,
      exif,
    );

    const inputs = await poseProcessor(decoded.rawImage);
    const pixelValues = inputs.pixel_values;
    const reshaped = inputs.reshaped_input_sizes?.[0];
    const scaledH = reshaped?.[0] ?? pixelValues?.dims?.[2] ?? decoded.height;
    const scaledW = reshaped?.[1] ?? pixelValues?.dims?.[3] ?? decoded.width;
    const inputName = poseModel.sessions?.model?.inputNames?.[0];
    const modelInputs = { ...inputs };
    if (pixelValues) {
      modelInputs.images = pixelValues;
      modelInputs.pixel_values = pixelValues;
      if (inputName && !(inputName in modelInputs)) modelInputs[inputName] = pixelValues;
    }
    const outputs = await poseModel(modelInputs);
    let detections = inferenceStack.decodePoseModelOutputs(
      outputs,
      scaledW,
      scaledH,
      decoded.width,
      decoded.height,
    );
    for (const v of Object.values(outputs)) {
      if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
    }

    if (vitModel && vitProcessor && detections.length > 0) {
      const topIndices = vitposeHelpers.selectDetectionsForVitPoseRefinement(detections, 2);
      for (const idx of topIndices) {
        const det = detections[idx];
        const cropInfo = vitposeHelpers.computeVitPoseCropBox(
          det.box,
          decoded.width,
          decoded.height,
        );
        if (!cropInfo) continue;
        const cropped = vitposeHelpers.cropRawImagePixelRect(decoded.rawImage, cropInfo.pixelRect);
        if (!cropped) continue;
        const vitIn = await vitProcessor(cropped);
        const vitOut = await vitModel({ pixel_values: vitIn.pixel_values });
        const heatmaps = vitOut.heatmaps ?? Object.values(vitOut)[0];
        if (heatmaps && Array.isArray(heatmaps.dims) && heatmaps.dims.length === 4 && heatmaps.data) {
          const [, numKps, hh, hw] = heatmaps.dims;
          const kps = vitposeHelpers.decodeVitPoseHeatmaps(
            heatmaps.data,
            numKps,
            hh,
            hw,
            cropInfo.cropBox,
            0,
          );
          detections = detections.map((d, j) =>
            j === idx ? vitposeHelpers.mergeRefinedKeypoints(d, kps) : d,
          );
        }
        for (const v of Object.values(vitOut)) {
          if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
        }
      }
    }

    const pose = poseScoring.evaluatePoseAndFraming(
      detections,
      decoded.width,
      decoded.height,
      decoded.rgba,
    );
    const sharp = pose.primarySubjectBox
      ? poseScoring.evaluatePlayerSharpnessOnRgba(
          decoded.rgba,
          decoded.width,
          decoded.height,
          pose.primarySubjectBox,
          pose.eyeFocusBox,
          pose.primaryKeypoints ?? [],
          pose.eyesVisible,
          pose.framingType,
        )
      : {};
    const layer2 = {
      ...pose,
      playerSharpnessScore: sharp.playerSharpnessScore,
      headSharpnessScore: sharp.headSharpnessScore,
      eyeDetailScore: sharp.eyeDetailScore,
      torsoSharpnessScore: sharp.torsoSharpnessScore,
      subjectFocusRatio: sharp.subjectFocusRatio,
      playerFocusQuality: sharp.playerFocusQuality,
      playerSharpnessChecked: true,
    };

    const record = {
      id,
      sessionId: "offline_eval",
      fileName: `${id}${ext}`,
      stemKey: id,
      relativePath: `${id}${ext}`,
      hasRaw: false,
      hasJpg: true,
      fileSize: decoded.fileSize,
      lastModified: decoded.mtimeMs,
      exif,
      burstId: id,
      burstIndex: 0,
      burstSize: 1,
      isBurstLeader: true,
      stageStatus: "layer2_scored",
      layer1,
      layer2,
      layer3: null,
      matchedPlayers: [],
      manualJerseyNumber: null,
      manualPlayerName: null,
      operatorDecision: "none",
      starRating: 0,
      sharpnessSubScore: 0,
      faceEyeSubScore: 0,
      movementSubScore: 0,
      framingSubScore: 0,
      editorialSubScore: 0,
      finalScore: 0,
      globalRank: 0,
      selectedForGame: false,
      selectionRank: null,
      selectionReason: "not_selected",
    };

    if (runSiglip) {
      const blob = new Blob([readFileSync(filePath)], { type: "image/jpeg" });
      const siglip = await inferenceStack.runSiglipZeroShot(
        blob,
        types.DEFAULT_PIPELINE_CONFIG.siglipModelId,
      );
      record.layer3 = {
        siglipActionScore: siglip.siglipActionScore,
        siglipPortraitScore: siglip.siglipPortraitScore,
        siglipFramingScore: siglip.siglipFramingScore,
        siglipMoments: siglip.siglipMoments,
        siglipPromptVersion: siglip.siglipPromptVersion,
        siglipFallbackReason: siglip.siglipFallbackReason ?? null,
        vlmAnalyzed: false,
        vlmCoolnessScore: null,
        vlmFaceEyesVisible: null,
        detectedPlayers: [],
        caption: "",
        actions: [],
        needsJerseyReview: false,
        modelUsed: null,
      };
      record.stageStatus = "layer3_scored";
    }

    photos.push(record);
  }

  if (typeof poseModel.dispose === "function") await poseModel.dispose();
  if (vitModel && typeof vitModel.dispose === "function") await vitModel.dispose();
  await inferenceStack.unloadAllModels();

  sdScanner.assignBursts(
    photos,
    types.DEFAULT_PIPELINE_CONFIG.burstGapMs,
    types.DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
    types.DEFAULT_PIPELINE_CONFIG.maxSurvivorsPerSubBurst,
  );

  const ranked = portfolioRanker.scoreAndRankAllPhotos(
    photos,
    types.DEFAULT_SCORING_WEIGHTS,
    [],
    portfolioConfig,
    types.DEFAULT_PIPELINE_CONFIG.targetTeamName,
  );

  const halfCap = Math.max(1, Math.round(ranked.photos.length * 0.5));
  const preSiglip50 = new Set(
    recoveryPlanner
      .selectPreSiglipCandidates(ranked.photos, halfCap, 2, {
        minSharpnessGate: portfolioConfig.minSharpnessGate,
      })
      .map((p) => p.id),
  );

  const sharpValues = [];
  const finalValues = [];
  const preSemValues = [];
  let blurryCount = 0;
  let backFocusedCount = 0;

  const byFraming = new Map();
  const byArchetype = new Map();

  for (const p of ranked.photos) {
    const measured = photoAnalysis.measuredPlayerSharpness(p);
    const blurry = photoAnalysis.isPhotoBlurry(p, portfolioConfig.minSharpnessGate);
    if (blurry) blurryCount++;
    if (p.layer2?.playerFocusQuality === "back_focused") backFocusedCount++;
    if (measured !== null) {
      sharpValues.push(measured);
      finalValues.push(p.finalScore);
      preSemValues.push(recoveryPlanner.computePreSemanticPriority(p));
    }

    const framing = p.layer2?.framingType ?? "unknown";
    if (!byFraming.has(framing)) byFraming.set(framing, []);
    byFraming.get(framing).push(p);

    const archetype = p.layer2?.poseArchetype ?? "unknown";
    if (!byArchetype.has(archetype)) byArchetype.set(archetype, []);
    byArchetype.get(archetype).push(p);
  }

  const corrSharpFinal = pearsonCorrelation(sharpValues, finalValues);
  const corrSharpPreSem = pearsonCorrelation(sharpValues, preSemValues);

  console.log("\n## Summary Metrics\n");
  console.log(
    formatMarkdownTable(
      ["Metric", "Value"],
      [
        ["Sampled photos", ranked.photos.length],
        [
          `Blurry gated (gate=${portfolioConfig.minSharpnessGate})`,
          `${blurryCount} (${formatNumber((blurryCount / ranked.photos.length) * 100, 1)}%)`,
        ],
        [
          "back_focused flagged",
          `${backFocusedCount} (${formatNumber((backFocusedCount / ranked.photos.length) * 100, 1)}%)`,
        ],
        ["corr(playerSharpness, finalScore)", formatNumber(corrSharpFinal, 3)],
        ["corr(playerSharpness, preSemPriority)", formatNumber(corrSharpPreSem, 3)],
        ["Median finalScore", formatNumber(median(ranked.photos.map((p) => p.finalScore)), 1)],
      ],
    ),
  );

  console.log("\n## Framing Breakdown\n");
  const framingRows = [...byFraming.entries()]
    .sort((a, b) => b[1].length - a[1].length)
    .map(([framing, list]) => [
      framing,
      list.length,
      formatNumber(median(list.map((p) => photoAnalysis.measuredPlayerSharpness(p) ?? NaN)), 1),
      formatNumber(median(list.map((p) => p.finalScore)), 1),
      `${formatNumber((list.filter((p) => preSiglip50.has(p.id)).length / list.length) * 100, 1)}%`,
    ]);
  console.log(
    formatMarkdownTable(
      ["Framing", "Count", "Med Sharp", "Med Final", "Pre-SigLIP 50% Survival"],
      framingRows,
    ),
  );

  console.log("\n## Pose Archetype Breakdown\n");
  const archetypeRows = [...byArchetype.entries()]
    .sort((a, b) => b[1].length - a[1].length)
    .map(([arch, list]) => [
      arch,
      list.length,
      formatNumber(median(list.map((p) => p.finalScore)), 1),
      `${formatNumber((list.filter((p) => preSiglip50.has(p.id)).length / list.length) * 100, 1)}%`,
      runSiglip
        ? formatNumber(
            median(
              list.map((p) =>
                p.layer3?.siglipMoments
                  ? portfolioRanker.computePeakMomentScore(p.layer3.siglipMoments)
                  : NaN,
              ),
            ),
            1,
          )
        : "—",
    ]);
  console.log(
    formatMarkdownTable(
      ["Archetype", "Count", "Med Final", "Pre-SigLIP 50% Survival", "Med Peak Moment"],
      archetypeRows,
    ),
  );

  if (args.json) {
    writeFileSync(
      String(args.json),
      JSON.stringify(
        {
          sampleCount: ranked.photos.length,
          totalAvailable: allFiles.length,
          poseModelId,
          refineModelId,
          runSiglip,
          minSharpnessGate: portfolioConfig.minSharpnessGate,
          blurryCount,
          backFocusedCount,
          corrSharpFinal,
          corrSharpPreSem,
          framingBreakdown: framingRows,
          archetypeBreakdown: archetypeRows,
        },
        null,
        2,
      ) + "\n",
    );
    console.log(`\nWrote aggregate JSON report to ${args.json}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
