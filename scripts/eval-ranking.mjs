#!/usr/bin/env node
/**
 * Offline Layer 1 + Layer 2 + optional Layer 3 SigLIP v2 + Layer 4 ranking
 * evaluator for RinkRank.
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
import { compareHockeyVisionRankings, findHockeyVisionGraphs } from "./hockey-vision-eval.mjs";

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
  --hockey-vision <dir>    Run exported hockey-vision-puck/player ONNX graphs from <dir> on the CPU
                           and compare rankings with and without their evidence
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
    canonContainer,
    imageMetrics,
    inferenceStack,
    poseScoring,
    vitposeHelpers,
    groupInteraction,
    panoramicDetection,
    smartCrop,
    sdScanner,
    recoveryPlanner,
    portfolioRanker,
    photoAnalysis,
  ] = await Promise.all([
    import("@huggingface/transformers"),
    import("../src/types.ts"),
    import("../src/lib/canonContainer.ts"),
    import("../src/lib/imageMetrics.ts"),
    import("../src/lib/inferenceStack.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/vitposeRefinement.ts"),
    import("../src/lib/groupInteraction.ts"),
    import("../src/lib/panoramicDetection.ts"),
    import("../src/lib/smartCrop.ts"),
    import("../src/lib/sdScanner.ts"),
    import("../src/pipeline/recoveryPlanner.ts"),
    import("../src/lib/portfolioRanker.ts"),
    import("../src/lib/photoAnalysis.ts"),
  ]);
  const [hockeyDetector, hockeyVisionScoring] = await Promise.all([
    import("../src/lib/hockeyDetector.ts"),
    import("../src/lib/hockeyVisionScoring.ts"),
  ]);

  const { AutoModel, AutoProcessor, RawImage } = transformers;
  const limit = Math.max(1, Number(args.limit) || 200);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const dtype = String(args.dtype || "fp16");
  const poseModelId = String(args["pose-model"] || types.DEFAULT_PIPELINE_CONFIG.poseModelId);
  const rawRefine = args.refine ?? types.DEFAULT_PIPELINE_CONFIG.poseRefinementModelId;
  const refineModelId =
    rawRefine && String(rawRefine).toLowerCase() !== "none" ? String(rawRefine) : null;
  const runSiglip = Boolean(args.siglip);
  const sharpMod = runSiglip ? (await import("sharp")).default : null;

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

  if (refineModelId) {
    const warmImg = new RawImage(new Uint8ClampedArray(64 * 64 * 3), 64, 64, 3);
    await vitposeHelpers.refineDetectionsWithVitPose(
      warmImg,
      [
        {
          box: { x1: 0.2, y1: 0.1, x2: 0.8, y2: 0.9 },
          score: 0.9,
          keypoints: Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, score: 0.5 })),
        },
      ],
      { modelId: refineModelId, maxDetections: 1, gpuOnly: false },
    );
  }
  if (runSiglip && sharpMod) {
    const warmBuf = await sharpMod({
      create: { width: 64, height: 64, channels: 3, background: { r: 180, g: 190, b: 200 } },
    })
      .jpeg({ quality: 85 })
      .toBuffer();
    await inferenceStack.runSiglipZeroShot(
      new Blob([warmBuf], { type: "image/jpeg" }),
      types.DEFAULT_PIPELINE_CONFIG.siglipModelId,
    );
  }

  const hockeyGraphs = args["hockey-vision"] ? findHockeyVisionGraphs(String(args["hockey-vision"])) : [];
  if (args["hockey-vision"] && hockeyGraphs.length === 0) {
    console.error("No hockey-vision-puck.onnx or hockey-vision-player.onnx found in --hockey-vision.");
    process.exit(1);
  }
  const ortNode = hockeyGraphs.length ? await import("onnxruntime-node") : null;
  const hockeySessions = [];
  for (const graph of hockeyGraphs) {
    hockeySessions.push({
      ...graph,
      session: await ortNode.InferenceSession.create(graph.file, { executionProviders: ["cpu"] }),
      totalMs: 0,
    });
  }

  let totalLayer1Ms = 0;
  let totalLayer2Ms = 0;
  let totalSiglipMs = 0;
  let siglipFallbackCount = 0;

  const photos = [];
  const loopStart = performance.now();
  for (let i = 0; i < sampled.length; i++) {
    const before = { l2: totalLayer2Ms, sig: totalSiglipMs, hv: hockeySessions.reduce((a, d) => a + d.totalMs, 0) };
    const filePath = sampled[i];
    const fileBytes = readFileSync(filePath);
    const fileBlob = new Blob([fileBytes], { type: "image/jpeg" });
    const decoded = await decodeLocalImage(filePath, maxDim);
    const id = `eval_${String(i + 1).padStart(5, "0")}`;
    const ext = path.extname(filePath);
    const container = await canonContainer.inspectPhotoContainer(
      fileBlob,
      path.basename(filePath),
    );
    const exif = container.exif;

    const tL1 = performance.now();
    const layer1 = imageMetrics.computeLayer1MetricsFromRgba(
      decoded.rgba,
      decoded.width,
      decoded.height,
      exif,
    );
    totalLayer1Ms += performance.now() - tL1;

    const tL2 = performance.now();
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

    if (refineModelId && detections.length > 0) {
      const dynamicMax = groupInteraction.selectVitPoseMaxDetections(
        detections,
        decoded.width,
        decoded.height,
      );
      const priorityIndices = panoramicDetection.selectPanoramicVitPosePriorityIndices(
        detections,
        decoded.width,
        decoded.height,
      );
      const refined = await vitposeHelpers.refineDetectionsWithVitPose(
        decoded.rawImage,
        detections,
        {
          modelId: refineModelId,
          maxDetections: dynamicMax,
          priorityIndices,
          gpuOnly: false,
        },
      );
      detections = refined.detections;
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

    let updatedGroup = pose.groupInteraction ?? null;
    if (updatedGroup && updatedGroup.subjects.length > 0) {
      const groupOutputs = updatedGroup.subjects.map((sub) => ({
        subjectId: sub.subjectId,
        sharpness: poseScoring.evaluatePlayerSharpnessOnRgba(
          decoded.rgba,
          decoded.width,
          decoded.height,
          sub.box,
          sub.eyeFocusBox,
          sub.keypoints ?? [],
          sub.eyesVisible,
          pose.framingType,
        ),
      }));
      updatedGroup = groupInteraction.applyGroupSubjectSharpness(
        updatedGroup,
        groupOutputs,
        portfolioConfig.minSharpnessGate,
      );
    }
    totalLayer2Ms += performance.now() - tL2;

    const layer2 = {
      ...pose,
      groupInteraction: updatedGroup,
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

    if (runSiglip && sharpMod) {
      const previewJpeg = await sharpMod(decoded.rgba, {
        raw: { width: decoded.width, height: decoded.height, channels: 4 },
      })
        .jpeg({ quality: 88 })
        .toBuffer();
      const previewBlob = new Blob([previewJpeg], { type: "image/jpeg" });
      const tSig = performance.now();
      const siglip = await inferenceStack.runSiglipZeroShot(
        previewBlob,
        types.DEFAULT_PIPELINE_CONFIG.siglipModelId,
      );
      totalSiglipMs += performance.now() - tSig;
      if (siglip.siglipFallbackReason) siglipFallbackCount++;
      record.layer3 = {
        siglipActionScore: siglip.siglipActionScore,
        siglipPortraitScore: siglip.siglipPortraitScore,
        siglipFramingScore: siglip.siglipFramingScore,
        siglipMoments: siglip.siglipMoments,
        siglipGroup: siglip.siglipGroup ?? null,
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

    if (hockeySessions.length) {
      const size = hockeyDetector.HOCKEY_DETECTOR_INPUT_SIZE;
      const input = hockeyDetector.letterboxRgba(decoded.rgba, decoded.width, decoded.height, size);
      let shadow;
      for (const detector of hockeySessions) {
        const tHv = performance.now();
        const { session } = detector;
        const tensor = new ortNode.Tensor("float32", input.data, [1, 3, size, size]);
        const outputs = await session.run({ [session.inputNames[0]]: tensor });
        const output = outputs[session.outputNames[0]];
        const detections = hockeyDetector.decodeHockeyDetections(detector.id, output, {
          sourceWidth: decoded.width,
          sourceHeight: decoded.height,
          scale: input.scale,
          padX: input.padX,
          padY: input.padY,
        });
        detector.totalMs += performance.now() - tHv;
        shadow = hockeyDetector.withHockeyDetections(
          shadow,
          { id: detector.id, url: path.basename(detector.file) },
          detections,
        );
      }
      record.hockeyDetections = shadow;
    }

    photos.push(record);
    const hvMs = hockeySessions.reduce((a, d) => a + d.totalMs, 0) - before.hv;
    const elapsedS = (performance.now() - loopStart) / 1000;
    const etaS = (elapsedS / (i + 1)) * (sampled.length - i - 1);
    process.stderr.write(
      `[${i + 1}/${sampled.length}] pose ${Math.round(totalLayer2Ms - before.l2)} ms` +
        (runSiglip ? `, siglip ${Math.round(totalSiglipMs - before.sig)} ms` : "") +
        (hockeySessions.length ? `, hockey-vision ${Math.round(hvMs)} ms` : "") +
        `; ETA ${Math.round(etaS)} s\n`,
    );
  }
  for (const detector of hockeySessions) await detector.session.release();

  if (typeof poseModel.dispose === "function") await poseModel.dispose();
  await inferenceStack.unloadAllModels();

  const tRank = performance.now();
  sdScanner.assignBursts(
    photos,
    types.DEFAULT_PIPELINE_CONFIG.burstGapMs,
    types.DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
    types.DEFAULT_PIPELINE_CONFIG.maxSurvivorsPerSubBurst,
    types.DEFAULT_PIPELINE_CONFIG.burstSelectionPolicy,
    { minSharpnessGate: portfolioConfig.minSharpnessGate },
  );

  const controlRanked = hockeySessions.length
    ? portfolioRanker.scoreAndRankAllPhotos(
        photos.map((photo) => ({ ...structuredClone(photo), hockeyDetections: undefined })),
        types.DEFAULT_SCORING_WEIGHTS,
        [],
        portfolioConfig,
        types.DEFAULT_PIPELINE_CONFIG.targetTeamName,
      )
    : null;
  const ranked = portfolioRanker.scoreAndRankAllPhotos(
    photos,
    types.DEFAULT_SCORING_WEIGHTS,
    [],
    portfolioConfig,
    types.DEFAULT_PIPELINE_CONFIG.targetTeamName,
  );
  for (const p of ranked.photos) {
    p.autoCrop = smartCrop.computePhotoAutoCrop(p);
  }
  const totalRankMs = performance.now() - tRank;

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
  const n = Math.max(1, ranked.photos.length);
  const panoramicCount = ranked.photos.filter((p) => p.panoramicAction?.isCandidate).length;
  const groupCount = ranked.photos.filter(
    (p) =>
      p.layer2?.groupInteraction != null &&
      p.layer2.groupInteraction.confirmationState !== "rejected",
  ).length;

  console.log("\n## Summary Metrics\n");
  const summaryRows = [
    ["Sampled photos", ranked.photos.length],
    ["Layer 1 avg latency", `${formatNumber(totalLayer1Ms / n, 2)} ms/photo`],
    ["Layer 2 avg latency", `${formatNumber(totalLayer2Ms / n, 2)} ms/photo`],
    ...(runSiglip
      ? [
          ["SigLIP2 avg latency", `${formatNumber(totalSiglipMs / n, 2)} ms/photo`],
          ["SigLIP2 fallbacks", `${siglipFallbackCount} / ${ranked.photos.length}`],
        ]
      : []),
    ["Burst + Rank total", `${formatNumber(totalRankMs, 2)} ms`],
    [
      `Blurry gated (gate=${portfolioConfig.minSharpnessGate})`,
      `${blurryCount} (${formatNumber((blurryCount / n) * 100, 1)}%)`,
    ],
    [
      "back_focused flagged",
      `${backFocusedCount} (${formatNumber((backFocusedCount / n) * 100, 1)}%)`,
    ],
    ["Panoramic candidates", `${panoramicCount} (${formatNumber((panoramicCount / n) * 100, 1)}%)`],
    ["Group interaction candidates", `${groupCount} (${formatNumber((groupCount / n) * 100, 1)}%)`],
    ["corr(playerSharpness, finalScore)", formatNumber(corrSharpFinal, 3)],
    ["corr(playerSharpness, preSemPriority)", formatNumber(corrSharpPreSem, 3)],
    ["Median finalScore", formatNumber(median(ranked.photos.map((p) => p.finalScore)), 1)],
  ];
  console.log(formatMarkdownTable(["Metric", "Value"], summaryRows));

  let hockeyVision = null;
  if (controlRanked) {
    const evidence = new Map(
      ranked.photos.map((p) => [p.id, hockeyVisionScoring.evaluateHockeyVisionEvidence(p)]),
    );
    hockeyVision = {
      detectors: hockeySessions.map((d) => ({ id: d.id, cpuMsPerPhoto: d.totalMs / n })),
      ...compareHockeyVisionRankings(controlRanked.photos, ranked.photos, evidence),
    };
    console.log("\n## Hockey-Vision paired comparison (descriptive, not accuracy)\n");
    console.log(
      formatMarkdownTable(["Metric", "Value"], [
        ...hockeyVision.detectors.map((d) => [`${d.id} CPU latency`, `${formatNumber(d.cpuMsPerPhoto, 1)} ms/photo`]),
        ["Photos with puck bonus", hockeyVision.puckBonusPhotos],
        ["Photos with goalie bonus", hockeyVision.goalieBonusPhotos],
        ["Official-only photos", hockeyVision.officialOnlyPhotos],
        ["Photos whose score changed", hockeyVision.scoreChanged],
        ["Score delta median (min..max)", `${formatNumber(hockeyVision.medianScoreDelta, 2)} (${formatNumber(hockeyVision.minScoreDelta, 2)}..${formatNumber(hockeyVision.maxScoreDelta, 2)})`],
        ["Median / max rank shift", `${formatNumber(hockeyVision.medianAbsRankShift, 0)} / ${formatNumber(hockeyVision.maxAbsRankShift, 0)}`],
        ["Selected without / with", `${hockeyVision.selectedControl} / ${hockeyVision.selectedTreatment}`],
        ["Selected overlap", hockeyVision.selectedOverlap],
        ["Selected added / removed", `${hockeyVision.selectedAdded} / ${hockeyVision.selectedRemoved}`],
        ["Removed as official-only", hockeyVision.selectedRemovedOfficialOnly],
      ]),
    );
  }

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
          avgLayer1Ms: totalLayer1Ms / n,
          avgLayer2Ms: totalLayer2Ms / n,
          avgSiglipMs: runSiglip ? totalSiglipMs / n : null,
          siglipFallbackCount: runSiglip ? siglipFallbackCount : null,
          totalRankMs,
          blurryCount,
          backFocusedCount,
          panoramicCount,
          groupCount,
          corrSharpFinal,
          corrSharpPreSem,
          framingBreakdown: framingRows,
          archetypeBreakdown: archetypeRows,
          hockeyVision,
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
