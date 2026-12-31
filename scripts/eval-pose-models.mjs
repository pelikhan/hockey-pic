#!/usr/bin/env node
/**
 * Offline Layer 2 pose model & ViTPose refinement benchmark for Hockey Pic Studio.
 *
 * Uses the live production decoders, pose kinematics, player sharpness, and
 * calibrated ViTPose top-down refinement from `src/lib/` against a stratified
 * sample of local hockey photos. Prints aggregate Markdown tables only (no
 * private filenames or local paths in output by default).
 */

import { writeFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import {
  collectImageFiles,
  decodeLocalImage,
  formatMarkdownTable,
  formatNumber,
  mean,
  median,
  parseCliArgs,
  registerSrcTsHooks,
  stratifiedSample,
} from "./eval-lib.mjs";

const ACTION_ARCHETYPES = new Set([
  "shooting_reach",
  "goalie_save",
  "celebration",
  "collision",
  "falling",
  "flying",
]);

function printUsage() {
  console.log(`Usage:
  node scripts/eval-pose-models.mjs --dir /path/to/photos [options]

Options:
  --dir <path>             Root directory of local hockey photos (required)
  --limit <n>              Stratified photo count (default: 120)
  --max-dim <px>           Longest-edge preview dimension (default: 768)
  --models <id,id,...>     Comma-separated Stage-1 pose models
                           (default: Xenova/yolov8n-pose,Xenova/RTMO-l)
  --dtypes <d,d,...>       Comma-separated dtypes to test (default: fp16)
  --refine <modelId>       Optional Stage-2 ViTPose model
                           (e.g. onnx-community/vitpose-plus-base-ONNX)
  --refine-modes <m,...>   Stage-2 merge modes: none,calibrated,uncalibrated
                           (default: none,calibrated when --refine is set)
  --max-detections <n>     Top-K detections refined by ViTPose (default: 2)
  --json <path>            Write aggregate JSON summary (omits file paths)
  --help                   Show this help text
`);
}

function uncalibratedMerge(original, refined, minRefinedScore = 0.15) {
  const keypoints = Array.from({ length: 17 }, (_, k) => {
    const orig = original.keypoints[k] ?? { x: 0, y: 0, score: 0 };
    const next = refined[k];
    if (
      next &&
      Number.isFinite(next.x) &&
      Number.isFinite(next.y) &&
      Number.isFinite(next.score) &&
      next.score >= minRefinedScore
    ) {
      return {
        x: Math.max(0, Math.min(1, next.x)),
        y: Math.max(0, Math.min(1, next.y)),
        score: Math.max(0, Math.min(1, next.score)),
      };
    }
    return orig;
  });
  return { box: original.box, score: original.score, keypoints };
}

async function runStage1(model, processor, rawImage, decodePoseModelOutputs) {
  const t0 = performance.now();
  const inputs = await processor(rawImage);
  const pixelValues = inputs.pixel_values;
  const reshaped = inputs.reshaped_input_sizes?.[0];
  const scaledHeight = reshaped?.[0] ?? pixelValues?.dims?.[2] ?? rawImage.height;
  const scaledWidth = reshaped?.[1] ?? pixelValues?.dims?.[3] ?? rawImage.width;

  const sessionInputName = model.sessions?.model?.inputNames?.[0];
  const modelInputs = { ...inputs };
  if (pixelValues) {
    modelInputs.images = pixelValues;
    modelInputs.pixel_values = pixelValues;
    if (sessionInputName && !(sessionInputName in modelInputs)) {
      modelInputs[sessionInputName] = pixelValues;
    }
  }
  const outputs = await model(modelInputs);
  const detections = decodePoseModelOutputs(
    outputs,
    scaledWidth,
    scaledHeight,
    rawImage.width,
    rawImage.height,
  );
  for (const val of Object.values(outputs)) {
    if (val && typeof val === "object" && typeof val.dispose === "function") {
      val.dispose();
    }
  }
  return { detections, elapsedMs: performance.now() - t0 };
}

async function runVitPoseOnDetections(
  vitModel,
  vitProcessor,
  rawImage,
  detections,
  maxDetections,
  helpers,
) {
  const {
    computeVitPoseCropBox,
    cropRawImagePixelRect,
    decodeVitPoseHeatmaps,
    selectDetectionsForVitPoseRefinement,
  } = helpers;
  const targetIndices = selectDetectionsForVitPoseRefinement(detections, maxDetections);
  const refinedByIndex = new Map();
  const t0 = performance.now();

  const prepared = [];
  for (const idx of targetIndices) {
    const det = detections[idx];
    if (!det) continue;
    const cropInfo = computeVitPoseCropBox(det.box, rawImage.width, rawImage.height);
    if (!cropInfo) continue;
    const cropped = cropRawImagePixelRect(rawImage, cropInfo.pixelRect);
    if (!cropped) continue;
    prepared.push({ idx, cropBox: cropInfo.cropBox, cropped });
  }

  if (prepared.length === 0) {
    return { refinedByIndex, elapsedMs: performance.now() - t0 };
  }

  let ranBatched = false;
  if (prepared.length > 1) {
    let batchInputs = null;
    let batchOutputs = null;
    try {
      batchInputs = await vitProcessor(prepared.map((item) => item.cropped));
      const pv = batchInputs?.pixel_values;
      if (pv && Array.isArray(pv.dims) && pv.dims[0] === prepared.length) {
        batchOutputs = await vitModel({ pixel_values: pv });
        const heatmaps = batchOutputs.heatmaps ?? Object.values(batchOutputs)[0];
        if (
          heatmaps &&
          Array.isArray(heatmaps.dims) &&
          heatmaps.dims.length === 4 &&
          heatmaps.dims[0] === prepared.length &&
          heatmaps.data
        ) {
          const [, numKps, hh, hw] = heatmaps.dims;
          for (let b = 0; b < prepared.length; b++) {
            const item = prepared[b];
            const kps = decodeVitPoseHeatmaps(
              heatmaps.data,
              numKps,
              hh,
              hw,
              item.cropBox,
              b,
            );
            refinedByIndex.set(item.idx, kps);
          }
          ranBatched = true;
        }
      }
    } catch {
      // Fall back to sequential per-crop inference if batch axis is fixed to 1
    } finally {
      if (batchInputs) {
        for (const val of Object.values(batchInputs)) {
          if (val && typeof val === "object" && typeof val.dispose === "function") {
            val.dispose();
          }
        }
      }
      if (batchOutputs) {
        for (const val of Object.values(batchOutputs)) {
          if (val && typeof val === "object" && typeof val.dispose === "function") {
            val.dispose();
          }
        }
      }
    }
  }

  if (!ranBatched) {
    for (const item of prepared) {
      const inputs = await vitProcessor(item.cropped);
      const outputs = await vitModel({ pixel_values: inputs.pixel_values });
      const heatmaps = outputs.heatmaps ?? Object.values(outputs)[0];
      if (heatmaps && Array.isArray(heatmaps.dims) && heatmaps.dims.length === 4 && heatmaps.data) {
        const [, numKps, hh, hw] = heatmaps.dims;
        const kps = decodeVitPoseHeatmaps(
          heatmaps.data,
          numKps,
          hh,
          hw,
          item.cropBox,
          0,
        );
        refinedByIndex.set(item.idx, kps);
      }
      for (const val of Object.values(inputs)) {
        if (val && typeof val === "object" && typeof val.dispose === "function") {
          val.dispose();
        }
      }
      for (const val of Object.values(outputs)) {
        if (val && typeof val === "object" && typeof val.dispose === "function") {
          val.dispose();
        }
      }
    }
  }

  return { refinedByIndex, elapsedMs: performance.now() - t0 };
}

function summarizeRun(label, dtype, records) {
  const latencies = [];
  const playerCounts = [];
  const bodyKpCounts = [];
  const sharpnesses = [];
  const movements = [];
  const orientations = { frontal: 0, three_quarter: 0, profile: 0, away: 0, unknown: 0 };
  let eyesVisibleCount = 0;
  let actionCount = 0;

  for (const r of records) {
    latencies.push(r.elapsedMs);
    playerCounts.push(r.pose.playerCount);
    if (r.pose.playerCount > 0) {
      const kps = r.pose.primaryKeypoints ?? [];
      let visBody = 0;
      for (let k = 5; k < 17; k++) {
        if ((kps[k]?.score ?? 0) >= 0.25) visBody++;
      }
      bodyKpCounts.push(visBody);
      if (r.pose.eyesVisible) eyesVisibleCount++;
      orientations[r.pose.faceOrientation] = (orientations[r.pose.faceOrientation] ?? 0) + 1;
      if (Number.isFinite(r.sharpness)) sharpnesses.push(r.sharpness);
      movements.push(r.pose.poseMovementScore);
      if (ACTION_ARCHETYPES.has(r.pose.poseArchetype)) actionCount++;
    } else {
      orientations.unknown++;
    }
  }

  const total = records.length || 1;
  return {
    config: label,
    dtype,
    frames: records.length,
    medianMs: median(latencies),
    meanPlayers: mean(playerCounts),
    meanBodyKps: mean(bodyKpCounts),
    eyesVisiblePct: (eyesVisibleCount / total) * 100,
    orientations,
    medianSharpness: median(sharpnesses),
    medianMovement: median(movements),
    actionRatePct: (actionCount / total) * 100,
  };
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    limit: "120",
    "max-dim": "768",
    models: "Xenova/yolov8n-pose,Xenova/RTMO-l",
    dtypes: "fp16",
    "max-detections": "2",
  });

  if (args.help || !args.dir) {
    printUsage();
    process.exit(args.help ? 0 : 1);
  }

  registerSrcTsHooks();
  const [
    transformers,
    inferenceStack,
    poseScoring,
    vitposeHelpers,
  ] = await Promise.all([
    import("@huggingface/transformers"),
    import("../src/lib/inferenceStack.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/vitposeRefinement.ts"),
  ]);

  const { AutoModel, AutoModelForPoseEstimation, AutoProcessor } = transformers;
  const limit = Math.max(1, Number(args.limit) || 120);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const maxDetections = Math.max(1, Number(args["max-detections"]) || 2);
  const models = String(args.models).split(",").map((s) => s.trim()).filter(Boolean);
  const dtypes = String(args.dtypes).split(",").map((s) => s.trim()).filter(Boolean);
  const refineModelId = args.refine ? String(args.refine).trim() : null;
  const refineModes = refineModelId
    ? String(args["refine-modes"] || "none,calibrated")
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean)
    : ["none"];

  const allFiles = collectImageFiles(String(args.dir));
  const sampled = stratifiedSample(allFiles, limit, String(args.dir));
  if (sampled.length === 0) {
    console.error("No image files found under the specified directory.");
    process.exit(1);
  }

  console.log(
    `Decoding ${sampled.length} stratified photos (from ${allFiles.length} total, maxDim=${maxDim}px)...`,
  );
  const frames = [];
  for (const filePath of sampled) {
    frames.push(await decodeLocalImage(filePath, maxDim));
  }

  let vitModel = null;
  let vitProcessor = null;
  if (refineModelId && refineModes.some((m) => m !== "none")) {
    console.log(`Loading Stage-2 refinement model ${refineModelId} (fp16)...`);
    vitProcessor = await AutoProcessor.from_pretrained(refineModelId);
    vitModel = await AutoModelForPoseEstimation.from_pretrained(refineModelId, {
      dtype: "fp16",
    });
  }

  const summaries = [];

  for (const modelId of models) {
    for (const dtype of dtypes) {
      console.log(`Benchmarking ${modelId} (${dtype})...`);
      const processor = await AutoProcessor.from_pretrained(modelId);
      const model = await AutoModel.from_pretrained(modelId, { dtype });

      const modeRecords = new Map(refineModes.map((m) => [m, []]));
      for (const frame of frames) {
        const { detections: stage1Dets, elapsedMs: s1Ms } = await runStage1(
          model,
          processor,
          frame.rawImage,
          inferenceStack.decodePoseModelOutputs,
        );

        let vitResult = null;
        if (vitModel && vitProcessor && refineModes.some((m) => m !== "none")) {
          vitResult = await runVitPoseOnDetections(
            vitModel,
            vitProcessor,
            frame.rawImage,
            stage1Dets,
            maxDetections,
            vitposeHelpers,
          );
        }

        for (const mode of refineModes) {
          let finalDets = stage1Dets;
          let totalMs = s1Ms;
          if (mode !== "none" && vitResult) {
            totalMs += vitResult.elapsedMs;
            finalDets = stage1Dets.map((det, idx) => {
              const refinedKps = vitResult.refinedByIndex.get(idx);
              if (!refinedKps) return det;
              return mode === "uncalibrated"
                ? uncalibratedMerge(det, refinedKps)
                : vitposeHelpers.mergeRefinedKeypoints(det, refinedKps);
            });
          }

          const pose = poseScoring.evaluatePoseAndFraming(
            finalDets,
            frame.width,
            frame.height,
            frame.rgba,
          );
          const sharp = pose.primarySubjectBox
            ? poseScoring.evaluatePlayerSharpnessOnRgba(
                frame.rgba,
                frame.width,
                frame.height,
                pose.primarySubjectBox,
                pose.eyeFocusBox,
                pose.primaryKeypoints ?? [],
                pose.eyesVisible,
                pose.framingType,
              )
            : { playerSharpnessScore: undefined };
          modeRecords.get(mode).push({
            elapsedMs: totalMs,
            pose,
            sharpness: sharp.playerSharpnessScore,
          });
        }
      }

      if (typeof model.dispose === "function") {
        await model.dispose();
      }

      for (const mode of refineModes) {
        const label =
          mode === "none"
            ? modelId
            : `${modelId} + ${refineModelId.split("/").pop()} (${mode})`;
        summaries.push(summarizeRun(label, dtype, modeRecords.get(mode)));
      }
    }
  }

  if (vitModel && typeof vitModel.dispose === "function") {
    await vitModel.dispose();
  }

  console.log("");
  console.log(
    formatMarkdownTable(
      [
        "Configuration",
        "Dtype",
        "Med ms",
        "Players/f",
        "Body KPs",
        "Eyes %",
        "Away",
        "Med Sharp",
        "Med Move",
        "Action %",
      ],
      summaries.map((s) => [
        s.config,
        s.dtype,
        formatNumber(s.medianMs, 1),
        formatNumber(s.meanPlayers, 2),
        formatNumber(s.meanBodyKps, 2),
        `${formatNumber(s.eyesVisiblePct, 1)}%`,
        s.orientations.away,
        formatNumber(s.medianSharpness, 1),
        formatNumber(s.medianMovement, 1),
        `${formatNumber(s.actionRatePct, 1)}%`,
      ]),
    ),
  );

  if (args.json) {
    writeFileSync(
      String(args.json),
      JSON.stringify(
        {
          sampleCount: frames.length,
          totalAvailable: allFiles.length,
          maxDim,
          maxDetections,
          summaries,
        },
        null,
        2,
      ) + "\n",
    );
    console.log(`\nWrote aggregate JSON summary to ${args.json}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
