#!/usr/bin/env node
/**
 * Offline Lightweight Jersey OCR Evaluator (`src/lib/jerseyOcr.ts` + TrOCR).
 *
 * Runs live Layer 2 pose detection -> rectified multi-ROI planning -> upright
 * warping -> lightweight OCR inference (`Xenova/trocr-small-printed` by default)
 * -> closed-roster ambiguity gating on local hockey photos (`--dir /Users/peli/pics`).
 *
 * Privacy: prints aggregate metrics and anonymized jersey numbers only — never
 * logs local paths, filenames, or player names.
 */

import { readFileSync } from "node:fs";
import path from "node:path";
import {
  collectImageFiles,
  decodeLocalImage,
  formatNumber,
  mean,
  median,
  parseCliArgs,
  quantile,
  registerSrcTsHooks,
  stratifiedSample,
} from "./eval-lib.mjs";

async function main() {
  const args = parseCliArgs(process.argv.slice(2));
  const dir = String(args.dir || "/Users/peli/pics");
  const rosterPath = String(args.roster || "rosters/14UAA.csv");
  const limit = Math.max(1, Number(args.limit) || 40);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const poseModelId = String(args["pose-model"] || "onnx-community/yolo26n-pose-ONNX");
  const ocrModelId = String(args["ocr-model"] || "onnx-community/Florence-2-base-ft");
  const ocrDtype = String(args["ocr-dtype"] || "q4");
  const poseDtype = String(args["pose-dtype"] || "fp16");

  registerSrcTsHooks();
  const [
    transformers,
    rosterMod,
    inferenceStackMod,
    poseScoringMod,
    partialMod,
    jerseyOcrMod,
    jerseyColorMod,
    typesMod,
  ] = await Promise.all([
    import("@huggingface/transformers"),
    import("../src/lib/roster.ts"),
    import("../src/lib/inferenceStack.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/jerseyRoi.ts"),
    import("../src/lib/jerseyOcr.ts"),
    import("../src/lib/vlmPrompt.ts"),
    import("../src/types.ts"),
  ]);

  const {
    AutoModel,
    AutoProcessor,
    AutoTokenizer,
    Florence2ForConditionalGeneration,
    RawImage,
    pipeline,
  } = transformers;
  const csvText = readFileSync(path.resolve(rosterPath), "utf8");
  const roster = rosterMod.parseRosterCsv(csvText);
  const targetTeam = roster[0]?.team ?? typesMod.DEFAULT_PIPELINE_CONFIG.targetTeamName;
  const allFiles = collectImageFiles(dir);
  const sampled = stratifiedSample(allFiles, limit, dir);

  console.log(
    `Evaluating ${sampled.length} photos (from ${allFiles.length} total), roster=${roster.length} players, pose=${poseModelId}, ocr=${ocrModelId} (${ocrDtype})`,
  );

  const tPoseLoad0 = performance.now();
  const poseProcessor = await AutoProcessor.from_pretrained(poseModelId);
  const poseModel = await AutoModel.from_pretrained(poseModelId, { dtype: poseDtype });
  const poseLoadMs = performance.now() - tPoseLoad0;

  const tOcrLoad0 = performance.now();
  const isFlorence = ocrModelId.toLowerCase().includes("florence-2");
  const isMgpStr = ocrModelId.toLowerCase().includes("mgp-str");
  let ocrPipe = null;
  let flProcessor = null;
  let flTokenizer = null;
  let flModel = null;
  let mgpProcessor = null;
  let mgpModel = null;
  if (isFlorence) {
    [flProcessor, flTokenizer] = await Promise.all([
      AutoProcessor.from_pretrained(ocrModelId),
      AutoTokenizer.from_pretrained(ocrModelId),
    ]);
    flModel = await Florence2ForConditionalGeneration.from_pretrained(ocrModelId, {
      dtype: {
        embed_tokens: "fp16",
        vision_encoder: "fp16",
        encoder_model: ocrDtype,
        decoder_model_merged: ocrDtype,
      },
    });
  } else if (isMgpStr) {
    mgpProcessor = await AutoProcessor.from_pretrained(ocrModelId);
    mgpModel = await AutoModel.from_pretrained(ocrModelId, { dtype: ocrDtype });
  } else {
    ocrPipe = await pipeline("image-to-text", ocrModelId, { dtype: ocrDtype });
  }
  const ocrLoadMs = performance.now() - tOcrLoad0;

  const MGP_VOCAB = [
    "[GO]", "[s]",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
  ];

  function decodeMgpCharLogits(charLogits) {
    const dims = charLogits.dims; // [1, 27, 38]
    const steps = dims[1];
    const classes = dims[2];
    const data = charLogits.data;
    let text = "";
    let probSum = 0;
    let count = 0;
    for (let t = 0; t < steps; t++) {
      const base = t * classes;
      let maxVal = -Infinity;
      let maxIdx = 0;
      for (let c = 0; c < classes; c++) {
        const v = data[base + c];
        if (v > maxVal) {
          maxVal = v;
          maxIdx = c;
        }
      }
      if (maxIdx === 1) break; // [s] EOS
      if (maxIdx === 0) continue; // [GO]
      let sumExp = 0;
      for (let c = 0; c < classes; c++) {
        sumExp += Math.exp(data[base + c] - maxVal);
      }
      const prob = 1 / sumExp;
      text += MGP_VOCAB[maxIdx] ?? "";
      probSum += prob;
      count++;
    }
    return {
      text: text.toUpperCase(),
      confidence: count > 0 ? probSum / count : 0,
    };
  }

  console.log(
    `Loaded pose in ${formatNumber(poseLoadMs, 0)} ms, OCR in ${formatNumber(ocrLoadMs, 0)} ms`,
  );

  const poseLatencies = [];
  const ocrLatencies = [];
  const roiCallsPerFrame = [];
  const escalationCounts = new Map();
  const rawTokenCounts = new Map();
  const resolvedNumbers = new Map();

  let framesWithPrimary = 0;
  let framesWithRois = 0;
  let framesResolved = 0;
  let framesResolvedBackOnly = 0;
  let framesWithPartialObs = 0;
  let framesWithAnyDigits = 0;
  let totalRoiCalls = 0;

  for (const filePath of sampled) {
    const decoded = await decodeLocalImage(filePath, maxDim);
    const { width, height, rgba, rawImage } = decoded;

    // Layer 2 Pose
    const tPose0 = performance.now();
    const poseInputs = await poseProcessor(rawImage);
    const pv = poseInputs.pixel_values;
    const reshaped = poseInputs.reshaped_input_sizes?.[0];
    const scaledH = reshaped?.[0] ?? pv?.dims?.[2] ?? height;
    const scaledW = reshaped?.[1] ?? pv?.dims?.[3] ?? width;
    const inputName = poseModel.sessions?.model?.inputNames?.[0];
    const modelInputs = { ...poseInputs };
    if (pv) {
      modelInputs.images = pv;
      modelInputs.pixel_values = pv;
      if (inputName && !(inputName in modelInputs)) modelInputs[inputName] = pv;
    }
    const poseOutputs = await poseModel(modelInputs);
    const detections = inferenceStackMod.decodePoseModelOutputs(
      poseOutputs,
      scaledW,
      scaledH,
      width,
      height,
    );
    for (const v of Object.values(poseOutputs)) {
      if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
    }
    const layer2 = poseScoringMod.evaluatePoseAndFraming(detections, width, height, rgba);
    poseLatencies.push(performance.now() - tPose0);

    if (!layer2.primarySubjectBox || !layer2.primaryKeypoints) {
      escalationCounts.set("no_primary_person", (escalationCounts.get("no_primary_person") ?? 0) + 1);
      continue;
    }
    const primary = { box: layer2.primarySubjectBox, keypoints: layer2.primaryKeypoints };
    framesWithPrimary++;

    const tOcr0 = performance.now();
    const torsoBox = layer2.jerseyCropBox ?? primary.box;
    const tx1 = Math.max(0, Math.floor(torsoBox.x1 * width));
    const ty1 = Math.max(0, Math.floor(torsoBox.y1 * height));
    const tx2 = Math.min(width, Math.ceil(torsoBox.x2 * width));
    const ty2 = Math.min(height, Math.ceil(torsoBox.y2 * height));
    const tw = Math.max(1, tx2 - tx1);
    const th = Math.max(1, ty2 - ty1);
    const torsoRgb = new Uint8ClampedArray(tw * th * 3);
    for (let y = 0; y < th; y++) {
      for (let x = 0; x < tw; x++) {
        const so = ((ty1 + y) * width + (tx1 + x)) * 4;
        const doff = (y * tw + x) * 3;
        torsoRgb[doff] = rgba[so];
        torsoRgb[doff + 1] = rgba[so + 1];
        torsoRgb[doff + 2] = rgba[so + 2];
      }
    }
    const isOpponentTorso =
      jerseyColorMod.isSnoKingTargetTeam(targetTeam) &&
      jerseyColorMod.detectOpponentTorsoFromRgb(torsoRgb, tw, th);
    if (isOpponentTorso) {
      escalationCounts.set("opponent_torso", (escalationCounts.get("opponent_torso") ?? 0) + 1);
      ocrLatencies.push(performance.now() - tOcr0);
      continue;
    }

    const reads = [];
    let resolvedEarly = false;
    let finalInterp = null;
    let frameOcrCalls = 0;

    if (isFlorence) {
      const cropBox = jerseyOcrMod.computePrimaryPlayerOcrCropBox(
        primary.box,
        layer2.jerseyCropBox,
      );
      if (!cropBox) {
        escalationCounts.set("no_rois", (escalationCounts.get("no_rois") ?? 0) + 1);
        ocrLatencies.push(performance.now() - tOcr0);
        continue;
      }
      framesWithRois++;
      const x1 = Math.max(0, Math.floor(cropBox.x1 * width));
      const y1 = Math.max(0, Math.floor(cropBox.y1 * height));
      const x2 = Math.min(width, Math.ceil(cropBox.x2 * width));
      const y2 = Math.min(height, Math.ceil(cropBox.y2 * height));
      const cw = Math.max(1, x2 - x1);
      const ch = Math.max(1, y2 - y1);
      const rgb = new Uint8ClampedArray(cw * ch * 3);
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) {
          const so = ((y1 + y) * width + (x1 + x)) * 4;
          const doff = (y * cw + x) * 3;
          rgb[doff] = rgba[so];
          rgb[doff + 1] = rgba[so + 1];
          rgb[doff + 2] = rgba[so + 2];
        }
      }
      const cropImg = new RawImage(rgb, cw, ch, 3);
      const task = "<OCR_WITH_REGION>";
      const prompts = flProcessor.construct_prompts(task);
      const textInputs = flTokenizer(prompts);
      const visionInputs = await flProcessor(cropImg);
      const genIds = await flModel.generate({ ...textInputs, ...visionInputs, max_new_tokens: 64 });
      const genText = flTokenizer.batch_decode(genIds, { skip_special_tokens: false })[0] ?? "";
      for (const bag of [textInputs, visionInputs, { genIds }]) {
        for (const v of Object.values(bag)) {
          if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
        }
      }
      const parsed = flProcessor.post_process_generation(genText, task, cropImg.size);
      const ocrRegion = parsed[task] ?? {};
      const mapped = jerseyOcrMod.mapFlorenceOcrRegionsToReads(
        ocrRegion.labels ?? [],
        ocrRegion.quad_boxes ?? [],
        cw,
        ch,
      );
      totalRoiCalls++;
      frameOcrCalls = 1;
      for (const r of mapped) {
        reads.push(r);
        const cleanTok = r.text.slice(0, 24) || "<empty>";
        rawTokenCounts.set(cleanTok, (rawTokenCounts.get(cleanTok) ?? 0) + 1);
      }
      finalInterp = jerseyOcrMod.interpretJerseyOcrReads({
        reads,
        targetTeamName: targetTeam,
        roster,
        gameJersey: null,
        modelId: ocrModelId,
        primarySubjectBox: primary.box,
      });
      if (finalInterp.resolved) resolvedEarly = true;
    } else {
      const plans = jerseyOcrMod.planJerseyOcrRois(
        primary.keypoints,
        primary.box,
        layer2.jerseyCropBox,
        width,
        height,
      );
      if (plans.length === 0) {
        escalationCounts.set("no_rois", (escalationCounts.get("no_rois") ?? 0) + 1);
        ocrLatencies.push(performance.now() - tOcr0);
        continue;
      }
      framesWithRois++;

      for (let i = 0; i < plans.length; i++) {
        const plan = plans[i];
        const warped = partialMod.warpRectifiedCropRgba(
          rgba,
          width,
          height,
          plan.roi,
          plan.outWidth,
          plan.outHeight,
        );
        const rgb = new Uint8ClampedArray(plan.outWidth * plan.outHeight * 3);
        for (let p = 0, q = 0; p < warped.length; p += 4, q += 3) {
          rgb[q] = warped[p];
          rgb[q + 1] = warped[p + 1];
          rgb[q + 2] = warped[p + 2];
        }
        const roiImage = new RawImage(rgb, plan.outWidth, plan.outHeight, 3);
        let text = "";
        let charConf = 1;
        if (isMgpStr) {
          const inp = await mgpProcessor(roiImage);
          const out = await mgpModel(inp);
          const dec = decodeMgpCharLogits(out.char_logits);
          for (const v of Object.values(out)) {
            if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
          }
          text = dec.text;
          charConf = dec.confidence;
        } else {
          const out = await ocrPipe(roiImage, {
            max_new_tokens: plan.kind === "nameplate" ? 16 : 8,
          });
          text = (
            Array.isArray(out) && out[0] && typeof out[0].generated_text === "string"
              ? out[0].generated_text
              : ""
          ).trim();
        }
        totalRoiCalls++;
        frameOcrCalls++;
        reads.push({
          kind: plan.kind,
          text,
          roiConfidence: plan.roi.confidence * charConf,
          box: plan.roi.box,
        });

        const cleanTok = `${text.slice(0, 24) || "<empty>"} (${formatNumber(charConf, 2)})`;
        rawTokenCounts.set(cleanTok, (rawTokenCounts.get(cleanTok) ?? 0) + 1);

        if (plan.kind === "back_number" && i === 0 && text.length > 0) {
          const early = jerseyOcrMod.interpretJerseyOcrReads({
            reads,
            targetTeamName: targetTeam,
            roster,
            gameJersey: null,
            modelId: ocrModelId,
            primarySubjectBox: primary.box,
          });
          if (early.resolved) {
            finalInterp = early;
            resolvedEarly = true;
            break;
          }
        }
      }

      if (!finalInterp) {
        finalInterp = jerseyOcrMod.interpretJerseyOcrReads({
          reads,
          targetTeamName: targetTeam,
          roster,
          gameJersey: null,
          modelId: ocrModelId,
          primarySubjectBox: primary.box,
        });
      }
    }

    ocrLatencies.push(performance.now() - tOcr0);
    roiCallsPerFrame.push(frameOcrCalls);

    if (reads.some((r) => jerseyOcrMod.parseOcrJerseyDigits(r.text) !== null)) {
      framesWithAnyDigits++;
    }
    if ((finalInterp.semantic.partialObservations?.length ?? 0) > 0) {
      framesWithPartialObs++;
    }
    if (finalInterp.resolved) {
      framesResolved++;
      if (resolvedEarly) framesResolvedBackOnly++;
      const num = finalInterp.semantic.detectedPlayers[0]?.jerseyNumber ?? "?";
      resolvedNumbers.set(num, (resolvedNumbers.get(num) ?? 0) + 1);
    } else {
      const reason = finalInterp.escalationReason ?? "unknown";
      escalationCounts.set(reason, (escalationCounts.get(reason) ?? 0) + 1);
    }
  }

  console.log("\n=== Jersey OCR Real-Photo Eval Summary ===");
  console.log(`Sampled photos:          ${sampled.length}`);
  console.log(`With primary person:     ${framesWithPrimary} (${formatNumber((100 * framesWithPrimary) / sampled.length, 1)}%)`);
  console.log(`With planned ROIs:       ${framesWithRois} (${formatNumber((100 * framesWithRois) / Math.max(1, framesWithPrimary), 1)}% of primary)`);
  console.log(`Any digits parsed:       ${framesWithAnyDigits} (${formatNumber((100 * framesWithAnyDigits) / Math.max(1, framesWithRois), 1)}% of ROI frames)`);
  console.log(`Resolved by fast OCR:    ${framesResolved} (${formatNumber((100 * framesResolved) / Math.max(1, framesWithRois), 1)}% of ROI frames, ${formatNumber((100 * framesResolved) / sampled.length, 1)}% of all)`);
  console.log(`  - Early exit (1 ROI):  ${framesResolvedBackOnly}`);
  console.log(`Partial obs emitted:     ${framesWithPartialObs}`);
  console.log(`Total OCR ROI calls:     ${totalRoiCalls} (avg ${formatNumber(mean(roiCallsPerFrame), 2)}/frame)`);
  console.log(`Pose latency (ms):       median=${formatNumber(median(poseLatencies), 1)}, p90=${formatNumber(quantile(poseLatencies, 0.9), 1)}, mean=${formatNumber(mean(poseLatencies), 1)}`);
  console.log(`OCR latency (ms):        median=${formatNumber(median(ocrLatencies), 1)}, p90=${formatNumber(quantile(ocrLatencies, 0.9), 1)}, mean=${formatNumber(mean(ocrLatencies), 1)}`);

  console.log("\nEscalation reasons:");
  for (const [k, v] of [...escalationCounts.entries()].sort((a, b) => b[1] - a[1])) {
    console.log(`  ${k}: ${v}`);
  }

  console.log("\nResolved jersey numbers (anonymized counts):");
  for (const [k, v] of [...resolvedNumbers.entries()].sort((a, b) => b[1] - a[1])) {
    console.log(`  #${k}: ${v}`);
  }

  console.log("\nTop 20 raw OCR outputs (across all ROIs):");
  for (const [k, v] of [...rawTokenCounts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 20)) {
    console.log(`  ${JSON.stringify(k)}: ${v}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
