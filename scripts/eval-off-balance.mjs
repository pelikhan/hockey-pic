#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { collectImageFiles, formatMarkdownTable, registerSrcTsHooks, stratifiedSample } from "./eval-lib.mjs";

registerSrcTsHooks();
const { DEFAULT_PIPELINE_CONFIG, DEFAULT_PORTFOLIO_CONFIG } = await import("../src/types.ts");
const { evaluateOffBalance, offBalanceCue } = await import("../src/lib/offBalance.ts");
const { isPhotoBlurry } = await import("../src/lib/photoAnalysis.ts");

const usage = `node scripts/eval-off-balance.mjs --dir <photos> [--limit 120]
  [--pose-only] [--rtmo-onnx <640px-model.onnx>] [--labels <labels.json>] [--json <report.json>]`;

export function summarize(rows, poseOnly) {
  const counts = { sampled: rows.length, withPlayers: 0, candidates: 0, possibleContact: 0 };
  const poses = { fall: 0, airborne: 0, bracing: 0, stumble: 0 };
  const matches = poseOnly ? null : { ...poses };
  const createLabelMetrics = () => ({
    positives: 0, controlled: 0, unsafe: 0,
    truePositives: 0, falsePositives: 0, unsafeMatches: 0,
  });
  const labels = createLabelMetrics();
  const byFraming = new Map();
  const byPose = new Map();
  const recordLabel = (metrics, label, detected) => {
    metrics[label === "off_balance" ? "positives" : label]++;
    if (detected && label === "off_balance") metrics.truePositives++;
    else if (detected) metrics.falsePositives++;
    if (detected && label === "unsafe") metrics.unsafeMatches++;
  };
  let withheld = 0;
  for (const { photo, label } of rows) {
    if (photo.layer2.playerCount) counts.withPlayers++;
    const cue = offBalanceCue(photo);
    if (cue) {
      counts.candidates++;
      poses[cue.kind]++;
      if (cue.possibleContact) counts.possibleContact++;
    }
    const decision = poseOnly ? null : evaluateOffBalance(photo);
    if (decision === "review") withheld++;
    const match = decision !== null && decision !== "review" &&
      !isPhotoBlurry(photo, DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate);
    if (matches && match) matches[decision]++;

    // Pose-only recall measures candidate generation, never safety or shareability.
    const detected = poseOnly ? Boolean(cue) : match;
    if (["off_balance", "controlled", "unsafe"].includes(label)) {
      recordLabel(labels, label, detected);
      const framing = photo.layer2.framingType ?? "unknown";
      const pose = cue?.kind ?? "no_candidate";
      for (const [groups, key] of [[byFraming, framing], [byPose, pose]]) {
        if (!groups.has(key)) groups.set(key, createLabelMetrics());
        recordLabel(groups.get(key), label, detected);
      }
    }
  }
  const finalizeLabels = (metrics) => {
    const predicted = metrics.truePositives + metrics.falsePositives;
    return {
      ...metrics,
      precision: predicted ? metrics.truePositives / predicted : null,
      recall: metrics.positives ? metrics.truePositives / metrics.positives : null,
    };
  };
  const hasLabels = labels.positives + labels.controlled + labels.unsafe > 0;
  return {
    ...counts, poses, matches, withheld: poseOnly ? null : withheld,
    labeled: hasLabels ? {
      ...finalizeLabels(labels),
      byFraming: Object.fromEntries([...byFraming].sort(([a], [b]) => a.localeCompare(b))
        .map(([key, value]) => [key, finalizeLabels(value)])),
      byPose: Object.fromEntries([...byPose].sort(([a], [b]) => a.localeCompare(b))
        .map(([key, value]) => [key, finalizeLabels(value)])),
    } : null,
  };
}

// Standalone OpenMMLab RTMO exports take unnormalized BGR with bottom/right padding.
async function localRtmo(modelPath, inference) {
  const { InferenceSession, Tensor } = await import("onnxruntime-node");
  const { evaluatePoseAndFraming } = await import("../src/lib/poseScoring.ts");
  const session = await InferenceSession.create(modelPath);
  return {
    async run(image) {
      const { width, height } = image;
      const scale = 640 / Math.max(width, height);
      const w = Math.max(1, Math.round(width * scale));
      const h = Math.max(1, Math.round(height * scale));
      const { data } = await image.clone().resize(w, h);
      const plane = 640 * 640;
      const input = new Float32Array(3 * plane).fill(114);
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const src = (y * w + x) * 3;
          const dst = y * 640 + x;
          input[dst] = data[src + 2];
          input[plane + dst] = data[src + 1];
          input[2 * plane + dst] = data[src];
        }
      }
      const tensor = new Tensor("float32", input, [1, 3, 640, 640]);
      const outputs = await session.run({ [session.inputNames[0]]: tensor });
      try {
        if (!outputs.dets || !outputs.keypoints) throw new Error("Expected RTMO dets and keypoints.");
        const poses = inference.decodePoseModelOutputs(outputs, w, h, width, height);
        return evaluatePoseAndFraming(poses, width, height, image.rgba().data);
      } finally {
        tensor.dispose();
        for (const output of Object.values(outputs)) output.dispose();
      }
    },
    close: () => session.release(),
  };
}

async function main() {
  const { values: args } = parseArgs({ options: {
    dir: { type: "string" }, limit: { type: "string", default: "120" },
    "pose-only": { type: "boolean", default: false }, "rtmo-onnx": { type: "string" },
    labels: { type: "string" }, json: { type: "string" }, help: { type: "boolean" },
  } });
  if (args.help) return console.log(usage);
  const limit = Number(args.limit);
  if (!args.dir || !Number.isSafeInteger(limit) || limit < 1) throw new Error(usage);
  const files = stratifiedSample(collectImageFiles(args.dir), limit, args.dir);
  if (!files.length) throw new Error("No supported images found.");
  const labels = args.labels ? JSON.parse(readFileSync(args.labels, "utf8")) : {};
  if (!labels || Array.isArray(labels) || typeof labels !== "object" ||
    Object.values(labels).some(v => !["off_balance", "controlled", "unsafe"].includes(v))) {
    throw new Error("Expected relative image paths mapped to off_balance, controlled or unsafe.");
  }

  const { default: sharp } = await import("sharp");
  const { RawImage } = await import("@huggingface/transformers");
  const inference = await import("../src/lib/inferenceStack.ts");
  const config = DEFAULT_PIPELINE_CONFIG;
  const poseOnly = args["pose-only"];
  const rtmo = args["rtmo-onnx"] ? await localRtmo(args["rtmo-onnx"], inference) : null;
  const rows = [];
  try {
    for (const file of files) {
      let bytes;
      try {
        bytes = await sharp(readFileSync(file)).rotate().resize(768, 768, {
          fit: "inside", withoutEnlargement: true,
        }).jpeg({ quality: 88 }).toBuffer();
      } catch (cause) {
        throw new Error(`Cannot read or decode sample ${rows.length + 1}.`, { cause });
      }
      const preview = new Blob([bytes], { type: "image/jpeg" });
      const layer2 = rtmo
        ? await rtmo.run((await RawImage.fromBlob(preview)).rgb())
        : await inference.runPoseInference(preview, config.poseModelId, undefined, true, config.poseRefinementModelId);
      if (layer2.fallbackReason) throw new Error(`Pose unavailable: ${layer2.fallbackReason}`);
      let layer3 = null;
      if (!poseOnly) {
        const scores = await inference.runSiglipZeroShot(preview, config.siglipModelId);
        if (scores.siglipFallbackReason || !scores.siglipMoments?.offBalance) {
          throw new Error("No SigLIP balance evidence. Use --pose-only for candidate counts only.");
        }
        layer3 = { ...scores, actions: [], vlmAnalyzed: false };
      }
      const key = path.relative(args.dir, file).split(path.sep).join("/");
      rows.push({ photo: { layer2, layer3 }, label: labels[key] });
    }
  } finally {
    await rtmo?.close();
    await inference.unloadAllModels();
  }
  const report = {
    mode: poseOnly ? "pose-only" : "pose + SigLIP",
    pose: rtmo ? "local RTMO (no refinement)" : config.poseModelId,
    ...summarize(rows, poseOnly),
  };
  if (args.labels && !report.labeled) throw new Error("No labels matched the sample.");
  console.log(formatMarkdownTable(["Metric", "Value"], Object.entries(report).map(
    ([key, value]) => [key, value === null ? "not evaluated" : typeof value === "object" ? JSON.stringify(value) : value],
  )));
  if (args.json) writeFileSync(args.json, `${JSON.stringify(report, null, 2)}\n`);
}

if (import.meta.main) {
  main().catch(error => {
    console.error(error.path ? `File operation failed (${error.code}).` : error.message);
    process.exitCode = 1;
  });
}
