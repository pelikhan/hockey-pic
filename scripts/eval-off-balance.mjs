#!/usr/bin/env node
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { collectImageFiles, formatMarkdownTable, formatNumber, loadEvalLabelsFromDir, quantile, registerSrcTsHooks, stratifiedSample } from "./eval-lib.mjs";

registerSrcTsHooks();
const { DEFAULT_PIPELINE_CONFIG, DEFAULT_PORTFOLIO_CONFIG } = await import("../src/types.ts");
const { toOffBalanceLabelsMap } = await import("../src/lib/evalLabels.ts");
const {
  evaluateOffBalance,
  offBalanceCue,
  OFF_BALANCE_HAZARD_INJURY,
  OFF_BALANCE_MAX_FOUL,
  OFF_BALANCE_MAX_INJURY,
  OFF_BALANCE_MIN_LOSS_OF_CONTROL,
} = await import("../src/lib/offBalance.ts");
const { isPhotoBlurry } = await import("../src/lib/photoAnalysis.ts");

const usage = `node scripts/eval-off-balance.mjs --dir <photos> [--limit 120]
  [--pose-only] [--pose-model <id>] [--refine <id|none>] [--min-sharpness <n>]
  [--rtmo-onnx <640px-model.onnx>] [--labels <labels.json> | --exif-labels] [--json <report.json>]`;

const ACTION_VETOES = new Set(["goalie_save", "celebration", "battle", "shooting"]);

function round1(value) {
  return value == null || !Number.isFinite(value) ? null : Math.round(value * 10) / 10;
}

function summarizeAxis(values) {
  if (!values.length) return null;
  return {
    min: round1(quantile(values, 0)),
    p25: round1(quantile(values, 0.25)),
    median: round1(quantile(values, 0.5)),
    p75: round1(quantile(values, 0.75)),
    p90: round1(quantile(values, 0.9)),
    max: round1(quantile(values, 1)),
  };
}

function summarizeBalanceScores(scoresList) {
  const lossOfControl = [];
  const injury = [];
  const foul = [];
  let lossOfControlPass = 0;
  let injuryPass = 0;
  let foulPass = 0;
  let bothSafe = 0;
  let hazardReview = 0;
  for (const s of scoresList) {
    lossOfControl.push(s.lossOfControl);
    injury.push(s.injury);
    foul.push(s.foul);
    if (s.lossOfControl >= OFF_BALANCE_MIN_LOSS_OF_CONTROL) lossOfControlPass++;
    const safeInjury = s.injury >= 0 && s.injury < OFF_BALANCE_MAX_INJURY;
    const safeFoul = s.foul >= 0 && s.foul <= OFF_BALANCE_MAX_FOUL;
    if (safeInjury) injuryPass++;
    if (safeFoul) foulPass++;
    if (safeInjury && safeFoul) bothSafe++;
    if (s.injury >= OFF_BALANCE_HAZARD_INJURY || s.foul > OFF_BALANCE_MAX_FOUL) hazardReview++;
  }
  return {
    count: scoresList.length,
    lossOfControl: summarizeAxis(lossOfControl),
    injury: summarizeAxis(injury),
    foul: summarizeAxis(foul),
    lossOfControlPass,
    injuryPass,
    foulPass,
    bothSafe,
    hazardReview,
  };
}

export function summarize(rows, poseOnly, options = {}) {
  const minSharpnessGate = options.minSharpnessGate ?? DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate;
  const counts = { sampled: rows.length, withPlayers: 0, candidates: 0, possibleContact: 0 };
  const poses = { fall: 0, airborne: 0, bracing: 0, stumble: 0 };
  const matches = poseOnly ? null : { ...poses };
  const gates = poseOnly ? null : {
    noCueClean: 0,
    noCueHazardReview: 0,
    candidateContactReview: 0,
    candidateInjuryReview: 0,
    candidateFoulReview: 0,
    candidateActionVeto: 0,
    candidateLowLossOfControl: 0,
    candidateBlurry: 0,
    matched: 0,
  };
  const allBalanceScores = [];
  const candidateBalanceScores = [];
  const framingCounts = new Map();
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
    const framing = photo.layer2.framingType ?? "unknown";
    if (!framingCounts.has(framing)) {
      framingCounts.set(framing, poseOnly
        ? { sampled: 0, candidates: 0, possibleContact: 0 }
        : { sampled: 0, candidates: 0, possibleContact: 0, withheld: 0, matched: 0 });
    }
    const framingEntry = framingCounts.get(framing);
    framingEntry.sampled++;

    const cue = offBalanceCue(photo);
    if (cue) {
      counts.candidates++;
      poses[cue.kind]++;
      framingEntry.candidates++;
      if (cue.possibleContact) {
        counts.possibleContact++;
        framingEntry.possibleContact++;
      }
    }
    const decision = poseOnly ? null : evaluateOffBalance(photo);
    if (decision === "review") {
      withheld++;
      framingEntry.withheld++;
    }
    const blurry = isPhotoBlurry(photo, minSharpnessGate);
    const match = decision !== null && decision !== "review" && !blurry;
    if (matches && match) {
      matches[decision]++;
      framingEntry.matched++;
    }

    if (!poseOnly) {
      const scene = photo.layer3;
      const obScores = scene?.siglipFallbackReason ? undefined : scene?.siglipMoments?.offBalance;
      if (obScores) {
        allBalanceScores.push(obScores);
        if (cue) candidateBalanceScores.push(obScores);
      }
      if (!cue) {
        if (decision === "review") gates.noCueHazardReview++;
        else gates.noCueClean++;
      } else if (match) {
        gates.matched++;
      } else if (decision === "review") {
        if (cue.possibleContact) gates.candidateContactReview++;
        else if (obScores) {
          if (!(obScores.injury >= 0 && obScores.injury < OFF_BALANCE_MAX_INJURY)) {
            gates.candidateInjuryReview++;
          }
          if (!(obScores.foul >= 0 && obScores.foul <= OFF_BALANCE_MAX_FOUL)) {
            gates.candidateFoulReview++;
          }
        }
      } else if (decision === null) {
        if (scene?.actions?.some((a) => ACTION_VETOES.has(a))) gates.candidateActionVeto++;
        else gates.candidateLowLossOfControl++;
      } else if (blurry) {
        gates.candidateBlurry++;
      }
    }

    // Pose-only recall measures candidate generation, never safety or shareability.
    const detected = poseOnly ? Boolean(cue) : match;
    if (["off_balance", "controlled", "unsafe"].includes(label)) {
      recordLabel(labels, label, detected);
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
    ...counts,
    poses,
    matches,
    withheld: poseOnly ? null : withheld,
    gates,
    siglipStats: poseOnly ? null : {
      all: summarizeBalanceScores(allBalanceScores),
      candidates: summarizeBalanceScores(candidateBalanceScores),
    },
    byFraming: Object.fromEntries(
      [...framingCounts].sort(([a], [b]) => a.localeCompare(b)),
    ),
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
    "pose-only": { type: "boolean", default: false },
    "pose-model": { type: "string" },
    refine: { type: "string" },
    "min-sharpness": { type: "string" },
    "rtmo-onnx": { type: "string" },
    labels: { type: "string" },
    "exif-labels": { type: "boolean", default: false },
    json: { type: "string" }, help: { type: "boolean" },
  } });
  if (args.help) return console.log(usage);
  const limit = Number(args.limit);
  if (!args.dir || !Number.isSafeInteger(limit) || limit < 1) throw new Error(usage);
  const minSharpnessGate = args["min-sharpness"] !== undefined
    ? Number(args["min-sharpness"])
    : DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate;
  if (!Number.isFinite(minSharpnessGate) || minSharpnessGate < 0) throw new Error(usage);
  const files = stratifiedSample(collectImageFiles(args.dir), limit, args.dir);
  if (!files.length) throw new Error("No supported images found.");
  let labels = {};
  if (args.labels) {
    labels = JSON.parse(readFileSync(args.labels, "utf8"));
  } else if (args["exif-labels"]) {
    const loaded = await loadEvalLabelsFromDir(args.dir, files);
    labels = toOffBalanceLabelsMap(loaded.entries);
  }
  if (!labels || Array.isArray(labels) || typeof labels !== "object" ||
    Object.values(labels).some(v => !["off_balance", "controlled", "unsafe"].includes(v))) {
    throw new Error("Expected relative image paths mapped to off_balance, controlled or unsafe.");
  }

  const { default: sharp } = await import("sharp");
  const { RawImage } = await import("@huggingface/transformers");
  const inference = await import("../src/lib/inferenceStack.ts");
  const config = DEFAULT_PIPELINE_CONFIG;
  const poseOnly = args["pose-only"];
  const poseModelId = args["pose-model"] || config.poseModelId;
  const refineModelId = args.refine !== undefined
    ? (args.refine.toLowerCase() === "none" ? undefined : args.refine)
    : config.poseRefinementModelId;
  const rtmo = args["rtmo-onnx"] ? await localRtmo(args["rtmo-onnx"], inference) : null;
  const rows = [];
  const tStart = performance.now();
  let totalPoseMs = 0;
  let totalSiglipMs = 0;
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
      const tPose = performance.now();
      const layer2 = rtmo
        ? await rtmo.run((await RawImage.fromBlob(preview)).rgb())
        : await inference.runPoseInference(preview, poseModelId, undefined, true, refineModelId);
      totalPoseMs += performance.now() - tPose;
      if (layer2.fallbackReason) throw new Error(`Pose unavailable: ${layer2.fallbackReason}`);
      let layer3 = null;
      if (!poseOnly) {
        const tSig = performance.now();
        const scores = await inference.runSiglipZeroShot(preview, config.siglipModelId);
        totalSiglipMs += performance.now() - tSig;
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
  const elapsedSec = round1((performance.now() - tStart) / 1000);
  const report = {
    mode: poseOnly ? "pose-only" : "pose + SigLIP",
    pose: rtmo ? "local RTMO (no refinement)" : poseModelId,
    refine: rtmo ? "none" : (refineModelId ?? "none"),
    minSharpnessGate,
    thresholds: {
      lossOfControlMin: OFF_BALANCE_MIN_LOSS_OF_CONTROL,
      injuryMax: OFF_BALANCE_MAX_INJURY,
      foulMax: OFF_BALANCE_MAX_FOUL,
      hazardInjury: OFF_BALANCE_HAZARD_INJURY,
    },
    timing: {
      elapsedSec,
      poseMsPerPhoto: round1(totalPoseMs / rows.length),
      siglipMsPerPhoto: poseOnly ? null : round1(totalSiglipMs / rows.length),
    },
    ...summarize(rows, poseOnly, { minSharpnessGate }),
  };
  if ((args.labels || args["exif-labels"]) && !report.labeled) {
    throw new Error("No labels matched the sample.");
  }
  const summaryKeys = [
    "mode", "pose", "refine", "minSharpnessGate", "sampled", "withPlayers",
    "candidates", "possibleContact", "poses", "matches", "withheld", "gates", "timing", "labeled",
  ];
  console.log(formatMarkdownTable(["Metric", "Value"], summaryKeys.map((key) => {
    const value = report[key];
    return [key, value === null ? "not evaluated" : typeof value === "object" ? JSON.stringify(value) : value];
  })));
  if (report.siglipStats) {
    const formatAxisRow = (scope, axis, stats) => [
      scope,
      axis,
      formatNumber(stats?.min),
      formatNumber(stats?.p25),
      formatNumber(stats?.median),
      formatNumber(stats?.p75),
      formatNumber(stats?.p90),
      formatNumber(stats?.max),
    ];
    console.log("\n### SigLIP Balance Score Distributions\n");
    console.log(formatMarkdownTable(
      ["Scope", "Axis", "Min", "P25", "Median", "P75", "P90", "Max"],
      [
        formatAxisRow(`all (n=${report.siglipStats.all.count})`, "lossOfControl", report.siglipStats.all.lossOfControl),
        formatAxisRow(`all (n=${report.siglipStats.all.count})`, "injury", report.siglipStats.all.injury),
        formatAxisRow(`all (n=${report.siglipStats.all.count})`, "foul", report.siglipStats.all.foul),
        formatAxisRow(`candidates (n=${report.siglipStats.candidates.count})`, "lossOfControl", report.siglipStats.candidates.lossOfControl),
        formatAxisRow(`candidates (n=${report.siglipStats.candidates.count})`, "injury", report.siglipStats.candidates.injury),
        formatAxisRow(`candidates (n=${report.siglipStats.candidates.count})`, "foul", report.siglipStats.candidates.foul),
      ],
    ));
  }
  if (args.json) writeFileSync(args.json, `${JSON.stringify(report, null, 2)}\n`);
}

if (import.meta.main) {
  main().catch(error => {
    console.error(error.path ? `File operation failed (${error.code}).` : error.message);
    process.exitCode = 1;
  });
}
