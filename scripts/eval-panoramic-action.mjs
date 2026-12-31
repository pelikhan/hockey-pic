#!/usr/bin/env node
/**
 * Offline Panoramic Action Detection, Phase, & Ranking Evaluator
 * (`specs/panoramic-action.md` §14).
 *
 * Supports:
 *   - Real local photo directory + JSONL annotations (`--dir` + `--annotations`)
 *   - Built-in deterministic synthetic validation suite (`--synthetic`)
 *   - Variants V0 (Baseline), V1 (Geometry Only), V2 (Geometry + Sharpness),
 *     V3 (V2 + SigLIP v3), V4 (V3 + Hi-Res ROI Verify), V5 (Full System)
 *
 * Privacy: aggregate metrics only — never writes local paths, filenames, or
 * personal metadata to stdout or `--json` output.
 */

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  formatMarkdownTable,
  formatNumber,
  parseCliArgs,
  registerSrcTsHooks,
} from "./eval-lib.mjs";

const VALID_VARIANTS = new Set(["V0", "V1", "V2", "V3", "V4", "V5", "all"]);
const VALID_PHASES = new Set([
  "approach",
  "windup",
  "release",
  "puck_in_flight",
  "deflection",
  "goalie_reaction",
  "save",
  "goal",
  "aftermath",
  "unknown",
]);
const VALID_PERSPECTIVES = new Set(["offensive", "defensive", "neutral", "opponent_only"]);

function printUsage() {
  console.log(`Usage:
  node scripts/eval-panoramic-action.mjs --dir /path/to/photos --annotations /path/to/pano.jsonl [options]
  node scripts/eval-panoramic-action.mjs --synthetic [options]

Options:
  --dir <path>           Root directory of local hockey photos
  --annotations <path>   Private JSONL file with ground-truth panoramic labels
  --variant <V0..V5|all> Variant(s) to evaluate (default: all)
  --target-jersey <col>  Optional target team jersey color ("color" or "white", default: "color")
  --synthetic            Run on built-in synthetic panoramic evaluation fixtures
  --json <path>          Write aggregate-only JSON metrics report
  --help                 Show this help text
`);
}

function validateAnnotation(row, lineNumber) {
  const errors = [];
  if (typeof row.is_panoramic !== "boolean") {
    errors.push(`line ${lineNumber}: missing boolean is_panoramic`);
  }
  if (row.phase != null && !VALID_PHASES.has(row.phase)) {
    errors.push(`line ${lineNumber}: invalid phase "${row.phase}"`);
  }
  if (row.perspective != null && !VALID_PERSPECTIVES.has(row.perspective)) {
    errors.push(`line ${lineNumber}: invalid perspective "${row.perspective}"`);
  }
  if (
    row.quality_rating != null &&
    (typeof row.quality_rating !== "number" || row.quality_rating < 1 || row.quality_rating > 5)
  ) {
    errors.push(`line ${lineNumber}: quality_rating must be 1..5`);
  }
  return errors;
}

function loadAnnotations(filePath) {
  const raw = readFileSync(filePath, "utf8");
  const rows = [];
  const errors = [];
  for (const [idx, line] of raw.split(/\r?\n/).entries()) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const parsed = JSON.parse(trimmed);
      errors.push(...validateAnnotation(parsed, idx + 1));
      rows.push(parsed);
    } catch (err) {
      errors.push(`line ${idx + 1}: invalid JSON (${err.message})`);
    }
  }
  return { rows, errors };
}

function computePrAuc(scored) {
  // Tie-break negatives before positives so an all-zero baseline never gets an inflated PR-AUC
  const sorted = [...scored].sort((a, b) =>
    b.score !== a.score ? b.score - a.score : Number(a.label) - Number(b.label),
  );
  const totalPos = sorted.filter((x) => x.label).length;
  if (totalPos === 0) return 0;
  let tp = 0;
  let fp = 0;
  let prevRecall = 0;
  let auc = 0;
  for (const item of sorted) {
    if (item.label) tp++;
    else fp++;
    const recall = tp / totalPos;
    const precision = tp / Math.max(1, tp + fp);
    auc += (recall - prevRecall) * precision;
    prevRecall = recall;
  }
  return auc;
}

function spearmanCorrelation(xs, ys) {
  if (xs.length !== ys.length || xs.length < 2) return 0;
  const rank = (arr) => {
    const indexed = arr.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
    const out = new Array(arr.length);
    for (let i = 0; i < indexed.length; ) {
      let j = i;
      while (j + 1 < indexed.length && indexed[j + 1].v === indexed[i].v) j++;
      const avg = (i + j) / 2 + 1;
      for (let k = i; k <= j; k++) out[indexed[k].i] = avg;
      i = j + 1;
    }
    return out;
  };
  const rx = rank(xs);
  const ry = rank(ys);
  const mx = rx.reduce((s, v) => s + v, 0) / rx.length;
  const my = ry.reduce((s, v) => s + v, 0) / ry.length;
  let num = 0;
  let dx = 0;
  let dy = 0;
  for (let i = 0; i < rx.length; i++) {
    const a = rx[i] - mx;
    const b = ry[i] - my;
    num += a * b;
    dx += a * a;
    dy += b * b;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : 0;
}

function makePose(cx, cy, h, facing, jerseyColor, shootingReachScore, goalieSaveScore, sharp = 82) {
  const w = h * (goalieSaveScore > 60 ? 0.50 : 0.36);
  const y1 = cy - h * 0.5;
  const y2 = cy + h * 0.5;
  const kps = Array.from({ length: 17 }, () => ({ x: cx, y: cy, score: 0.9 }));
  kps[0] = { x: cx + facing * w * 0.14, y: y1 + h * 0.14, score: 0.95 };
  kps[5] = { x: cx - w * 0.24, y: y1 + h * 0.28, score: 0.92 };
  kps[6] = { x: cx + w * 0.24, y: y1 + h * 0.28, score: 0.92 };
  kps[9] = { x: cx + facing * w * 0.36, y: y1 + h * 0.52, score: 0.9 };
  kps[10] = { x: cx + facing * w * 0.42, y: y1 + h * 0.50, score: 0.9 };
  kps[15] = { x: cx - w * 0.18, y: y1 + h * 0.90, score: 0.88 };
  kps[16] = { x: cx + w * 0.18, y: y1 + h * 0.90, score: 0.88 };
  return {
    box: { x1: cx - w * 0.5, y1, x2: cx + w * 0.5, y2 },
    score: 0.93,
    keypoints: kps,
    jerseyColor,
    shootingReachScore,
    goalieSaveScore,
    facingDirX: facing,
    sharpnessPreview: sharp,
  };
}

function buildSyntheticFixtures() {
  const baseExif = {
    width: 6000,
    height: 4000,
    iso: 1600,
    shutterSpeed: 1 / 1250,
    aperture: 2.8,
    focalLength: 135,
    capturedAt: null,
    orientation: 1,
  };
  const baseLayer1 = (sharp = 84) => ({
    width: 6000,
    height: 4000,
    sharpnessScore: sharp,
    subjectSharpnessScore: sharp,
    exposureScore: 86,
    noiseScore: 84,
    contrastScore: 82,
    motionBlurRisk: 10,
    highlightClipPct: 1,
    shadowClipPct: 1,
    layer1Score: sharp,
  });

  const makeItem = (id, label, phase, perspective, quality, candidates, extra = {}) => ({
    id,
    label,
    phase,
    perspective,
    quality,
    photo: {
      exif: { ...baseExif, ...(extra.exif ?? {}) },
      layer1: baseLayer1(extra.layer1Sharp ?? 84),
      layer2: {
        playerCount: candidates.length,
        primarySubjectBox: candidates[0]?.box ?? null,
        jerseyCropBox: null,
        eyeFocusBox: null,
        primaryKeypoints: candidates[0]?.keypoints ?? null,
        otherPlayerBoxes: candidates.slice(1).map((c) => ({ box: c.box, score: c.score, isReferee: false })),
        candidatePoses: candidates.map((c, i) => ({ ...c, detectionIndex: i })),
        faceEyeScore: 80,
        eyesVisible: true,
        faceOrientation: "three_quarter",
        poseMovementScore: 84,
        framingType: "whole_body",
        framingScore: 76,
        poseArchetype: extra.poseArchetype ?? "shooting_reach",
        playerSharpnessScore: extra.layer1Sharp ?? 84,
        jerseyColor: candidates[0]?.jerseyColor ?? null,
      },
      layer3: {
        actions: extra.actions ?? ["shooting", "goalie_save"],
        siglipMoments: extra.siglipMoment ?? undefined,
      },
    },
    hiResSharpness: extra.hiResSharpness ?? null,
    burstMotion: extra.burstMotion ?? null,
  });

  return [
    makeItem(
      "syn-off-release",
      true,
      "release",
      "offensive",
      5,
      [
        makePose(0.18, 0.56, 0.24, 1, "color", 88, 15, 86),
        makePose(0.82, 0.57, 0.22, -1, "white", 18, 88, 84),
      ],
      {
        siglipMoment: {
          actionIntensity: 84,
          momentPeakScore: 82,
          goalieActionScore: 78,
          celebrationScore: 10,
          faceoffScore: 8,
          panoShotOnGoalScore: 88,
          panoActionStoryScore: 86,
        },
        hiResSharpness: { shooter: 88, goalie: 86 },
        burstMotion: { shooterWristDeltaTowardGoal: 0.04, goalieLateralDelta: 0.01 },
      },
    ),
    makeItem(
      "syn-def-save",
      true,
      "save",
      "defensive",
      5,
      [
        makePose(0.20, 0.56, 0.23, 1, "white", 84, 18, 82),
        makePose(0.80, 0.58, 0.24, -1, "color", 20, 92, 88),
      ],
      {
        poseArchetype: "goalie_save",
        siglipMoment: {
          actionIntensity: 86,
          momentPeakScore: 84,
          goalieActionScore: 90,
          celebrationScore: 8,
          faceoffScore: 6,
          panoShotOnGoalScore: 86,
          panoActionStoryScore: 88,
        },
        hiResSharpness: { shooter: 83, goalie: 90 },
        burstMotion: { shooterWristDeltaTowardGoal: 0.01, goalieLateralDelta: 0.05 },
      },
    ),
    makeItem(
      "syn-off-windup",
      true,
      "windup",
      "offensive",
      4,
      [
        makePose(0.22, 0.55, 0.25, 1, "color", 82, 16, 80),
        makePose(0.79, 0.56, 0.22, -1, "white", 14, 78, 79),
      ],
      {
        poseArchetype: "shooting_reach",
        siglipMoment: {
          actionIntensity: 78,
          momentPeakScore: 74,
          goalieActionScore: 70,
          celebrationScore: 6,
          faceoffScore: 8,
          panoShotOnGoalScore: 80,
          panoActionStoryScore: 78,
        },
        hiResSharpness: { shooter: 82, goalie: 80 },
      },
    ),
    makeItem(
      "syn-soft-shooter-false-pos",
      false,
      "unknown",
      "neutral",
      2,
      [
        makePose(0.18, 0.56, 0.24, 1, "color", 84, 15, 78),
        makePose(0.82, 0.56, 0.22, -1, "white", 18, 86, 82),
      ],
      {
        siglipMoment: {
          actionIntensity: 72,
          momentPeakScore: 70,
          goalieActionScore: 74,
          celebrationScore: 6,
          faceoffScore: 10,
          panoShotOnGoalScore: 74,
          panoActionStoryScore: 70,
        },
        hiResSharpness: { shooter: 30, goalie: 84 },
      },
    ),
    makeItem(
      "syn-faceoff-neg",
      false,
      "unknown",
      "neutral",
      1,
      [
        makePose(0.46, 0.56, 0.28, 1, "color", 24, 18, 84),
        makePose(0.54, 0.56, 0.28, -1, "white", 24, 18, 84),
      ],
      {
        actions: ["faceoff"],
        poseArchetype: "gliding_upright",
        siglipMoment: {
          actionIntensity: 50,
          momentPeakScore: 48,
          goalieActionScore: 12,
          celebrationScore: 5,
          faceoffScore: 90,
          panoShotOnGoalScore: 18,
          panoActionStoryScore: 22,
        },
      },
    ),
    makeItem(
      "syn-back-to-back-neg",
      false,
      "unknown",
      "neutral",
      1,
      [
        makePose(0.22, 0.56, 0.24, -1, "color", 30, 12, 82),
        makePose(0.78, 0.56, 0.24, 1, "white", 30, 12, 82),
      ],
      {
        actions: ["skating"],
        poseArchetype: "skating_stride",
        siglipMoment: {
          actionIntensity: 40,
          momentPeakScore: 36,
          goalieActionScore: 10,
          celebrationScore: 5,
          faceoffScore: 8,
          panoShotOnGoalScore: 12,
          panoActionStoryScore: 16,
        },
      },
    ),
    makeItem(
      "syn-team-lineup-neg",
      false,
      "unknown",
      "neutral",
      1,
      [
        makePose(0.18, 0.56, 0.26, 0, "color", 15, 15, 86),
        makePose(0.38, 0.56, 0.26, 0, "color", 15, 15, 86),
        makePose(0.60, 0.56, 0.26, 0, "color", 15, 15, 86),
        makePose(0.82, 0.56, 0.26, 0, "color", 15, 15, 86),
      ],
      {
        actions: ["team"],
        poseArchetype: "gliding_upright",
        siglipMoment: {
          actionIntensity: 20,
          momentPeakScore: 20,
          goalieActionScore: 8,
          celebrationScore: 25,
          faceoffScore: 5,
          panoShotOnGoalScore: 10,
          panoActionStoryScore: 15,
        },
      },
    ),
  ];
}

function evaluateVariant(variant, fixtures, targetJersey, panoMod) {
  const scored = [];
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  let phaseCorrect = 0;
  let phaseTotal = 0;
  let perspCorrect = 0;
  let perspTotal = 0;
  const posScores = [];
  const posRatings = [];

  for (const fx of fixtures) {
    if (variant === "V0") {
      // V0 Baseline: no panoramic detector
      scored.push({ score: 0, label: fx.label });
      if (fx.label) fn++;
      else tn++;
      continue;
    }

    const useSiglip = variant === "V3" || variant === "V4" || variant === "V5";
    const useHiRes = variant === "V4" || variant === "V5";
    const useBurst = variant === "V5";

    const candidatePoses = (fx.photo.layer2?.candidatePoses ?? []).map((c, idx) => ({
      ...c,
      sharpnessHiRes:
        useHiRes && fx.hiResSharpness
          ? idx === 0
            ? fx.hiResSharpness.shooter
            : idx === 1
              ? fx.hiResSharpness.goalie
              : c.sharpnessPreview
          : undefined,
    }));

    const photoInput = {
      ...fx.photo,
      teamJersey: targetJersey ?? undefined,
      layer2: fx.photo.layer2 ? { ...fx.photo.layer2, candidatePoses } : null,
      layer3: {
        ...(fx.photo.layer3 ?? {}),
        siglipMoments: useSiglip ? fx.photo.layer3?.siglipMoments : undefined,
      },
    };

    const analysis = panoMod.evaluatePanoramicAction(photoInput, {
      jointSharpnessMethod: variant === "V1" ? "weighted_mean" : "harmonic_mean",
      burstContext: useBurst ? fx.burstMotion ?? undefined : undefined,
    });

    const rawScore = analysis?.scoreBreakdown?.panoramicScore ?? 0;
    const isSoftRejected =
      useHiRes &&
      analysis?.scoreBreakdown != null &&
      analysis.scoreBreakdown.jointSharpness != null &&
      analysis.scoreBreakdown.jointSharpness < 55;
    const predicted =
      !isSoftRejected &&
      analysis != null &&
      analysis.isCandidate &&
      analysis.confidence >= (variant === "V1" ? 0.35 : 0.45) &&
      rawScore >= 52;

    scored.push({ score: isSoftRejected ? rawScore * 0.4 : rawScore, label: fx.label });
    if (predicted && fx.label) tp++;
    else if (predicted && !fx.label) fp++;
    else if (!predicted && fx.label) fn++;
    else tn++;

    if (fx.label && analysis) {
      if (fx.phase && fx.phase !== "unknown") {
        phaseTotal++;
        if (analysis.phase === fx.phase) phaseCorrect++;
      }
      if (fx.perspective) {
        perspTotal++;
        if (analysis.perspective === fx.perspective) perspCorrect++;
      }
      if (typeof fx.quality === "number") {
        posScores.push(rawScore);
        posRatings.push(fx.quality);
      }
    }
  }

  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const fpr = fp + tn > 0 ? fp / (fp + tn) : 0;

  return {
    variant,
    sampleCount: fixtures.length,
    positives: tp + fn,
    negatives: fp + tn,
    prAuc: Number(computePrAuc(scored).toFixed(4)),
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    falsePositiveRate: Number(fpr.toFixed(4)),
    phaseAccuracy: phaseTotal > 0 ? Number((phaseCorrect / phaseTotal).toFixed(4)) : null,
    perspectiveAccuracy: perspTotal > 0 ? Number((perspCorrect / perspTotal).toFixed(4)) : null,
    rankSpearman: posScores.length >= 2 ? Number(spearmanCorrelation(posScores, posRatings).toFixed(4)) : null,
  };
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    variant: "all",
    "target-jersey": "color",
    synthetic: false,
  });

  if (args.help || (!args.synthetic && (!args.dir || !args.annotations))) {
    printUsage();
    process.exit(args.help ? 0 : 1);
  }

  if (!VALID_VARIANTS.has(args.variant)) {
    console.error(`Invalid --variant "${args.variant}". Expected V0..V5 or all.`);
    process.exit(1);
  }

  registerSrcTsHooks();
  const panoMod = await import("../src/lib/panoramicDetection.ts");

  let fixtures;
  let sourceKind = "synthetic";
  if (args.synthetic) {
    fixtures = buildSyntheticFixtures();
  } else {
    if (!existsSync(args.annotations)) {
      console.error(`Annotations file not found: ${path.basename(args.annotations)}`);
      process.exit(1);
    }
    const { rows, errors } = loadAnnotations(args.annotations);
    if (errors.length > 0) {
      console.error(`Annotation validation failed (${errors.length} errors):`);
      for (const err of errors.slice(0, 10)) console.error(`  - ${err}`);
      process.exit(1);
    }
    sourceKind = "local_annotations";
    const missingPhotos = rows.filter((row) => !row.photo);
    if (missingPhotos.length > 0) {
      console.error(
        `Annotation error: ${missingPhotos.length} row(s) are missing embedded \`photo\` analysis records required for offline evaluation.`,
      );
      process.exit(1);
    }
    fixtures = rows.map((row, idx) => ({
      id: `row-${idx + 1}`,
      label: row.is_panoramic,
      phase: row.phase ?? "unknown",
      perspective: row.perspective ?? "neutral",
      quality: row.quality_rating ?? null,
      photo: row.photo,
      hiResSharpness: row.hiResSharpness ?? null,
      burstMotion: row.burstMotion ?? null,
    }));
  }

  const variants = args.variant === "all" ? ["V0", "V1", "V2", "V3", "V4", "V5"] : [args.variant];
  const reports = variants.map((v) =>
    evaluateVariant(v, fixtures, args["target-jersey"] || null, panoMod),
  );

  const table = formatMarkdownTable(
    ["Variant", "PR-AUC", "F1", "Precision", "Recall", "FPR", "Phase Acc", "Persp Acc", "Spearman"],
    reports.map((r) => [
      r.variant,
      formatNumber(r.prAuc, 3),
      formatNumber(r.f1, 3),
      formatNumber(r.precision, 3),
      formatNumber(r.recall, 3),
      formatNumber(r.falsePositiveRate, 3),
      r.phaseAccuracy == null ? "—" : formatNumber(r.phaseAccuracy, 3),
      r.perspectiveAccuracy == null ? "—" : formatNumber(r.perspectiveAccuracy, 3),
      r.rankSpearman == null ? "—" : formatNumber(r.rankSpearman, 3),
    ]),
  );

  console.log(`Panoramic Action Evaluation (${sourceKind}, n=${fixtures.length})\n`);
  console.log(table);

  if (args.json) {
    writeFileSync(
      args.json,
      JSON.stringify({ sourceKind, sampleCount: fixtures.length, reports }, null, 2),
      "utf8",
    );
    console.log(`\nWrote aggregate JSON report.`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
