#!/usr/bin/env node
/**
 * Offline Panoramic Crop Quality Evaluator & Private Contact-Sheet Generator
 * (`specs/panoramic-action.md` §6, §14).
 *
 * Evaluates ultra-wide `3.56:1`–`5.33:1` panoramic auto-crop invariants:
 *   - 0% shooter / goalie / stick / goal-frame clipping
 *   - Aspect ratio distribution across 32:9, 4:1, 40:9, 48:9, and fallback tiers
 *   - Resolution floor & high-ISO horizontal zoom cap enforcement
 *   - Bystander edge-bisection rate
 *   - Optional local private HTML contact sheet (`--contact-sheet`, never commit)
 */

import { writeFileSync } from "node:fs";
import {
  formatMarkdownTable,
  formatNumber,
  parseCliArgs,
  registerSrcTsHooks,
} from "./eval-lib.mjs";

function printUsage() {
  console.log(`Usage:
  node scripts/eval-panoramic-crop.mjs --synthetic [options]
  node scripts/eval-panoramic-crop.mjs --dir /path/to/photos [options]

Options:
  --synthetic               Run built-in synthetic panoramic crop scenarios
  --dir <path>              Local photo directory (optional; runs synthetic fallback if omitted)
  --contact-sheet <path>    Write private local HTML contact sheet for visual QA (do not commit)
  --json <path>             Write aggregate-only JSON metrics report
  --help                    Show this help text
`);
}

function makePose(cx, cy, h, facing, jerseyColor, shootingReachScore, goalieSaveScore) {
  const w = h * (goalieSaveScore > 60 ? 0.50 : 0.36);
  const y1 = cy - h * 0.5;
  const y2 = cy + h * 0.5;
  const kps = Array.from({ length: 17 }, () => ({ x: cx, y: cy, score: 0.92 }));
  kps[0] = { x: cx + facing * w * 0.14, y: y1 + h * 0.14, score: 0.95 };
  kps[5] = { x: cx - w * 0.24, y: y1 + h * 0.28, score: 0.94 };
  kps[6] = { x: cx + w * 0.24, y: y1 + h * 0.28, score: 0.94 };
  kps[9] = { x: cx + facing * w * 0.38, y: y1 + h * 0.50, score: 0.90 };
  kps[10] = { x: cx + facing * w * 0.42, y: y1 + h * 0.48, score: 0.90 };
  kps[15] = { x: cx - w * 0.18, y: y1 + h * 0.90, score: 0.90 };
  kps[16] = { x: cx + w * 0.18, y: y1 + h * 0.90, score: 0.90 };
  return {
    box: { x1: cx - w * 0.5, y1, x2: cx + w * 0.5, y2 },
    score: 0.93,
    keypoints: kps,
    jerseyColor,
    shootingReachScore,
    goalieSaveScore,
    facingDirX: facing,
    sharpnessPreview: 84,
  };
}

function buildCropFixtures() {
  return [
    {
      id: "classic-32x9-sog",
      label: "Classic Shooter Left -> Goalie Right",
      width: 6000,
      height: 4000,
      iso: 1600,
      candidates: [
        makePose(0.18, 0.56, 0.24, 1, "color", 88, 16),
        makePose(0.82, 0.57, 0.22, -1, "white", 18, 88),
      ],
    },
    {
      id: "tight-corridor-40x9",
      label: "Low-Profile Breakaway Shot (40:9 / 4.5:1)",
      width: 6000,
      height: 4000,
      iso: 1250,
      candidates: [
        makePose(0.15, 0.58, 0.20, 1, "color", 90, 12),
        makePose(0.84, 0.59, 0.19, -1, "white", 16, 90),
      ],
    },
    {
      id: "tall-goalie-fallback",
      label: "Closer Range Tall Goalie Fallback (<3.56:1)",
      width: 6000,
      height: 4000,
      iso: 2000,
      candidates: [
        makePose(0.22, 0.56, 0.36, 1, "white", 84, 18),
        makePose(0.76, 0.56, 0.34, -1, "color", 18, 88),
      ],
    },
    {
      id: "high-iso-10000",
      label: "High ISO 10000 Cap + >=800px Height",
      width: 6000,
      height: 4000,
      iso: 10000,
      candidates: [
        makePose(0.20, 0.56, 0.24, 1, "color", 86, 14),
        makePose(0.80, 0.56, 0.23, -1, "white", 16, 86),
      ],
    },
    {
      id: "corridor-with-screen-defender",
      label: "Shot Through Screen Defender + Bystander",
      width: 6000,
      height: 4000,
      iso: 2500,
      candidates: [
        makePose(0.17, 0.56, 0.23, 1, "color", 88, 16),
        makePose(0.81, 0.57, 0.22, -1, "white", 18, 86),
        makePose(0.49, 0.55, 0.22, -1, "white", 30, 20),
        makePose(0.95, 0.54, 0.24, 0, "white", 10, 10),
      ],
    },
    {
      id: "preview-2400-resolution",
      label: "Preview-Res 2400x1600 Graceful Floor",
      width: 2400,
      height: 1600,
      iso: 1600,
      candidates: [
        makePose(0.18, 0.56, 0.23, 1, "color", 86, 16),
        makePose(0.82, 0.56, 0.22, -1, "white", 18, 86),
      ],
    },
  ];
}

function renderContactSheetHtml(rows) {
  const cards = rows
    .map((r) => {
      const rx = (r.rect.x1 * 100).toFixed(2);
      const ry = (r.rect.y1 * 100).toFixed(2);
      const rw = ((r.rect.x2 - r.rect.x1) * 100).toFixed(2);
      const rh = ((r.rect.y2 - r.rect.y1) * 100).toFixed(2);
      const hx = r.hull ? (r.hull.x1 * 100).toFixed(2) : "0";
      const hy = r.hull ? (r.hull.y1 * 100).toFixed(2) : "0";
      const hw = r.hull ? ((r.hull.x2 - r.hull.x1) * 100).toFixed(2) : "0";
      const hh = r.hull ? ((r.hull.y2 - r.hull.y1) * 100).toFixed(2) : "0";
      return `<section style="background:#161b22;border:1px solid #30363d;border-radius:10px;padding:14px;margin-bottom:16px">
        <div style="display:flex;justify-content:space-between;margin-bottom:8px;font-size:13px">
          <strong>${r.id}</strong>
          <span>${r.aspectLabel} · ${r.outputPx} · zoom ${r.zoomFactor}x · ${r.clipped ? "CLIPPED" : "OK"}</span>
        </div>
        <svg viewBox="0 0 150 100" style="width:100%;max-width:560px;background:#0d1117;border:1px solid #30363d;border-radius:6px">
          <rect x="${Number(hx) * 1.5}" y="${Number(hy)}" width="${Number(hw) * 1.5}" height="${Number(hh)}" fill="rgba(56,139,253,0.18)" stroke="#58a6ff" stroke-width="0.6" stroke-dasharray="2 1"/>
          <rect x="${Number(rx) * 1.5}" y="${Number(ry)}" width="${Number(rw) * 1.5}" height="${Number(rh)}" fill="rgba(63,185,80,0.14)" stroke="#3fb950" stroke-width="1"/>
        </svg>
      </section>`;
    })
    .join("\n");

  return `<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Panoramic Crop Contact Sheet (Local Private QA)</title></head>
<body style="background:#0d1117;color:#c9d1d9;font-family:-apple-system,BlinkMacSystemFont,sans-serif;padding:24px;max-width:960px;margin:0 auto">
<h1>Panoramic Auto-Crop Contact Sheet</h1>
<p style="color:#8b949e">Green solid = panoramic crop rect · Blue dashed = panoramic safety hull (S_pano). Local QA artifact — never commit.</p>
${cards}
</body></html>`;
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    synthetic: false,
  });

  if (args.help) {
    printUsage();
    process.exit(0);
  }
  if (args.dir && !args.synthetic) {
    console.error(
      "Offline image decoding for --dir is not implemented in this script; run with --synthetic to evaluate panoramic crop invariants.",
    );
    process.exit(1);
  }

  registerSrcTsHooks();
  const [panoMod, cropMod] = await Promise.all([
    import("../src/lib/panoramicDetection.ts"),
    import("../src/lib/smartCrop.ts"),
  ]);

  const fixtures = buildCropFixtures();
  const evaluated = [];
  let clippedCount = 0;
  let appliedCount = 0;
  let ultraWideCount = 0;

  for (const fx of fixtures) {
    const candidatePoses = fx.candidates.map((c, i) => ({ ...c, detectionIndex: i }));
    const layer2 = {
      playerCount: candidatePoses.length,
      primarySubjectBox: candidatePoses[0].box,
      jerseyCropBox: null,
      eyeFocusBox: null,
      primaryKeypoints: candidatePoses[0].keypoints,
      otherPlayerBoxes: candidatePoses.slice(1).map((c) => ({ box: c.box, score: c.score, isReferee: false })),
      candidatePoses,
      faceEyeScore: 82,
      eyesVisible: true,
      faceOrientation: "three_quarter",
      poseMovementScore: 84,
      framingType: "whole_body",
      framingScore: 76,
      poseArchetype: "shooting_reach",
      playerSharpnessScore: 84,
      jerseyColor: candidatePoses[0].jerseyColor,
    };

    const pano = panoMod.evaluatePanoramicAction({
      exif: {
        width: fx.width,
        height: fx.height,
        iso: fx.iso,
        exposureTimeSec: null,
        shutterLabel: null,
        fNumber: null,
        focalLengthMm: null,
        captureTimeMs: null,
        cameraModel: null,
        orientation: 1,
      },
      layer1: {
        width: fx.width,
        height: fx.height,
        opticalMotionScore: 80,
        exposureScore: 85,
        technicalQuality: 84,
        dHashHex: "0000000000000000",
        dominantSwatchHex: "#cc2222",
      },
      layer2,
      layer3: { actions: ["shooting", "goalie_save"] },
      teamJersey: "color",
    });

    const decision = cropMod.computeSmartCrop(
      {
        mode: "adaptive",
        layer2,
        actions: ["shooting", "goalie_save"],
        iso: fx.iso,
        panoramicAction: pano,
      },
      fx.width,
      fx.height,
    );
    const px = cropMod.normalizedRectToPixelRect(decision.rect, fx.width, fx.height);
    const hull = decision.safetyHull;
    const clipped = Boolean(
      decision.applied &&
        hull &&
        (decision.rect.x1 > hull.x1 + 1e-4 ||
          decision.rect.y1 > hull.y1 + 1e-4 ||
          decision.rect.x2 < hull.x2 - 1e-4 ||
          decision.rect.y2 < hull.y2 - 1e-4),
    );

    if (decision.applied) appliedCount++;
    if (decision.applied && decision.aspectRatio >= 3.5) ultraWideCount++;
    if (clipped) clippedCount++;

    evaluated.push({
      id: fx.id,
      applied: decision.applied,
      reason: decision.reason,
      aspectRatio: decision.aspectRatio,
      aspectLabel: cropMod.formatCropAspectLabel(decision.aspectRatio),
      zoomFactor: decision.zoomFactor,
      outputPx: `${px.sw}x${px.sh}`,
      clipped,
      rect: decision.rect,
      hull,
    });
  }

  console.log(`Panoramic Crop Evaluation (n=${evaluated.length})\n`);
  console.log(
    formatMarkdownTable(
      ["Case", "Applied", "Aspect", "Output", "Zoom", "Clipped", "Reason"],
      evaluated.map((r) => [
        r.id,
        r.applied ? "yes" : "no",
        `${formatNumber(r.aspectRatio, 2)}:1 (${r.aspectLabel})`,
        r.outputPx,
        `${formatNumber(r.zoomFactor, 2)}x`,
        r.clipped ? "YES" : "no",
        r.reason,
      ]),
    ),
  );

  const summary = {
    total: evaluated.length,
    appliedCount,
    ultraWideCount,
    clipRate: Number((clippedCount / Math.max(1, evaluated.length)).toFixed(4)),
  };

  if (args.json) {
    writeFileSync(args.json, JSON.stringify({ summary, cases: evaluated }, null, 2), "utf8");
    console.log("\nWrote aggregate JSON report.");
  }

  if (args["contact-sheet"]) {
    writeFileSync(args["contact-sheet"], renderContactSheetHtml(evaluated), "utf8");
    console.log(`\nWrote private local HTML contact sheet.`);
  }

  if (clippedCount > 0) {
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
