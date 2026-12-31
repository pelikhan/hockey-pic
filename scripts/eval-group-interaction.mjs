#!/usr/bin/env node
/**
 * Local laptop evaluation CLI for multi-player group interaction detection,
 * ranking, burst preservation, and group-aware auto-cropping (`specs/group-interaction.md` §13).
 *
 * Usage:
 *   node scripts/eval-group-interaction.mjs \
 *     --input <photos.json> \
 *     [--annotations <labels.json>] \
 *     [--baseline <baseline-report.json>] \
 *     [--compare-variants] \
 *     [--min-sharpness 52] \
 *     [--json <out.json>] \
 *     [--report <out.md>]
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { registerSrcTsHooks } from "./eval-lib.mjs";

registerSrcTsHooks();

const { computeGroupRankingBonus, fuseGroupSemanticsAndTeam } = await import(
  "../src/lib/groupInteraction.ts"
);
const { computePhotoAutoCrop } = await import("../src/lib/smartCrop.ts");
const { scoreAndRankAllPhotos } = await import("../src/lib/portfolioRanker.ts");
const { DEFAULT_PORTFOLIO_CONFIG, DEFAULT_SCORING_WEIGHTS } = await import("../src/types.ts");

function parseArgs(argv) {
  const opts = {
    input: null,
    annotations: null,
    baseline: null,
    team: null,
    compareVariants: false,
    minSharpness: DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate,
    jsonOut: null,
    reportOut: null,
    help: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--help" || arg === "-h") opts.help = true;
    else if (arg === "--input") opts.input = argv[++i] ?? null;
    else if (arg === "--annotations") opts.annotations = argv[++i] ?? null;
    else if (arg === "--baseline") opts.baseline = argv[++i] ?? null;
    else if (arg === "--team") opts.team = argv[++i] ?? null;
    else if (arg === "--compare-variants") opts.compareVariants = true;
    else if (arg === "--min-sharpness") opts.minSharpness = Number(argv[++i] ?? 52);
    else if (arg === "--json") opts.jsonOut = argv[++i] ?? null;
    else if (arg === "--report") opts.reportOut = argv[++i] ?? null;
  }
  return opts;
}

function inferTargetTeamName(photos, explicitTeam) {
  if (explicitTeam && explicitTeam.trim()) return explicitTeam.trim();
  for (const photo of photos) {
    const target = (photo.matchedPlayers ?? []).find(
      (m) => m.isTargetTeam && typeof m.team === "string" && m.team.trim().length > 0,
    );
    if (target) return target.team.trim();
  }
  return "";
}

function round(value, digits = 3) {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function percentile(sortedAsc, p) {
  if (sortedAsc.length === 0) return 0;
  const idx = Math.min(sortedAsc.length - 1, Math.floor(p * (sortedAsc.length - 1)));
  return sortedAsc[idx];
}

function loadPhotos(filePath) {
  const raw = JSON.parse(readFileSync(filePath, "utf8"));
  if (Array.isArray(raw)) return raw;
  if (Array.isArray(raw.photos)) return raw.photos;
  throw new Error(`Expected an array or { photos: [...] } in ${filePath}`);
}

function loadAnnotations(filePath) {
  if (!filePath) return new Map();
  const raw = JSON.parse(readFileSync(filePath, "utf8"));
  const map = new Map();
  if (Array.isArray(raw)) {
    for (const row of raw) {
      if (row.photoId) map.set(row.photoId, row);
      if (row.fileName) map.set(row.fileName, row);
    }
  } else if (raw && typeof raw === "object") {
    for (const [k, v] of Object.entries(raw)) {
      map.set(k, v);
    }
  }
  return map;
}

function getAnnotation(annotations, photo) {
  return annotations.get(photo.id) ?? annotations.get(photo.fileName) ?? null;
}

function isPositiveGroup(gi) {
  return Boolean(
    gi &&
      gi.subjects.length >= 2 &&
      gi.primaryCategory !== "incidental_group" &&
      gi.primaryCategory !== "unknown",
  );
}

/**
 * Evaluate a single pipeline variant on a set of photos + optional annotations.
 * Variants:
 * - baseline_single_subject: zeroes out group bonus (single-subject baseline)
 * - geometry_only: keeps provisional Stage 1 geometry without semantic/team fusion
 * - full_stage2: runs full Stage 2 fusion + bounded ranking bonus + group auto-crop
 */
export function evaluateVariant(
  photos,
  annotations,
  variant,
  minSharpness = 52,
  targetTeamName = "",
) {
  const effectiveTeam = inferTargetTeamName(photos, targetTeamName);
  const working = photos.map((raw) => {
    const photo = structuredClone(raw);
    if (variant === "baseline_single_subject") {
      if (photo.layer2) {
        photo.layer2 = { ...photo.layer2, groupInteraction: null };
      }
      photo.disableGroupAutoCrop = true;
    } else if (variant === "geometry_only") {
      if (photo.layer3) {
        photo.layer3 = {
          ...photo.layer3,
          siglipGroup: undefined,
          vlmAnalyzed: false,
          detectedPlayers: [],
        };
      }
      photo.teamJersey = undefined;
      photo.matchedPlayers = [];
      if (photo.layer2?.groupInteraction) {
        photo.layer2.groupInteraction = {
          ...photo.layer2.groupInteraction,
          confirmationState: "provisional",
          appliedRankingBonus: 0,
        };
      }
    } else if (variant === "full_stage2" && photo.layer2?.groupInteraction) {
      const fused = fuseGroupSemanticsAndTeam(photo, {
        targetTeamName: effectiveTeam,
        minSharpnessGate: minSharpness,
      });
      if (fused) {
        const bonus = computeGroupRankingBonus(photo, fused, minSharpness, 0);
        photo.layer2.groupInteraction = { ...fused, appliedRankingBonus: bonus };
      }
    }
    return photo;
  });

  const config = { ...DEFAULT_PORTFOLIO_CONFIG, minSharpnessGate: minSharpness };
  const ranked = scoreAndRankAllPhotos(
    working,
    DEFAULT_SCORING_WEIGHTS,
    [],
    config,
    effectiveTeam,
  );

  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  let exactCategoryMatches = 0;
  let annotatedPositive = 0;
  let incidentalTotal = 0;
  let incidentalFalsePositives = 0;
  let cropEvaluated = 0;
  let cropSafe = 0;

  const bonuses = [];
  const categoryCounts = {};
  let groupDetectedCount = 0;

  for (const photo of ranked.photos) {
    const gi = photo.layer2?.groupInteraction;
    const predGroup = isPositiveGroup(gi);
    if (predGroup) {
      groupDetectedCount++;
      const cat = gi.primaryCategory;
      categoryCounts[cat] = (categoryCounts[cat] ?? 0) + 1;
    }
    if (gi) {
      bonuses.push(gi.appliedRankingBonus ?? 0);
    }

    const ann = getAnnotation(annotations, photo);
    if (ann) {
      const explicitBool =
        typeof ann.isGroup === "boolean"
          ? ann.isGroup
          : typeof ann.isGenuineGroup === "boolean"
            ? ann.isGenuineGroup
            : null;
      const truthGroup =
        explicitBool !== null
          ? explicitBool
          : Boolean(ann.category && ann.category !== "incidental_group" && ann.category !== "unknown");
      if (truthGroup) {
        annotatedPositive++;
        if (predGroup) tp++;
        else fn++;
        if (ann.category && gi?.primaryCategory === ann.category) {
          exactCategoryMatches++;
        }
      } else {
        if (predGroup) fp++;
        else tn++;
        if (ann.category === "incidental_group" || explicitBool === false) {
          incidentalTotal++;
          if (predGroup) incidentalFalsePositives++;
        }
      }
    }

    if (predGroup && photo.exif?.width && photo.exif?.height && photo.layer2) {
      cropEvaluated++;
      const crop = computePhotoAutoCrop(photo, "adaptive");
      if (!crop.applied) {
        cropSafe++;
      } else {
        const allInside = gi.subjects.every(
          (s) =>
            s.box.x1 >= crop.rect.x1 - 0.02 &&
            s.box.x2 <= crop.rect.x2 + 0.02 &&
            s.box.y1 >= crop.rect.y1 - 0.02 &&
            s.box.y2 <= crop.rect.y2 + 0.02,
        );
        if (allInside) cropSafe++;
      }
    }
  }

  const positiveBonuses = bonuses.filter((b) => b > 0).sort((a, b) => a - b);
  const topSelected = ranked.selectedPhotos;
  const topSelectedGroupCount = topSelected.filter((p) =>
    isPositiveGroup(p.layer2?.groupInteraction),
  ).length;

  const precision = tp + fp > 0 ? tp / (tp + fp) : null;
  const recall = tp + fn > 0 ? tp / (tp + fn) : null;
  const f1 =
    precision !== null && recall !== null && precision + recall > 0
      ? (2 * precision * recall) / (precision + recall)
      : null;

  return {
    variant,
    totalPhotos: ranked.photos.length,
    groupDetectedCount,
    selectedCount: topSelected.length,
    selectedGroupCount: topSelectedGroupCount,
    selectedGroupShare:
      topSelected.length > 0 ? round(topSelectedGroupCount / topSelected.length, 4) : 0,
    categoryCounts,
    metrics: {
      precision: precision !== null ? round(precision) : null,
      recall: recall !== null ? round(recall) : null,
      f1: f1 !== null ? round(f1) : null,
      exactCategoryAccuracy:
        annotatedPositive > 0 ? round(exactCategoryMatches / annotatedPositive) : null,
      incidentalFalsePositiveRate:
        incidentalTotal > 0 ? round(incidentalFalsePositives / incidentalTotal) : null,
      cropSafetyRate: cropEvaluated > 0 ? round(cropSafe / cropEvaluated) : null,
    },
    bonusDistribution: {
      boostedCount: positiveBonuses.length,
      meanBoosted:
        positiveBonuses.length > 0
          ? round(positiveBonuses.reduce((s, v) => s + v, 0) / positiveBonuses.length, 2)
          : 0,
      p95Boosted: round(percentile(positiveBonuses, 0.95), 2),
      maxBoosted: positiveBonuses.length > 0 ? round(positiveBonuses[positiveBonuses.length - 1], 2) : 0,
    },
    confusion: { tp, fp, fn, tn },
  };
}

function formatMarkdownReport(summary) {
  const lines = [
    "# Group Interaction Evaluation Report",
    "",
    `- **Dataset:** \`${summary.input}\` (${summary.photoCount} photos)`,
    `- **Generated:** ${summary.generatedAt}`,
    "",
    "| Variant | Groups | Selected Share | Precision | Recall | F1 | Incidental FPR | Crop Safety | Max Bonus |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
  ];
  for (const r of summary.variants) {
    const fmt = (v) => (v === null ? "n/a" : `${(v * 100).toFixed(1)}%`);
    lines.push(
      `| ${r.variant} | ${r.groupDetectedCount} | ${(r.selectedGroupShare * 100).toFixed(1)}% | ${fmt(r.metrics.precision)} | ${fmt(r.metrics.recall)} | ${fmt(r.metrics.f1)} | ${fmt(r.metrics.incidentalFalsePositiveRate)} | ${fmt(r.metrics.cropSafetyRate)} | +${r.bonusDistribution.maxBoosted.toFixed(2)} |`,
    );
  }
  if (summary.baselineDelta) {
    lines.push("", "## Baseline Delta", "");
    lines.push(`- F1 delta: ${summary.baselineDelta.f1Delta ?? "n/a"}`);
    lines.push(`- Incidental FPR delta: ${summary.baselineDelta.incidentalFprDelta ?? "n/a"}`);
  }
  return lines.join("\n") + "\n";
}

function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (opts.help || !opts.input) {
    console.log(
      "Usage: node scripts/eval-group-interaction.mjs --input <photos.json> [--annotations <labels.json>] [--baseline <baseline.json>] [--compare-variants] [--min-sharpness 52] [--json <out.json>] [--report <out.md>]",
    );
    process.exit(opts.help ? 0 : 1);
  }
  if (!existsSync(opts.input)) {
    console.error(`Input file not found: ${opts.input}`);
    process.exit(1);
  }

  const photos = loadPhotos(opts.input);
  const annotations = loadAnnotations(opts.annotations);
  const variantNames = opts.compareVariants
    ? ["baseline_single_subject", "geometry_only", "full_stage2"]
    : ["full_stage2"];
  const targetTeamName = inferTargetTeamName(photos, opts.team);
  const variants = variantNames.map((name) =>
    evaluateVariant(photos, annotations, name, opts.minSharpness, targetTeamName),
  );

  let baselineDelta = null;
  if (opts.baseline && existsSync(opts.baseline)) {
    const base = JSON.parse(readFileSync(opts.baseline, "utf8"));
    const basePrimary = base.variants?.[base.variants.length - 1];
    const currPrimary = variants[variants.length - 1];
    if (basePrimary && currPrimary) {
      baselineDelta = {
        f1Delta:
          basePrimary.metrics?.f1 != null && currPrimary.metrics?.f1 != null
            ? round(currPrimary.metrics.f1 - basePrimary.metrics.f1)
            : null,
        incidentalFprDelta:
          basePrimary.metrics?.incidentalFalsePositiveRate != null &&
          currPrimary.metrics?.incidentalFalsePositiveRate != null
            ? round(
                currPrimary.metrics.incidentalFalsePositiveRate -
                  basePrimary.metrics.incidentalFalsePositiveRate,
              )
            : null,
      };
    }
  }

  const summary = {
    input: path.basename(opts.input),
    photoCount: photos.length,
    generatedAt: new Date().toISOString(),
    variants,
    baselineDelta,
  };

  if (opts.jsonOut) {
    mkdirSync(path.dirname(path.resolve(opts.jsonOut)), { recursive: true });
    writeFileSync(opts.jsonOut, JSON.stringify(summary, null, 2) + "\n", "utf8");
  }
  const md = formatMarkdownReport(summary);
  if (opts.reportOut) {
    mkdirSync(path.dirname(path.resolve(opts.reportOut)), { recursive: true });
    writeFileSync(opts.reportOut, md, "utf8");
  }
  console.log(md);
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? "").href) {
  main();
}
