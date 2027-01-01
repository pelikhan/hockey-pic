#!/usr/bin/env node
import { mkdirSync, openAsBlob, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseCliArgs, registerSrcTsHooks } from "./eval-lib.mjs";

const args = parseCliArgs(process.argv.slice(2), { compare: "timestamp,adaptive,adaptive-ambiguity" });
if (args.help || !args.dir) {
  console.log("Usage: node scripts/eval-burst-timestamps.mjs --dir GAME [--compare timestamp,adaptive,adaptive-ambiguity] [--gaps 450,800,1000] [--visual-hashes] [--labels boundaries.json] [--out RESULTS_DIR]");
  process.exit(args.help ? 0 : 1);
}
const modes = String(args.compare).split(",");
if (modes.some((mode) => !["timestamp", "adaptive", "adaptive-ambiguity"].includes(mode))) {
  throw new Error("Unknown comparison policy.");
}
const gaps = args.gaps === undefined ? [] : String(args.gaps).split(",").map(Number);
if (gaps.some((gap) => !Number.isFinite(gap) || gap <= 0)) throw new Error("Gaps must be positive milliseconds.");
for (const gap of gaps) modes.push(`timestamp@${gap}`);
const root = path.resolve(String(args.dir));
const output = args.out ? path.resolve(String(args.out)) : null;
if (output && (output === root || output.startsWith(root + path.sep))) {
  throw new Error("The results directory must be outside the photo directory.");
}

registerSrcTsHooks();
const { inspectPhotoContainer } = await import("../src/lib/canonContainer.ts");
const { orderCapturePhotos, resolveCaptureTime, compatibleCameraTimes, elapsedCaptureTime } = await import("../src/lib/captureTime.ts");
const { reconstructBursts, describeBurstBoundary, describeCaptureBursts, estimateCaptureCadence } = await import("../src/lib/burstReconstruction.ts");
const visual = args["visual-hashes"] ? await import("@huggingface/transformers") : null;
const metrics = visual ? await import("../src/lib/imageMetrics.ts") : null;

const files = new Map();
function visit(dir) {
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (entry.name.startsWith(".")) continue;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) { visit(full); continue; }
    if (!entry.isFile() || !/\.(jpe?g|cr2|cr3)$/i.test(entry.name)) continue;
    const relative = path.relative(root, full).split(path.sep).join("/");
    const stem = relative.replace(/\.[^.]+$/, "").toLowerCase();
    const old = files.get(stem);
    if (!old || (/\.jpe?g$/i.test(relative) && !/\.jpe?g$/i.test(old.relative))) {
      files.set(stem, { full, relative });
    }
  }
}
visit(root);
const photos = [];
for (const { full, relative } of files.values()) {
  const stat = statSync(full);
  const blob = await openAsBlob(full);
  const inspected = await inspectPhotoContainer(blob, path.basename(full));
  let layer1 = null;
  if (visual) {
    let image = await visual.RawImage.read(inspected.previewBlob);
    if (Math.max(image.width, image.height) > 128) {
      const ratio = 128 / Math.max(image.width, image.height);
      image = await image.resize(Math.max(1, Math.round(image.width * ratio)), Math.max(1, Math.round(image.height * ratio)));
    }
    const rgb = image.rgb();
    const luma = new Uint8Array(rgb.width * rgb.height);
    for (let i = 0; i < luma.length; i++) {
      luma[i] = Math.round(0.299 * rgb.data[i * 3] + 0.587 * rgb.data[i * 3 + 1] + 0.114 * rgb.data[i * 3 + 2]);
    }
    layer1 = { dHashHex: metrics.computeDHashHexFromLuma(luma, rgb.width, rgb.height) };
  }
  photos.push({
    id: relative,
    relativePath: relative,
    fileName: path.basename(full),
    lastModified: stat.mtimeMs,
    exif: inspected.exif,
    layer1,
  });
}
const ordered = orderCapturePhotos(photos);
const indices = new Map(ordered.map((photo, index) => [photo.id, index]));
const labels = args.labels ? JSON.parse(readFileSync(String(args.labels), "utf8")) : null;
if (labels !== null && !Array.isArray(labels)) throw new Error("Labels must be an array of adjacent-frame annotations.");
const annotations = new Map();
let orderingErrors = 0;
for (const label of labels ?? []) {
  if (typeof label.previous !== "string" || typeof label.current !== "string" || typeof label.sameBurst !== "boolean") {
    throw new Error("Each boundary annotation requires previous, current, and sameBurst.");
  }
  const left = indices.get(label.previous), right = indices.get(label.current);
  if (left === undefined || right === undefined || Math.abs(left - right) !== 1) {
    throw new Error("An annotated boundary does not identify adjacent imported photographs.");
  }
  if (right < left) orderingErrors++;
  const index = Math.max(left, right);
  if (annotations.has(index)) throw new Error("Duplicate boundary annotation.");
  annotations.set(index, label);
}

function f1(precision, recall) {
  if (precision === null || recall === null) return null;
  return precision + recall === 0 ? 0 : 2 * precision * recall / (precision + recall);
}
function scoreBoundaries(predicted, selected) {
  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (const [index, label] of selected) {
    const actual = !label.sameBurst, detected = predicted.has(index);
    if (actual && detected) tp++;
    else if (!actual && detected) fp++;
    else if (actual) fn++;
    else tn++;
  }
  const precision = tp + fp ? tp / (tp + fp) : null;
  const recall = tp + fn ? tp / (tp + fn) : null;
  return {
    count: selected.size, precision, recall, f1: f1(precision, recall),
    falseSplitRate: fp + tn ? fp / (fp + tn) : null,
    falseMergeRate: fn + tp ? fn / (fn + tp) : null,
  };
}
function pairMetrics(predicted) {
  if (annotations.size !== Math.max(0, ordered.length - 1) || ordered.length < 2) return null;
  const predictedIds = [], truthIds = [];
  let p = 0, t = 0;
  for (let i = 0; i < ordered.length; i++) {
    if (predicted.has(i)) p++;
    if (i > 0 && !annotations.get(i).sameBurst) t++;
    predictedIds.push(p); truthIds.push(t);
  }
  const predCounts = new Map(), truthCounts = new Map(), intersections = new Map();
  for (let i = 0; i < ordered.length; i++) {
    const a = predictedIds[i], b = truthIds[i], key = `${a}:${b}`;
    predCounts.set(a, (predCounts.get(a) ?? 0) + 1);
    truthCounts.set(b, (truthCounts.get(b) ?? 0) + 1);
    intersections.set(key, (intersections.get(key) ?? 0) + 1);
  }
  const pairs = (map) => [...map.values()].reduce((sum, n) => sum + n * (n - 1) / 2, 0);
  const common = pairs(intersections), pp = pairs(predCounts), tt = pairs(truthCounts);
  const precision = pp ? common / pp : null, recall = tt ? common / tt : null;
  const predictedGroups = new Map(), truthGroups = new Map();
  for (let i = 0; i < ordered.length; i++) {
    const a = predictedIds[i], b = truthIds[i];
    if (!predictedGroups.has(a)) predictedGroups.set(a, []);
    if (!truthGroups.has(b)) truthGroups.set(b, []);
    predictedGroups.get(a).push(i); truthGroups.get(b).push(i);
  }
  const exact = new Set([...predictedGroups.values()].map((group) => group.join(",")));
  return {
    framePairPrecision: precision, framePairRecall: recall, framePairF1: f1(precision, recall),
    exactBurstReconstructionRate: [...truthGroups.values()].filter((group) => exact.has(group.join(","))).length / truthGroups.size,
  };
}

const sourceCounts = {};
let subsecondCount = 0, missingFrameIndications = 0, incompatibleTimePairs = 0, timestampConflicts = 0;
for (const photo of ordered) {
  const time = resolveCaptureTime(photo);
  const source = time.source;
  sourceCounts[source] = (sourceCounts[source] ?? 0) + 1;
  if (time.precisionMs !== null && time.precisionMs < 1000) subsecondCount++;
  if (photo.exif.timestampConflictMs !== undefined) timestampConflicts++;
}
for (let i = 1; i < ordered.length; i++) {
  const prev = ordered[i - 1], curr = ordered[i];
  if (!compatibleCameraTimes(prev, curr)) incompatibleTimePairs++;
  const a = /^(.*?)(\d{4})\.[^.]+$/.exec(prev.fileName);
  const b = /^(.*?)(\d{4})\.[^.]+$/.exec(curr.fileName);
  if (a && b && a[1] === b[1]) {
    const gap = (Number(b[2]) - Number(a[2]) + 10000) % 10000;
    if (gap > 1 && gap < 100) missingFrameIndications++;
  }
}
const report = {
  photoCount: ordered.length,
  visualHashesComputed: Boolean(visual),
  sourceCounts,
  subsecondCount,
  missingFrameIndications,
  incompatibleTimePairs,
  timestampConflicts,
  estimatedCadenceMs: estimateCaptureCadence(ordered),
  annotations: labels === null ? null : { boundaries: annotations.size, orderingErrors },
  policies: {},
};
const predictions = new Map();
for (const mode of modes) {
  const config = mode.startsWith("timestamp@")
    ? { mode: "timestamp", burstGapMs: Number(mode.slice("timestamp@".length)) }
    : { mode: mode === "timestamp" ? "timestamp" : "adaptive", useVisualAmbiguity: mode === "adaptive-ambiguity" };
  const groups = reconstructBursts(ordered, config);
  const details = describeCaptureBursts(ordered, config);
  const boundaryIndices = new Set(groups.slice(1).map((group) => indices.get(group[0].id)));
  predictions.set(mode, boundaryIndices);
  const lengths = {};
  const lengthByPhoto = new Map();
  let uncertainBoundaries = 0;
  const globalCadence = config.mode === "adaptive" ? estimateCaptureCadence(ordered) : null;
  for (const group of groups) {
    lengths[group.length] = (lengths[group.length] ?? 0) + 1;
    for (const photo of group) lengthByPhoto.set(photo.id, group.length);
    for (let i = 1; i < group.length; i++) {
      const local = config.mode === "adaptive"
        ? estimateCaptureCadence(group.slice(Math.max(0, i - 12), i)) ?? globalCadence : null;
      if (describeBurstBoundary(group[i - 1], group[i], config, local).uncertain) uncertainBoundaries++;
    }
  }
  uncertainBoundaries += details.filter((detail) => detail.uncertainBoundary).length;
  const strata = {};
  for (const [index, label] of annotations) {
    const photo = ordered[index];
    const precision = resolveCaptureTime(photo).precisionMs;
    const gap = elapsedCaptureTime(ordered[index - 1], photo);
    const length = lengthByPhoto.get(photo.id);
    const motion = ["pan", "static", "unknown"].includes(label.cameraMotion) ? label.cameraMotion : "unknown";
    const keys = [
      `precision:${precision === null ? "unknown" : precision >= 1000 ? "seconds" : "subsecond"}`,
      `camera:${photo.exif.cameraModel ?? "unknown"}`,
      `motion:${motion}`,
      `cadence:${gap === null ? "unknown" : gap <= 125 ? "fast" : gap <= 350 ? "moderate" : "slow_or_pause"}`,
      `interval:${gap === null ? "unknown" : gap <= 125 ? "0-125" : gap <= 300 ? "126-300" : gap <= 600 ? "301-600" : gap <= 1000 ? "601-1000" : gap <= 2000 ? "1001-2000" : "2001+"}`,
      `labelSource:${typeof label.source === "string" && /^[a-z_-]{1,32}$/.test(label.source) ? label.source : "unspecified"}`,
      `burstLength:${length <= 1 ? "1" : length <= 5 ? "2-5" : length <= 16 ? "6-16" : "17+"}`,
    ];
    for (const key of keys) {
      if (!strata[key]) strata[key] = new Map();
      strata[key].set(index, label);
    }
  }
  report.policies[mode] = {
    burstLengths: lengths,
    uncertainBoundaryCount: uncertainBoundaries,
    uncertainBoundaryRate: ordered.length > 1
      ? uncertainBoundaries / (ordered.length - 1) : null,
    boundaryMetrics: labels === null ? null : scoreBoundaries(boundaryIndices, annotations),
    pairMetrics: labels === null ? null : pairMetrics(boundaryIndices),
    strata: labels === null ? null : Object.fromEntries(Object.entries(strata).map(([key, value]) => [key, scoreBoundaries(boundaryIndices, value)])),
  };
}
report.agreement = {};
for (let i = 0; i < modes.length; i++) {
  for (let j = i + 1; j < modes.length; j++) {
    const a = predictions.get(modes[i]), b = predictions.get(modes[j]);
    let equal = 0;
    for (let k = 1; k < ordered.length; k++) if (a.has(k) === b.has(k)) equal++;
    report.agreement[`${modes[i]}:${modes[j]}`] = ordered.length > 1 ? equal / (ordered.length - 1) : null;
  }
}
const json = JSON.stringify(report, null, 2);
if (output) {
  mkdirSync(output, { recursive: true });
  writeFileSync(path.join(output, "burst-timestamps.json"), json + "\n", { flag: "wx" });
} else {
  console.log(json);
}
