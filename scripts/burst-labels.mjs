#!/usr/bin/env node
// Builds burst-boundary labels for scripts/eval-burst-timestamps.mjs.
//   pairs: list adjacent frames in capture order with their gap.
//   build: merge hand labels with timing-only labels into boundaries JSON.
import { existsSync, openAsBlob, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseCliArgs, registerSrcTsHooks } from "./eval-lib.mjs";

const [command, ...rest] = process.argv.slice(2);
const args = parseCliArgs(rest, { "same-max": "120", "split-min": "3000" });
const usage = `Usage:
  node scripts/burst-labels.mjs pairs --dir GAME --out pairs.json
  node scripts/burst-labels.mjs build --pairs pairs.json --visual labels.txt --out boundaries.json [--same-max 120] [--split-min 3000] [--partial]`;

function outsideDir(file, dir) {
  const full = path.resolve(file), root = path.resolve(dir);
  if (full === root || full.startsWith(root + path.sep)) throw new Error("Write outputs outside the photo directory.");
  if (existsSync(full)) throw new Error(`Refusing to overwrite ${path.basename(full)}.`);
  return full;
}

async function pairs() {
  const root = path.resolve(String(args.dir));
  const out = outsideDir(String(args.out), root);
  registerSrcTsHooks();
  const { inspectPhotoContainer } = await import("../src/lib/canonContainer.ts");
  const { orderCapturePhotos, elapsedCaptureTime } = await import("../src/lib/captureTime.ts");
  const files = new Map();
  const visit = (dir) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      if (entry.name.startsWith(".")) continue;
      const full = path.join(dir, entry.name);
      if (entry.isDirectory()) { visit(full); continue; }
      if (!entry.isFile() || !/\.(jpe?g|cr2|cr3)$/i.test(entry.name)) continue;
      const relative = path.relative(root, full).split(path.sep).join("/");
      const stem = relative.replace(/\.[^.]+$/, "").toLowerCase();
      const old = files.get(stem);
      if (!old || (/\.jpe?g$/i.test(relative) && !/\.jpe?g$/i.test(old))) files.set(stem, relative);
    }
  };
  visit(root);
  const photos = [];
  for (const relative of files.values()) {
    const full = path.join(root, relative);
    const inspected = await inspectPhotoContainer(await openAsBlob(full), path.basename(full));
    photos.push({ id: relative, relativePath: relative, fileName: path.basename(full), exif: inspected.exif });
  }
  const ordered = orderCapturePhotos(photos);
  const result = [];
  for (let i = 1; i < ordered.length; i++) {
    result.push({ previous: ordered[i - 1].id, current: ordered[i].id, gapMs: elapsedCaptureTime(ordered[i - 1], ordered[i]) });
  }
  writeFileSync(out, JSON.stringify(result, null, 1) + "\n", { flag: "wx" });
  const buckets = [[120, "0-120"], [300, "121-300"], [600, "301-600"], [1000, "601-1000"], [3000, "1001-3000"], [Infinity, "3001+"]];
  const counts = Object.fromEntries(buckets.map(([, name]) => [name, 0]));
  let unknown = 0;
  for (const pair of result) {
    if (pair.gapMs === null) { unknown++; continue; }
    counts[buckets.find(([max]) => pair.gapMs <= max)[1]]++;
  }
  console.log(JSON.stringify({ photoCount: ordered.length, gapHistogram: counts, unknownGaps: unknown }, null, 2));
}

export function buildBoundaries(pairList, visualText, sameMax, splitMin, partial = false) {
  const visual = new Map();
  for (const line of visualText.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const match = /^(\d+)\s+([SD])$/i.exec(trimmed);
    if (!match) throw new Error(`Invalid label line: ${trimmed}`);
    const index = Number(match[1]);
    if (index >= pairList.length) throw new Error(`Label ${index} is outside the pair list.`);
    if (visual.has(index)) throw new Error(`Duplicate label ${index}.`);
    visual.set(index, match[2].toUpperCase() === "S");
  }
  return pairList.flatMap((pair, index) => {
    if (visual.has(index)) return { previous: pair.previous, current: pair.current, sameBurst: visual.get(index), source: "visual" };
    if (pair.gapMs !== null && pair.gapMs >= 0 && pair.gapMs <= sameMax) {
      return { previous: pair.previous, current: pair.current, sameBurst: true, source: "physical" };
    }
    if (pair.gapMs !== null && pair.gapMs > splitMin) {
      return { previous: pair.previous, current: pair.current, sameBurst: false, source: "physical" };
    }
    if (partial) return [];
    throw new Error(`Pair ${index} (${pair.gapMs ?? "unknown"} ms) needs a visual label.`);
  });
}

function build() {
  const pairList = JSON.parse(readFileSync(String(args.pairs), "utf8"));
  const out = path.resolve(String(args.out));
  if (existsSync(out)) throw new Error(`Refusing to overwrite ${path.basename(out)}.`);
  const sameMax = Number(args["same-max"]), splitMin = Number(args["split-min"]);
  if (!(sameMax >= 0) || !(splitMin > sameMax)) throw new Error("--split-min must exceed --same-max.");
  const boundaries = buildBoundaries(pairList, readFileSync(String(args.visual), "utf8"), sameMax, splitMin, Boolean(args.partial));
  writeFileSync(out, JSON.stringify(boundaries) + "\n", { flag: "wx" });
  const visual = boundaries.filter((b) => b.source === "visual");
  console.log(JSON.stringify({
    boundaries: boundaries.length,
    visual: visual.length,
    visualSplits: visual.filter((b) => !b.sameBurst).length,
    physical: boundaries.length - visual.length,
    unlabelled: pairList.length - boundaries.length,
  }, null, 2));
}

if (import.meta.url === `file://${process.argv[1]}`) {
  if (args.help || !["pairs", "build"].includes(command) ||
      (command === "pairs" && (!args.dir || !args.out)) ||
      (command === "build" && (!args.pairs || !args.visual || !args.out))) {
    console.log(usage);
    process.exit(args.help ? 0 : 1);
  }
  await (command === "pairs" ? pairs() : build());
}
