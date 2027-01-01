#!/usr/bin/env node
/**
 * Reads human-annotated eval labels stored in JPEG EXIF UserComment (tag 0x9286)
 * by Hockey Pic Studio's Labelling Mode.
 *
 * Usage:
 *   node scripts/read-eval-labels.mjs --dir /path/to/eval-suite
 *   node scripts/read-eval-labels.mjs --dir /path/to/eval-suite --json --out /tmp/labels.json
 *   node scripts/read-eval-labels.mjs --dir /path/to/eval-suite --jsonl --out /tmp/labels.jsonl
 *   node scripts/read-eval-labels.mjs --dir /path/to/eval-suite --format off-balance --out /tmp/off-balance-labels.json
 */
import { writeFileSync } from "node:fs";
import path from "node:path";
import {
  formatMarkdownTable,
  loadEvalLabelsFromDir,
  parseCliArgs,
  registerSrcTsHooks,
} from "./eval-lib.mjs";

registerSrcTsHooks();
const { toOffBalanceLabelsMap, EVAL_LABEL_SCHEMA } = await import(
  "../src/lib/evalLabels.ts"
);

const USAGE = `Usage: node scripts/read-eval-labels.mjs --dir <folder> [--json | --jsonl | --format off-balance] [--out <file>]`;

async function main() {
  const args = parseCliArgs(process.argv.slice(2));
  if (args.help || !args.dir || typeof args.dir !== "string") {
    console.log(USAGE);
    process.exit(args.help ? 0 : 1);
  }

  const rootDir = path.resolve(args.dir);
  const { entries, labelsByRelPath, summary } = await loadEvalLabelsFromDir(rootDir);

  if (args.format === "off-balance") {
    const map = toOffBalanceLabelsMap(entries);
    const serialized = `${JSON.stringify(map, null, 2)}\n`;
    if (typeof args.out === "string") {
      writeFileSync(args.out, serialized, "utf8");
      console.log(`Wrote ${Object.keys(map).length} off-balance labels to ${args.out}`);
    } else {
      process.stdout.write(serialized);
    }
    return;
  }

  if (args.jsonl) {
    const lines = [];
    for (const [relativePath, label] of labelsByRelPath.entries()) {
      lines.push(JSON.stringify({ relativePath, ...label }));
    }
    const serialized = lines.length > 0 ? `${lines.join("\n")}\n` : "";
    if (typeof args.out === "string") {
      writeFileSync(args.out, serialized, "utf8");
      console.log(`Wrote ${lines.length} JSONL label records to ${args.out}`);
    } else {
      process.stdout.write(serialized);
    }
    return;
  }

  if (args.json) {
    const payload = {
      schema: EVAL_LABEL_SCHEMA,
      summary,
      labels: Object.fromEntries(labelsByRelPath.entries()),
    };
    const serialized = `${JSON.stringify(payload, null, 2)}\n`;
    if (typeof args.out === "string") {
      writeFileSync(args.out, serialized, "utf8");
      console.log(`Wrote ${labelsByRelPath.size} labels to ${args.out}`);
    } else {
      process.stdout.write(serialized);
    }
    return;
  }

  // Default: privacy-safe aggregate summary table (no private filenames or paths).
  console.log(`# EXIF Eval Labels Summary\n`);
  console.log(
    formatMarkdownTable(
      ["Metric", "Count"],
      [
        ["Total images", summary.total],
        ["Labeled (EXIF)", summary.labeled],
        ["Unlabeled", summary.unlabeled],
        ["Good", summary.verdicts.good],
        ["Bad", summary.verdicts.bad],
        ["Maybe", summary.verdicts.maybe],
      ],
    ),
  );

  const ratingRows = [5, 4, 3, 2, 1]
    .filter((star) => (summary.ratings[star] ?? 0) > 0)
    .map((star) => [`${star}★`, summary.ratings[star]]);
  if (ratingRows.length > 0) {
    console.log(`\n## Quality Ratings\n`);
    console.log(formatMarkdownTable(["Rating", "Count"], ratingRows));
  }

  const tagRows = Object.entries(summary.tags)
    .filter(([, count]) => count > 0)
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .map(([tag, count]) => [tag, count]);
  if (tagRows.length > 0) {
    console.log(`\n## Tag Breakdown\n`);
    console.log(formatMarkdownTable(["Tag", "Count"], tagRows));
  }
}

await main();
