import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  collectImageFiles,
  formatMarkdownTable,
  mean,
  median,
  parseCliArgs,
  pearsonCorrelation,
  quantile,
  registerSrcTsHooks,
  stratifiedSample,
} from "./eval-lib.mjs";

test("collectImageFiles skips hidden and AppleDouble files and sorts deterministically", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "hockey-eval-test-"));
  try {
    mkdirSync(path.join(tmp, "gameA"));
    mkdirSync(path.join(tmp, "gameB"));
    mkdirSync(path.join(tmp, ".hidden"));
    writeFileSync(path.join(tmp, "gameB", "b1.JPG"), "x");
    writeFileSync(path.join(tmp, "gameA", "a2.jpeg"), "x");
    writeFileSync(path.join(tmp, "gameA", "a1.jpg"), "x");
    writeFileSync(path.join(tmp, "gameA", "._a1.jpg"), "x");
    writeFileSync(path.join(tmp, "gameA", "notes.txt"), "x");
    writeFileSync(path.join(tmp, ".hidden", "secret.jpg"), "x");

    const files = collectImageFiles(tmp).map((f) => path.relative(tmp, f));
    assert.deepEqual(files, [
      path.join("gameA", "a1.jpg"),
      path.join("gameA", "a2.jpeg"),
      path.join("gameB", "b1.JPG"),
    ]);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("stratifiedSample balances across subdirectories deterministically", () => {
  const root = "/virtual/photos";
  const files = [
    ...Array.from({ length: 10 }, (_, i) => path.join(root, "game1", `img_${i}.jpg`)),
    ...Array.from({ length: 10 }, (_, i) => path.join(root, "game2", `img_${i}.jpg`)),
    ...Array.from({ length: 2 }, (_, i) => path.join(root, "game3", `img_${i}.jpg`)),
  ];
  const sample = stratifiedSample(files, 8, root);
  assert.equal(sample.length, 8);
  const counts = { game1: 0, game2: 0, game3: 0 };
  for (const f of sample) {
    const group = path.relative(root, f).split(path.sep)[0];
    counts[group]++;
  }
  assert.deepEqual(counts, { game1: 3, game2: 3, game3: 2 });
  assert.deepEqual(sample, stratifiedSample(files, 8, root));
});

test("statistics and table helpers compute expected values", () => {
  assert.equal(median([10, 2, 8, 4]), 6);
  assert.equal(quantile([0, 10, 20, 30, 40], 0.25), 10);
  assert.equal(mean([2, 4, 6, Number.NaN]), 4);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-12);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3, 4], [8, 6, 4, 2]) + 1) < 1e-12);
  assert.equal(pearsonCorrelation([1, 1, 1], [1, 2, 3]), null);

  const table = formatMarkdownTable(["Model", "Score"], [["RTMO-l", "62.9"]]);
  assert.equal(
    table,
    "| Model | Score |\n| --- | --- |\n| RTMO-l | 62.9 |",
  );
});

test("parseCliArgs parses value flags, equals flags, and boolean flags", () => {
  const args = parseCliArgs(
    ["--dir", "/tmp/x", "--limit=50", "--siglip", "--models", "a,b"],
    { limit: "120", siglip: false },
  );
  assert.equal(args.dir, "/tmp/x");
  assert.equal(args.limit, "50");
  assert.equal(args.siglip, true);
  assert.equal(args.models, "a,b");
});

test("registerSrcTsHooks loads live TypeScript modules from src/lib", async () => {
  registerSrcTsHooks();
  const vitpose = await import("../src/lib/vitposeRefinement.ts");
  const pose = await import("../src/lib/poseScoring.ts");
  const ranker = await import("../src/lib/portfolioRanker.ts");
  assert.equal(typeof vitpose.mergeRefinedKeypoints, "function");
  assert.equal(typeof pose.postProcessRtmoPoseOutput, "function");
  assert.equal(typeof pose.postProcessYolo26End2EndPoseOutput, "function");
  assert.equal(typeof ranker.computePeakMomentScore, "function");
});
