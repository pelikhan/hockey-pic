import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  buildSyntheticEvaluationGames,
  formatWebGpuBenchmarkMarkdown,
} from "./eval-burst-inference.mjs";
import { registerSrcTsHooks } from "./eval-lib.mjs";

registerSrcTsHooks();

test("buildSyntheticEvaluationGames produces 3 complete games with labeled keepers and bursts", async () => {
  const types = await import("../src/types.ts");
  const { games, backend } = buildSyntheticEvaluationGames(types);
  assert.equal(games.length, 3);
  for (const g of games) {
    assert.ok(g.photos.length >= 30);
    assert.ok(g.keeperPhotoIds.size >= 3);
    assert.ok(g.exceptionalBurstIds.size >= 3);
  }
  const single = await backend.scoreSingle({
    key: "test",
    photoIds: [games[0].photos[0].id],
    kind: "full_frame",
  });
  assert.equal(typeof single.scores.siglipActionScore, "number");
  assert.equal(single.fallback, false);
});

test("eval-burst-inference CLI --synthetic writes privacy-safe JSON and Markdown reports", () => {
  const outDir = mkdtempSync(path.join(os.tmpdir(), "hockey-burst-eval-test-"));
  try {
    execFileSync(
      process.execPath,
      [
        path.resolve("scripts/eval-burst-inference.mjs"),
        "--synthetic",
        "--strategies",
        "individual,batched-4,mosaic-player-2x2,mosaic-adaptive-20",
        "--out",
        outDir,
      ],
      { encoding: "utf8" },
    );

    const jsonPath = path.join(outDir, "burst-inference-report.json");
    const mdPath = path.join(outDir, "burst-inference-report.md");
    assert.ok(existsSync(jsonPath));
    assert.ok(existsSync(mdPath));

    const json = JSON.parse(readFileSync(jsonPath, "utf8"));
    const md = readFileSync(mdPath, "utf8");

    assert.equal(json.evaluation.gameCount, 3);
    assert.equal(json.evaluation.strategies.length, 4);
    assert.ok(md.includes("## Strategy Comparison"));
    assert.ok(md.includes("## Quality-vs-Latency Pareto Frontier"));
    assert.ok(md.includes("## Paired Game-Level 95% Confidence Intervals"));
    assert.ok(md.includes("## Promotion Criteria Check"));
    assert.ok(!md.includes("/Volumes/"));
  } finally {
    rmSync(outDir, { recursive: true, force: true });
  }
});

test("formatWebGpuBenchmarkMarkdown renders cold/warm metrics and speedup table", () => {
  const md = formatWebGpuBenchmarkMarkdown({
    chromeVersion: "136.0.0.0",
    headless: false,
    modelId: "onnx-community/siglip2-base-patch16-384",
    adapterDescription: "Apple M3 Max",
    webgpuAvailable: true,
    coldLoadAndFirstInferenceMs: 1420.5,
    coldFallbackReason: null,
    decodeMsPerPhoto: 1.8,
    framesBenchmarked: 24,
    strategies: [
      {
        strategyId: "individual",
        frames: 24,
        modelExecutions: 24,
        gpuMsPerPhoto: 32.0,
        overheadMsPerPhoto: 1.8,
        wallSecPer1000: 33.8,
        fallbackRate: 0,
        peakMemoryMb: 120.4,
      },
      {
        strategyId: "mosaic-player-2x2",
        frames: 24,
        modelExecutions: 6,
        gpuMsPerPhoto: 9.0,
        overheadMsPerPhoto: 3.2,
        wallSecPer1000: 12.2,
        fallbackRate: 0,
        peakMemoryMb: 124.0,
      },
    ],
  });

  assert.ok(md.includes("Real Chrome WebGPU Hardware Benchmark"));
  assert.ok(md.includes("Apple M3 Max"));
  assert.ok(md.includes("2.77×"));
  assert.ok(md.includes("`mosaic-player-2x2`"));
});
