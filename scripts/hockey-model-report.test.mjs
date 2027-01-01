import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import {
  renderJson,
  renderMarkdown,
  validateManifest,
} from "./hockey-model-report.mjs";

const manifest = JSON.parse(readFileSync(new URL("../evaluation/hockey-models.json", import.meta.url), "utf8"));

test("inventory preserves unknown local-photo accuracy even for GPU-compatible models", () => {
  validateManifest(manifest);
  assert.ok(manifest.models.length >= 15);
  assert.ok(manifest.models.some(model => model.status === "webgpu-compatible" && model.warmP50Ms > 0));
  assert.ok(manifest.models.every(model => model.accuracy === null));
  assert.ok(manifest.models.some(model => model.id === "jerseynet" &&
    model.input === "[1,3,384,384] RGB FP32" &&
    model.preprocessing.includes("letterbox 384 x 384") &&
    model.outputDecoder.includes("Local peak selection")));
});

test("Markdown report distinguishes unknown and unmeasured values", () => {
  const report = renderMarkdown(manifest);
  assert.match(report, /Hockey model evaluation inventory/);
  assert.match(report, /Not evaluated/);
  assert.match(report, /Not measured/);
  assert.match(report, /WebGPU-compatible status requires an actual hardware adapter/);
  assert.match(report, /WebGPU p50 \/ p95 \| WASM p50 \/ p95/);
  assert.match(report, /Held-out local RinkRank photos demonstrate incremental value/);
  assert.doesNotMatch(report, /NaN|undefined/);
});

test("JSON report is valid and retains null measurements", () => {
  const report = JSON.parse(renderJson(manifest));
  assert.equal(report.models[0].accuracy, null);
});

test("manifest prevents promotion without the required evidence", () => {
  const promoted = structuredClone(manifest);
  const model = promoted.models.find(model => model.status === "not-evaluated");
  model.status = "webgpu-compatible";
  model.evidence = { browserInference: { status: "pass", provider: "webgpu", hardwareVerified: true } };
  assert.throws(() => validateManifest(promoted), /hardware-verified WebGPU/);
  model.evidence.browserInference = {
    ...model.evidence.browserInference, allNodesOnWebGpu: true, cpuFallbackDisabled: true,
  };
  assert.doesNotThrow(() => validateManifest(promoted));
});

test("recommendation requires measured accuracy, latency, memory, and held-out value", () => {
  const recommended = structuredClone(manifest);
  const model = recommended.models[0];
  model.status = "recommended";
  model.evidence = {
    onnxExport: { status: "pass" },
    nativeParity: { status: "pass" },
    browserInference: { status: "pass", provider: "wasm", hardwareVerified: false },
    incrementalValue: { status: "pass", heldOutGames: 3 },
  };
  assert.throws(() => validateManifest(recommended), /accuracy, latency, and memory/);
});
