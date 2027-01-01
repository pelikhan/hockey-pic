#!/usr/bin/env node

import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const STATUSES = new Set([
  "not-evaluated",
  "rejected",
  "exportable",
  "browser-compatible",
  "webgpu-compatible",
  "recommended",
]);
const STATUS_LABELS = {
  "not-evaluated": "Not evaluated",
  rejected: "Rejected",
  exportable: "Exportable",
  "browser-compatible": "Browser-compatible",
  "webgpu-compatible": "WebGPU-compatible",
  recommended: "Recommended",
};
const PASS = "pass";

function assert(condition, message) {
  if (!condition) throw new Error(message);
}

function requiredString(record, key, index) {
  assert(typeof record[key] === "string" && record[key].trim(), `models[${index}].${key} must be a non-empty string`);
}

function passed(record, key) {
  return record.evidence?.[key]?.status === PASS;
}

export function validateManifest(manifest) {
  assert(manifest && manifest.schemaVersion === 1, "Unsupported model manifest schemaVersion.");
  assert(manifest.statusDefinitions && typeof manifest.statusDefinitions === "object", "Manifest must define candidate statuses.");
  assert(Array.isArray(manifest.models) && manifest.models.length > 0, "Manifest must contain at least one model.");
  const ids = new Set();
  for (const [index, model] of manifest.models.entries()) {
    requiredString(model, "id", index);
    requiredString(model, "name", index);
    requiredString(model, "capability", index);
    requiredString(model, "priority", index);
    requiredString(model, "license", index);
    requiredString(model, "export", index);
    requiredString(model, "browser", index);
    requiredString(model, "limitations", index);
    for (const contract of ["preprocessing", "outputDecoder"]) {
      assert(Object.hasOwn(model, contract) &&
        (model[contract] === null || typeof model[contract] === "string"),
      `models[${index}].${contract} must be a string or null.`);
    }
    assert(!ids.has(model.id), `Duplicate model id "${model.id}".`);
    ids.add(model.id);
    assert(STATUSES.has(model.status), `models[${index}].status is not supported.`);
    for (const metric of ["accuracy", "downloadBytes", "coldLoadMs", "warmP50Ms", "warmP95Ms", "memoryMb"]) {
      assert(model[metric] === null || (typeof model[metric] === "number" && Number.isFinite(model[metric]) && model[metric] >= 0),
        `models[${index}].${metric} must be null or a finite non-negative number.`);
    }
    if (model.status === "exportable" || model.status === "recommended") {
      assert(passed(model, "onnxExport"), `${model.id} cannot be ${model.status} without a verified ONNX export.`);
      assert(passed(model, "nativeParity"), `${model.id} cannot be ${model.status} without native numerical parity.`);
    }
    if (model.status === "browser-compatible" || model.status === "webgpu-compatible" || model.status === "recommended") {
      assert(passed(model, "browserInference"), `${model.id} cannot be ${model.status} without browser inference evidence.`);
      assert(["wasm", "webgpu"].includes(model.evidence.browserInference.provider), `${model.id} needs the tested browser execution provider.`);
    }
    if (model.status === "webgpu-compatible" ||
        (model.status === "recommended" && model.evidence.browserInference.provider === "webgpu")) {
      const { provider, hardwareVerified, cpuFallbackDisabled, allNodesOnWebGpu } = model.evidence.browserInference;
      assert(provider === "webgpu" && hardwareVerified === true && cpuFallbackDisabled === true && allNodesOnWebGpu === true,
      `${model.id} cannot be ${model.status} without hardware-verified WebGPU execution.`);
    }
    if (model.status === "recommended") {
      assert(passed(model, "incrementalValue"), `${model.id} cannot be recommended without measured incremental value.`);
      assert(model.evidence.incrementalValue.heldOutGames >= 1, `${model.id} recommendation needs held-out game evidence.`);
      assert(model.accuracy !== null && model.warmP50Ms !== null && model.warmP95Ms !== null && model.memoryMb !== null,
        `${model.id} recommendation needs accuracy, latency, and memory measurements.`);
    }
    if (model.status === "rejected") {
      assert(typeof model.evidence?.rejection?.reason === "string" && model.evidence.rejection.reason.trim(),
        `${model.id} cannot be rejected without a documented reason.`);
    }
  }
  return manifest;
}

function display(value, suffix = "") {
  return value == null ? "Not measured" : `${value}${suffix}`;
}

function markdownCell(value) {
  return String(value ?? "Not identified").replaceAll("|", "\\|").replaceAll("\n", " ");
}

export function renderMarkdown(manifest) {
  validateManifest(manifest);
  const hardware = manifest.evaluationProtocol?.hardwareBenchmark;
  const rows = manifest.models.map(model => [
    model.sourceUrl ? `[${markdownCell(model.name)}](${model.sourceUrl})` : markdownCell(model.name),
    markdownCell(model.capability),
    STATUS_LABELS[model.status],
    model.downloadBytes != null
      ? model.downloadBytes.toLocaleString("en-US")
      : model.checkpointSizeBytesApprox == null ? "Not verified" : `~${model.checkpointSizeBytesApprox.toLocaleString("en-US")}`,
    display(model.evidence?.onnxExport?.bytes ?? (model.checkpoint?.endsWith(".onnx") ? model.downloadBytes : null)),
    markdownCell(manifest.evaluationProtocol?.initialPipelinePlacement?.[model.id] ?? "Not proposed."),
    display(model.accuracy),
    `${display(model.warmP50Ms, " ms")} / ${display(model.warmP95Ms, " ms")}`,
    `${display(model.evidence?.browserInference?.wasmP50Ms, " ms")} / ${display(model.evidence?.browserInference?.wasmP95Ms, " ms")}`,
    display(model.memoryMb, " MB"),
    markdownCell(model.limitations),
  ]);
  const header = "| Candidate | Capability | Status | Checkpoint bytes | ONNX bytes | Proposed placement | Real-photo accuracy | WebGPU p50 / p95 | WASM p50 / p95 | Memory | Limitations |\n|---|---|---|---:|---:|---|---:|---:|---:|---:|---|";
  return [
    "# Hockey model evaluation inventory",
    "",
    "Null measurements mean not measured; they are not zero.",
    ...(hardware ? ["", `${hardware.browser}, ${hardware.os}, ${hardware.device}; ONNX Runtime Web ${hardware.runtime}. ${hardware.input}`] : []),
    "",
    header,
    ...rows.map(row => `| ${row.join(" | ")} |`),
    "",
    "## Status definitions",
    "",
    ...Object.entries(manifest.statusDefinitions).map(([status, definition]) =>
      `- **${STATUS_LABELS[status] ?? status}:** ${definition}`),
    "",
    "WebGPU-compatible status requires an actual hardware adapter and all operators on WebGPU with CPU fallback disabled. It does not imply native parity for a published ONNX model, real-photo accuracy, or a recommendation.",
    "",
  ].join("\n");
}

export function renderJson(manifest) {
  validateManifest(manifest);
  return `${JSON.stringify(manifest, null, 2)}\n`;
}

function parseArgs(argv) {
  const args = { format: "markdown", manifest: null, out: null };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--format" || arg === "--manifest" || arg === "--out") {
      const value = argv[++i];
      assert(value && !value.startsWith("--"), `${arg} requires a value.`);
      args[arg.slice(2)] = value;
    } else if (arg === "--help") {
      args.help = true;
    } else {
      throw new Error(`Unknown option: ${arg}`);
    }
  }
  assert(args.format === "markdown" || args.format === "json", "--format must be markdown or json.");
  return args;
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    console.log("Usage: node scripts/hockey-model-report.mjs [--format markdown|json] [--manifest <path>] [--out <path>]");
    return;
  }
  const defaultManifest = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../evaluation/hockey-models.json");
  const manifest = JSON.parse(readFileSync(args.manifest ?? defaultManifest, "utf8"));
  const output = args.format === "json" ? renderJson(manifest) : renderMarkdown(manifest);
  if (args.out) writeFileSync(args.out, output, "utf8");
  else process.stdout.write(output);
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
