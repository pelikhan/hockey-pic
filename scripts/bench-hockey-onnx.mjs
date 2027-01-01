#!/usr/bin/env node
import { createHash } from "node:crypto";
import { createReadStream } from "node:fs";
import { readFile, stat, writeFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { platform, release } from "node:os";
import path from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";
import { quantile } from "./eval-lib.mjs";

// This function runs in a fresh Chrome tab for each provider/session configuration.
async function runInBrowser({ provider, strict, runs, wasmThreads, batch }) {
  const ort = await import(provider === "wasm" ? "/ort/ort.wasm.min.mjs" : "/ort/ort.webgpu.min.mjs");
  ort.env.wasm.wasmPaths = `${location.origin}/ort/`;
  ort.env.wasm.numThreads = wasmThreads;
  let adapter = null, dispatches = 0, submissions = 0;
  if (provider === "webgpu") {
    const gpu = await navigator.gpu?.requestAdapter();
    if (!gpu) return { provider, strict, error: "No WebGPU adapter." };
    const { vendor, architecture, device, description, isFallbackAdapter } = gpu.info;
    adapter = { vendor, architecture, device, description, isFallbackAdapter: isFallbackAdapter ?? null };
    if (isFallbackAdapter === true) return { provider, strict, adapter, error: "Software WebGPU adapter." };
    ort.env.webgpu.adapter = gpu;
    for (const method of ["dispatchWorkgroups", "dispatchWorkgroupsIndirect"]) {
      const original = GPUComputePassEncoder.prototype[method];
      GPUComputePassEncoder.prototype[method] = function (...args) {
        dispatches++;
        return original.apply(this, args);
      };
    }
    const submit = GPUQueue.prototype.submit;
    GPUQueue.prototype.submit = function (...args) {
      submissions++;
      return submit.apply(this, args);
    };
  }
  const sessionOptions = {
    executionProviders: [provider],
    logSeverityLevel: 0,
    extra: strict ? { session: { disable_cpu_ep_fallback: "1" } } : undefined,
  };
  const time = async fn => {
    const start = performance.now();
    const value = await fn();
    return { value, ms: performance.now() - start };
  };
  const result = { provider, strict, adapter, wasmThreads: ort.env.wasm.numThreads };
  let session;
  try {
    const fetched = await time(async () => {
      const response = await fetch("/model.onnx");
      if (!response.ok) throw new Error(`Model fetch failed (HTTP ${response.status}).`);
      return new Uint8Array(await response.arrayBuffer());
    });
    result.localReadMs = fetched.ms;
    const create = () => ort.InferenceSession.create(fetched.value, sessionOptions);
    const initialized = await time(create);
    session = initialized.value;
    result.initializeMs = initialized.ms;
    if (session.inputMetadata.length !== 1) throw new Error("Expected one model input.");
    const { name, type, shape } = session.inputMetadata[0];
    if (type !== "float32" || shape.length !== 4 ||
      !shape.slice(1).every(size => Number.isInteger(size) && size > 0)) {
      throw new Error("Expected a float32 NCHW image input with fixed CHW dimensions.");
    }
    const dynamicBatch = typeof shape[0] === "string";
    result.input = { name, type, shape, dynamicBatch };
    function makeTensor(n) {
      const data = new Float32Array(n * shape[1] * shape[2] * shape[3]);
      let seed = 20270101;
      for (let i = 0; i < data.length; i++) {
        seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
        data[i] = seed / 2 ** 32;
      }
      return new ort.Tensor("float32", data, [n, ...shape.slice(1)]);
    }
    const infer = async (tensor, snapshot = false) => {
      const outputs = await session.run({ [name]: tensor });
      try {
        const entries = [];
        for (const [output, value] of Object.entries(outputs)) {
          const data = await value.getData();
          if (snapshot) entries.push([output, { shape: value.dims, type: value.type, data: Array.from(data) }]);
        }
        return Object.fromEntries(entries);
      } finally {
        Object.values(outputs).forEach(value => value.dispose());
      }
    };
    const tensor = makeTensor(dynamicBatch ? 1 : shape[0]);
    const beforeDispatches = dispatches, beforeSubmissions = submissions;
    result.firstInferenceMs = (await time(() => infer(tensor))).ms;
    result.gpuDispatches = dispatches - beforeDispatches;
    result.gpuSubmissions = submissions - beforeSubmissions;
    result.warmMs = [];
    for (let i = 0; i < runs; i++) result.warmMs.push((await time(() => infer(tensor))).ms);
    result.outputs = await infer(tensor, true);
    result.jsHeapBytes = performance.memory?.usedJSHeapSize ?? null;
    if (dynamicBatch && batch > 1) {
      const batchTensor = makeTensor(batch);
      try {
        result.batch = { size: batch, ms: (await time(() => infer(batchTensor))).ms };
      } catch (error) {
        result.batch = { size: batch, error: String(error) };
      } finally {
        batchTensor.dispose();
      }
    }
    tensor.dispose();
    result.releaseMs = (await time(() => session.release())).ms;
    session = null;
    const reloaded = await time(create);
    session = reloaded.value;
    result.reloadMs = reloaded.ms;
  } catch (error) {
    result.error = String(error);
  } finally {
    if (session) await session.release();
  }
  return result;
}

export function compareOutputs(reference, actual) {
  if (!reference || !actual) return null;
  if (Object.keys(reference).length !== Object.keys(actual).length) return { pass: false, reason: "Output count differs." };
  const atol = 1e-3, rtol = 1e-4;
  const outputs = {};
  for (const [name, expected] of Object.entries(reference)) {
    const observed = actual[name];
    if (!observed || expected.type !== observed.type ||
      String(expected.shape) !== String(observed.shape) || expected.data.length !== observed.data.length) {
      return { pass: false, reason: `Output contract differs for ${name}.` };
    }
    let maxAbs = 0, mismatches = 0;
    for (const [i, a] of expected.data.entries()) {
      const b = observed.data[i];
      const diff = Math.abs(a - b);
      if (!Number.isFinite(a) || !Number.isFinite(b) || diff > atol + rtol * Math.abs(a)) mismatches++;
      if (Number.isFinite(diff)) maxAbs = Math.max(maxAbs, diff);
    }
    outputs[name] = { shape: expected.shape, type: expected.type, maxAbs, mismatches };
  }
  return { pass: Object.values(outputs).every(output => output.mismatches === 0), atol, rtol, outputs };
}

export function allNodesOnWebGpu(session, chromeWebGpu) {
  return !session.error && session.provider === "webgpu" && session.strict &&
    chromeWebGpu === "enabled" && session.adapter?.isFallbackAdapter === false &&
    session.gpuDispatches > 0 && session.gpuSubmissions > 0 &&
    session.placementLog.some(line => /All nodes placed on \[WebGpuExecutionProvider\]/.test(line));
}

async function main() {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
      "node-modules": { type: "string" },
      runs: { type: "string", default: "20" },
      "wasm-threads": { type: "string", default: "4" },
      batch: { type: "string", default: "2" },
      out: { type: "string" },
      help: { type: "boolean" },
    },
  });
  if (values.help) {
    console.log("Usage: node scripts/bench-hockey-onnx.mjs <model.onnx> [<model.onnx> ...] [--runs 20] [--wasm-threads 4] [--batch 2] [--node-modules <dir>] [--out <report.json>]");
    return;
  }
  if (!positionals.length) throw new Error("Pass one or more local ONNX model files.");
  const [runs, wasmThreads, batch] = ["runs", "wasm-threads", "batch"].map(key => {
    const value = Number(values[key]);
    if (!Number.isSafeInteger(value) || value < 1) throw new Error(`--${key} must be a positive integer.`);
    return value;
  });
  const require = values["node-modules"]
    ? createRequire(path.join(path.resolve(values["node-modules"]), "../package.json"))
    : createRequire(import.meta.url);
  const { chromium } = require("playwright-core");
  const dist = path.dirname(require.resolve("onnxruntime-web/webgpu"));
  const runtime = JSON.parse(await readFile(path.join(dist, "../package.json"), "utf8")).version;
  const lock = JSON.parse(await readFile(new URL("../package-lock.json", import.meta.url), "utf8"));
  const expectedRuntime = lock.packages["node_modules/onnxruntime-web"].version;
  if (runtime !== expectedRuntime) throw new Error(`Expected ONNX Runtime Web ${expectedRuntime}, found ${runtime}.`);
  const modelPaths = positionals.map(file => path.resolve(file));
  let modelPath;
  const server = createServer(async (req, res) => {
    const url = req.url;
    const ortFile = /^\/ort\/(ort[.-][\w.-]+\.(?:mjs|wasm))$/.exec(url);
    const file = ortFile ? path.join(dist, ortFile[1]) : url === "/model.onnx" ? modelPath : null;
    res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
    res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
    res.setHeader("Cache-Control", "no-store");
    if (url === "/") return res.end("<!doctype html><title>Local ONNX benchmark</title>");
    if (!file) return res.writeHead(404).end();
    try {
      const { size } = await stat(file);
      const type = file.endsWith(".mjs") ? "text/javascript" : file.endsWith(".wasm") ? "application/wasm" : "application/octet-stream";
      res.writeHead(200, { "Content-Type": type, "Content-Length": size });
      createReadStream(file).on("error", error => res.destroy(error)).pipe(res);
    } catch (error) {
      res.writeHead(error.code === "ENOENT" ? 404 : 500).end();
    }
  });
  await new Promise((resolve, reject) => server.once("error", reject).listen(0, "127.0.0.1", resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  try {
    browser = await chromium.launch({ channel: "chrome", headless: false, args: ["--enable-unsafe-webgpu"] });
    const cdp = await browser.newBrowserCDPSession();
    const { gpu } = await cdp.send("SystemInfo.getInfo");
    await cdp.detach();
    const report = {
      measuredAt: new Date().toISOString(), chrome: browser.version(), os: `${platform()} ${release()}`,
      runtime, runs, device: gpu.devices.map(({ vendorString, deviceString }) => ({ vendorString, deviceString })),
      chromeWebGpu: gpu.featureStatus?.webgpu ?? null, input: "deterministic FP32 tensor; not an accuracy evaluation", models: [],
    };
    for (modelPath of modelPaths) {
      const hash = createHash("sha256");
      for await (const chunk of createReadStream(modelPath)) hash.update(chunk);
      const model = { file: path.basename(modelPath), bytes: (await stat(modelPath)).size, sha256: hash.digest("hex"), sessions: [] };
      const configs = [
        { provider: "webgpu", strict: true },
        { provider: "wasm", strict: false },
      ];
      const results = [];
      for (const { provider, strict } of configs) {
        const context = await browser.newContext({ serviceWorkers: "block" });
        const placement = new Set();
        try {
          await context.route("**/*", route =>
            new URL(route.request().url()).origin === origin ? route.continue() : route.abort());
          const page = await context.newPage();
          page.on("console", message => {
            const text = message.text();
            if (/node placements|nodes placed|assigned to |fallback to CPU|DisableCpuEpFallback/i.test(text)) {
              placement.add(text);
            }
          });
          await page.goto(origin);
          const result = await page.evaluate(runInBrowser, { provider, strict, runs, wasmThreads, batch });
          if (result.error && strict) configs.splice(1, 0, { provider: "webgpu", strict: false });
          if (result.warmMs?.length) {
            result.warmP50Ms = quantile(result.warmMs, 0.5);
            result.warmP95Ms = quantile(result.warmMs, 0.95);
            result.samplesPerSecond = 1000 * result.warmMs.length / result.warmMs.reduce((a, b) => a + b);
          }
          const hardwareDispatches = result.gpuDispatches > 0 && result.gpuSubmissions > 0 &&
            result.adapter?.isFallbackAdapter === false && report.chromeWebGpu === "enabled";
          result.hardwareDispatches = hardwareDispatches;
          result.placementLog = [...placement];
          result.allNodesOnWebGpu = allNodesOnWebGpu(result, report.chromeWebGpu);
          results.push(result);
          console.error(`${model.file} ${provider}${strict ? " (strict)" : ""}: ${result.error ?? `${result.warmP50Ms.toFixed(1)} ms p50`}`);
        } finally {
          await context.close();
        }
      }
      const reference = results.find(result => result.provider === "wasm");
      model.sessions = results.map(({ outputs, ...result }) => ({
        ...result, wasmParity: result.provider === "webgpu" ? compareOutputs(reference?.outputs, outputs) : null,
      }));
      report.models.push(model);
    }
    const output = `${JSON.stringify(report, null, 2)}\n`;
    if (values.out) await writeFile(values.out, output, { flag: "wx" });
    else process.stdout.write(output);
    if (report.models.some(model => model.sessions.every(session => session.error))) process.exitCode = 1;
  } finally {
    try {
      await browser?.close();
    } finally {
      server.close();
    }
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main().catch(error => {
    console.error(error.message);
    process.exitCode = 1;
  });
}
