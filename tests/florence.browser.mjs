import assert from "node:assert/strict";
import { readdir } from "node:fs/promises";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";
import { MODEL_DB_NAME } from "../src/pipeline/storageNamespace.ts";
import { DEFAULT_PIPELINE_CONFIG } from "../src/types.ts";

test("production inference worker loads Florence-2 on WebGPU", {
  timeout: 3 * 60_000,
}, async (t) => {
  const workers = (await readdir("dist/assets")).filter(name => /^inferenceWorker-.*\.js$/.test(name));
  assert.equal(workers.length, 1, "Run npm run build before testing the production worker");
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const hosted = process.env.GITHUB_ACTIONS === "true";
  const browser = await chromium.launch({
    channel: "chrome",
    headless: hosted,
    args: hosted
      ? ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--disable-dev-shm-usage"]
      : [],
  });
  t.after(() => browser.close());
  console.log("Chrome", browser.version());
  const page = await browser.newPage();
  page.on("console", message => console.log(message.type(), message.text()));
  page.on("requestfailed", request => console.error(new URL(request.url()).pathname, request.failure()));
  page.on("response", response => {
    if (response.status() >= 400) console.error(response.status(), new URL(response.url()).pathname);
  });
  await page.goto(server.resolvedUrls.local[0]);
  const result = await page.evaluate(async ({ workerUrl, name, config, hosted }) => {
    const worker = new Worker(workerUrl, { type: "module", name });
    function send(request) {
      return new Promise((resolve, reject) => {
        worker.onerror = event => reject(new Error(event.message || "Worker failed to start"));
        worker.onmessage = ({ data }) => {
          if (data.type === "model_progress") {
            if (data.load?.state === "ready") resolve(data);
            return;
          }
          if (data.requestId !== request.requestId || !data.ok) {
            reject(new Error(data.error || "Unexpected worker response"));
          } else {
            resolve(data);
          }
        };
        worker.postMessage(request);
      });
    }
    try {
      const { capabilities } = await send({ type: "check_capabilities", requestId: "probe" });
      console.log("Worker capabilities:", JSON.stringify(capabilities));
      if (!capabilities.webgpuAvailable) throw new Error(capabilities.adapterDescription);
      if (!hosted && /swiftshader|llvmpipe|basic render/i.test(capabilities.adapterDescription)) {
        throw new Error("Target-device test requires hardware WebGPU, not a software adapter");
      }

      // The worker decodes a preview before loading. No crop means no generation.
      const canvas = new OffscreenCanvas(32, 32);
      canvas.getContext("2d").fillRect(0, 0, 32, 32);
      return await send({
        type: "run_layer3_jersey_ocr",
        requestId: "ocr",
        photoId: "synthetic",
        imageBlob: await canvas.convertToBlob(),
        jerseyCropBox: null,
        gameJersey: null,
        config,
        rosterHint: [],
      });
    } finally {
      worker.terminate();
    }
  }, {
    workerUrl: `/assets/${workers[0]}`,
    name: MODEL_DB_NAME,
    hosted,
    config: { ...DEFAULT_PIPELINE_CONFIG, targetTeamName: "Synthetic" },
  });
  assert.equal(result.modelId, "onnx-community/Florence-2-base-ft");
  assert.equal(result.load?.state, "ready", "Worker returned before WebGPU session initialization");
  console.log(result.modelId, result.load);
});
