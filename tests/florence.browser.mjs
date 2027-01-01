import assert from "node:assert/strict";
import { readdir } from "node:fs/promises";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";
import { MODEL_DB_NAME } from "../src/pipeline/storageNamespace.ts";
import { DEFAULT_PIPELINE_CONFIG } from "../src/types.ts";

test("production inference worker loads Florence-2 on WebGPU and runs jersey OCR", {
  timeout: 15 * 60_000,
}, async (t) => {
  const workers = (await readdir("dist/assets")).filter(name => /^inferenceWorker-.*\.js$/.test(name));
  assert.equal(workers.length, 1, "Run npm run build before testing the production worker");
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({
    channel: "chrome",
    args: process.env.GITHUB_ACTIONS === "true"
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
  const result = await page.evaluate(async ({ workerUrl, name, config }) => {
    const worker = new Worker(workerUrl, { type: "module", name });
    let ready = false;
    function send(request) {
      return new Promise((resolve, reject) => {
        worker.onerror = event => reject(new Error(event.message || "Worker failed to start"));
        worker.onmessage = ({ data }) => {
          if (data.type === "model_progress") {
            if (data.modelId === config.jerseyOcrModelId && data.statusText === "Florence-2 WebGPU session ready") {
              ready = true;
              console.log(data.modelId, data.statusText);
            }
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

      const canvas = new OffscreenCanvas(320, 320);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "white";
      ctx.fillRect(0, 0, 320, 320);
      ctx.fillStyle = "black";
      ctx.font = "bold 160px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("14", 160, 215);
      const response = await send({
        type: "run_layer3_jersey_ocr",
        requestId: "ocr",
        photoId: "synthetic",
        imageBlob: await canvas.convertToBlob(),
        primarySubjectBox: { x1: 0, y1: 0, x2: 1, y2: 1 },
        jerseyCropBox: { x1: 0.1, y1: 0.2, x2: 0.9, y2: 0.8 },
        gameJersey: null,
        config,
        rosterHint: [{ team: config.targetTeamName, jerseyNumber: "14", playerName: "Sample" }],
      });
      return { ready, response };
    } finally {
      worker.terminate();
    }
  }, {
    workerUrl: `/assets/${workers[0]}`,
    name: MODEL_DB_NAME,
    config: { ...DEFAULT_PIPELINE_CONFIG, targetTeamName: "Synthetic" },
  });
  assert.ok(result.ready, "OCR returned without initializing Florence-2 on WebGPU");
  assert.equal(result.response.type, "layer3_jersey_ocr_result");
  assert.equal(typeof result.response.result.resolved, "boolean");
});
