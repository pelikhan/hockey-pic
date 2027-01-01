import assert from "node:assert/strict";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("Inference releases each decoded bitmap and canvas, even on readback failure", { timeout: 60_000 }, async (t) => {
  const server = process.env.INFERENCE_MEMORY_URL
    ? null
    : await preview({ preview: { host: "127.0.0.1", port: 0 } });
  if (server) t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.goto(process.env.INFERENCE_MEMORY_URL ?? server.resolvedUrls.local[0]);
  const entryUrl = await page.locator('script[type="module"][src]').first().evaluate((script) => script.src);
  const entry = await (await page.request.get(entryUrl)).text();
  const workerPath = entry.match(/inferenceWorker-[\w-]+\.js/)?.[0];
  assert.ok(workerPath, "The production bundle references an inference worker");
  const workerUrl = new URL(workerPath, entryUrl).href;

  const stats = await page.evaluate(async (workerUrl) => {
    const wrapper = URL.createObjectURL(new Blob([`
      const stats = { bitmaps: 0, closed: 0, canvases: 0, reset: 0 };
      const decodeCanvases = new WeakSet();
      const decode = self.createImageBitmap;
      self.createImageBitmap = async (...args) => {
        const bitmap = await decode(...args);
        stats.bitmaps++;
        const close = bitmap.close.bind(bitmap);
        bitmap.close = () => { stats.closed++; close(); };
        return bitmap;
      };
      self.OffscreenCanvas = class extends OffscreenCanvas {
        get width() { return super.width; }
        set width(value) {
          if (value === 0 && decodeCanvases.delete(this)) stats.reset++;
          super.width = value;
        }
      };
      const drawImage = OffscreenCanvasRenderingContext2D.prototype.drawImage;
      OffscreenCanvasRenderingContext2D.prototype.drawImage = function (image, ...args) {
        if (image instanceof ImageBitmap && !decodeCanvases.has(this.canvas)) {
          decodeCanvases.add(this.canvas);
          stats.canvases++;
        }
        return drawImage.call(this, image, ...args);
      };
      Object.defineProperty(navigator, "gpu", { value: undefined });
      const getImageData = OffscreenCanvasRenderingContext2D.prototype.getImageData;
      let failReadback = false;
      OffscreenCanvasRenderingContext2D.prototype.getImageData = function (...args) {
        if (failReadback) throw new Error("Synthetic readback failure");
        return getImageData.call(this, ...args);
      };
      self.addEventListener("message", (event) => {
        if (event.data === "stats") self.postMessage(stats);
        failReadback = event.data?.photoId === "failed-readback";
      });
      await import(${JSON.stringify(workerUrl)});
      self.postMessage("ready");
    `], { type: "text/javascript" }));
    const worker = new Worker(wrapper, { type: "module" });
    const response = (matches, send) => new Promise((resolve, reject) => {
      worker.onmessage = ({ data }) => { if (matches(data)) resolve(data); };
      worker.onerror = ({ message }) => reject(new Error(message));
      send?.();
    });
    try {
      await response((data) => data === "ready");
      const canvas = new OffscreenCanvas(768, 512);
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#377095";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      const imageBlob = await canvas.convertToBlob({ type: "image/jpeg" });
      for (const photoId of [...Array.from({ length: 40 }, (_, i) => String(i)), "failed-readback"]) {
        const result = await response((data) => data.type === "layer2_pose_result", () =>
          worker.postMessage({
            type: "run_layer2_pose", requestId: photoId, photoId, imageBlob,
            poseModelId: "Xenova/yolov8n-pose",
          }),
        );
        if (!result.ok || (photoId === "failed-readback") !==
            /preview image could not be decoded/.test(result.analysis.fallbackReason)) {
          throw new Error(`Unexpected pose result for ${photoId}`);
        }
      }
      return await response((data) => "bitmaps" in data, () => worker.postMessage("stats"));
    } finally {
      worker.terminate();
      URL.revokeObjectURL(wrapper);
    }
  }, workerUrl);
  assert.equal(stats.bitmaps, 41, "Each pose request decodes once, even on readback failure");
  assert.equal(stats.canvases, stats.bitmaps, "Each bitmap was drawn to a decode canvas");
  assert.equal(stats.closed, stats.bitmaps, "Every decoded bitmap was closed");
  assert.equal(stats.reset, stats.canvases, "Every decode canvas released its backing store");
});
