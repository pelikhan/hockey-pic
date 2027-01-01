import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

test("JPEG previews render in a worker and survive client recreation in IndexedDB", async (t) => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage();
  const url = server.resolvedUrls.local[0];
  await page.route(`${url}preview-worker-test`, (route) => route.fulfill({
    contentType: "text/html", body: "<title>Worker preview test</title>",
  }));
  await page.goto(`${url}preview-worker-test`);
  const result = await page.evaluate(async () => {
    const { ComputeWorkerClient } = await import("/src/lib/computeWorkerClient.ts");
    const { getStudioDb, clearSession } = await import("/src/lib/storage.ts");
    const canvas = document.createElement("canvas");
    canvas.width = 1200;
    canvas.height = 800;
    canvas.getContext("2d").fillRect(0, 0, canvas.width, canvas.height);
    const jpeg = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg"));
    const raw = new File([new Uint8Array(64), jpeg], "sample.NEF", { lastModified: 1 });
    const originalGetContext = HTMLCanvasElement.prototype.getContext;
    HTMLCanvasElement.prototype.getContext = () => { throw new Error("Rendering on main thread"); };
    const client = new ComputeWorkerClient();
    let restored;
    try {
      const first = await client.renderPreview(raw, raw.name, "sample-v1", 600);
      client.terminate();
      restored = new ComputeWorkerClient();
      const second = await restored.renderPreview(new Blob(["not an image"]), raw.name, "sample-v1", 600);
      const bitmap = await createImageBitmap(second);
      const db = await getStudioDb();
      const key = JSON.stringify(["rendered-jpeg-v1", location.pathname, "sample-v1", 600]);
      const persisted = await db.get("analysisPreviews", key);
      const changed = await restored.renderPreview(new Blob(["not an image"]), raw.name, "sample-v2", 600);
      const uncached = await restored.renderPreview(raw, raw.name, "uncached", 600, false);
      const uncachedKey = JSON.stringify(["rendered-jpeg-v1", location.pathname, "uncached", 600]);
      const skippedCache = await db.get("analysisPreviews", uncachedKey);
      const bypassed = await restored.renderPreview(new Blob(["not an image"]), raw.name, "sample-v1", 600, false);
      const dimensions = [bitmap.width, bitmap.height];
      bitmap.close();
      await clearSession("preview-session");
      const afterClear = await db.get("analysisPreviews", key);
      return {
        dimensions, type: first.type, persisted: persisted.size, size: second.size, changed,
        uncachedType: uncached.type, skippedCache, bypassed, afterClear,
      };
    } finally {
      client.terminate();
      restored?.terminate();
      HTMLCanvasElement.prototype.getContext = originalGetContext;
    }
  });
  assert.deepEqual(result.dimensions, [600, 400]);
  assert.equal(result.type, "image/jpeg");
  assert.equal(result.persisted, result.size);
  assert.equal(result.changed, null);
  assert.equal(result.uncachedType, "image/jpeg");
  assert.equal(result.skippedCache, undefined);
  assert.equal(result.bypassed, null);
  assert.equal(result.afterClear, undefined);
});

test("Loupe wheel zoom and horizontal comparison work independently", async (t) => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("requestfailed", (request) => errors.push(`${request.url()}: ${request.failure()?.errorText}`));
  const url = server.resolvedUrls.local[0];
  await page.route(`${url}loupe-test`, (route) => route.fulfill({
    contentType: "text/html",
    body: `<div id="root"></div><script type="module">
      import "/@vite/client";
      import RefreshRuntime from "/@react-refresh";
      RefreshRuntime.injectIntoGlobalHook(window);
      window.$RefreshReg$ = () => {};
      window.$RefreshSig$ = () => type => type;
      window.__vite_plugin_react_preamble_installed__ = true;
      import "/src/styles/studio.css";
      const { default: { createElement, useState } } = await import("/node_modules/.vite/deps/react.js");
      const { default: { createRoot } } = await import("/node_modules/.vite/deps/react-dom_client.js");
      const { LoupeModal } = await import("/src/components/LoupeModal.tsx");
      const canvas = document.createElement("canvas");
      canvas.width = 800;
      canvas.height = 600;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#a5b6c7";
      ctx.fillRect(0, 0, 800, 600);
      ctx.fillStyle = "#67829b";
      ctx.fillRect(0, 100, 800, 70);
      ctx.fillStyle = "#bacbd8";
      ctx.fillRect(0, 170, 800, 430);
      ctx.strokeStyle = "#a84f56";
      ctx.lineWidth = 8;
      ctx.beginPath();
      ctx.arc(400, 410, 105, 0, Math.PI * 2);
      ctx.moveTo(400, 170);
      ctx.lineTo(400, 600);
      ctx.stroke();
      ctx.fillStyle = "#182231";
      ctx.fillRect(420, 425, 30, 11);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg"));
      const noOp = () => {};
      const load = async () => blob;
      const photos = ["sample-rink", "next-sample"].map(id => ({
        id, fileName: id + ".JPG", fingerprint: id, exif: {},
        layer1: null, layer2: null, layer3: null, matchedPlayers: [],
        manualJerseyNumber: null, manualPlayerName: null, operatorDecision: "auto",
      }));
      function App() {
        const [photoId, onNavigate] = useState(photos[0].id);
        return createElement(LoupeModal, {
          photos, allPhotos: photos, photoId, onNavigate, roster: [], coverage: [],
          history: { undoLabel: null, redoLabel: null, onUndo: noOp, onRedo: noOp },
          loadImage: load, loadOriginal: load, onReview: noOp,
          onClose: noOp, onEdit: noOp,
        });
      }
      createRoot(document.getElementById("root")).render(createElement(App));
    </script>`,
  }));
  await page.goto(`${url}loupe-test`);
  const stage = page.locator(".loupe__stage");
  const image = stage.locator(".loupe__canvas");
  const slider = stage.getByRole("slider");
  await slider.waitFor({ timeout: 8000 }).catch((error) => {
    throw new Error(`${error.message}\n${errors.join("\n")}`, { cause: error });
  });
  assert.equal(await slider.getAttribute("aria-valuenow"), "50");
  const screenshots = process.env.LOUPE_SCREENSHOTS_DIR;
  if (screenshots) await stage.screenshot({ path: join(screenshots, "loupe-fit.png") });
  await stage.hover();
  await page.mouse.wheel(0, -500);
  await page.waitForFunction(() => Number(document.querySelector(".loupe__canvas").style.scale) > 2);
  assert.equal(await slider.getAttribute("aria-valuenow"), "50");
  const zoom = await image.evaluate((el) => el.style.scale);
  await page.mouse.wheel(150, 10);
  await page.waitForFunction(() => Number(document.querySelector(".loupe__compare-divider").getAttribute("aria-valuenow")) > 50);
  assert.equal(await image.evaluate((el) => el.style.scale), zoom);
  if (screenshots) await stage.screenshot({ path: join(screenshots, "loupe-zoom-and-split.png") });
  await page.mouse.wheel(-2000, 0);
  await page.waitForFunction(() => document.querySelector(".loupe__compare-divider").getAttribute("aria-valuenow") === "0");
  await page.mouse.wheel(0, 600);
  await page.waitForFunction(() => document.querySelector(".loupe__canvas").style.scale === "");
  await page.mouse.wheel(0, -400);
  await page.waitForFunction(() => Number(document.querySelector(".loupe__canvas").style.scale) > 1);
  await stage.press("ArrowRight");
  await page.getByText(/2 of 2 · next-sample/).waitFor();
  assert.equal(await image.evaluate((el) => el.style.scale), "");
  const slide = () => image.evaluate((el) => ({
    nav: el.dataset.nav,
    animations: el.getAnimations().map((a) => a.animationName),
  }));
  const forward = await slide();
  assert.match(forward.nav, /^next-/);
  assert.ok(forward.animations.some((name) => name.startsWith("loupe-slide-next")));
  await stage.press("ArrowLeft");
  await page.getByText(/1 of 2 · sample-rink/).waitFor();
  const back = await slide();
  assert.match(back.nav, /^prev-/);
  assert.ok(back.animations.some((name) => name.startsWith("loupe-slide-prev")));
});
