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
      const binaryJpeg = new File([jpeg], "binary.JPG", { type: "application/octet-stream" });
      const binaryPreview = await restored.renderPreview(binaryJpeg, binaryJpeg.name, "binary", 600, false);
      const binaryBitmap = await createImageBitmap(binaryPreview);
      const binaryDimensions = [binaryBitmap.width, binaryBitmap.height];
      binaryBitmap.close();
      const uncachedKey = JSON.stringify(["rendered-jpeg-v1", location.pathname, "uncached", 600]);
      const skippedCache = await db.get("analysisPreviews", uncachedKey);
      const bypassed = await restored.renderPreview(new Blob(["not an image"]), raw.name, "sample-v1", 600, false);
      const dimensions = [bitmap.width, bitmap.height];
      bitmap.close();
      await clearSession("preview-session");
      const afterClear = await db.get("analysisPreviews", key);
      return {
        dimensions, type: first.type, persisted: persisted.size, size: second.size, changed,
        uncachedType: uncached.type, skippedCache, bypassed, afterClear, binaryDimensions,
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
  assert.deepEqual(result.binaryDimensions, [600, 400]);
  assert.equal(result.skippedCache, undefined);
  assert.equal(result.bypassed, null);
  assert.equal(result.afterClear, undefined);
});

test("Loupe swaps worker-decoded originals and releases active and late images on navigation and close", async (t) => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const url = server.resolvedUrls.local[0];
  await page.route(`${url}full-resolution-test`, (route) => route.fulfill({
    contentType: "text/html",
    body: `<div id="root"></div><script type="module">
      import "/@vite/client";
      import RefreshRuntime from "/@react-refresh";
      RefreshRuntime.injectIntoGlobalHook(window);
      window.$RefreshReg$ = () => {};
      window.$RefreshSig$ = () => type => type;
      window.__vite_plugin_react_preamble_installed__ = true;
      import "/src/styles/studio.css";
      const { default: { createElement, useState, StrictMode } } = await import("/node_modules/.vite/deps/react.js");
      const { default: { createRoot } } = await import("/node_modules/.vite/deps/react-dom_client.js");
      const { LoupeModal } = await import("/src/components/LoupeModal.tsx");
      const { resolveLoupeFullResolution } = await import("/src/pipeline/pipelineController.ts");
      const canvas = document.createElement("canvas");
      canvas.width = 1920;
      canvas.height = 1280;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#23394c";
      ctx.fillRect(0, 0, 1920, 1280);
      ctx.fillStyle = "#d5e6ee";
      ctx.fillRect(0, 380, 1920, 900);
      ctx.strokeStyle = "#c15a67";
      ctx.lineWidth = 12;
      ctx.beginPath();
      ctx.arc(960, 880, 240, 0, Math.PI * 2);
      ctx.moveTo(960, 380);
      ctx.lineTo(960, 1280);
      ctx.stroke();
      ctx.fillStyle = "#276795";
      ctx.fillRect(850, 580, 150, 210);
      ctx.fillStyle = "#172637";
      ctx.fillRect(875, 510, 100, 75);
      ctx.fillRect(865, 790, 45, 150);
      ctx.fillRect(945, 790, 45, 150);
      ctx.fillRect(840, 935, 90, 12);
      ctx.fillRect(935, 935, 90, 12);
      ctx.fillStyle = "white";
      ctx.font = "bold 64px sans-serif";
      ctx.fillText("42", 884, 690);
      const original = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.98));
      const small = document.createElement("canvas");
      small.width = 384;
      small.height = 256;
      small.getContext("2d").drawImage(canvas, 0, 0, 384, 256);
      const preview = await new Promise(resolve => small.toBlob(resolve, "image/jpeg", 0.7));
      const photos = ["sample-rink", "next-sample"].map((id, index) => ({
        id, fileName: id + ".JPG", fingerprint: id, exif: {},
        globalRank: index + 1, burstIndex: 0, burstSize: 1,
        finalScore: 0, sharpnessSubScore: 0, faceEyeSubScore: 0,
        movementSubScore: 0, framingSubScore: 0, editorialSubScore: 0,
        layer1: null, layer2: null, layer3: null, matchedPlayers: [],
        manualJerseyNumber: null, manualPlayerName: null, operatorDecision: "auto",
      }));
      const assets = new Map(photos.map(photo => [photo.id, {
        id: photo.id, fileName: photo.fileName, primaryFile: new File([original], photo.fileName),
      }]));
      window.fullFrames = [];
      window.releaseFull = {};
      window.abortedPhotos = [];
      window.mainDecodes = 0;
      window.createImageBitmap = () => { window.mainDecodes++; throw new Error("Main-thread decode"); };
      const loadImage = async () => preview;
      const loadFull = async (photo, signal) => {
        signal.addEventListener("abort", () => window.abortedPhotos.push(photo.id), { once: true });
        const image = await resolveLoupeFullResolution(photo, assets, signal);
        window.fullFrames.push({ id: photo.id, image });
        await new Promise(resolve => { window.releaseFull[photo.id] = resolve; });
        return image;
      };
      const noOp = () => {};
      function App() {
        const [photoId, onNavigate] = useState(photos[0].id);
        const [open, setOpen] = useState(true);
        return open ? createElement(LoupeModal, {
          photos, allPhotos: photos, photoId, onNavigate, roster: [], coverage: [],
          history: { undoLabel: null, redoLabel: null, onUndo: noOp, onRedo: noOp },
          loadImage, loadOriginal: loadFull, onReview: noOp,
          onClose: () => setOpen(false), onEdit: noOp,
        }) : createElement("p", null, "Viewer closed");
      }
      createRoot(document.getElementById("root")).render(createElement(StrictMode, null, createElement(App)));
    </script>`,
  }));
  await page.goto(`${url}full-resolution-test`);
  await page.waitForFunction(() => window.fullFrames?.length === 1);
  assert.equal(await page.locator("[data-full-resolution]").count(), 0);
  assert.match(await page.locator("[data-resolution-status]").innerText(), /Loading full resolution/);
  const screenshots = process.env.LOUPE_SCREENSHOTS_DIR;
  if (screenshots) await page.getByRole("dialog").screenshot({ path: join(screenshots, "loupe-preview-loading.png") });
  await page.evaluate(() => window.releaseFull["sample-rink"]());
  await page.waitForFunction(() => document.querySelector("[data-full-resolution] canvas")?.width === 1920);
  assert.match(await page.locator("[data-resolution-status]").innerText(), /Full resolution: 1920 x 1280/);
  if (screenshots) await page.getByRole("dialog").screenshot({ path: join(screenshots, "loupe-full-resolution.png") });
  await page.evaluate(() => { window.firstFullCanvas = document.querySelector("[data-full-resolution] canvas"); });
  await page.locator(".loupe__stage").press("ArrowRight");
  await page.waitForFunction(() => window.fullFrames[0].image.bitmap.width === 0);
  assert.equal(await page.evaluate(() => window.firstFullCanvas.width), 0);
  await page.waitForFunction(() => window.fullFrames.length === 2);
  await page.getByRole("button", { name: "Close", exact: true }).click();
  await page.getByText("Viewer closed").waitFor();
  await page.evaluate(() => window.releaseFull["next-sample"]());
  await page.waitForFunction(() => window.fullFrames.every(({ image }) => image.bitmap.width === 0));
  assert.deepEqual(await page.evaluate(() => window.abortedPhotos), ["sample-rink", "next-sample"]);
  assert.equal(await page.evaluate(() => window.mainDecodes), 0);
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
      const { resolveLoupeFullResolution } = await import("/src/pipeline/pipelineController.ts");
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
      const photos = ["sample-rink", "next-sample"].map((id, index) => ({
        id, fileName: id + ".JPG", fingerprint: id, exif: {},
        globalRank: index + 1, burstIndex: 0, burstSize: 1,
        finalScore: 0, sharpnessSubScore: 0, faceEyeSubScore: 0,
        movementSubScore: 0, framingSubScore: 0, editorialSubScore: 0,
        layer1: null, layer2: null, layer3: null, matchedPlayers: [],
        manualJerseyNumber: null, manualPlayerName: null, operatorDecision: "auto",
      }));
      const assets = new Map(photos.map(photo => [photo.id, {
        id: photo.id, fileName: photo.fileName, primaryFile: new File([blob], photo.fileName),
      }]));
      const loadFull = (photo, signal) => resolveLoupeFullResolution(photo, assets, signal);
      function App() {
        const [photoId, onNavigate] = useState(photos[0].id);
        return createElement(LoupeModal, {
          photos, allPhotos: photos, photoId, onNavigate, roster: [], coverage: [],
          history: { undoLabel: null, redoLabel: null, onUndo: noOp, onRedo: noOp },
          loadImage: load, loadOriginal: loadFull, onReview: noOp,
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
    animations: el.getAnimations().map((a) => ({
      name: a.animationName, duration: a.effect.getTiming().duration,
    })),
  }));
  const forward = await slide();
  assert.match(forward.nav, /^next-/);
  assert.ok(forward.animations.every(({ name, duration }) => name.startsWith("loupe-slide-next") && duration <= 100));
  await stage.press("ArrowLeft");
  await page.getByText(/1 of 2 · sample-rink/).waitFor();
  const back = await slide();
  assert.match(back.nav, /^prev-/);
  assert.ok(back.animations.every(({ name, duration }) => name.startsWith("loupe-slide-prev") && duration <= 100));
});
