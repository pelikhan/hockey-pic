import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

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
