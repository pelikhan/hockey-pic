import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("RinkRank shows a static loader before the studio and handles a failed bundle", async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ reducedMotion: "reduce" });
  const url = server.resolvedUrls.local[0];
  let releaseBundle;
  const bundleReady = new Promise(resolve => { releaseBundle = resolve; });
  const entry = /\/assets\/index-[^/]+\.js$/;
  await page.route(entry, async route => {
    await bundleReady;
    await route.continue();
  });
  await page.goto(url, { waitUntil: "commit" });
  const loader = page.locator(".boot-loader");
  try {
    await loader.getByRole("status").getByText("Opening the studio…").waitFor();
    assert.equal(await loader.locator(".boot-progress").evaluate(el =>
      getComputedStyle(el, "::after").animationName), "none");
  } finally {
    releaseBundle();
  }
  await page.getByRole("heading", { name: "RinkRank" }).waitFor();
  assert.equal(await loader.count(), 0);
  const banner = await page.locator('meta[property="og:image"]').getAttribute("content");
  assert.equal((await page.request.get(new URL(new URL(banner).pathname.split("/").pop(), url).href))
    .headers()["content-type"], "image/png");

  await page.unroute(entry);
  await page.route(entry, route => route.abort());
  await page.reload();
  await loader.getByRole("link", { name: "Reload the page" }).waitFor();
  assert.equal(await loader.locator(".boot-progress").isVisible(), false);

  const noScript = await browser.newPage({ javaScriptEnabled: false });
  await noScript.goto(url);
  await noScript.getByRole("heading", { name: "RinkRank needs JavaScript" }).waitFor();
  assert.equal(await noScript.locator(".boot-loader").isVisible(), false);
});

test("Studio opens System check from a single icon beside the title", async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 850 } });
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "gpu", { configurable: true, value: {
      requestAdapter: async () => ({
        info: { vendor: "test" },
        features: new Set(),
        limits: { maxBufferSize: 1024 ** 3 },
      }),
    } });
  });
  await page.goto(server.resolvedUrls.local[0]);

  await page.evaluate(async () => {
    const open = indexedDB.open("hockey-pic:idb:models-v1", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("files");
    const db = await new Promise((resolve, reject) => {
      open.onsuccess = () => resolve(open.result);
      open.onerror = () => reject(open.error);
    });
    const tx = db.transaction("files", "readwrite");
    tx.objectStore("files").put({ body: new Blob(["weights"]), headers: [] },
      "https://huggingface.co/example/pose/resolve/main/onnx/model.onnx");
    tx.objectStore("files").put({ body: new Blob(["config"]), headers: [] },
      "https://huggingface.co/example/pose/resolve/v2/config.json");
    await new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onerror = () => reject(tx.error);
    });
    db.close();
    localStorage.setItem("model-cache-test", "preserved");
  });

  const header = page.locator("header.app-header");
  const titleRow = header.locator(".app-header__title");
  await titleRow.getByRole("heading", { name: "RinkRank" }).waitFor();
  assert.equal(await page.title(), "RinkRank: hockey photo culling");
  const favicon = await page.locator('link[rel="icon"]').evaluate(link => link.href);
  const logo = await titleRow.locator("img").evaluate(async image => {
    await image.decode();
    return image.currentSrc;
  });
  assert.equal(logo, favicon);
  const button = titleRow.getByRole("button", { name: "System check", exact: true });
  await button.waitFor();
  assert.equal(await header.getByRole("button", { name: /System check/ }).count(), 1);
  assert.equal(await button.textContent(), "");
  assert.equal(await button.locator("svg").count(), 1);
  assert.match(await button.getAttribute("aria-description"), /^(Passed|Warning)$/);
  const screenshots = process.env.DOCTOR_SCREENSHOTS_DIR;
  if (screenshots) await header.screenshot({ path: join(screenshots, "system-check-after.png") });

  await button.press("Enter");
  const dialog = page.getByRole("dialog", { name: "System check" });
  await dialog.getByRole("list", { name: "Platform requirements" }).waitFor();
  await dialog.getByRole("button", { name: "Clear all databases" }).waitFor();
  await dialog.getByText("example/pose", { exact: true }).waitFor();
  await dialog.getByText("main/onnx/model.onnx", { exact: false }).waitFor();
  await dialog.getByText("v2/config.json", { exact: false }).waitFor();
  if (screenshots) await dialog.screenshot({ path: join(screenshots, "system-check-dialog.png") });
  await dialog.getByRole("button", { name: "Clear downloaded models" }).click();
  const confirmation = page.getByRole("dialog", { name: "Clear downloaded models?" });
  await confirmation.getByRole("button", { name: "Cancel" }).click();
  await dialog.getByText("example/pose", { exact: true }).waitFor();
  await dialog.getByRole("button", { name: "Clear downloaded models" }).click();
  await confirmation.getByRole("button", { name: "Clear downloaded models" }).click();
  await dialog.getByText("No model files downloaded.").waitFor();
  assert.equal(await page.evaluate(() => localStorage.getItem("model-cache-test")), "preserved");
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  assert.equal(await dialog.count(), 0);
  assert.equal(await button.evaluate(el => el === document.activeElement), true);
  await button.click();
  await dialog.getByText("No model files downloaded.").waitFor();
});

test("Doctor reuses Studio's folder, explains blockers, and reports bursts", {
  timeout: 420_000,
}, async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1200, height: 1050 } });
  const retiredDownloads = [];
  page.on("request", request => {
    if (/(?:qwen|florence|trocr|mgp-str)/i.test(request.url())) retiredDownloads.push(request.url());
  });
  await page.goto(server.resolvedUrls.local[0]);
  const doctor = page.getByRole("button", { name: "Doctor", exact: true });
  const screenshots = process.env.DOCTOR_SCREENSHOTS_DIR;
  await doctor.click();
  const dialog = page.getByRole("dialog", { name: "Pipeline Doctor" });
  const run = dialog.getByRole("button", { name: "Run pipeline" });
  const batch = dialog.getByRole("region", { name: "Test batch" });
  const preflight = dialog.getByRole("region", { name: "Prerequisite checks" });
  const disclosure = preflight.locator("summary");
  const recheck = preflight.getByRole("button", { name: "Recheck prerequisites" });
  const gpu = preflight.getByRole("listitem").filter({ hasText: "WebGPU hardware acceleration" });
  await preflight.getByRole("status").filter({ hasText: /passed/i }).waitFor();
  assert.equal(await recheck.isVisible(), false);
  await disclosure.press("Enter");
  await gpu.getByText("Passed", { exact: true }).waitFor();
  await batch.getByRole("status").filter({ hasText: "Close Doctor and open a photo folder in Studio" }).waitFor();
  assert.equal(await run.isDisabled(), true);
  if (screenshots) await dialog.screenshot({ path: join(screenshots, "doctor-in-app-blocked.png") });
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  assert.equal(await doctor.evaluate(el => el === document.activeElement), true);

  // Use a real, persistable directory handle without opening the native picker.
  await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory();
    const folder = await root.getDirectoryHandle("Synthetic rink", { create: true });
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 200;
    const ctx = canvas.getContext("2d");
    for (let index = 0; index < 6; index++) {
      ctx.fillStyle = "#ced9e8";
      ctx.fillRect(0, 0, 320, 200);
      ctx.strokeStyle = "#a94444";
      ctx.strokeRect(15, 15, 290, 170);
      ctx.fillStyle = "#233149";
      ctx.fillRect(130 + index, index < 3 ? 60 : 110, 22, 12);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg"));
      const handle = await folder.getFileHandle(`sample-${index + 1}.jpg`, { create: true });
      const stream = await handle.createWritable();
      await stream.write(blob);
      await stream.close();
    }
    // Supply known timestamps in the scan response because OPFS can't set mtime.
    window.showDirectoryPicker = async () => folder;
    const createWorker = window.Worker;
    window.Worker = class extends createWorker {
      set onmessage(handler) {
        super.onmessage = event => {
          if (event.data?.type === "scan_directory_result" && event.data.ok) {
            for (const asset of event.data.assets) {
              const index = Number(/^sample-(\d+)\.jpg$/.exec(asset.fileName)?.[1]) - 1;
              if (!Number.isFinite(index)) continue;
              const lastModified = Date.UTC(2025, 0, 1) + (index < 3 ? 0 : 4000) + (index % 3) * 700;
              asset.cameraLastModified = lastModified;
            }
          }
          handler?.(event);
        };
      }
    };
  });
  await page.getByRole("button", { name: /Open SD Card \/ Folder/ }).click();
  await page.getByText(/Found 6 photos in/).first().waitFor();
  const header = page.locator("header.app-header");
  assert.equal(await header.getByRole("button", { name: /Roster/ }).count(), 0);
  assert.equal(await header.getByRole("combobox", { name: "Team", exact: true }).count(), 0);
  await header.getByRole("link", { name: "SnoKing Jr Thunderbirds" }).waitFor();
  const jerseys = header.getByLabel("Our jerseys", { exact: true });
  await jerseys.selectOption("white");
  assert.equal(await jerseys.inputValue(), "white");
  if (screenshots) await header.screenshot({ path: join(screenshots, "organization-after-jersey.png") });

  const gallery = page.getByRole("main", { name: "Photo gallery" });
  const filters = gallery.getByRole("group", { name: "Show" });
  await filters.getByRole("button", { name: /^All Ranked/ }).click();
  await page.waitForURL(/organization=snoking-jr-thunderbirds/);
  await gallery.locator("[data-card-open]").first().click();
  const loupe = page.getByRole("dialog");
  const assignment = loupe.getByRole("form", { name: "Assign player ID to main player" });
  await assignment.getByRole("textbox", { name: "Main player" }).fill("#14 Alex");
  await assignment.getByRole("button", { name: "Assign", exact: true }).click();
  await loupe.getByText("Main player · #14 Alex", { exact: true }).waitFor();
  if (screenshots) await loupe.screenshot({ path: join(screenshots, "after-manual-label.png") });
  await loupe.getByRole("button", { name: "Close", exact: true }).click();
  await filters.getByRole("button", { name: /^Assigned/ }).click();
  await gallery.getByText("#14 Alex", { exact: true }).waitFor();
  assert.equal(await gallery.locator("[data-card-open]").count(), 1);

  await doctor.click();
  await batch.getByText("Studio folder: Synthetic rink", { exact: true }).waitFor();
  await preflight.getByRole("status").filter({ hasText: "All required checks passed" }).waitFor();
  assert.equal(await run.isEnabled(), true);
  assert.equal(await recheck.isVisible(), false);
  if (screenshots) await dialog.screenshot({ path: join(screenshots, "doctor-prerequisites-collapsed.png") });
  await disclosure.click();
  await page.evaluate(() => {
    Object.defineProperty(navigator, "gpu", { value: undefined, configurable: true });
  });
  await recheck.click();
  await gpu.getByText("Failed", { exact: true }).waitFor();
  await preflight.getByRole("status").filter({ hasText: "Required checks failed" }).waitFor();
  await batch.getByRole("status").filter({ hasText: "A required browser check failed" }).waitFor();
  assert.equal(await run.isDisabled(), true);

  await page.evaluate(() => {
    Reflect.deleteProperty(navigator, "gpu");
    Object.defineProperty(window, "showDirectoryPicker", { value: undefined, configurable: true });
  });
  await recheck.click();
  await gpu.getByText("Passed", { exact: true }).waitFor();
  await preflight.getByRole("listitem").filter({ hasText: "File System Access" })
    .getByText("Warning", { exact: true }).waitFor();
  assert.equal(await run.isEnabled(), true);
  if (screenshots) await preflight.screenshot({ path: join(screenshots, "doctor-prerequisites-expanded.png") });
  await disclosure.click();
  await preflight.getByRole("status").filter({ hasText: "Passed with warnings" }).waitFor();
  assert.equal(await recheck.isVisible(), false);

  await run.click();
  const cancel = batch.getByRole("button", { name: "Cancel run" });
  await cancel.waitFor();
  const spacing = await batch.evaluate(el => {
    const description = el.querySelector("p.muted").getBoundingClientRect();
    const [run, cancel] = [...el.querySelectorAll("button")].map(button => button.getBoundingClientRect());
    return { above: run.top - description.bottom, between: cancel.left - run.right };
  });
  assert.ok(spacing.above >= 12 && spacing.between >= 8, JSON.stringify(spacing));
  if (screenshots) await batch.screenshot({ path: join(screenshots, "doctor-running-controls.png") });
  const bursts = dialog.getByRole("region", { name: "Burst results" });
  await bursts.getByText("2 multi-frame bursts · 2 groups", { exact: false }).waitFor({ timeout: 100_000 });
  assert.equal(await bursts.getByRole("row").count(), 7);
  assert.match(await bursts.getByRole("row").filter({ hasText: "sample-6.jpg" }).innerText(), /\+1400 ms/);
  const phases = dialog.getByRole("region", { name: "Pipeline phases" });
  assert.match(await phases.getByRole("listitem").filter({ hasText: "Capture" }).innerText(), /6 processed/);
  assert.match(await phases.getByRole("listitem").filter({ hasText: "Portfolio ranking" }).innerText(), /6 processed/);
  await phases.getByRole("listitem").filter({ hasText: "Panoramic verification" })
    .getByText("Focus worker processed", { exact: false }).waitFor({ timeout: 200_000 });
  assert.equal(await phases.getByRole("listitem").filter({ hasText: /jersey|recovery/i }).count(), 0);
  assert.deepEqual(retiredDownloads, []);
  const outcomes = await phases.getByRole("listitem").allTextContents();
  console.log("Doctor phase outcomes:", outcomes.join("\n"));
  assert.equal(await batch.getByRole("alert").count(), 0);
  if (screenshots) {
    await batch.screenshot({ path: join(screenshots, "doctor-in-app-controls.png") });
    await phases.screenshot({ path: join(screenshots, "doctor-in-app-phases.png") });
    await bursts.screenshot({ path: join(screenshots, "doctor-in-app-bursts.png") });
  }
  await dialog.getByRole("button", { name: "Close", exact: true }).click();
  await dialog.waitFor({ state: "hidden" });
});
