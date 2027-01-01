import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("Studio previews unprocessed photos and requires a jersey for each game in scope", async (t) => {
  const server = await preview({
    build: { outDir: process.env.GAME_COUNTS_BASELINE_DIST ?? process.env.JERSEY_BASELINE_DIST ?? "dist" },
    preview: { host: "127.0.0.1", port: 0 },
  });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "gpu", { configurable: true, value: {
      requestAdapter: async () => ({
        info: { vendor: "test", architecture: "test" },
        features: new Set(),
        limits: { maxBufferSize: 1024 ** 3 },
      }),
    } });
    window.showDirectoryPicker = async () => { throw new Error("Sample card is not ready"); };
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory();
    const folder = await root.getDirectoryHandle("Sample card", { create: true });
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 320;
    const ctx = canvas.getContext("2d");
    for (let index = 0; index < 14; index++) {
      ctx.fillStyle = "#ddebf5";
      ctx.fillRect(0, 0, 480, 320);
      ctx.strokeStyle = "#b94853";
      ctx.lineWidth = 4;
      ctx.strokeRect(12, 12, 456, 296);
      ctx.beginPath();
      ctx.arc(240, 160, 64, 0, 2 * Math.PI);
      ctx.stroke();
      for (const [x, y, color] of [
        [132 + (index % 6) * 14, 110, index < 6 ? "#fff" : "#194b84"],
        [312 - (index % 6) * 10, 202, "#a33343"],
      ]) {
        ctx.fillStyle = color;
        ctx.strokeStyle = "#152537";
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(x + 22, y + 12);
        ctx.lineTo(x + 38, y);
        ctx.lineTo(x + 62, y + 18);
        ctx.lineTo(x + 53, y + 40);
        ctx.lineTo(x + 44, y + 34);
        ctx.lineTo(x + 44, y + 62);
        ctx.lineTo(x + 6, y + 62);
        ctx.lineTo(x + 6, y + 34);
        ctx.lineTo(x - 3, y + 40);
        ctx.lineTo(x - 12, y + 18);
        ctx.closePath();
        ctx.fill();
        ctx.stroke();
      }
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 1));
      const handle = await folder.getFileHandle(`sample-${index + 1}.jpg`, { create: true });
      const stream = await handle.createWritable();
      // Pad tiny synthetic JPEGs past the scanner's minimum photo size.
      await stream.write(new Blob([blob, new Uint8Array(8192)]));
      await stream.close();
    }
    window.showDirectoryPicker = async () => folder;
    const BrowserWorker = window.Worker;
    window.Worker = class extends BrowserWorker {
      set onmessage(handler) {
        super.onmessage = (event) => {
          if (event.data?.type === "scan_directory_result" && event.data.ok) {
            for (const asset of event.data.assets) {
              const index = Number(/^sample-(\d+)\.jpg$/.exec(asset.fileName)?.[1]) - 1;
              const lastModified = Date.UTC(2026, 0, 1, index < 6 ? 10 : 12, index < 6 ? index : index - 6);
              const file = new File([asset.primaryFile], asset.fileName, { type: "image/jpeg", lastModified });
              Object.assign(asset, { lastModified, primaryFile: file, jpegFile: file });
            }
          }
          handler?.(event);
        };
      }
    };
  });
  const gallery = page.getByRole("main", { name: "Photo gallery" });
  const galleryPreviews = gallery.getByRole("list", { name: "Source photo previews" });
  await gallery.getByText("No photos yet", { exact: true }).waitFor();
  assert.equal(await galleryPreviews.count(), 0);
  const openFolder = page.getByRole("button", { name: "Open SD Card / Folder", exact: true });
  assert.equal(await openFolder.getByText("Open SD Card / Folder", { exact: true }).isVisible(), true);
  await openFolder.click();
  await page.getByText(/Found 14 photos across 2 games/).waitFor();
  const gamePicker = page.getByRole("combobox", { name: "Game", exact: true });
  const gameCountScreenshots = process.env.GAME_COUNTS_SCREENSHOTS_DIR;
  if (gameCountScreenshots && process.env.GAME_COUNTS_BASELINE_DIST) {
    await gamePicker.selectOption({ index: 1 });
    await page.getByRole("button", { name: "White", exact: true }).click();
    await page.locator(".jersey-setup").waitFor({ state: "hidden" });
    await page.screenshot({ path: join(gameCountScreenshots, "game-counts-before.png") });
    return;
  }
  const screenshots = process.env.JERSEY_SCREENSHOTS_DIR;
  if (screenshots && process.env.JERSEY_BASELINE_DIST) {
    await page.screenshot({ path: join(screenshots, "jersey-before.png") });
    return;
  }
  assert.equal(await openFolder.isEnabled(), true);
  assert.equal(await openFolder.locator("svg").isVisible(), true);
  assert.equal(await openFolder.getByText("Open SD Card / Folder", { exact: true }).isVisible(), false);
  assert.equal(await openFolder.locator("kbd").isVisible(), false);

  const run = page.getByRole("button", { name: "Run", exact: true });
  const setup = page.getByRole("region", { name: /choose our jersey/i });
  const assertPreviews = async (scope, expectedFiles) => {
    await Promise.all(expectedFiles.map((file) =>
      scope.getByRole("img", { name: `Sample photo: ${file}`, exact: true }).waitFor(),
    ));
    const previews = scope.locator("img");
    assert.equal(await previews.count(), expectedFiles.length);
    assert.deepEqual(await previews.evaluateAll(async (images) => {
      await Promise.all(images.map((image) => image.decode()));
      return images.map((image) => image.alt.replace("Sample photo: ", ""));
    }), expectedFiles);
  };
  const gameOneFiles = ["sample-1.jpg", "sample-3.jpg", "sample-4.jpg", "sample-6.jpg"];
  const gameTwoFiles = ["sample-8.jpg", "sample-10.jpg", "sample-12.jpg", "sample-14.jpg"];
  await setup.getByRole("heading", { name: "Game 1: choose our jersey" }).waitFor();
  await assertPreviews(setup, gameOneFiles);
  assert.equal(await galleryPreviews.count(), 0);
  assert.equal(await run.isDisabled(), true);
  await run.press("Enter");
  await page.getByText(/Found 14 photos across 2 games/).waitFor();
  if (screenshots) await page.screenshot({ path: join(screenshots, "jersey-previews.png") });
  await setup.getByRole("button", { name: "White", exact: true }).click();
  await setup.getByRole("heading", { name: "Game 2: choose our jersey" }).waitFor();
  await assertPreviews(setup, gameTwoFiles);
  assert.equal(await run.isDisabled(), true);

  await page.getByRole("button", { name: "Games: 2 of 2" }).click();
  const games = page.getByRole("region", { name: "Select games" });
  const firstGame = games.getByRole("checkbox", { name: /Game 1/ });
  const secondGame = games.getByRole("checkbox", { name: /Game 2/ });
  const waitForGalleryCount = (count) => page.waitForFunction((expected) => {
    const button = [...document.querySelectorAll(".gallery__filters button")]
      .find((element) => element.textContent?.startsWith("All Ranked"));
    return button?.querySelector(".segmented__count")?.textContent?.replace(/\D/g, "") === String(expected);
  }, count);
  const assertCaptured = async (count) => {
    const countText = await page.locator(".funnel__stage").first().locator(".funnel__count").innerText();
    assert.equal(countText.split("\n")[0], String(count));
  };
  await secondGame.uncheck();
  assert.equal(await run.isEnabled(), true);
  assert.equal(await gamePicker.locator("option").first().textContent(), "Selected games (6 photos)");
  await waitForGalleryCount(6);
  await assertCaptured(6);
  if (screenshots) await page.screenshot({ path: join(screenshots, "games-excluded.png") });
  await firstGame.uncheck();
  assert.equal(await run.isDisabled(), true);
  await firstGame.check();
  assert.equal(await run.isEnabled(), true);
  await secondGame.check();
  assert.equal(await run.isDisabled(), true);
  await waitForGalleryCount(14);
  await page.getByRole("button", { name: "Games: 2 of 2" }).click();

  assert.match(await gamePicker.locator("option").nth(1).textContent(), /^Game 1 · [^(]+ \(6 photos\)$/);
  assert.match(await gamePicker.locator("option").nth(2).textContent(), /^Game 2 · [^(]+ \(8 photos\)$/);
  await gamePicker.selectOption({ index: 1 });
  await setup.waitFor({ state: "hidden" });
  await assertCaptured(6);
  await waitForGalleryCount(6);
  if (gameCountScreenshots) await page.screenshot({ path: join(gameCountScreenshots, "game-counts-after.png") });
  assert.equal(await run.isEnabled(), true);
  await gamePicker.selectOption({ index: 0 });
  await assertCaptured(14);
  assert.equal(await run.isDisabled(), true);
  await setup.getByRole("button", { name: "Color", exact: true }).click();
  await setup.waitFor({ state: "hidden" });
  assert.equal(await run.isEnabled(), true);
  await page.getByRole("button", { name: "Our jerseys: 1 white, 1 color", exact: true }).waitFor();
  if (screenshots) await page.screenshot({ path: join(screenshots, "jersey-selected.png") });
  await gamePicker.selectOption({ index: 1 });
  await assertCaptured(6);
  await waitForGalleryCount(6);
  await gallery.getByText("Ready to filter", { exact: true }).waitFor();
  await assertPreviews(galleryPreviews, gameOneFiles);
  await gamePicker.selectOption({ index: 2 });
  await assertCaptured(8);
  await waitForGalleryCount(8);
  await assertPreviews(galleryPreviews, gameTwoFiles);
  if (gameCountScreenshots) await page.screenshot({ path: join(gameCountScreenshots, "game-counts-next-game.png") });
  await gamePicker.selectOption({ index: 0 });
  await assertCaptured(14);
  await waitForGalleryCount(14);
});
