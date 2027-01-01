import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("Doctor runs a small batch through the production pipeline and reports bursts", {
  timeout: 120_000,
}, async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const studio = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  await studio.goto(server.resolvedUrls.local[0]);
  const link = studio.getByRole("link", { name: "Doctor (opens in a new tab)" });
  const screenshots = process.env.DOCTOR_SCREENSHOTS_DIR;
  if (screenshots) {
    await link.waitFor();
    await studio.screenshot({ path: join(screenshots, "doctor-entry.png") });
  }
  const [page] = await Promise.all([studio.waitForEvent("popup"), link.click()]);
  const run = page.getByRole("button", { name: "Run pipeline" });
  await run.waitFor();
  assert.equal(await run.isDisabled(), true);
  const photos = page.getByLabel("Photos (up to 24 files)");

  await photos.setInputFiles(Array.from({ length: 25 }, (_, index) => ({
    name: `extra-${index}.jpg`,
    mimeType: "image/jpeg",
    buffer: Buffer.alloc(0),
  })));
  await page.getByRole("alert").filter({ hasText: "Choose at most 24 files." }).waitFor();
  assert.equal(await run.isDisabled(), true);

  await photos.evaluate(async input => {
    const canvas = document.createElement("canvas");
    canvas.width = 320;
    canvas.height = 200;
    const ctx = canvas.getContext("2d");
    const transfer = new DataTransfer();
    for (let index = 0; index < 6; index++) {
      ctx.fillStyle = "#ced9e8";
      ctx.fillRect(0, 0, 320, 200);
      ctx.strokeStyle = "#a94444";
      ctx.strokeRect(15, 15, 290, 170);
      ctx.fillStyle = "#233149";
      ctx.fillRect(130 + index, index < 3 ? 60 : 110, 22, 12);
      const blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg"));
      const captureOffset = (index < 3 ? 0 : 2000) + (index % 3) * 100;
      transfer.items.add(new File([blob], `sample-${index + 1}.jpg`, {
        type: blob.type,
        lastModified: Date.UTC(2025, 0, 1) + captureOffset,
      }));
    }
    input.files = transfer.files;
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });

  await run.click();
  const bursts = page.getByRole("region", { name: "Burst results" });
  await bursts.getByText("2 multi-frame bursts · 2 groups", { exact: false }).waitFor({ timeout: 100_000 });
  assert.equal(await bursts.getByRole("row").count(), 7);
  assert.match(await bursts.getByRole("row").filter({ hasText: "sample-6.jpg" }).innerText(), /\+200 ms/);
  const phases = page.getByRole("region", { name: "Pipeline phases" });
  assert.match(await phases.getByRole("listitem").filter({ hasText: "Capture" }).innerText(), /6 processed/);
  assert.match(await phases.getByRole("listitem").filter({ hasText: "Portfolio ranking" }).innerText(), /6 processed/);
  assert.match(await phases.getByRole("listitem").filter({ hasText: "Roster recovery" }).innerText(), /No photos processed/);
  assert.equal(await page.getByRole("alert").count(), 0);
  if (screenshots) await page.screenshot({ path: join(screenshots, "doctor-bursts.png"), fullPage: true });
});
