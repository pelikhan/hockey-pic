import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("Studio keeps one Learning status button to the right of the gallery filters", async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1360, height: 800 } });
  await page.goto(server.resolvedUrls.local[0]);

  const gallery = page.getByRole("main", { name: "Photo gallery" });
  const toolbar = gallery.locator(".gallery__toolbar");
  const filters = toolbar.getByRole("group", { name: "Show" });
  const learning = page.getByRole("button", { name: /^Learning:/ });
  const off = toolbar.getByRole("button", { name: "Learning: Off", exact: true });
  const recording = toolbar.getByRole("button", { name: "Learning: Recording", exact: true });
  const dialog = page.getByRole("dialog", { name: "Learning", exact: true });
  const shortcut = dialog.getByRole("button", { name: "Worth another look", exact: true });
  const screenshots = process.env.LEARNING_SCREENSHOTS_DIR;

  await off.waitFor();
  assert.equal(await learning.count(), 1);
  assert.equal(await filters.getByRole("button", { name: /^Learning:/ }).count(), 0);
  const filterBox = await filters.boundingBox();
  const learningBox = await off.boundingBox();
  assert.ok(learningBox.x >= filterBox.x + filterBox.width, "Learning should be to the right of the filter group");
  assert.ok(learningBox.y >= filterBox.y && learningBox.y + learningBox.height <= filterBox.y + filterBox.height,
    "Learning should share the filters' row");
  if (screenshots) await toolbar.screenshot({ path: join(screenshots, "learning-gallery-after.png") });
  await off.press("Enter");
  const checkbox = dialog.getByRole("checkbox", { name: "Record my culling decisions" });
  await checkbox.waitFor();
  assert.equal(await shortcut.count(), 0);
  await checkbox.check();
  await shortcut.waitFor();

  await shortcut.press("Enter");
  const reviewTab = dialog.getByRole("button", { name: "Review", exact: true, pressed: true });
  await reviewTab.waitFor();
  assert.equal(await reviewTab.evaluate(el => el === document.activeElement), true);
  assert.equal(await dialog.getByLabel("Review list").inputValue(), "Worth another look");
  await dialog.getByRole("button", { name: "Back to setup" }).click();
  await checkbox.waitFor();
  assert.equal(await checkbox.isChecked(), true);

  await page.keyboard.press("Escape");
  await dialog.waitFor({ state: "hidden" });
  await recording.waitFor();
  assert.equal(await learning.count(), 1);
  assert.equal(await toolbar.getByRole("button", { name: "Worth another look", exact: true }).count(), 0);
  assert.equal(await recording.evaluate(el => el === document.activeElement), true);
  if (screenshots) {
    await recording.blur();
    await toolbar.screenshot({ path: join(screenshots, "learning-gallery-recording.png") });
  }

  await page.reload();
  await recording.waitFor();
  await page.setViewportSize({ width: 480, height: 800 });
  const narrow = await recording.boundingBox();
  assert.ok(narrow.x >= 0 && narrow.x + narrow.width <= 480, "Learning should stay inside the narrow viewport");
});

test("Learning keeps the error visible when opened from the status button", async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.addInitScript(() => {
    localStorage.setItem("hockey-pic:learning-v1", JSON.stringify({ mode: "invalid", collect: true }));
  });
  await page.goto(server.resolvedUrls.local[0]);

  await page.getByRole("button", { name: "Learning: Needs attention", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Learning", exact: true });
  await dialog.getByRole("alert").filter({ hasText: "Unrecognized learning settings." }).waitFor();
  await dialog.getByRole("button", { name: "Refresh", exact: true }).waitFor();
});
