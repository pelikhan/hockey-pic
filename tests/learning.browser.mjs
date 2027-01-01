import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("Studio keeps learning status and controls behind one header button", async t => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1360, height: 800 } });
  await page.goto(server.resolvedUrls.local[0]);

  const header = page.locator("header.app-header");
  const learning = header.getByRole("button", { name: /^Learning:/ });
  const off = header.getByRole("button", { name: "Learning: Off", exact: true });
  const recording = header.getByRole("button", { name: "Learning: Recording", exact: true });
  const dialog = page.getByRole("dialog", { name: "Learning", exact: true });
  const shortcut = dialog.getByRole("button", { name: "Worth another look", exact: true });
  const screenshots = process.env.LEARNING_SCREENSHOTS_DIR;

  await off.waitFor();
  assert.equal(await learning.count(), 1);
  assert.equal(await header.getByText("Off", { exact: true }).filter({ visible: true }).count(), 0);
  if (screenshots) await header.screenshot({ path: join(screenshots, "learning-after.png") });
  await off.press("Enter");
  const checkbox = dialog.getByRole("checkbox", { name: "Record my culling decisions" });
  await checkbox.waitFor();
  assert.equal(await shortcut.count(), 0);
  await checkbox.check();
  await shortcut.waitFor();
  if (screenshots) await dialog.screenshot({ path: join(screenshots, "learning-setup.png") });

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
  assert.equal(await header.getByRole("button", { name: "Worth another look", exact: true }).count(), 0);
  assert.equal(await recording.evaluate(el => el === document.activeElement), true);
  if (screenshots) {
    await recording.blur();
    await header.screenshot({ path: join(screenshots, "learning-recording.png") });
  }

  await page.reload();
  await recording.waitFor();
});
