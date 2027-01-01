import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

const fixture = "/tooltip-studio";
const screenshots = process.env.TOOLTIP_SCREENSHOTS_DIR;

async function assertPainted(tip) {
  await tip.waitFor({ state: "visible" });
  assert.equal(await tip.evaluate((el) => {
    const { left, right, top, bottom } = el.getBoundingClientRect();
    return [top + 6, bottom - 6].every((y) =>
      [left + 8, right - 8].every((x) => document.elementFromPoint(x, y) === el));
  }), true, `Tooltip is clipped or covered: ${await tip.textContent()}`);
}

async function checkTooltips(page, scope) {
  const session = await page.context().newCDPSession(page);
  try {
    return await checkTriggers(page, scope, session);
  } finally {
    await session.detach();
  }
}

async function checkTriggers(page, scope, session) {
  const triggers = scope.locator("[aria-describedby]").filter({ visible: true });
  let checked = 0;
  for (const trigger of await triggers.all()) {
    const ids = (await trigger.getAttribute("aria-describedby")).split(/\s+/);
    const tip = page.locator('[role="tooltip"]').and(page.locator(
      ids.map(id => `[id=${JSON.stringify(id)}]`).join(","),
    ));
    if (!(await tip.count())) continue;
    checked++;
    const text = await tip.textContent();
    await trigger.scrollIntoViewIfNeeded();
    // Chromium includes the computed accessible description in its AX tree even when the popover is closed.
    const { root } = await session.send("DOM.getDocument");
    const { nodeId } = await session.send("DOM.querySelector", {
      nodeId: root.nodeId,
      selector: `[aria-describedby=${JSON.stringify(ids.join(" "))}]`,
    });
    const { nodes } = await session.send("Accessibility.getPartialAXTree", { nodeId });
    assert.ok(nodes[0]?.description?.value.includes(text), `Missing accessible description: ${text}`);
    assert.equal(await trigger.evaluate(el => el.tabIndex), 0);

    await trigger.hover();
    await assertPainted(tip);
    if (checked === 1) {
      const anchor = await trigger.boundingBox();
      const box = await tip.boundingBox();
      const x = (Math.max(anchor.x, box.x) + Math.min(anchor.x + anchor.width, box.x + box.width)) / 2;
      await page.mouse.move(x, anchor.y + anchor.height / 2);
      await page.mouse.move(x, box.y + box.height / 2, { steps: 12 });
      await assertPainted(tip);
    }
    await page.keyboard.press("Escape");
    await tip.waitFor({ state: "hidden" });
    await page.mouse.move(0, 0);

    await page.keyboard.press("Tab");
    await trigger.focus();
    await assertPainted(tip);
    await trigger.press("Escape");
    await tip.waitFor({ state: "hidden" });
    assert.equal(await trigger.evaluate(el => el === document.activeElement), true);
    await page.keyboard.press("Tab");
    await tip.waitFor({ state: "hidden" });
  }
  return checked;
}

test("Studio tooltips are described, fully painted, hoverable, and dismissible", { timeout: 90_000 }, async t => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  await server.listen();
  const url = server.resolvedUrls.local[0];
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());

  const actual = await browser.newPage({ viewport: { width: 1100, height: 750 }, colorScheme: "dark" });
  await actual.goto(url);
  const cancel = actual.getByRole("button", { name: "Cancel", exact: true });
  await actual.locator(".funnel__stages").evaluate(el => { el.hidden = true; });
  await cancel.hover();
  await assertPainted(actual.getByRole("tooltip", { name: "Nothing is running." }));
  if (screenshots) {
    await actual.screenshot({ path: join(screenshots, "tooltip-after.png"), clip: { x: 0, y: 0, width: 1100, height: 325 } });
  }
  await actual.close();

  for (const viewport of [{ width: 1100, height: 750 }, { width: 390, height: 720 }]) {
    const page = await browser.newPage({ viewport });
    page.setDefaultTimeout(5_000);
    await page.route(url => url.pathname === fixture, async route => {
      const body = await server.transformIndexHtml(fixture, `<!doctype html><html lang="en">
        <head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
        <body><div id="root"></div><script type="module" src="/tests/fixtures/tooltip-studio.jsx"></script></body>
        </html>`);
      await route.fulfill({ contentType: "text/html", body });
    });
    await page.goto(new URL(fixture, url).href);
    await page.getByRole("button", { name: "Show details" }).click();
    assert.equal(await checkTooltips(page, page.locator(".funnel")), 15);
    assert.equal(await checkTooltips(page, page.locator(".gallery")), 10);
    for (const name of [/1 not analyzed/, /1 player blurry/, /1 not finalists/, /1 burst repeats/, /1 not chosen/]) {
      await page.getByRole("button", { name }).click();
      assert.equal(await checkTooltips(page, page.locator(".tip-anchor:has(> .gallery__dropped)")), 1);
    }

    await page.getByRole("button", { name: "Export Photos", exact: true }).click();
    assert.equal(await checkTooltips(page, page.locator(".finder-help:popover-open")), 1);

    await page.goto(new URL(`${fixture}?running`, url).href);
    await page.locator(".funnel__dropped-text").first().waitFor();
    assert.equal(await checkTooltips(page, page.locator(".funnel")), 14);

    await page.goto(new URL(`${fixture}?reset`, url).href);
    await page.getByRole("button", { name: "Reset", exact: true }).click();
    const dialog = page.getByRole("dialog", { name: "Sample dialog" });
    assert.equal(await checkTooltips(page, dialog), 1);
    await dialog.waitFor({ state: "visible" });
    await page.close();
  }
});
