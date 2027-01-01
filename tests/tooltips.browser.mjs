import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

const fixture = "/tooltip-studio";
const screenshots = process.env.TOOLTIP_SCREENSHOTS_DIR;

async function openSyntheticStudio(page, server, query = "") {
  await page.route(url => url.pathname === fixture, async route => {
    const body = await server.transformIndexHtml(fixture, `<!doctype html><html lang="en">
      <head><meta name="viewport" content="width=device-width, initial-scale=1"></head>
      <body><div id="root"></div><script type="module" src="/tests/fixtures/tooltip-studio.jsx"></script></body>
      </html>`);
    await route.fulfill({ contentType: "text/html", body });
  });
  await page.goto(new URL(`${fixture}${query}`, server.resolvedUrls.local[0]).href);
}

test("Studio cursors distinguish clickable, disabled, and text controls", async t => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  await server.listen();
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(8000);
  await openSyntheticStudio(page, server, "?gallery");

  const cursor = control => control.evaluate(el => getComputedStyle(el).cursor);
  const button = name => page.getByRole("button", { name, exact: true });
  const shortcuts = page.locator(".shortcut-settings > summary");
  assert.equal(await cursor(shortcuts), "pointer");
  await shortcuts.click();
  assert.equal(await cursor(button("Save shortcuts")), "pointer");
  await shortcuts.click();

  assert.equal(await cursor(page.locator(".card__open").first()), "pointer");
  assert.equal(await cursor(button("List view")), "pointer");
  assert.equal(await cursor(button("Cancel")), "not-allowed");
  assert.equal(await cursor(page.getByLabel("Sort", { exact: true })), "pointer");

  const search = page.getByRole("searchbox", { name: "Search photos" });
  assert.equal(await cursor(search), "text");
  await button("List view").click();
  const selectAll = page.locator("label.check").filter({ hasText: "Select all" });
  const checkbox = selectAll.getByRole("checkbox");
  for (const control of [selectAll, checkbox]) assert.equal(await cursor(control), "pointer");
  await search.fill("no matching photo");
  await page.getByText("No photos match").waitFor();
  for (const control of [selectAll, checkbox]) assert.equal(await cursor(control), "not-allowed");
});

test("List view sorts micro previews and edits only checked results as one undo step", async t => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  await server.listen();
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  page.setDefaultTimeout(8000);
  await openSyntheticStudio(page, server, "?gallery");
  const gallery = page.getByRole("main");
  const button = name => gallery.getByRole("button", { name, exact: true });
  await gallery.locator(".card__open").first().waitFor();
  await button("List view").click();
  const rows = gallery.getByRole("listitem");
  const preview = rows.first().locator("img");
  await preview.waitFor();
  assert.ok((await preview.boundingBox()).width <= 64);
  assert.ok(await rows.count() < 60);
  await gallery.getByLabel("Select rink-59.jpg").check();
  await page.keyboard.press("ArrowDown");
  await page.keyboard.press("Space");
  assert.ok(await gallery.getByLabel("Select rink-58.jpg").isChecked());
  await gallery.getByLabel("Sort", { exact: true }).selectOption("file_name");
  assert.match(await rows.first().innerText(), /rink-0\.jpg/);
  await button("Ascending").click();
  assert.ok(await rows.first().getByRole("checkbox").isChecked());
  await gallery.getByLabel("Select all 60").check();
  await gallery.getByLabel("Search photos").fill("rink-1");
  await gallery.getByLabel("Select all 11").waitFor();
  await button("Favorite").click();
  await gallery.getByLabel("Search photos").clear();
  await gallery.getByLabel("Sort", { exact: true }).selectOption("rating");
  assert.match(await rows.first().innerText(), /rink-19\.jpg/);
  await gallery.getByRole("button", { name: /Favorites.*11 photos/ }).click();
  await gallery.getByLabel("Select all 11").check();
  await gallery.getByLabel("Rate selected photos").selectOption("2");
  assert.match(await rows.first().innerText(), /2 \/ 5/);
  await button("Undo").click();
  assert.match(await rows.first().innerText(), /4 \/ 5/);
  await button("Undo").click();
  await gallery.getByText("No photos match").waitFor();
  await gallery.getByRole("button", { name: /All Ranked/ }).click();
  await gallery.getByLabel("Select all 60").check();
  await button("Exclude").click();
  await gallery.getByRole("button", { name: /Blurry \/ Rejected.*60 photos/ }).waitFor();
  await page.setViewportSize({ width: 375, height: 800 });
  await page.waitForFunction(() => document.querySelector(".photo-row").clientWidth < 375);
  assert.ok(await rows.first().evaluate(row => row.scrollWidth <= row.clientWidth));
});

async function checkDisclosure(toggle, { selector, pseudo = null, property = "block-size", opening, unfocusable }) {
  const { sizes, focusEntered } = await toggle.evaluate(async (button, { selector, pseudo, property, unfocusable }) => {
    const targets = [...document.querySelectorAll(selector)];
    const readSizes = () => targets.map(target =>
      parseFloat(getComputedStyle(target, pseudo).getPropertyValue(property)));
    const start = readSizes();
    button.click();
    await new Promise(requestAnimationFrame);
    await new Promise(requestAnimationFrame);
    await new Promise(requestAnimationFrame);
    const middle = readSizes();
    const control = unfocusable ? document.querySelector(unfocusable) : null;
    control?.focus();
    const focusEntered = control === document.activeElement;
    await new Promise(resolve => setTimeout(resolve, 300));
    return { sizes: readSizes().map((end, index) => [start[index], middle[index], end]), focusEntered };
  }, { selector, pseudo, property, unfocusable });
  assert.equal(focusEntered, false, "Closing content should not accept focus during the transition");
  assert.ok(sizes.length > 0);
  for (const size of sizes) {
    const [start, middle, end] = size;
    assert.ok(opening ? start < middle && middle < end : start > middle && middle > end,
      `${selector} did not interpolate: ${size.join(", ")}`);
  }
}

test("Studio disclosures animate in both directions and respect reduced motion", async t => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  await server.listen();
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
  const images = process.env.DISCLOSURE_SCREENSHOTS_DIR;
  const capture = async (target, name) => {
    if (images) await target.screenshot({ path: join(images, `disclosure-${name}.png`) });
  };
  await page.goto(server.resolvedUrls.local[0]);

  const scoring = page.getByLabel("Scoring controls", { exact: true });
  const sidebar = page.locator(".controls");
  await capture(sidebar, "scoring-collapsed");
  for (const opening of [true, false]) {
    await checkDisclosure(scoring, { selector: ".studio__body", property: "grid-template-columns", opening });
    if (opening) await capture(sidebar, "scoring-expanded");
  }
  await page.setViewportSize({ width: 480, height: 900 });
  for (const opening of [true, false]) {
    await checkDisclosure(scoring, {
      selector: ".controls details", pseudo: "::details-content", opening,
      unfocusable: opening ? undefined : ".controls input",
    });
  }
  await page.setViewportSize({ width: 1200, height: 900 });

  await page.getByRole("button", { name: "Doctor", exact: true }).click();
  const doctor = page.getByRole("dialog", { name: "Pipeline Doctor" });
  const prerequisites = doctor.getByRole("region", { name: "Prerequisite checks" });
  const summary = prerequisites.locator("summary");
  for (const opening of [true, false]) {
    await checkDisclosure(summary, { selector: ".doctor__panel details", pseudo: "::details-content", opening });
    if (opening) await capture(prerequisites, "doctor-expanded");
  }
  await doctor.getByRole("button", { name: "Close", exact: true }).click();

  await page.getByRole("button", { name: /^Learning:/ }).click();
  await page.getByRole("button", { name: "More learning tools" }).click();
  const matching = page.locator(".learning-card").filter({ has: page.locator("summary", { hasText: "Visual matching" }) });
  for (const opening of [true, false]) {
    await checkDisclosure(matching.locator("summary"), {
      selector: "details.learning-card:has(input[aria-label='Rink'])", pseudo: "::details-content", opening,
    });
    if (opening) await capture(matching, "learning-expanded");
  }

  await openSyntheticStudio(page, server);
  const toggle = page.locator(".funnel button[aria-expanded]");
  const funnel = page.locator(".funnel");
  const details = page.locator(".funnel__details");
  await capture(funnel, "funnel-collapsed");
  for (const opening of [true, false]) {
    await checkDisclosure(toggle, { selector: ".funnel__stages, .funnel__details", opening });
    if (opening) await capture(funnel, "funnel-expanded");
  }
  await page.waitForFunction(() => !document.querySelector(".funnel__details").hasChildNodes());

  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const opening of [true, false]) {
    await toggle.press("Enter");
    assert.equal(await toggle.getAttribute("aria-expanded"), String(opening));
    assert.equal(await details.isVisible(), opening);
    assert.equal(await details.evaluate(el => el.getAnimations().length), 0);
  }
});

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
    await openSyntheticStudio(page, server);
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
