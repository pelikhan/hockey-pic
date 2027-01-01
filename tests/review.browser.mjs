import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve, relative, join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { build, createServer, preview } from "vite";

const artifacts = process.env.REVIEW_ARTIFACTS_DIR;
const root = resolve(".");
const baselineRef = process.env.REVIEW_BASELINE_REF ?? "e23510db398020e66482e96e0c7676d0cdb06b61";
const tracked = new Set(execFileSync("git", ["ls-tree", "-r", "--name-only", baselineRef, "src"], { encoding: "utf8" }).trim().split("\n"));
const html = `<div id="root"></div><script type="module">
  import "/@vite/client";
  import RefreshRuntime from "/@react-refresh";
  RefreshRuntime.injectIntoGlobalHook(window);
  window.$RefreshReg$ = () => {};
  window.$RefreshSig$ = () => type => type;
  window.__vite_plugin_react_preamble_installed__ = true;
  await import("/tests/fixtures/review-studio.jsx");
</script>`;

async function setup(t, baseline = false, production = false) {
  const options = {
    server: { host: "127.0.0.1", port: 0 },
    plugins: baseline ? [{
      name: "baseline-source", enforce: "pre",
      load(id) {
        const path = relative(root, id.split("?")[0]);
        if (tracked.has(path)) return execFileSync("git", ["show", `${baselineRef}:${path}`], { encoding: "utf8" });
      },
    }] : [],
  };
  let server;
  let url;
  if (production) {
    const output = await mkdtemp(join(tmpdir(), "rinkrank-review-"));
    t.after(async () => {
      if (server) await new Promise((resolve) => server.httpServer.close(resolve));
      await rm(output, { recursive: true });
    });
    await build({
      ...options, logLevel: "error",
      build: {
        outDir: output, emptyOutDir: true, minify: true,
        rollupOptions: { input: resolve("tests/fixtures/review.html") },
      },
    });
    server = await preview({
      logLevel: "error", build: { outDir: output },
      preview: { host: "127.0.0.1", port: 0 },
    });
    url = `${server.resolvedUrls.local[0]}tests/fixtures/review.html`;
  } else {
    server = await createServer(options);
    await server.listen();
    t.after(() => server.close());
    url = `${server.resolvedUrls.local[0]}review-playtest`;
  }
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1600, height: 1100 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.stack));
  if (!production) await page.route(url, (route) => route.fulfill({ contentType: "text/html", body: html }));
  await page.goto(url);
  await page.getByRole("button", { name: "Review burst leaders" }).click();
  assert.ok(await page.locator(".gallery__scroll .card").count() < 100, "Gallery DOM should be virtualized");
  await page.locator(".loupe__stage .photo-image").first().waitFor();
  // Avoid the intentionally expensive enhancement path in navigation benchmarks.
  await page.keyboard.press("e");
  await page.waitForTimeout(300);
  t.after(() => assert.deepEqual(errors, []));
  return { page, url };
}

async function navigation(page, count = 10) {
  return page.evaluate(async (count) => {
    const latencies = [];
    for (let i = 0; i < count; i++) {
      const stage = document.querySelector(".loupe__stage");
      const before = document.querySelector(".sheet__description").textContent;
      const start = performance.now();
      stage.dispatchEvent(new KeyboardEvent("keydown", {
        key: "ArrowRight", code: "ArrowRight", bubbles: true,
      }));
      stage.dispatchEvent(new KeyboardEvent("keyup", { key: "ArrowRight", code: "ArrowRight", bubbles: true }));
      await new Promise((resolve) => {
        const paint = () => {
          const current = document.querySelector('.loupe__photo[data-current] img');
          if (document.querySelector(".sheet__description").textContent !== before && current?.complete && current.naturalWidth > 0) {
            requestAnimationFrame(() => {
              latencies.push(performance.now() - start);
              resolve();
            });
          } else requestAnimationFrame(paint);
        };
        requestAnimationFrame(paint);
      });
    }
    return latencies;
  }, count);
}

test("baseline and current cached navigation on representative synthetic games", async (t) => {
  const results = {};
  for (const baseline of [true, false]) {
    await t.test(baseline ? "baseline" : "current", async (t) => {
      const { page } = await setup(t, baseline, true);
      const mode = baseline ? "baseline" : "current";
      if (artifacts) {
        await mkdir(artifacts, { recursive: true });
        await page.screenshot({ path: join(artifacts, `${mode}-review.png`) });
      }
      const latency = await navigation(page);
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "Switch sample game" }).click();
      await page.getByRole("button", { name: "Review burst leaders" }).click();
      await page.keyboard.press("e");
      await page.waitForTimeout(300);
      latency.push(...await navigation(page));
      latency.sort((a, b) => a - b);
      results[mode] = {
        games: 2, gamePhotos: 1200, burstSize: 80, transitions: latency.length,
        medianMs: latency[Math.floor(latency.length / 2)],
        p95Ms: latency[Math.ceil(latency.length * 0.95) - 1],
        maxMs: Math.max(...latency),
      };
      await page.keyboard.press("Escape");
      await page.getByRole("button", { name: "Review burst leaders" }).click();
      await page.keyboard.press("e");
      await page.waitForTimeout(300);
      const started = Date.now();
      const countsBefore = await page.evaluate(() => ({
        keys: window.reviewMetrics.keys, mouse: window.reviewMetrics.mouse,
      }));
      for (let i = 0; i < 6; i++) {
        await page.waitForTimeout(220);
        await page.keyboard.press(i % 2 ? "x" : "f");
        await page.waitForFunction((index) =>
          document.querySelector(".sheet__description")?.textContent.includes(`Sample-2-${String((index + 1) * 80).padStart(4, "0")}`),
        i);
      }
      const durationMs = Date.now() - started;
      const task = await page.evaluate((countsBefore) => ({
        keys: window.reviewMetrics.keys - countsBefore.keys,
        mouse: window.reviewMetrics.mouse - countsBefore.mouse,
        errors: window.reviewPhotos.slice(0, 401).filter((p, i) =>
          i % 80 === 0 && p.operatorDecision !== (i / 80 % 2 ? "reject" : "pick"),
        ).length,
      }), countsBefore);
      assert.equal(task.errors, 0);
      results[mode].scriptedReview = { photos: 6, durationMs, photosPerMinute: 360000 / durationMs, ...task };
      if (!baseline) assert.ok(results[mode].p95Ms < 100, JSON.stringify(results[mode]));
    });

  }
  console.log("Cached transition results:", JSON.stringify(results));
  if (artifacts) await writeFile(join(artifacts, "navigation.json"), JSON.stringify(results, null, 2));
});

test("keyboard-only review, burst correction, provenance, filters, and resume", async (t) => {
  const { page, url } = await setup(t);
  const started = Date.now();
  await page.keyboard.press("a"); // Disable automatic advance.
  const pressDecision = async (key) => {
    await page.waitForTimeout(240);
    await page.keyboard.press(key);
  };
  const byId = (id) => page.evaluate((id) => window.reviewPhotos.find((p) => p.id === id), id);
  assert.equal((await byId("sample-1-0")).humanReview, undefined);
  await pressDecision("r");
  assert.ok((await byId("sample-1-0")).humanReview.confirmedAt);
  assert.equal((await byId("sample-1-0")).operatorDecision, "auto");
  await pressDecision("5");
  await page.keyboard.press(";");
  await page.waitForFunction(() => document.activeElement === document.querySelector(".review-overlay input"));
  await page.keyboard.type("Shot release, not a duplicate");
  await page.keyboard.press("Enter");
  await page.keyboard.press("j");
  await page.waitForFunction(() => document.activeElement === document.querySelector(".loupe__player-input"));
  await page.keyboard.type("#42 Sample");
  await page.keyboard.press("Enter");
  await page.keyboard.press("g");
  await page.keyboard.press("Control+z");
  await page.keyboard.press("Control+Shift+z");
  await page.keyboard.press("h");
  assert.equal(await page.locator(".review-overlay").count(), 0);
  await page.keyboard.press("h");
  await page.keyboard.press("ArrowDown");
  await pressDecision("s");
  assert.equal((await byId("sample-1-1")).burstChoice, "replacement");
  assert.equal((await byId("sample-1-0")).operatorDecision, "reject");
  await page.keyboard.press("Control+z");
  assert.equal((await byId("sample-1-0")).operatorDecision, "auto");
  await page.keyboard.press("Control+Shift+z");
  await page.keyboard.press("q");
  await page.keyboard.press("=");
  await page.keyboard.press("Shift+ArrowRight");
  const transforms = await page.locator(".review-comparison__frame > div").evaluateAll((els) =>
    els.map((el) => ({ transform: el.style.transform, origin: el.style.transformOrigin })),
  );
  assert.equal(transforms.length, 2);
  assert.deepEqual(transforms[0], transforms[1]);
  assert.equal(transforms[0].transform, "scale(1.5)");
  if (artifacts) await page.screenshot({ path: join(artifacts, "current-comparison.png") });
  await page.keyboard.press("q");
  await page.keyboard.press("ArrowDown");
  await pressDecision("d");
  assert.equal((await byId("sample-1-2")).burstChoice, "distinct");
  assert.equal((await byId("sample-1-1")).operatorDecision, "pick");
  // Long bursts are bounded and the active frame remains centered.
  for (let i = 0; i < 30; i++) await page.keyboard.press("ArrowDown");
  assert.ok(await page.locator(".review-filmstrip--burst li").count() < 20);
  const centerDelta = await page.locator(".review-filmstrip--burst").evaluate((el) => {
    const active = el.querySelector("[aria-current]").getBoundingClientRect();
    const viewport = el.getBoundingClientRect();
    return Math.abs(active.x + active.width / 2 - (viewport.x + viewport.width / 2));
  });
  assert.ok(centerDelta < 10, `Center delta ${centerDelta}`);
  await page.keyboard.press("n");
  await page.waitForFunction(() => document.querySelector(".sheet__description").textContent.includes("Sample-1-0080"));
  const mouseBefore = await page.evaluate(() => window.reviewMetrics.mouse);
  assert.equal(mouseBefore, 1, "Only opening the initial queue should use a mouse");
  await page.waitForFunction(() => window.reviewMetrics.writes === 0);
  const metrics = await page.evaluate(() => window.reviewMetrics);
  metrics.durationMs = Date.now() - started;
  metrics.annotationErrors = 0;
  assert.equal(metrics.replacements, 1);
  assert.equal(metrics.undos, 2);
  assert.equal(metrics.redos, 2);
  assert.deepEqual(metrics.errors, []);
  await page.evaluate(() => { window.reviewStep = "gallery filters"; });
  await page.keyboard.press("Escape");
  await page.getByRole("checkbox", { name: "Human-reviewed", exact: true }).check();
  await page.waitForFunction(() => document.querySelectorAll(".gallery__scroll .card").length === 3);
  await page.getByRole("checkbox", { name: "Human-corrected", exact: true }).check();
  assert.equal(await page.locator(".gallery__scroll .card").count(), 3);
  await page.getByRole("checkbox", { name: "Human-reviewed", exact: true }).uncheck();
  await page.getByRole("checkbox", { name: "Human-corrected", exact: true }).uncheck();
  await page.getByRole("checkbox", { name: "Flagged", exact: true }).check();
  await page.waitForFunction(() => document.querySelectorAll(".gallery__scroll .card").length === 1);
  await page.goto(url);
  await page.evaluate(() => { window.reviewStep = "resume"; });
  await page.getByRole("button", { name: "Resume review", exact: true }).click();
  await page.waitForFunction(() => document.querySelector(".sheet__description").textContent.includes("Sample-1-0080"));
  assert.equal((await byId("sample-1-0")).reviewNote, "Shot release, not a duplicate");
  assert.equal((await byId("sample-1-0")).manualJerseyNumber, "42");
  assert.equal((await byId("sample-1-0")).reviewReconsider, true);
  assert.equal((await byId("sample-1-1")).burstChoice, "replacement");
  await page.keyboard.press("ArrowDown");
  await page.waitForTimeout(100);
  await page.reload();
  await page.getByRole("button", { name: "Resume review", exact: true }).click();
  await page.waitForFunction(() =>
    document.querySelector('.review-filmstrip--burst [aria-current]').getAttribute("aria-label").startsWith("Sample-1-0081"),
  );
  await page.evaluate(() => window.reviewRerank());
  assert.equal((await byId("sample-1-0")).reviewNote, "Shot release, not a duplicate");
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Switch sample game" }).click();
  assert.equal(await page.getByRole("button", { name: "Resume review", exact: true }).count(), 0);
  await page.getByRole("button", { name: "Review burst leaders" }).click();
  await page.waitForTimeout(300);
  await page.keyboard.press("r");
  assert.ok((await byId("sample-2-0")).humanReview.confirmedAt);
  await page.keyboard.press("Escape");
  await page.getByText("1/1200 human reviewed", { exact: true }).waitFor();
  await page.getByRole("button", { name: "Switch sample game" }).click();
  await page.getByRole("button", { name: "Resume review", exact: true }).click();
  await page.waitForFunction(() =>
    document.querySelector('.review-filmstrip--burst [aria-current]').getAttribute("aria-label").startsWith("Sample-1-0081"),
  );
  metrics.resumeChecks = 3;
  console.log("Keyboard workflow:", JSON.stringify(metrics));
  if (artifacts) {
    await page.screenshot({ path: join(artifacts, "current-reviewed.png") });
    await writeFile(join(artifacts, "workflow.json"), JSON.stringify(metrics, null, 2));
  }
});

test("remapped shortcuts are visible, exclusive, persistent, and safe in text fields", async (t) => {
  const { page } = await setup(t);
  const inspector = page.locator(".loupe__inspector");
  await inspector.getByText("Keyboard shortcuts", { exact: true }).click();
  const binding = inspector.getByRole("textbox", { name: "Shortcut for favorite", exact: true });
  await binding.press("w");
  await inspector.getByRole("button", { name: "Save shortcuts", exact: true }).click();
  await inspector.getByText("Shortcuts saved.", { exact: true }).waitFor();
  await inspector.getByText("Keyboard shortcuts", { exact: true }).click();
  assert.equal(await page.locator('.review-overlay button[aria-keyshortcuts="w"]').count(), 1);
  await page.locator(".loupe__stage").focus();
  await page.keyboard.press("f");
  assert.equal(await page.evaluate(() => window.reviewPhotos[0].operatorDecision), "auto");
  await page.keyboard.press("j");
  await page.waitForFunction(() => document.activeElement === document.querySelector(".loupe__player-input"));
  await page.keyboard.type("#42 w");
  assert.equal(await page.evaluate(() => window.reviewPhotos[0].operatorDecision), "auto");
  await page.keyboard.press("Escape");
  await page.keyboard.press("w");
  await page.waitForFunction(() => window.reviewPhotos[0].operatorDecision === "pick");
  await page.waitForFunction(() => window.reviewMetrics.writes === 0);
  await page.reload();
  await page.getByRole("button", { name: "Resume review", exact: true }).click();
  await page.locator('.review-overlay button[aria-keyshortcuts="w"]').waitFor();
  await page.locator(".loupe__stage").focus();
  await page.keyboard.press("f");
  assert.equal(await page.evaluate(() => window.reviewPhotos.find((p) => p.id === "sample-1-80").operatorDecision), "auto");
  await page.waitForTimeout(240);
  await page.keyboard.press("w");
  await page.waitForFunction(() => window.reviewPhotos.find((p) => p.id === "sample-1-80").operatorDecision === "pick");
});

test("details pane collapses, expands, and remembers the preference", async (t) => {
  const { page } = await setup(t);
  const width = await page.locator(".loupe__stage").evaluate((el) => el.clientWidth);
  const collapse = page.getByRole("button", { name: /Collapse details/ });
  assert.equal(await collapse.getAttribute("aria-expanded"), "true");
  await collapse.click();
  assert.equal(await page.getByRole("region", { name: "Photo details", exact: true }).count(), 0);
  assert.ok(await page.locator(".loupe__stage").evaluate((el) => el.clientWidth) > width);
  if (artifacts) await page.screenshot({ path: join(artifacts, "current-pane-collapsed.png") });
  await page.keyboard.press("\\");
  await page.getByRole("region", { name: "Photo details", exact: true }).waitFor();
  await page.keyboard.press("\\");
  await page.waitForFunction(async () => await window.reviewPreference("review-details-expanded") === false);
  await page.reload();
  await page.getByRole("button", { name: "Resume review", exact: true }).click();
  await page.getByRole("button", { name: /Expand details/ }).waitFor();
  assert.equal(await page.getByRole("region", { name: "Photo details", exact: true }).count(), 0);
  await page.getByRole("button", { name: /Expand details/ }).click();
  await page.getByRole("region", { name: "Photo details", exact: true }).waitFor();
});

test("secondary review tools collapse for a keyboard-first zen workspace", async (t) => {
  const { page } = await setup(t);
  const tools = page.locator(".review-tools");
  const collapsedHeight = await page.locator(".loupe__stage").evaluate((el) => el.clientHeight);
  assert.equal(await tools.isVisible(), false);
  await page.getByRole("button", { name: /Expand review tools/ }).click();
  assert.equal(await tools.isVisible(), true);
  assert.ok(await page.locator(".loupe__stage").evaluate((el) => el.clientHeight) < collapsedHeight);
  await page.keyboard.press("i");
  assert.equal(await tools.isVisible(), false);
  await page.keyboard.press("j");
  await page.getByRole("textbox", { name: "Main player", exact: true }).waitFor();
  await page.keyboard.type("#42 Sample");
  await page.keyboard.press("Enter");
  assert.equal(await tools.isVisible(), false, "Temporary player entry should return to the collapsed workspace");
  await page.keyboard.press("i");
  await page.waitForFunction(async () => await window.reviewPreference("review-tools-expanded") === true);
  await page.reload();
  await page.getByRole("button", { name: "Resume review", exact: true }).click();
  await page.getByRole("button", { name: /Collapse review tools/ }).waitFor();
  assert.equal(await tools.isVisible(), true);
  await page.keyboard.press("i");
  await page.keyboard.press("h");
  await page.keyboard.press("\\");
  assert.equal(await tools.isVisible(), false);
  assert.equal(await page.locator(".review-overlay").count(), 0);
  assert.equal(await page.getByRole("region", { name: "Photo details", exact: true }).count(), 0);
  if (artifacts) await page.screenshot({ path: join(artifacts, "current-zen.png") });
});
