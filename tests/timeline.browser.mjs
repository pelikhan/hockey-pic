import assert from "node:assert/strict";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

test("the timeline scrolls its bars and game labels together", async t => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 500, height: 800 }, reducedMotion: "reduce" });
  await page.goto(server.resolvedUrls.local[0], { waitUntil: "networkidle" });
  await page.evaluate(async () => {
    const { default: React } = await import("/node_modules/.vite/deps/react.js");
    const { default: { createRoot } } = await import("/node_modules/.vite/deps/react-dom_client.js");
    const { FunnelTelemetry } = await import("/src/components/FunnelTelemetry.tsx");
    const { createInitialProgress } = await import("/src/pipeline/pipelineController.ts");
    const photos = Array.from({ length: 42 }, (_, i) => ({
      id: `photo-${i}`,
      lastModified: 1_700_000_000_000 + Math.floor(i / 31) * 86_400_000 + (i % 31) * 60_000,
      exif: { captureTimeMs: null },
      stageStatus: "discovered",
      layer1: { exposureScore: 80 },
      layer2: null,
      layer3: null,
      selectedForGame: false,
      burstSize: 1,
    }));
    document.body.innerHTML = '<div id="timeline-test"></div>';
    const container = document.getElementById("timeline-test");
    const noop = () => {};
    createRoot(container).render(React.createElement(FunnelTelemetry, {
      progress: { ...createInitialProgress(photos.length), phase: "scanning" },
      onPauseCapture: noop,
      onResumeCapture: noop,
      captureResumeQueued: false,
      captureResumeBlocked: null,
      targetCount: 20,
      forecast: null,
      photos,
      recentPhotos: [],
      loadImage: noop,
      onOpenRecent: noop,
      filter: "all",
      onFilterChange: noop,
      timeRange: null,
      onTimeRangeChange: range => { container.dataset.selected = JSON.stringify(range); },
    }));
  });

  const scroll = page.getByRole("region", { name: "Scrollable game timeline" });
  await scroll.waitFor();
  const sizes = await scroll.evaluate(el => ({
    clientWidth: el.clientWidth,
    scrollWidth: el.scrollWidth,
    plotWidth: el.querySelector(".timeline__plot").getBoundingClientRect().width,
    axisWidth: el.querySelector(".timeline__axis").getBoundingClientRect().width,
    lastSlotRight: el.querySelector(".timeline__slot:last-child").getBoundingClientRect().right,
    plotRight: el.querySelector(".timeline__plot").getBoundingClientRect().right,
    secondGameLeft: el.querySelector(".timeline__gap").nextElementSibling.getBoundingClientRect().left,
    secondLabelLeft: el.querySelector(".timeline__axis--games span:nth-child(2)").getBoundingClientRect().left,
  }));
  assert.ok(sizes.scrollWidth > sizes.clientWidth);
  assert.equal(sizes.plotWidth, sizes.axisWidth);
  assert.ok(Math.abs(sizes.lastSlotRight - sizes.plotRight) < 1);
  assert.ok(Math.abs(sizes.secondGameLeft - sizes.secondLabelLeft) < 1);

  const slots = scroll.locator("button.timeline__slot");
  await slots.last().click();
  assert.ok(await scroll.evaluate(el => el.scrollLeft) > 0);
  assert.notEqual(await page.locator("#timeline-test").getAttribute("data-selected"), null);
  await slots.last().press("Home");
  assert.equal(await slots.first().evaluate(el => el === document.activeElement), true);
  assert.equal(await scroll.evaluate(el => el.scrollLeft), 0);

  await page.setViewportSize({ width: 2000, height: 800 });
  assert.equal(await scroll.evaluate(el => el.scrollWidth === el.clientWidth), true);
});
