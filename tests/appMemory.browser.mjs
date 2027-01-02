import assert from "node:assert/strict";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

const PHOTOS = 240;
const EDITS = 12;

/** Counts the photo records that a heap snapshot still holds. */
async function countPhotoRecords(page) {
  const cdp = await page.context().newCDPSession(page);
  await cdp.send("HeapProfiler.enable");
  for (let i = 0; i < 3; i++) await cdp.send("HeapProfiler.collectGarbage");
  const chunks = [];
  cdp.on("HeapProfiler.addHeapSnapshotChunk", ({ chunk }) => chunks.push(chunk));
  await cdp.send("HeapProfiler.takeHeapSnapshot", { reportProgress: false });
  await cdp.detach();
  const { snapshot: { meta }, nodes, edges, strings } = JSON.parse(chunks.join(""));
  const nodeFields = meta.node_fields.length;
  const edgeFields = meta.edge_fields.length;
  const edgeCountField = meta.node_fields.indexOf("edge_count");
  const property = meta.edge_types[0].indexOf("property");
  const objectType = meta.node_types[0].indexOf("object");
  let records = 0;
  for (let node = 0, edge = 0; node < nodes.length; node += nodeFields) {
    const end = edge + nodes[node + edgeCountField] * edgeFields;
    if (nodes[node] === objectType && strings[nodes[node + 1]] === "Object") {
      const names = new Set();
      for (let e = edge; e < end; e += edgeFields) {
        if (edges[e] === property) names.add(strings[edges[e + 1]]);
      }
      if (names.has("sessionId") && names.has("stemKey") && names.has("operatorDecision")) records++;
    }
    edge = end;
  }
  return records;
}

test("Studio does not keep copies of the photos from earlier renders", async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  page.setDefaultTimeout(30_000);
  page.on("pageerror", (error) => assert.fail(error));
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "gpu", { configurable: true, value: {
      requestAdapter: async () => ({
        info: { vendor: "test", architecture: "test" },
        features: new Set(),
        limits: { maxBufferSize: 1024 ** 3 },
      }),
    } });
    window.showDirectoryPicker = async () => {
      const root = await navigator.storage.getDirectory();
      return root.getDirectoryHandle("Card");
    };
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page.evaluate(async (count) => {
    const root = await navigator.storage.getDirectory();
    const folder = await (await root.getDirectoryHandle("Card", { create: true }))
      .getDirectoryHandle("100CANON", { create: true });
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 320;
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#ddebf5";
    ctx.fillRect(0, 0, 480, 320);
    ctx.fillStyle = "#a33343";
    ctx.fillRect(160, 90, 90, 140);
    const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 1));
    for (let index = 1; index <= count; index++) {
      const handle = await folder.getFileHandle(`sample-${index}.jpg`, { create: true });
      const stream = await handle.createWritable();
      // Pad tiny synthetic JPEGs past the scanner's minimum photo size.
      await stream.write(new Blob([blob, new Uint8Array(8192)]));
      await stream.close();
    }
  }, PHOTOS);

  await page.getByRole("button", { name: "Open SD Card / Folder" }).click();
  await page.getByText(new RegExp(`Found ${PHOTOS} photos`)).first().waitFor();
  await page.getByRole("region", { name: /choose our jersey/i })
    .getByRole("button", { name: "White", exact: true }).click();
  await page.getByRole("button", { name: /^All Ranked/ }).click();
  const favorite = page.getByRole("button", { name: "Favorite sample-1.jpg", exact: true });
  for (let edit = 1; edit <= EDITS; edit++) {
    await favorite.click();
    await page.waitForFunction((pressed) => document.querySelector('[aria-label="Favorite sample-1.jpg"]')
      ?.getAttribute("aria-pressed") === pressed, String(edit % 2 === 1));
  }
  await page.waitForTimeout(500);

  const records = await countPhotoRecords(page);
  console.log(`${records} photo records for ${PHOTOS} photos after ${EDITS} edits`);
  // The current and the previous render each hold a few views of the photos. Before the
  // fix, every edit kept about three more copies through callbacks of older renders.
  assert.ok(records <= PHOTOS * 10, `${records} photo records for ${PHOTOS} photos`);
});
