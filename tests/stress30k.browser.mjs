// Seeds 30,000 synthetic photos (4 games, the AI fixtures repeated) and browses them.
// Run with: npm run build && node --test tests/stress30k.browser.mjs
// Override the size with STRESS_PHOTOS=4000.
import assert from "node:assert/strict";
import { mkdtemp, readdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";
import { preview } from "vite";

const PHOTOS = Number(process.env.STRESS_PHOTOS ?? 30_000);
const GAMES = 4;
const fixtures = fileURLToPath(new URL("./fixtures/ai-card/", import.meta.url));

async function seed(page, sources) {
  await page.evaluate(async ({ sources, count, games }) => {
    const resize = async (bitmap, width, quality) => {
      const canvas = new OffscreenCanvas(width, Math.round(width * bitmap.height / bitmap.width));
      canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
      return canvas.convertToBlob({ type: "image/jpeg", quality });
    };
    const images = [];
    for (const source of sources) {
      const bitmap = await createImageBitmap(await (await fetch(source)).blob());
      images.push({ thumbnail: await resize(bitmap, 320, 0.7), preview: await resize(bitmap, 2048, 0.3) });
      bitmap.close();
    }
    const db = await new Promise((resolve, reject) => {
      const request = indexedDB.open("hockey-pic:studio-v1");
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const done = (tx) => new Promise((resolve, reject) => {
      tx.oncomplete = resolve;
      tx.onerror = tx.onabort = () => reject(tx.error);
    });
    const box = { x1: 0.3, y1: 0.2, x2: 0.6, y2: 0.9 };
    const keypoints = () => Array.from({ length: 17 }, () => ({ x: Math.random(), y: Math.random(), score: 0.9 }));
    const perGame = Math.ceil(count / games);
    const record = (i) => {
      const game = Math.floor(i / perGame);
      const time = Date.UTC(2026, 0, 10 + game, 17) + (i % perGame) * 1000;
      const name = `IMG_${String(i).padStart(6, "0")}.JPG`;
      const score = (i * 7919) % 100;
      return {
        id: `stress/${name}`, sessionId: "card_stress", stemKey: `stress/${name}`,
        fileName: name, rawFileName: null, relativePath: `DCIM/100SYNTH/${name}`,
        fingerprint: `fp-${i}`, fileSize: 330_000, lastModified: time,
        stageStatus: "layer3_scored", burstId: `burst-${Math.floor(i / 5)}`, burstIndex: i % 5,
        burstSize: 5, isBurstLeader: i % 5 === 0,
        exif: { captureTimeMs: time, exposureTimeSec: 0.001, shutterLabel: "1/1000", fNumber: 2.8,
          iso: 3200, focalLengthMm: 200, orientation: 1, cameraModel: "AI test card", width: 6000, height: 4000 },
        layer1: { width: 6000, height: 4000, opticalMotionScore: 70, exposureScore: 80,
          technicalQuality: 75, dHashHex: "0f0f0f0f0f0f0f0f", dominantSwatchHex: "#a33343" },
        layer2: { playerCount: 4, primarySubjectBox: box, jerseyCropBox: box, eyeFocusBox: box,
          primaryKeypoints: keypoints(),
          otherPlayerBoxes: [{ box, score: 0.8 }, { box, score: 0.7 }, { box, score: 0.6 }],
          candidatePoses: [0, 1, 2, 3].map((d) => ({ detectionIndex: d, box, score: 0.8,
            keypoints: keypoints(), jerseyColor: "white" })),
          faceEyeScore: score, eyesVisible: true, faceOrientation: "frontal", poseMovementScore: score,
          framingType: "whole_body", framingScore: 70, jerseyColor: "white",
          playerSharpnessScore: 60 + (score % 40), playerSharpnessChecked: true },
        layer3: null, teamJersey: "white", matchedPlayers: [], manualJerseyNumber: null,
        manualPlayerName: null, operatorDecision: "auto", starRating: 0,
        sharpnessSubScore: score, faceEyeSubScore: score, movementSubScore: score, framingSubScore: 70,
        editorialSubScore: 50, finalScore: score, globalRank: i + 1,
        selectedForGame: score > 97, selectionRank: null, selectionReason: "none",
      };
    };
    for (let start = 0; start < count; start += 500) {
      const tx = db.transaction(["photos", "thumbnails", "analysisPreviews"], "readwrite");
      for (let i = start; i < Math.min(count, start + 500); i++) {
        const photo = record(i);
        const image = images[i % images.length];
        tx.objectStore("photos").put(photo);
        tx.objectStore("thumbnails").put(image.thumbnail, photo.id);
        tx.objectStore("analysisPreviews").put(image.preview, photo.id);
      }
      await done(tx);
    }
    const tx = db.transaction("sessions", "readwrite");
    tx.objectStore("sessions").put({ id: "card_stress", name: "Stress card", sourceFolderName: "Stress card",
      totalPhotos: count, selectedCount: 0, phase: "complete", createdAtMs: 1, updatedAtMs: Date.now() });
    await done(tx);
    db.close();
  }, { sources, count: PHOTOS, games: GAMES });
}

/** Counts the live object URLs and the bytes their Blobs pin. */
function trackObjectUrls() {
  const live = new Map();
  window.__objectUrls = live;
  const create = URL.createObjectURL.bind(URL);
  const revoke = URL.revokeObjectURL.bind(URL);
  URL.createObjectURL = (blob) => {
    const url = create(blob);
    live.set(url, blob.size);
    return url;
  };
  URL.revokeObjectURL = (url) => {
    live.delete(url);
    revoke(url);
  };
}

/** Decoded images and Blobs live outside the JS heap, so read the renderer processes too (Linux). */
async function rendererMB(profile) {
  let kb = 0;
  for (const pid of await readdir("/proc").catch(() => [])) {
    if (!/^\d+$/.test(pid)) continue;
    const command = await readFile(`/proc/${pid}/cmdline`, "utf8").catch(() => "");
    if (!command.includes("--type=renderer") || !command.includes(profile)) continue;
    const status = await readFile(`/proc/${pid}/status`, "utf8").catch(() => "");
    kb += Number(/VmRSS:\s+(\d+)/.exec(status)?.[1] ?? 0);
  }
  return Math.round(kb / 1024);
}

async function measure(page, cdp, profile, label) {
  await page.waitForTimeout(500);
  await cdp.send("HeapProfiler.collectGarbage");
  const { usedSize } = await cdp.send("Runtime.getHeapUsage");
  const dom = await page.evaluate(() => ({
    urls: window.__objectUrls.size,
    urlBytes: [...window.__objectUrls.values()].reduce((a, b) => a + b, 0),
    images: document.images.length,
    nodes: document.getElementsByTagName("*").length,
  }));
  const result = { label, heapMB: Math.round(usedSize / 2 ** 20), rendererMB: await rendererMB(profile), ...dom,
    urlMB: +(dom.urlBytes / 2 ** 20).toFixed(1) };
  delete result.urlBytes;
  console.log(JSON.stringify(result));
  return result;
}

test(`Studio browses ${PHOTOS} photos as a lazy view`, { timeout: 900_000 }, async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  // A profile on disk, because the default in-memory profile cannot hold this much IndexedDB data.
  const profile = await mkdtemp(join(tmpdir(), "rinkrank-stress-"));
  const context = await chromium.launchPersistentContext(profile, {
    channel: "chrome", viewport: { width: 1440, height: 900 },
  });
  t.after(async () => {
    await context.close();
    await rm(profile, { recursive: true, force: true });
  });
  const page = context.pages()[0] ?? await context.newPage();
  page.setDefaultTimeout(240_000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("crash", () => errors.push("page crashed"));
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "gpu", { configurable: true, value: {
      requestAdapter: async () => ({
        info: { vendor: "test", architecture: "test" },
        features: new Set(),
        limits: { maxBufferSize: 1024 ** 3 },
      }),
    } });
  });
  await page.addInitScript(trackObjectUrls);
  await page.goto(server.resolvedUrls.local[0]);
  await page.getByRole("button", { name: "Open SD Card / Folder" }).waitFor();
  const sources = await Promise.all(["IMG_0001", "IMG_0004", "IMG_0006", "IMG_0025", "IMG_0028"].map(async (name) =>
    `data:image/jpeg;base64,${(await readFile(`${fixtures}DCIM/100SYNTH/${name}.JPG`)).toString("base64")}`));
  let start = Date.now();
  await seed(page, sources);
  console.log(`seeded ${PHOTOS} photos in ${Date.now() - start} ms`);

  const cdp = await page.context().newCDPSession(page);
  start = Date.now();
  await page.reload();
  await page.getByRole("button", { name: /^All Ranked/ }).click();
  await page.locator(".photo-grid img, img.photo-image").first().waitFor();
  console.log(`restored in ${Date.now() - start} ms`);
  const loaded = await measure(page, cdp, profile, "loaded");

  // Scroll through the whole gallery.
  await page.evaluate(async () => {
    const image = document.querySelector("img.photo-image");
    let scroller = image.parentElement;
    while (scroller && !(scroller.scrollHeight > scroller.clientHeight + 10 &&
        /auto|scroll/.test(getComputedStyle(scroller).overflowY))) scroller = scroller.parentElement;
    const target = scroller ?? document.scrollingElement;
    for (let step = 1; step <= 300; step++) {
      target.scrollTop = target.scrollHeight * step / 300;
      await new Promise((resolve) => setTimeout(resolve, 30));
    }
    target.scrollTop = 0;
  });
  const scrolled = await measure(page, cdp, profile, "scrolled");

  await page.locator("img.photo-image").first().click();
  await page.locator("dialog[open] img").first().waitFor();
  for (let i = 0; i < 100; i++) {
    await page.keyboard.press("ArrowRight");
    await page.waitForTimeout(60);
  }
  const reviewed = await measure(page, cdp, profile, "reviewed 100");
  await page.keyboard.press("Escape");
  const closed = await measure(page, cdp, profile, "closed loupe");

  assert.deepEqual(errors, []);
  for (const sample of [loaded, scrolled, reviewed, closed]) {
    assert.ok(sample.urls <= 200, `${sample.label}: ${sample.urls} live object URLs`);
    assert.ok(sample.images <= 200, `${sample.label}: ${sample.images} images in the page`);
  }
});
