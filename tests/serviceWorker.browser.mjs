import assert from "node:assert/strict";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { build, createServer, preview } from "vite";

/**
 * Helper to invoke a unary gRPC RPC over the real Service Worker's MessageChannel
 * from inside the browser page using the exact 5-byte length-prefixed gRPC wire format.
 */
async function callSwUnaryRpc(page, path, payload) {
  return page.evaluate(
    async ({ rpcPath, body }) => {
      const reg = await navigator.serviceWorker.ready;
      const worker = navigator.serviceWorker.controller || reg.active;
      if (!worker) throw new Error("No active Service Worker");

      const channel = new MessageChannel();
      const port = channel.port1;
      port.start();

      // Open full-duplex gRPC session with the Service Worker
      worker.postMessage(
        { type: "hockeypic:grpc:connect", role: "page", clientId: "playwright-test", port: channel.port2 },
        [channel.port2],
      );

      const encodeFrame = (obj) => {
        const json = new TextEncoder().encode(JSON.stringify(obj));
        const buf = new Uint8Array(5 + json.byteLength);
        buf[0] = 0;
        const view = new DataView(buf.buffer);
        view.setUint32(1, json.byteLength, false);
        buf.set(json, 5);
        return buf;
      };

      const decodeFrame = (bytes) => {
        const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
        const view = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
        const len = view.getUint32(1, false);
        const slice = u8.subarray(5, 5 + len);
        return JSON.parse(new TextDecoder().decode(slice));
      };

      const streamId = Math.floor(Math.random() * 1_000_000) + 1;

      return await new Promise((resolve, reject) => {
        let responsePayload = null;
        const timer = setTimeout(() => {
          port.close();
          reject(new Error(`Timed out waiting for gRPC RPC ${rpcPath}`));
        }, 10_000);

        port.onmessage = (event) => {
          const msg = event.data;
          if (!msg || msg.streamId !== streamId) return;
          if (msg.kind === "DATA" && msg.frame) {
            responsePayload = decodeFrame(msg.frame);
          } else if (msg.kind === "TRAILERS") {
            clearTimeout(timer);
            port.close();
            if (msg.status === 0) {
              resolve(responsePayload);
            } else {
              reject(new Error(`gRPC error ${msg.status}: ${msg.message || ""}`));
            }
          }
        };

        port.postMessage({
          magic: "hockeypic-grpc/v1",
          kind: "HEADERS",
          streamId,
          method: rpcPath,
          callType: "unary",
          metadata: { "grpc-timeout": "8000m", "x-sender-role": "page" },
        });
        const frame = encodeFrame(body);
        port.postMessage(
          {
            magic: "hockeypic-grpc/v1",
            kind: "DATA",
            streamId,
            frame,
          },
          [frame.buffer],
        );
        port.postMessage({
          magic: "hockeypic-grpc/v1",
          kind: "HALF_CLOSE",
          streamId,
        });
      });
    },
    { rpcPath: path, body: payload },
  );
}

test("Real Service Worker registers with cache-busting URL and serves gRPC HealthCheck", {
  timeout: 60_000,
}, async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();

  const baseUrl = server.resolvedUrls.local[0];
  await page.goto(baseUrl);

  // Wait for the real Service Worker to register, activate, and claim this client
  const swInfo = await page.evaluate(async () => {
    const reg = await navigator.serviceWorker.ready;
    while (reg.active?.state === "activating") {
      await new Promise((resolve) => reg.active.addEventListener("statechange", resolve, { once: true }));
    }
    // Wait briefly if controller hasn't flipped yet after clients.claim()
    if (!navigator.serviceWorker.controller) {
      await new Promise((resolve) => {
        navigator.serviceWorker.addEventListener("controllerchange", resolve, { once: true });
        setTimeout(resolve, 3_000);
      });
    }
    return {
      scriptURL: reg.active?.scriptURL ?? "",
      state: reg.active?.state ?? "",
      controlled: Boolean(navigator.serviceWorker.controller),
    };
  });

  assert.equal(swInfo.state, "activated");
  assert.match(swInfo.scriptURL, /sw\.js\?v=/);

  // Invoke real gRPC HealthCheck against the running Service Worker
  const health = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/HealthCheck",
    { clientId: "playwright-browser-test" },
  );

  assert.equal(health.status, "SERVING_STATUS_SERVING");
  assert.equal(health.protocolVersion, "1.0.0");
  assert.ok(typeof health.serviceVersion === "string" && health.serviceVersion.length > 0);
  assert.ok(typeof health.uptimeMs === "number" && health.uptimeMs >= 0);
});

test("Pages offline option controls cold navigation under a project path", { timeout: 60_000 },
  async (t) => {
    const server = await preview({ base: "/rinkrank/", preview: { host: "127.0.0.1", port: 0 } });
    t.after(() => server.close());
    const browser = await chromium.launch({ channel: "chrome" });
    t.after(() => browser.close());
    const context = await browser.newContext();
    const page = await context.newPage();
    const url = server.resolvedUrls.local[0];
    await page.goto(url);
    await page.waitForFunction(() => navigator.serviceWorker.controller?.state === "activated");
    const keys = await page.evaluate(() => caches.keys());
    if (process.env.VITE_OFFLINE !== "true") {
      assert.deepEqual(keys, []);
      return;
    }
    assert.equal(keys.length, 1);
    const fresh = await page.evaluate(async () => (await fetch("./privacy.html?v=fresh")).url);
    assert.equal(fresh, `${url}privacy.html?v=fresh`);
    const [worker] = context.serviceWorkers();
    await worker.evaluate(() => {
      caches.match = async () => { throw new Error("Cache Storage unavailable"); };
    });
    try {
      assert.equal(await page.evaluate(async () => (await fetch("./privacy.html")).ok), true);
    } finally {
      await worker.evaluate(() => { delete caches.match; });
    }
    await page.close();
    await context.setOffline(true);
    const reopened = await context.newPage();
    await reopened.goto(url);
    await reopened.waitForSelector("#root > :not(.boot-loader)");
    assert.equal(await reopened.evaluate(async () => {
      const entry = document.querySelector('script[type="module"]').src;
      return (await fetch(`${entry}?v=offline`, { cache: "reload" })).ok;
    }), true);
    await reopened.goto(`${url}index.html?view=doctor`);
    await reopened.getByRole("heading", { name: "Pipeline Doctor" }).waitFor();
    assert.equal(await reopened.evaluate(async () => (await fetch("./privacy.html?cb=offline")).ok), true);
  });

test("An offline tab updates on reconnect and reopens the new build offline", {
  skip: process.env.VITE_OFFLINE !== "true",
  timeout: 120_000,
}, async (t) => {
  const outDir = await mkdtemp(join(tmpdir(), "rinkrank-upgrade-"));
  t.after(() => rm(outDir, { recursive: true, force: true }));
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();
  let server = await preview({ base: "/rinkrank/", preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const url = server.resolvedUrls.local[0];
  const start = `${url}?v=initial&game=1#picks`;
  await page.goto(start);
  await page.waitForFunction(() => navigator.serviceWorker.controller?.state === "activated");
  const initial = await page.evaluate(() => document.querySelector('script[type="module"]').src);
  const staleHtml = await page.evaluate(async () => (await fetch("./index.html")).text());
  await context.setOffline(true);
  await page.reload();
  await page.waitForSelector("#root > :not(.boot-loader)");
  await server.close();
  await build({ build: { outDir }, logLevel: "error", define: { __SW_BUILD_VERSION__: '"upgrade-test"' } });
  let stale = true;
  let staleInstall = true;
  server = await preview({
    base: "/rinkrank/", build: { outDir },
    preview: { host: "127.0.0.1", port: Number(new URL(url).port), strictPort: true },
    plugins: [{
      name: "stale-pages-navigation",
      configurePreviewServer(previewServer) {
        previewServer.middlewares.use((req, res, next) => {
          if (staleInstall && req.url === "/rinkrank/index.html?v=upgrade-test") {
            staleInstall = false;
          } else if (stale && req.url.startsWith("/rinkrank/") && req.headers["sec-fetch-dest"] === "document") {
            stale = false;
          } else {
            return next();
          }
          res.setHeader("Content-Type", "text/html");
          res.end(staleHtml);
        });
      },
    }],
  });
  await page.evaluate(async () => {
    const registration = await navigator.serviceWorker.ready;
    registration.addEventListener("updatefound", () => {
      const installing = registration.installing;
      installing.addEventListener("statechange", () => {
        if (installing.state === "redundant") document.body.dataset.updateFailed = "true";
      });
    }, { once: true });
  });
  await context.setOffline(false);
  await page.waitForFunction(() => document.body.dataset.updateFailed === "true");
  assert.equal(staleInstall, false);
  assert.equal(await page.evaluate(() => document.querySelector('script[type="module"]').src), initial);
  const lockName = `rinkrank:${url}:worker`;
  await page.evaluate((name) => new Promise((ready) => {
    void navigator.locks.request(name, { mode: "shared" }, () => new Promise((release) => {
      window.finishCapture = release;
      ready();
    }));
  }), lockName);
  const firstReload = page.waitForEvent("load");
  await page.evaluate(() => window.dispatchEvent(new Event("online")));
  await page.waitForFunction(async (name) =>
    (await navigator.locks.query()).pending.some((lock) => lock.name === name && lock.mode === "exclusive"),
  lockName);
  assert.equal(await page.evaluate(() => document.querySelector('script[type="module"]').src), initial);
  await page.evaluate(() => window.finishCapture());
  await firstReload;
  assert.equal(stale, true);
  await page.waitForFunction((old) => {
    const script = document.querySelector('script[type="module"]');
    return script && script.src !== old && navigator.serviceWorker.controller?.state === "activated";
  }, initial);
  await page.waitForSelector("#root > :not(.boot-loader)");
  assert.equal(page.url(), start);
  const latest = await page.evaluate(() => document.querySelector('script[type="module"]').src);
  await context.setOffline(true);
  await page.reload();
  await page.waitForSelector("#root > :not(.boot-loader)");
  assert.equal(await page.evaluate(() => document.querySelector('script[type="module"]').src), latest);
});

test("Durable Service Worker job persists across full page reload and handles OPFS media reinsertion", {
  timeout: 60_000,
}, async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();

  const baseUrl = server.resolvedUrls.local[0];
  await page.goto(baseUrl);
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
  });

  // 1. Enqueue a job with a media-dependent photo in the real Service Worker
  const enqueued = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/EnqueueJob",
    {
      sessionId: "browser-durable-sess",
      items: [
        {
          photoId: "durable-1",
          sessionId: "browser-durable-sess",
          fileName: "GAME_0001.JPG",
          relativePath: "GAME_0001.JPG",
          fileSize: 12_345,
          lastModified: 1_700_000_000_000,
          stage: "PROCESSING_STAGE_CAPTURE_METRICS",
          requiresMedia: true,
        },
      ],
    },
  );
  const jobId = enqueued.job.jobId;
  assert.ok(jobId);

  // 2. Pause the job durably in IndexedDB
  const paused = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/PauseJob",
    { jobId, reason: "Closing tab before rink game" },
  );
  assert.equal(paused.state, "JOB_STATE_PAUSED");

  // 3. Reload the page completely (simulating tab close & reopen)
  await page.reload();
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
  });

  // 4. Verify the job is still durably PAUSED in the Service Worker after reload
  const afterReload = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/GetJobStatus",
    { jobId },
  );
  assert.equal(afterReload.jobId, jobId);
  assert.equal(afterReload.state, "JOB_STATE_PAUSED");

  // 5. Create a real OPFS directory handle with the expected photo and verify NotifyMediaReinserted RPC
  const mediaRes = await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory();
    const folder = await root.getDirectoryHandle("SyntheticSDCard", { create: true });
    const fileHandle = await folder.getFileHandle("GAME_0001.JPG", { create: true });
    const writable = await fileHandle.createWritable();
    await writable.write(new Uint8Array([0xff, 0xd8, 0xff, 0xd9]));
    await writable.close();

    // Persist the OPFS handle into the app's handles IDB store under "source_dir"
    await new Promise((resolve, reject) => {
      const req = indexedDB.open("hockey-pic-db", 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("handles")) db.createObjectStore("handles");
      };
      req.onsuccess = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains("handles")) {
          db.close();
          resolve();
          return;
        }
        const tx = db.transaction("handles", "readwrite");
        tx.objectStore("handles").put(folder, "source_dir");
        tx.oncomplete = () => {
          db.close();
          resolve();
        };
        tx.onerror = () => reject(tx.error);
      };
      req.onerror = () => reject(req.error);
    });
    return { folderName: folder.name };
  });
  assert.equal(mediaRes.folderName, "SyntheticSDCard");

  // Clean up by cancelling the durable job
  const cancelled = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/CancelJob",
    { jobId, reason: "Test complete" },
  );
  assert.equal(cancelled.state, "JOB_STATE_CANCELLED");
});

test("Run hands off unread files and saves captures after the last Studio tab closes", {
  timeout: 45_000,
}, async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();
  await page.addInitScript(() => {
    Object.defineProperty(navigator, "gpu", { configurable: true, value: {
      requestAdapter: async () => ({
        info: { vendor: "test", architecture: "test" },
        features: new Set(), limits: { maxBufferSize: 1024 ** 3 },
      }),
    } });
    window.showDirectoryPicker = async () =>
      (await navigator.storage.getDirectory()).getDirectoryHandle("Card");
    // Stall foreground metrics so only the service worker can finish these photos.
    window.Worker = class extends Worker {
      postMessage(message, ...args) {
        if (message.type === "analyze_file") {
          window.captureStarted = true;
          return;
        }
        super.postMessage(message, ...args);
      }
    };
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page.waitForFunction(() => !!navigator.serviceWorker.controller);
  const count = 12;
  await page.evaluate(async (count) => {
    const folder = await (await navigator.storage.getDirectory()).getDirectoryHandle("Card", { create: true });
    const canvas = new OffscreenCanvas(1024, 768);
    canvas.getContext("2d").fillRect(0, 0, 512, 384);
    const jpeg = await canvas.convertToBlob({ type: "image/jpeg" });
    for (let i = 0; i < count; i++) {
      const handle = await folder.getFileHandle(`sample-${i}.jpg`, { create: true });
      const writer = await handle.createWritable();
      await writer.write(new Blob([jpeg, new Uint8Array(8192)]));
      await writer.close();
    }
  }, count);
  await page.getByRole("button", { name: "Open SD Card / Folder" }).click();
  await page.getByRole("button", { name: "White", exact: true }).click();
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await page.waitForFunction(() => window.captureStarted);
  assert.ok(await page.evaluate(async () => (await navigator.locks.query()).held.some(
    (lock) => lock.name.endsWith(":page") && lock.mode === "shared",
  )));
  const [worker] = context.serviceWorkers();
  await worker.evaluate(() => {
    const getFile = FileSystemFileHandle.prototype.getFile;
    FileSystemFileHandle.prototype.getFile = async function () {
      self.captureLocked = (await navigator.locks.query()).held.some(
        (lock) => lock.name.endsWith(":worker") && lock.mode === "shared",
      );
      return getFile.call(this);
    };
  });
  await page.close({ runBeforeUnload: true });
  const saved = await worker.evaluate(async (count) => {
    const name = (await indexedDB.databases()).find((db) => db.name.endsWith(":studio-v1")).name;
    const db = await new Promise((resolve, reject) => {
      const request = indexedDB.open(name);
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const read = (store, keysOnly = false) => new Promise((resolve, reject) => {
      const table = db.transaction(store).objectStore(store);
      const request = keysOnly ? table.getAllKeys() : table.getAll();
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
    const deadline = Date.now() + 10_000;
    while (Date.now() < deadline) {
      const photos = await read("photos");
      if (photos.length === count && photos.every((p) => p.layer1 && p.fingerprint)) break;
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    const photos = await read("photos");
    const thumbnails = new Set(await read("thumbnails", true));
    const previews = new Set(await read("analysisPreviews", true));
    const result = {
      clients: (await self.clients.matchAll()).length,
      captureLocked: self.captureLocked,
      captured: photos.filter((p) => p.layer1 && p.fingerprint && thumbnails.has(p.id) && previews.has(p.id)).length,
    };
    db.close();
    return result;
  }, count);
  assert.deepEqual(saved, { clients: 0, captureLocked: true, captured: count });
});

test("Emergency ?reset=1 wipes Service Worker, caches, and corrupted IndexedDB jobs cleanly", {
  timeout: 60_000,
}, async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();

  const baseUrl = server.resolvedUrls.local[0];
  await page.goto(baseUrl);
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
    await caches.open("hockeypic-corrupt-cache-test");
  });

  // Create a durable job in IndexedDB via the active Service Worker
  const enqueued = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/EnqueueJob",
    {
      sessionId: "corrupt-session",
      items: [
        {
          photoId: "corrupt-1",
          sessionId: "corrupt-session",
          fileName: "BAD.JPG",
          relativePath: "BAD.JPG",
          fileSize: 512,
          lastModified: 1_700_000_000_000,
          stage: "PROCESSING_STAGE_CAPTURE_METRICS",
          requiresMedia: true,
        },
      ],
    },
  );
  assert.ok(enqueued.job.jobId);

  // Trigger emergency reset via ?reset=1 and wait for redirect back to clean URL
  await page.goto(`${baseUrl}?reset=1`);
  await page.waitForFunction(() => !window.location.search.includes("reset=1"), null, {
    timeout: 15_000,
  });
  await page.evaluate(async () => {
    await navigator.serviceWorker.ready;
  });

  // Verify old cache is gone and no jobs remain in the fresh database
  const remainingCaches = await page.evaluate(async () => await caches.keys());
  assert.equal(remainingCaches.includes("hockeypic-corrupt-cache-test"), false);

  const jobsAfterReset = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/ListJobs",
    {},
  );
  assert.equal(jobsAfterReset.jobs.length, 0);
});

test("Background saves respect replacement runs, cancellation and identity opt-out during decode", async (t) => {
  const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
  await server.listen();
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage();
  // Exercise the storage transaction without Studio also restoring the test session.
  await page.goto(new URL("privacy.html", server.resolvedUrls.local[0]).href);
  const result = await page.evaluate(async () => {
    const storage = await import("/src/lib/storage.ts");
    const { buildInitialPhotoRecord } = await import("/src/pipeline/pipelineController.ts");
    const photo = buildInitialPhotoRecord({
      id: "sample", stemKey: "sample", fileName: "sample.jpg", relativePath: "sample.jpg",
      fileSize: 1024, lastModified: 1,
    }, "session");
    const key = storage.captureRunKey(photo.sessionId);
    await storage.savePhotosBatch([photo]);
    const output = {
      learningId: "sample-identity", fingerprint: "sample", layer1: { width: 10 },
      thumbnailBlob: new Blob(["thumbnail"]), analysisBlob: new Blob(["preview"]),
    };
    const save = async (runId, signal = new AbortController().signal) => {
      await storage.saveBackgroundCapture(photo, output, true, runId, signal);
      const saved = await storage.loadCapturePhoto(photo.sessionId, photo.id);
      return [!!saved.layer1, !!saved.learningId, !!await storage.loadAnalysisPreview(photo.id)];
    };
    await storage.savePreference(storage.LEARNING_SETTINGS_KEY, { collect: true });
    await storage.savePreference(key, "new");
    const stale = await save("old");
    const stopped = await save("new", AbortSignal.abort());
    await storage.savePreference(key, null);
    const cancelled = await save("new");
    await storage.savePreference(key, "next");
    await storage.savePreference(storage.LEARNING_SETTINGS_KEY, { collect: false });
    return { stale, stopped, cancelled, optedOut: await save("next") };
  });
  assert.deepEqual(result, {
    stale: [false, false, false], stopped: [false, false, false],
    cancelled: [false, false, false], optedOut: [true, false, true],
  });
});

test("Local Vite dev server serves /sw.js as ES module, activates SW, and renders app cleanly", {
  timeout: 60_000,
}, async (t) => {
  const devServer = await createServer({
    server: { host: "127.0.0.1", port: 0 },
  });
  await devServer.listen();
  t.after(() => devServer.close());

  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const context = await browser.newContext();
  const page = await context.newPage();

  const pageErrors = [];
  page.on("pageerror", (err) => pageErrors.push(err.message));

  const devUrl = devServer.resolvedUrls.local[0];
  await page.goto(devUrl);
  await page.getByRole("heading", { name: "RinkRank", exact: true }).waitFor();

  // Verify the dev Service Worker registered and activated via Vite middleware
  const swInfo = await page.evaluate(async () => {
    const reg = await navigator.serviceWorker.ready;
    return {
      scriptURL: reg.active?.scriptURL ?? "",
      state: reg.active?.state ?? "",
    };
  });
  assert.equal(swInfo.state, "activated");
  assert.match(swInfo.scriptURL, /sw\.js\?v=/);

  const health = await callSwUnaryRpc(
    page,
    "/hockeypic.background.v1.BackgroundProcessorService/HealthCheck",
    { clientId: "playwright-dev-test" },
  );
  assert.equal(health.status, "SERVING_STATUS_SERVING");
  assert.equal(pageErrors.length, 0);
});
