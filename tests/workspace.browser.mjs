import assert from "node:assert/strict";
import { join } from "node:path";
import test from "node:test";
import { chromium } from "playwright-core";
import { preview } from "vite";

test("A workspace imports photos by game and records decisions and exports", async (t) => {
  const server = await preview({ preview: { host: "127.0.0.1", port: 0 } });
  t.after(() => server.close());
  const browser = await chromium.launch({ channel: "chrome" });
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
  page.setDefaultTimeout(15_000);
  const screenshots = process.env.WORKSPACE_SCREENSHOTS_DIR;
  const shoot = (name) => screenshots && page.screenshot({ path: join(screenshots, `${name}.png`) });
  page.on("pageerror", (error) => assert.fail(error));
  await page.clock.install();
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
      return root.getDirectoryHandle(window.nextFolder);
    };
    // Files in browser storage always have the current time.
    const getFile = FileSystemFileHandle.prototype.getFile;
    FileSystemFileHandle.prototype.getFile = async function () {
      const file = await getFile.call(this);
      const index = Number(/^sample-(\d+)\.jpg$/.exec(file.name)?.[1]);
      if (!index || window.nextFolder !== "Card") return file;
      const lastModified = Date.UTC(2026, 0, index <= 2 ? 10 : 11, 18, index);
      return new File([file], file.name, { type: "image/jpeg", lastModified });
    };
  });
  await page.goto(server.resolvedUrls.local[0]);
  await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory();
    await root.getDirectoryHandle("Season", { create: true });
    const card = await root.getDirectoryHandle("Card", { create: true });
    const folder = await card.getDirectoryHandle("100CANON", { create: true });
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 320;
    const ctx = canvas.getContext("2d");
    for (let index = 1; index <= 4; index++) {
      ctx.fillStyle = "#ddebf5";
      ctx.fillRect(0, 0, 480, 320);
      ctx.fillStyle = index <= 2 ? "#a33343" : "#194b84";
      ctx.fillRect(100 + index * 30, 90, 90, 140);
      const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 1));
      const handle = await folder.getFileHandle(`sample-${index}.jpg`, { create: true });
      const stream = await handle.createWritable();
      // Pad tiny synthetic JPEGs past the scanner's minimum photo size.
      await stream.write(new Blob([blob, new Uint8Array(8192)]));
      await stream.close();
    }
  });
  const choose = async (folder, button) => {
    await page.evaluate((name) => { window.nextFolder = name; }, folder);
    await page.getByRole("button", { name: button }).click();
  };
  const driveReading = (freeBytes) => page.evaluate(async (bytes) => {
    const root = await navigator.storage.getDirectory();
    const workspace = await root.getDirectoryHandle("Season");
    const marker = await workspace.getFileHandle("rinkrank-workspace.json");
    const { id } = JSON.parse(await (await marker.getFile()).text());
    const data = await workspace.getDirectoryHandle("data");
    const handle = await data.getFileHandle("drive-space.json", { create: true });
    const stream = await handle.createWritable();
    await stream.write(JSON.stringify({ workspaceId: id, freeBytes: bytes, checkedAt: Date.now() }));
    await stream.close();
  }, freeBytes);
  const readRows = (file) => page.evaluate(async (name) => {
    const root = await navigator.storage.getDirectory();
    const data = await (await root.getDirectoryHandle("Season")).getDirectoryHandle("data");
    const handle = await data.getFileHandle(name).catch(() => null);
    const text = handle ? await (await handle.getFile()).text() : "";
    return text.split("\n").filter(Boolean).map((line) => JSON.parse(line));
  }, file);
  const waitForRows = async (matches) => {
    for (let attempt = 0; attempt < 100; attempt++) {
      const rows = (await readRows("annotations.jsonl")).filter(matches);
      if (rows.length > 0) return rows;
      await page.waitForTimeout(100);
    }
    return assert.fail("The workspace has no matching annotation.");
  };
  const listFiles = (folder) => page.evaluate(async (name) => {
    const walk = async (dir, prefix) => {
      const paths = [];
      for await (const entry of dir.values()) {
        const path = `${prefix}${entry.name}`;
        paths.push(...(entry.kind === "directory" ? await walk(entry, `${path}/`) : [path]));
      }
      return paths.sort();
    };
    const root = await navigator.storage.getDirectory();
    return walk(await (await root.getDirectoryHandle("Season")).getDirectoryHandle(name), "");
  }, folder);

  await shoot("before-open");
  await choose("Season", "Open Workspace");
  await page.getByText(/has no photos yet/).first().waitFor();
  const storage = page.getByRole("button", { name: /^Photos: / });
  await page.getByRole("button", { name: /Photos: 0 B .*Free space unknown/ }).waitFor();
  await storage.click();
  const details = page.getByRole("region", { name: "Workspace storage" });
  const monitor = details.getByRole("link", { name: "Download the local monitor" });
  const download = page.waitForEvent("download");
  await monitor.click();
  assert.equal((await download).suggestedFilename(), "rinkrank-space.mjs");
  await shoot("monitor");
  await details.getByRole("button", { name: "Close" }).click();
  await driveReading(10_000_000_000);
  await page.clock.fastForward(15_000);
  await page.getByRole("button", { name: /Photos: 0 B .*10 GB free/ }).waitFor();
  assert.doesNotMatch(await storage.innerText(), /Low disk space/);
  await choose("Card", "Import Photos");
  await page.getByText('Imported 4 photos from "Card" into 2 game folders.').first().waitFor();
  await page.getByText(/Found 4 photos across 2 games/).first().waitFor();
  assert.deepEqual(await listFiles("games"), [
    "2026-01-10_18-01-00/100CANON/sample-1.jpg",
    "2026-01-10_18-01-00/100CANON/sample-2.jpg",
    "2026-01-11_18-03-00/100CANON/sample-3.jpg",
    "2026-01-11_18-03-00/100CANON/sample-4.jpg",
  ]);
  assert.equal((await readRows("photos.jsonl")).length, 4);
  await page.getByRole("button", { name: /^Photos: [\d.]+ KB .*10 GB free/ }).waitFor();
  const originalUsage = await storage.innerText();
  await shoot("imported");

  const setup = page.getByRole("region", { name: /choose our jersey/i });
  await setup.getByRole("button", { name: "White", exact: true }).click();
  await setup.getByRole("heading", { name: /Game 2/ }).waitFor();
  await setup.getByRole("button", { name: "Color", exact: true }).click();
  const [jersey] = await waitForRows((row) => row.type === "jersey");
  assert.equal(jersey.after.teamJersey, "white");
  await page.getByRole("button", { name: /^All Ranked/ }).click();
  await page.getByRole("button", { name: "Favorite sample-1.jpg" }).click();
  const [favorite] = await waitForRows((row) => row.type === "edit" && row.action === "apply");
  assert.equal(favorite.after.operatorDecision, "pick");
  await page.keyboard.press("ControlOrMeta+z");
  const [undo] = await waitForRows((row) => row.action === "undo");
  assert.equal(undo.photo, favorite.photo);
  assert.equal(undo.after.operatorDecision, "auto");
  await page.keyboard.press("ControlOrMeta+Shift+z");
  await waitForRows((row) => row.action === "redo");

  await page.getByRole("button", { name: /^Export Photos/ }).first().click();
  const panel = page.getByRole("region", { name: "Export Photos" });
  await panel.getByText("exports").first().waitFor();
  await shoot("export");
  await panel.getByRole("button", { name: /^Export/ }).last().click();
  const exported = await waitForRows((row) => row.type === "export");
  const files = await listFiles("exports");
  assert.ok(files.length > 0);
  assert.ok(files.every((file) => /^2026-01-1[01]_18-0[13]-00\//.test(file)), files.join());
  assert.ok(files.includes(exported[0].details.file.replace(/^exports\//, "")));
  await driveReading(9_999_999_999);
  await page.clock.fastForward(15_000);
  await page.getByRole("button", { name: /Low disk space: 9.99 GB free/ }).waitFor();
  await storage.click();
  await details.getByText(/Originals \(4\): .* in 4 files/).waitFor();
  await details.getByText(/Exports: .* in 4 files/).waitFor();
  assert.notEqual((await storage.innerText()).split("·")[0], originalUsage.split("·")[0]);
  await shoot("storage");
  await details.getByRole("button", { name: "Close" }).click();
  await shoot("low-space");
  await driveReading(15_000_000_000);
  await page.evaluate(() => window.dispatchEvent(new Event("focus")));
  await page.getByRole("button", { name: /15 GB free/ }).waitFor();
  assert.doesNotMatch(await storage.innerText(), /Low disk space/);
  await page.clock.fastForward(45_000);
  await page.getByRole("button", { name: /Free space unknown/ }).waitFor();

  // The saved folder opens again after a reload, with its decisions.
  await page.reload();
  await page.getByRole("button", { name: "Workspace: Season" }).waitFor();
  await page.getByText(/Found 4 photos/).first().waitFor();
  await page.getByRole("button", { name: /^Favorites\b.*\b1\b/ }).waitFor();
  await page.getByRole("button", { name: "Our jerseys: 1 white, 1 color", exact: true }).waitFor();
  await shoot("reloaded");
  await choose("Card", "Import Photos");
  await page.getByText("4 photos were already in the workspace.").first().waitFor();

  await choose("Card", /Open SD Card/);
  await page.getByRole("button", { name: "Open Workspace" }).waitFor();
  assert.equal(await storage.count(), 0);
  await page.getByRole("button", { name: /^Favorites\b.*\b0\b/ }).waitFor();
  assert.equal((await listFiles("games")).length, 4);

  // The workspace files are enough to restore all decisions.
  await page.evaluate(async () => {
    const request = (r) => new Promise((resolve, reject) => {
      r.onsuccess = () => resolve(r.result);
      r.onerror = () => reject(r.error);
    });
    for (const { name } of await indexedDB.databases()) {
      const db = await request(indexedDB.open(name));
      for (const store of db.objectStoreNames) {
        await request(db.transaction(store, "readwrite").objectStore(store).clear());
      }
      db.close();
    }
  });
  // The address still links to a game of the card.
  await page.evaluate(() => history.replaceState(null, "", location.pathname));
  await page.reload();
  await choose("Season", "Open Workspace");
  await page.getByRole("button", { name: /^Favorites\b.*\b1\b/ }).waitFor();
  await page.getByRole("button", { name: "Our jerseys: 1 white, 1 color", exact: true }).waitFor();
});
