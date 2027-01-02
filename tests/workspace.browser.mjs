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
  const shoot = (name) => screenshots && page.screenshot({ path: join(screenshots, `${name}.png`), animations: "disabled" });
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
      if (!index) return file;
      const card = await (await navigator.storage.getDirectory()).getDirectoryHandle("Card", { create: true });
      if (!(await card.resolve(this))) return file;
      const lastModified = Date.UTC(2026, 0, index <= 2 ? 10 : 11, 18, index);
      return new File([file], file.name, { type: "image/jpeg", lastModified });
    };
    const arrayBuffer = File.prototype.arrayBuffer;
    File.prototype.arrayBuffer = async function () {
      const gate = window.copyGates?.get(this.name);
      if (gate) {
        window.copyGates.delete(this.name);
        window.copying = this.name;
        await gate;
      }
      return arrayBuffer.call(this);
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

  const openWorkspace = page.getByRole("button", { name: "Open Workspace", exact: true });
  const importPhotos = page.getByRole("button", { name: "Import Photos", exact: true });
  for (const action of [openWorkspace, importPhotos]) {
    assert.equal(await action.innerText(), "");
    assert.equal(await action.locator("svg").count(), 1);
  }
  await openWorkspace.hover();
  await page.getByRole("tooltip", { name: "Open Workspace" }).waitFor();
  await shoot("before-open");
  await choose("Season", "Open Workspace");
  await page.getByText(/has no photos yet/).first().waitFor();
  const storage = page.getByRole("button", { name: /^Photos: / });
  await page.getByRole("button", { name: "Photos: 0 B", exact: true }).waitFor();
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
  await importPhotos.hover();
  await page.getByRole("tooltip", { name: "Import Photos" }).waitFor();
  await shoot("import");
  await page.evaluate(() => {
    window.copyGates = new Map();
    window.releaseCopy = new Map();
    for (const name of ["sample-1.jpg", "sample-2.jpg"]) {
      window.copyGates.set(name, new Promise((resolve) => window.releaseCopy.set(name, resolve)));
    }
  });
  const importing = page.getByRole("region", { name: "Import Photos" });
  const importToast = page.locator(".notification-stack").getByRole("region", { name: "Import Photos" });
  await choose("Card", "Import Photos");
  await page.waitForFunction(() => window.copying === "sample-1.jpg");
  await page.clock.fastForward(2000);
  await page.evaluate(() => window.releaseCopy.get("sample-1.jpg")());
  await page.waitForFunction(() => window.copying === "sample-2.jpg");
  await importing.getByText(/Importing 1 of 4/).waitFor();
  await importing.getByText(/About \d+ sec left · Finish around/).waitFor();
  if (screenshots) await importing.screenshot({ path: join(screenshots, "import-progress.png") });
  await importing.getByRole("button", { name: "Stop" }).click();
  await page.evaluate(() => window.releaseCopy.get("sample-2.jpg")());
  await importToast.getByText(/^Stopped\. Imported 2 photos/).waitFor();
  await importToast.getByText(/choose Import Photos again/).waitFor();
  await page.getByText(/Found 2 photos/).first().waitFor();
  assert.equal((await readRows("photos.jsonl")).length, 2);

  await choose("Card", "Import Photos");
  await importToast.getByText('Imported 2 photos from "Card" into 1 game folder.').waitFor();
  await importToast.getByText("2 photos were already in the workspace.").waitFor();
  if (screenshots) await importToast.screenshot({ path: join(screenshots, "import-resumed.png") });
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
  const workspaceBar = page.getByRole("group", { name: "Workspace", exact: true });
  const picker = workspaceBar.getByRole("button", { name: /^Games:/ });
  const games = page.getByRole("region", { name: "Workspace games" });
  const first = games.getByRole("checkbox", { name: /Game 1/ });
  const second = games.getByRole("checkbox", { name: /Game 2/ });
  const firstJersey = games.getByRole("combobox", { name: /Our jersey for Game 1/ });
  const secondJersey = games.getByRole("combobox", { name: /Our jersey for Game 2/ });
  const done = games.getByRole("button", { name: "Done" });
  await picker.click();
  assert.equal(await firstJersey.inputValue(), "white");
  assert.equal(await secondJersey.inputValue(), "color");
  await second.uncheck();
  await games.getByText("1 of 2 checked · 2 photos").waitFor();
  await games.getByRole("button", { name: "Color", exact: true }).click();
  assert.equal(await firstJersey.inputValue(), "color");
  await firstJersey.selectOption("white");
  await waitForRows((row) => row.type === "jersey" && row.photo === null && row.after.teamJersey === "white");
  await shoot("games");
  await games.getByRole("button", { name: "Clear selection" }).click();
  assert.equal(await first.isChecked(), false);
  assert.equal(await second.isChecked(), false);
  await games.getByRole("button", { name: /^Only Game 2/ }).click();
  assert.equal(await second.isChecked(), true);
  await games.getByRole("button", { name: "Select all" }).click();
  await done.click();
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
  // The favorite is also saved in a labeled preview. Originals stay as imported.
  const comments = (folder) => page.evaluate(async (path) => {
    const found = [];
    const walk = async (dir) => {
      for await (const entry of dir.values()) {
        if (entry.kind === "directory") await walk(entry);
        else found.push([entry.name, /\{"app":"RinkRank","type":"results"[^}]*\}/.exec(
          await (await entry.getFile()).text())?.[0]]);
      }
    };
    let dir = await navigator.storage.getDirectory();
    for (const part of path.split("/")) dir = await dir.getDirectoryHandle(part, { create: true });
    await walk(dir);
    return found.flatMap(([file, json]) => (json ? [{ file, ...JSON.parse(json) }] : []));
  }, folder);
  let saved = [];
  for (let attempt = 0; attempt < 100 && saved[0]?.decision !== "pick"; attempt++) {
    await page.waitForTimeout(200);
    saved = (await comments("Season/previews")).filter((tag) => tag.file === "sample-1.preview.jpg");
  }
  assert.equal(saved[0]?.decision, "pick");
  assert.equal(saved[0].preview, true);
  assert.deepEqual(await comments("Season/games"), []);
  assert.deepEqual(await comments("Card"), []);

  await page.getByRole("button", { name: /^Export Photos/ }).first().click();
  const panel = page.getByRole("region", { name: "Export Photos" });
  await panel.getByText("exports").first().waitFor();
  await shoot("export");
  await panel.getByRole("button", { name: /^Export/ }).last().click();
  const exported = await waitForRows((row) => row.type === "export");
  const exportToast = page.locator(".notification-stack").getByRole("region", { name: "Export Photos" });
  await exportToast.getByText(/^Saved .*enhanced JPEG/).waitFor();
  await exportToast.evaluate((element) => Promise.all(element.getAnimations().map((animation) => animation.finished)));
  const importBottom = await importToast.evaluate((element) => element.getBoundingClientRect().bottom);
  const exportTop = await exportToast.evaluate((element) => element.getBoundingClientRect().top);
  assert.ok(importBottom < exportTop, "Import and export notifications stack without overlapping");
  await shoot("stacked-notifications");
  await exportToast.getByRole("button", { name: "Close" }).click();
  await exportToast.waitFor({ state: "hidden" });
  await importToast.waitFor();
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
  await page.getByRole("button", { name: /^Photos: [\d.]+ (?:B|KB|MB|GB|TB)$/ }).waitFor();

  // The saved folder opens again after a reload, with its decisions.
  await page.reload();
  await workspaceBar.getByText("Season", { exact: true }).waitFor();
  await page.getByText(/Found 4 photos/).first().waitFor();
  await page.getByRole("button", { name: /^Favorites\b.*\b1\b/ }).waitFor();
  await picker.click();
  assert.equal(await firstJersey.inputValue(), "white");
  assert.equal(await secondJersey.inputValue(), "color");
  await done.click();
  await shoot("reloaded");
  await choose("Card", "Import Photos");
  await importToast.getByText("4 photos were already in the workspace.").waitFor();
  const animation = () => importToast.evaluate((element) => getComputedStyle(element).animationName);
  assert.equal(await animation(), "notification-slide-up");
  await page.emulateMedia({ reducedMotion: "reduce" });
  assert.equal(await animation(), "none");
  await picker.click();
  await second.uncheck();
  await done.click();
  await waitForRows((row) => row.type === "game" && row.game.startsWith("2026-01-11") && !row.after.included);
  await page.getByRole("button", { name: /^All Ranked\b.*\b2\b/ }).waitFor();
  await shoot("selected");
  await page.setViewportSize({ width: 360, height: 640 });
  const bounds = await importToast.boundingBox();
  assert.ok(bounds.x >= 0 && bounds.x + bounds.width <= 360 && bounds.y + bounds.height > 560 &&
    bounds.y + bounds.height <= 640, "Notification fits in the bottom corner on a narrow screen");
  await page.setViewportSize({ width: 1440, height: 900 });
  await importToast.getByRole("button", { name: "Close" }).click();
  await importToast.waitFor({ state: "hidden" });
  assert.equal(await page.locator("#photo-gallery-main").evaluate((element) => element === document.activeElement), true);
  await shoot("notification-dismissed");

  await choose("Card", /Open SD Card/);
  await workspaceBar.waitFor({ state: "hidden" });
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
  await picker.click();
  assert.equal(await first.isChecked(), true);
  assert.equal(await second.isChecked(), false);
  assert.equal(await firstJersey.inputValue(), "white");
  assert.equal(await secondJersey.inputValue(), "color");
  await done.click();

  // A later import belongs to game 2, even though that game isn't selected.
  await page.evaluate(async () => {
    const root = await navigator.storage.getDirectory();
    const folder = await (await root.getDirectoryHandle("Card")).getDirectoryHandle("100CANON");
    const file = await (await folder.getFileHandle("sample-4.jpg")).getFile();
    const handle = await folder.getFileHandle("sample-5.jpg", { create: true });
    const writer = await handle.createWritable();
    await writer.write(file);
    await writer.close();
  });
  await choose("Card", "Import Photos");
  await page.getByText(/Imported 1 photo from/).first().waitFor();
  await picker.click();
  assert.equal(await second.isChecked(), false);
  assert.equal(await secondJersey.inputValue(), "color");
  await second.check();
  await games.getByText("2 of 2 checked · 5 photos").waitFor();
  await done.click();
  assert.equal(await setup.count(), 0);
});
