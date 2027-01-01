import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { execFile } from "node:child_process";
import { mkdir, readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";
import test from "node:test";
import { chromium } from "playwright-core";
import { createServer } from "vite";

// CC0 camera originals from raw.pixls.us, mirrored without modification in release v1.
const repository = "tellodaniel/revelraw-sample-raw-files";
const fixtures = [
  {
    name: "Canon-5D-Mark-IV.CR2",
    model: "Canon EOS 5D Mark IV",
    kind: "cr2",
    sha256: "02b23f9cc6dc4c99fb39aa4d1f65ac227804d06461ac1bd0f842aa2f3beb8fe4",
  },
  {
    name: "Canon-EOS-R.CR3",
    model: "Canon EOS R",
    kind: "cr3",
    sha256: "cfd118af4477ef37538eb953421572a7a5c80694e59764049223107cc0c9ae83",
  },
];
const fixtureDirectory = new URL("../data/fixtures/canon-raw/", import.meta.url);

for (const fixture of fixtures) {
  test(`real ${fixture.model} ${fixture.kind.toUpperCase()} imports, caches previews and exports JPEG`, { timeout: 180_000 }, async (t) => {
    await mkdir(fixtureDirectory, { recursive: true });
    const path = new URL(fixture.name, fixtureDirectory);
    let bytes;
    try {
      bytes = await readFile(path);
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      await promisify(execFile)("gh", [
        "release", "download", "v1", "--repo", repository,
        "--pattern", fixture.name, "--dir", fileURLToPath(fixtureDirectory),
      ]);
      bytes = await readFile(path);
    }
    assert.equal(createHash("sha256").update(bytes).digest("hex"), fixture.sha256, "camera original checksum");

    const server = await createServer({ server: { host: "127.0.0.1", port: 0 } });
    await server.listen();
    t.after(() => server.close());
    const browser = await chromium.launch({ channel: "chrome" });
    t.after(() => browser.close());
    const page = await browser.newPage();
    const url = server.resolvedUrls.local[0];
    await page.route(`${url}canon-raw-test`, (route) => route.fulfill({
      contentType: "text/html", body: "<title>Canon RAW regression</title>",
    }));
    await page.route(`${url}camera-original`, (route) => route.fulfill({
      contentType: "application/octet-stream", body: bytes,
    }));
    await page.goto(`${url}canon-raw-test`);
    const result = await page.evaluate(async (fixture) => {
      const { inspectPhotoContainer } = await import("/src/lib/canonContainer.ts");
      const { scanFileList } = await import("/src/lib/sdScanner.ts");
      const { ComputeWorkerClient } = await import("/src/lib/computeWorkerClient.ts");
      const { getStudioDb } = await import("/src/lib/storage.ts");
      const blob = await (await fetch("/camera-original")).blob();
      const file = new File([blob], fixture.name, { lastModified: 1 });
      const assets = await scanFileList([file]);
      const inspection = await inspectPhotoContainer(file, file.name);
      const embedded = await createImageBitmap(inspection.previewBlob);
      const dimensions = [embedded.width, embedded.height];
      embedded.close();
      const client = new ComputeWorkerClient();
      try {
        const preview = await client.renderPreview(file, file.name, fixture.sha256, 768);
        const bitmap = await createImageBitmap(preview);
        const previewDimensions = [bitmap.width, bitmap.height];
        bitmap.close();
        const db = await getStudioDb();
        const cacheKey = JSON.stringify(["rendered-jpeg-v1", location.pathname, fixture.sha256, 768]);
        const cached = await db.get("analysisPreviews", cacheKey);
        const root = await navigator.storage.getDirectory();
        const destination = await root.getDirectoryHandle(fixture.kind, { create: true });
        const exported = await client.enhancePicks({
          photos: [{ id: assets[0].id, fileName: file.name, selectionRank: 1 }],
          assetMap: new Map([[assets[0].id, assets[0]]]),
          destination,
          cropMode: "none",
          signal: new AbortController().signal,
          onProgress() {},
        });
        if (exported.error) throw new Error(exported.error);
        const outputName = `R0001_${file.name.replace(/\.[^.]+$/, "")}.jpg`;
        const output = await (await destination.getFileHandle(outputName)).getFile();
        const outputInspection = await inspectPhotoContainer(output, output.name);
        const decoded = await createImageBitmap(output);
        const outputDimensions = [decoded.width, decoded.height];
        decoded.close();
        return {
          assetCount: assets.length, rawFileName: assets[0].rawFileName,
          kind: inspection.kind, model: inspection.exif.cameraModel,
          dimensions, previewDimensions, previewType: preview.type,
          cachedSize: cached.size, previewSize: preview.size,
          saved: exported.saved, outputDimensions,
          outputExif: outputInspection.exif,
        };
      } finally {
        client.terminate();
      }
    }, fixture);
    assert.equal(result.assetCount, 1);
    assert.equal(result.rawFileName, fixture.name);
    assert.equal(result.kind, fixture.kind);
    assert.equal(result.model, fixture.model);
    assert.deepEqual(result.dimensions, [6720, 4480]);
    assert.deepEqual(result.previewDimensions, [768, 512]);
    assert.equal(result.previewType, "image/jpeg");
    assert.equal(result.cachedSize, result.previewSize);
    assert.equal(result.saved, 1);
    assert.deepEqual(result.outputDimensions, result.dimensions);
    assert.equal(result.outputExif.orientation, 1);
    assert.equal(result.outputExif.width, 6720);
    assert.equal(result.outputExif.height, 4480);
  });
}
