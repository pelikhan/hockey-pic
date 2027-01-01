import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterAll, describe, expect, it } from "vitest";
import { inspectPhotoContainer } from "../src/lib/canonContainer";
import { detectGameSessions } from "../src/pipeline/gameSessions";
import manifest from "./fixtures/ai-card/manifest.json";

const card = mkdtempSync(join(tmpdir(), "ai-card-"));
afterAll(() => rmSync(card, { recursive: true, force: true }));
execFileSync(process.execPath, ["scripts/prepare-test-card.mjs", card]);

describe("AI-generated test card", () => {
  it("has a manifest entry and matching EXIF time for every photo", async () => {
    const files = readdirSync(join(card, "DCIM/100SYNTH")).sort();
    expect(files.map((name) => `DCIM/100SYNTH/${name}`)).toEqual(manifest.map((photo) => photo.path));
    expect(readdirSync("tests/fixtures/ai-card/DCIM/100SYNTH").sort()).toEqual(files);
    for (const photo of manifest) {
      const { kind, exif } = await inspectPhotoContainer(
        new Blob([readFileSync(join(card, photo.path))]), photo.path,
      );
      expect(kind).toBe("jpeg");
      expect(exif.captureTime?.timestampMs, photo.path).toBe(Date.parse(photo.capturedAt));
    }
  });

  it("splits into the labeled games once file times are restored", () => {
    const games = detectGameSessions(manifest.map(({ path }) => {
      const { size, mtimeMs } = statSync(join(card, path));
      return { id: path, fileName: path.split("/").pop()!, relativePath: path, sizeBytes: size, lastModified: mtimeMs };
    }));
    expect(games.map((game) => game.photoCount)).toEqual(
      [1, 2].map((id) => manifest.filter((photo) => photo.game === id).length),
    );
  });
});
