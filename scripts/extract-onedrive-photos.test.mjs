import assert from "node:assert/strict";
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { crc32, deflateRawSync } from "node:zlib";
import { extractPhotos } from "./extract-onedrive-photos.mjs";

async function fixture(t, entries) {
  const directory = await mkdtemp(join(tmpdir(), "onedrive-extractor-test-"));
  t.after(() => rm(directory, { recursive: true, force: true }));
  const archive = join(directory, "photos.zip");
  const destination = join(directory, "output");
  await mkdir(destination);
  const local = [];
  const central = [];
  let offset = 0;
  for (const { name, contents = "", checksum, mode = 0o100644 } of entries) {
    const filename = Buffer.from(name);
    const data = Buffer.from(contents);
    const compressed = deflateRawSync(data);
    const header = Buffer.alloc(30);
    header.writeUInt32LE(0x04034b50, 0);
    header.writeUInt16LE(20, 4);
    header.writeUInt16LE(0x0800, 6);
    header.writeUInt16LE(8, 8);
    header.writeUInt16LE(0x5821, 12); // 2024-01-01
    header.writeUInt32LE(checksum ?? crc32(data), 14);
    header.writeUInt32LE(compressed.length, 18);
    header.writeUInt32LE(data.length, 22);
    header.writeUInt16LE(filename.length, 26);
    const record = Buffer.alloc(46);
    record.writeUInt32LE(0x02014b50, 0);
    record.writeUInt16LE(0x0314, 4);
    header.copy(record, 6, 4, 30);
    record.writeUInt32LE(mode * 0x10000, 38);
    record.writeUInt32LE(offset, 42);
    local.push(header, filename, compressed);
    central.push(record, filename);
    offset += header.length + filename.length + compressed.length;
  }
  const end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0);
  end.writeUInt16LE(entries.length, 8);
  end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(central.reduce((size, part) => size + part.length, 0), 12);
  end.writeUInt32LE(offset, 16);
  await writeFile(archive, Buffer.concat([...local, ...central, end]));
  return { archive, destination };
}

test("extracts only photos from a wrapped archive without overwriting a folder", async (t) => {
  const { archive, destination } = await fixture(t, [
    { name: "Game/day/", mode: 0o040755 },
    { name: "Game/day/one.JPG", contents: "photo one" },
    { name: "Game/two.CR2", contents: "photo two" },
    { name: "Game/notes.txt", contents: "notes" },
  ]);
  assert.deepEqual(await extractPhotos(archive, destination, "Game", 3), { count: 2, bytes: 18n, skipped: 1 });
  assert.equal(await readFile(join(destination, "Game/day/one.JPG"), "utf8"), "photo one");
  assert.deepEqual((await readdir(join(destination, "Game"))).sort(), ["day", "two.CR2"]);
  await assert.rejects(extractPhotos(archive, destination, "game", 3), /refusing to overwrite/);
});

test("rejects incomplete or corrupt archives without publishing partial output", async (t) => {
  const { archive, destination } = await fixture(t, [
    { name: "one.jpg", contents: "ok" },
    { name: "two.jpg", contents: "bad CRC", checksum: 0 },
  ]);
  await assert.rejects(extractPhotos(archive, destination, "Game", 3), /fewer than OneDrive lists/);
  await assert.rejects(extractPhotos(archive, destination, "Game", 2), /integrity check failed/);
  assert.deepEqual(await readdir(destination), []);
});

test("rejects ZIP traversal, symlinks, and case-equivalent photo paths", async (t) => {
  for (const [entries, error] of [
    [[{ name: "../outside.jpg", contents: "outside" }], /invalid relative path|unsafe entry/],
    [[{ name: "link.jpg", mode: 0o120777, contents: "elsewhere" }], /unsafe entry/],
    [[{ name: "one.jpg", contents: "one" }, { name: "ONE.JPG", contents: "two" }], /duplicate/],
  ]) {
    const { archive, destination } = await fixture(t, entries);
    await assert.rejects(extractPhotos(archive, destination, "Game", 1), error);
    assert.deepEqual(await readdir(destination), []);
  }
});
