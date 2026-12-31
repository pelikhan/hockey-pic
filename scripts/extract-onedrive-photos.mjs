import { createWriteStream } from "node:fs";
import { lstat, mkdir, mkdtemp, readdir, rename, rm, rmdir, statfs, utimes } from "node:fs/promises";
import { dirname, extname, join } from "node:path";
import { pipeline } from "node:stream/promises";
import { crc32 } from "node:zlib";
import yauzl from "yauzl";

const imageExtensions = new Set(
  ".jpg .jpeg .jpe .jfif .png .webp .heic .heif .avif .gif .bmp .tif .tiff .dng .cr2 .cr3 .arw .nef .raf".split(" "),
);
export const filenameKey = (name) => name.normalize("NFD").toUpperCase().toLowerCase().normalize("NFD");
const safeName = (name) =>
  name && name !== "." && name !== ".." && !/[/\\:]/.test(name) && !Array.from(name).some((c) => c.charCodeAt(0) < 32);

export async function extractPhotos(archive, destination, folder, expected) {
  if (!safeName(folder) || !(await lstat(destination)).isDirectory()) {
    throw Error("Invalid destination.");
  }
  if ((await readdir(destination)).some((name) => filenameKey(name) === filenameKey(folder))) {
    throw Error("Folder already exists; refusing to overwrite.");
  }

  const zip = await yauzl.openPromise(archive, { autoClose: false, strictFileNames: true });
  let temporary;
  try {
    const entries = [];
    for await (const entry of zip.eachEntry()) {
      const directory = entry.fileName.endsWith("/");
      const parts = (directory ? entry.fileName.slice(0, -1) : entry.fileName).split("/");
      const mode = (entry.externalFileAttributes >>> 16) & 0o170000;
      if (parts.some((part) => !safeName(part)) || ![0, 0o100000, 0o040000].includes(mode)) {
        throw Error("Archive contains an unsafe entry.");
      }
      entries.push({ entry, directory, parts });
    }
    if (!entries.length) throw Error("Archive is empty.");

    const wrapped = entries.every(({ parts }) => parts[0] === folder);
    const photos = [];
    const keys = new Set();
    const direct = new Set();
    let bytes = 0n;
    let skipped = 0;
    for (const { entry, directory, parts } of entries) {
      const relative = wrapped ? parts.slice(1) : parts;
      if (!relative.length && !directory) throw Error("Archive entry lacks a filename.");
      if (relative.length) direct.add(relative[0]);
      if (directory) continue;
      if (!imageExtensions.has(extname(relative.at(-1)).toLowerCase())) {
        skipped++;
        continue;
      }
      const key = filenameKey(relative.join("/"));
      if (keys.has(key) || entry.uncompressedSize === 0) {
        throw Error("Archive contains a duplicate or empty photo.");
      }
      keys.add(key);
      photos.push({ entry, relative });
      bytes += BigInt(entry.uncompressedSize);
    }
    if (direct.size < expected) {
      throw Error(`Archive contains ${direct.size} direct entries, fewer than OneDrive lists (${expected}).`);
    }
    if (!photos.length) throw Error("Archive contains no supported photos.");
    const disk = await statfs(destination, { bigint: true });
    if (bytes > disk.bavail * disk.bsize) throw Error("Insufficient free disk space.");

    temporary = await mkdtemp(join(destination, ".onedrive-"));
    const root = join(temporary, folder);
    for (const { entry, relative } of photos) {
      const output = join(root, ...relative);
      await mkdir(dirname(output), { recursive: true });
      let size = 0;
      let checksum = 0;
      await pipeline(
        await zip.openReadStreamPromise(entry),
        async function* verify(chunks) {
          for await (const chunk of chunks) {
            size += chunk.length;
            checksum = crc32(chunk, checksum);
            yield chunk;
          }
        },
        createWriteStream(output, { flags: "wx" }),
      );
      if (size !== entry.uncompressedSize || checksum !== entry.crc32) {
        throw Error(`Archive integrity check failed for ${relative.join("/")}.`);
      }
      const stamp = entry.getLastModDate({ forceDosFormat: true });
      await utimes(output, stamp, stamp);
    }

    const final = join(destination, folder);
    await mkdir(final);
    // Publish only after all photos pass ZIP CRC and size checks.
    try {
      await rename(root, final);
    } catch (error) {
      await rmdir(final);
      throw error;
    }
    return { count: photos.length, bytes, skipped };
  } finally {
    zip.close();
    if (temporary) await rm(temporary, { recursive: true, force: true });
  }
}
