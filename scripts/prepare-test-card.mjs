import { copyFile, mkdir, readFile, utimes } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const source = fileURLToPath(new URL("../tests/fixtures/ai-card/", import.meta.url));
const target = process.argv[2];
if (!target) {
  console.error("Usage: node scripts/prepare-test-card.mjs <output-folder>");
  process.exit(1);
}

const photos = JSON.parse(await readFile(join(source, "manifest.json"), "utf8"));
for (const { path, capturedAt } of photos) {
  const output = resolve(target, path);
  await mkdir(dirname(output), { recursive: true });
  await copyFile(join(source, path), output);
  // Git does not keep file times, which Studio uses to separate games.
  const time = new Date(capturedAt);
  await utimes(output, time, time);
}
console.log(`Copied ${photos.length} photos to ${resolve(target)}`);
