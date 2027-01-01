// Run locally with Node.js: node rinkrank-space.mjs "/path/to/workspace"
import { randomUUID } from "node:crypto";
import { readFile, rename, rm, statfs, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { setTimeout as wait } from "node:timers/promises";

const root = process.argv[2];
if (!root) throw new Error('Usage: node rinkrank-space.mjs "/path/to/workspace"');
const target = join(root, "data", "drive-space.json");
let workspaceId;

for (;;) {
  const marker = JSON.parse(await readFile(join(root, "rinkrank-workspace.json"), "utf8"));
  if (marker.format !== "rinkrank-workspace" || marker.version !== 1 || !marker.id ||
      (workspaceId && marker.id !== workspaceId)) {
    throw new Error("Workspace missing, changed or unsupported. Open it in RinkRank first.");
  }
  workspaceId = marker.id;
  const disk = await statfs(root, { bigint: true });
  const freeBytes = Number(disk.bavail * disk.bsize);
  const reading = { workspaceId, freeBytes, checkedAt: Date.now() };
  const temp = `${target}.${randomUUID()}.tmp`;
  try {
    await writeFile(temp, JSON.stringify(reading), { flag: "wx" });
    await rename(temp, target);
  } finally {
    await rm(temp, { force: true });
  }
  console.log(`${new Date().toLocaleTimeString()}  ${freeBytes.toLocaleString()} bytes free. Press Ctrl+C to stop.`);
  await wait(15_000);
}
