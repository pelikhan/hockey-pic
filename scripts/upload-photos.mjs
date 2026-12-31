import { constants } from "node:fs";
import { lstat, open, readdir } from "node:fs/promises";
import { join } from "node:path";
import { parseArgs } from "node:util";

const usage = `Usage: node scripts/upload-photos.mjs --source <folder> --drive-id <id> --folder-id <id> [--dry-run]

Upload photos to an existing OneDrive or SharePoint folder. Live uploads
require MS_GRAPH_ACCESS_TOKEN in the environment. Same-name files are not
overwritten. Dry-run lists local candidates without contacting Microsoft.`;

const extensions = /\.(jpe?g|png|webp|heic|heif|gif|tiff?|bmp|avif)$/i;
const chunkSize = 10 * 1024 * 1024; // A multiple of Graph's 320 KiB fragment unit.

async function request(fetch, url, options, action) {
  try {
    return await fetch(url, {
      ...options,
      redirect: "error",
      signal: AbortSignal.timeout(60_000),
    });
  } catch {
    throw new Error(`${action} failed: network error, timeout, or unexpected redirect.`);
  }
}

async function checkStatus(response, expected, action) {
  if (!expected.includes(response.status)) {
    await response.body?.cancel();
    const hint = {
      401: " Check that the Microsoft Graph token is valid and unexpired.",
      403: " Check the token permissions and write access to the folder.",
      404: " Check the drive and folder IDs and your access.",
      409: " A same-name item or another destination conflict prevented the upload.",
      429: " Microsoft Graph is throttling requests; wait before trying again.",
    }[response.status] ?? "";
    throw new Error(`${action} failed (HTTP ${response.status}).${hint}`);
  }
}

async function readJson(response, action) {
  try {
    return await response.json();
  } catch {
    throw new Error(`${action} returned an unreadable response.`);
  }
}

async function uploadPhoto(fetch, folderUrl, auth, photo) {
  const file = await open(photo.path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
  try {
    const stat = await file.stat();
    if (!stat.isFile() || stat.size !== photo.size) {
      throw new Error("The local file changed after scanning.");
    }

    const session = await request(fetch, `${folderUrl}:/${encodeURIComponent(photo.name)}:/createUploadSession`, {
      method: "POST",
      headers: { ...auth, "Content-Type": "application/json" },
      body: JSON.stringify({
        item: { "@microsoft.graph.conflictBehavior": "fail", name: photo.name },
      }),
    }, "Creating the upload session");
    await checkStatus(session, [200], "Creating the upload session");
    const data = await readJson(session, "Creating the upload session");
    let uploadUrl;
    try {
      uploadUrl = new URL(data?.uploadUrl);
      if (uploadUrl.protocol !== "https:" || uploadUrl.username || uploadUrl.password) throw new Error();
    } catch {
      throw new Error("Microsoft Graph did not return a valid HTTPS upload URL.");
    }

    const buffer = Buffer.allocUnsafe(Math.min(chunkSize, stat.size));
    for (let offset = 0; offset < stat.size;) {
      const length = Math.min(buffer.length, stat.size - offset);
      let filled = 0;
      while (filled < length) {
        const { bytesRead } = await file.read(buffer, filled, length - filled, offset + filled);
        if (bytesRead === 0) throw new Error("The local file was truncated during upload.");
        filled += bytesRead;
      }

      const next = offset + length;
      // The session URL is preauthenticated; never send the Graph bearer token to it.
      const response = await request(fetch, uploadUrl, {
        method: "PUT",
        headers: {
          "Content-Length": String(length),
          "Content-Range": `bytes ${offset}-${next - 1}/${stat.size}`,
        },
        body: buffer.subarray(0, length),
      }, "Uploading file bytes");
      await checkStatus(response, next === stat.size ? [200, 201] : [202], "Uploading file bytes");
      await response.body?.cancel();
      offset = next;
    }
  } finally {
    await file.close();
  }
}

function getOptions(args) {
  try {
    return parseArgs({
      args,
      options: {
        source: { type: "string" },
        "drive-id": { type: "string" },
        "folder-id": { type: "string" },
        "dry-run": { type: "boolean" },
        help: { type: "boolean", short: "h" },
      },
    }).values;
  } catch {
    throw new Error("Invalid arguments. Run with --help for usage.");
  }
}

export async function main(args, {
  fetch = globalThis.fetch,
  env = process.env,
  log = console.log,
} = {}) {
  const { source, "drive-id": drive, "folder-id": folder, "dry-run": dryRun, help } = getOptions(args);
  if (help) {
    log(usage);
    return;
  }
  if (!source?.trim() || !drive || !folder || ![drive, folder].every(id => /^[\w!+=-]+$/.test(id))) {
    throw new Error("Provide --source, --drive-id and --folder-id (Graph IDs, not sharing links).");
  }

  const photos = [];
  const entries = await readdir(source, { withFileTypes: true });
  for (const { name } of entries.filter(entry => entry.isFile()).sort((a, b) => a.name.localeCompare(b.name))) {
    if (name.startsWith(".") || !extensions.test(name)) continue;
    const path = join(source, name);
    const stat = await lstat(path);
    if (!stat.isFile() || stat.size === 0) {
      throw new Error(`${JSON.stringify(name)} is not a nonempty regular file.`);
    }
    photos.push({ name, path, size: stat.size });
  }

  if (!photos.length) throw new Error("No supported photos found in the source folder.");
  if (dryRun) {
    log(`Dry run: ${photos.length} photo(s) to drive ${drive}, folder ${folder}.`);
    for (const { name, size } of photos) log(`${JSON.stringify(name)} (${size} bytes)`);
    return;
  }

  const token = env.MS_GRAPH_ACCESS_TOKEN?.trim();
  if (!token || !/^[A-Za-z0-9._~+/-]+=*$/.test(token)) {
    throw new Error("Set MS_GRAPH_ACCESS_TOKEN to a valid Microsoft Graph bearer token.");
  }
  const auth = { Authorization: `Bearer ${token}` };
  const folderUrl = `https://graph.microsoft.com/v1.0/drives/${encodeURIComponent(drive)}/items/${encodeURIComponent(folder)}`;
  const destination = await request(fetch, `${folderUrl}?$select=folder`, { headers: auth }, "Checking the destination folder");
  await checkStatus(destination, [200], "Checking the destination folder");
  const item = await readJson(destination, "Checking the destination folder");
  if (!item?.folder || typeof item.folder !== "object") {
    throw new Error("The destination item is not a folder.");
  }
  for (const [index, photo] of photos.entries()) {
    try {
      await uploadPhoto(fetch, folderUrl, auth, photo);
    } catch (error) {
      const detail = error?.code ? `Local file operation failed (${error.code}).` : error.message;
      throw new Error(`${JSON.stringify(photo.name)}: ${detail} ${index} of ${photos.length} uploads confirmed.`);
    }
    log(`Uploaded ${JSON.stringify(photo.name)} (${index + 1}/${photos.length}).`);
  }
}

if (import.meta.main) {
  try {
    await main(process.argv.slice(2));
  } catch (error) {
    console.error(`Upload stopped: ${error?.code ? `Source folder operation failed (${error.code}).` : error.message}`);
    process.exitCode = 1;
  }
}
