import { detectGameSessions } from "../pipeline/gameSessions";
import type { CompletionEstimate, DiscoveredAsset, PhotoRecord } from "../types";
import { gameFolderName } from "./computeWorkerClient";
import { writeChunksToNewFile } from "./exporter";

const MARKER_FILE = "rinkrank-workspace.json";
const FORMAT = "rinkrank-workspace";
const VERSION = 1;
/** Folders that Windows and Linux make on an empty drive. Names with a dot are ignored too. */
const SYSTEM_FOLDERS = new Set(["SYSTEM VOLUME INFORMATION", "$RECYCLE.BIN", "LOST+FOUND"]);
const PHOTOS_FILE = "photos.jsonl";
/** Photos without a usable time, and files the user put directly in `games/`. */
const UNSORTED = "unsorted";
/** FAT cards store times in steps of 2 seconds. */
const SAME_TIME_MS = 2000;
const MANIFEST_BATCH = 25;
const MAX_CONSECUTIVE_FAILURES = 3;
const SAMPLE_BYTES = 4096;
const SESSION_PREFIX = "workspace_";

export interface PhotoWorkspace {
  id: string;
  name: string;
  root: FileSystemDirectoryHandle;
  /** Imported originals, one folder per game. */
  games: FileSystemDirectoryHandle;
  exports: FileSystemDirectoryHandle;
  data: FileSystemDirectoryHandle;
}

/** One line of `data/photos.jsonl`. RAW and JPEG files of a photo share `photo`. */
export interface ImportedFile {
  v: 1;
  photo: string;
  game: string;
  /** Path below `games/`. */
  file: string;
  /** Path on the card or folder that it came from. */
  original: string;
  bytes: number;
  sha256: string;
  /** SHA-256 of the first, middle and last 4 KiB, for repeat imports. */
  sampleSha256?: string;
  /** Time of the original file. Copies get a new time. */
  originalTime: string;
  importedAt: string;
  transaction: string;
}

export interface ImportProgress {
  completed: number;
  total: number;
  currentFile: string;
  estimate?: CompletionEstimate;
}

export interface ImportSummary {
  transaction: string;
  source: string;
  photos: number;
  files: number;
  games: string[];
  alreadyImported: number;
  failedFiles: string[];
  stopped: boolean;
  error: string | null;
}

export const workspaceSessionId = (workspaceId: string) => `${SESSION_PREFIX}${workspaceId}`;

export const workspaceIdOfSession = (sessionId: string): string | null =>
  sessionId.startsWith(SESSION_PREFIX) ? sessionId.slice(SESSION_PREFIX.length) : null;

const withoutExtension = (path: string) => path.replace(/\.[^./]+$/, "");

/** Joins all data files: the path below `games/` without its extension. */
export const photoKey = (photo: Pick<PhotoRecord, "relativePath">) =>
  withoutExtension(photo.relativePath);

export function gameFolderOf(photo: Pick<PhotoRecord, "relativePath">): string {
  const slash = photo.relativePath.indexOf("/");
  return slash < 0 ? UNSORTED : photo.relativePath.slice(0, slash);
}

const isNotFound = (error: unknown) =>
  error instanceof DOMException && error.name === "NotFoundError";

async function existingFile(
  dir: FileSystemDirectoryHandle,
  name: string,
): Promise<File | null> {
  try {
    return await (await dir.getFileHandle(name)).getFile();
  } catch (error) {
    if (isNotFound(error)) return null;
    throw error;
  }
}

/** Opens a workspace, or makes one in an empty folder. Other folders are refused. */
export async function openWorkspace(root: FileSystemDirectoryHandle): Promise<PhotoWorkspace> {
  const marker = await existingFile(root, MARKER_FILE);
  let id: string;
  // An interrupted first write leaves an empty marker.
  if (marker && marker.size > 0) {
    let saved: { format?: unknown; version?: unknown; id?: unknown } | null = null;
    try {
      saved = JSON.parse(await marker.text());
    } catch {
      // Reported below.
    }
    if (saved?.format !== FORMAT || typeof saved.id !== "string" || !saved.id || typeof saved.version !== "number") {
      throw new Error(`"${MARKER_FILE}" in "${root.name}" is damaged. Restore it, or choose another folder.`);
    }
    if (saved.version > VERSION) {
      throw new Error(`"${root.name}" was made by a newer version of RinkRank. Reload this page to update.`);
    }
    id = saved.id;
  } else {
    for await (const name of root.keys()) {
      if (!name.startsWith(".") && !name.startsWith(MARKER_FILE) && !SYSTEM_FOLDERS.has(name.toUpperCase())) {
        throw new Error(`"${root.name}" is not empty. Make a new folder in it, or choose an existing RinkRank workspace.`);
      }
    }
    id = crypto.randomUUID();
    await writeChunksToNewFile(root, MARKER_FILE, [
      `${JSON.stringify({ format: FORMAT, version: VERSION, id, createdAt: new Date().toISOString() }, null, 2)}\n`,
    ]);
  }
  const folder = (name: string) => root.getDirectoryHandle(name, { create: true });
  return {
    id,
    name: root.name,
    root,
    games: await folder("games"),
    exports: await folder("exports"),
    data: await folder("data"),
  };
}

/** Skips damaged lines, such as the last line after a crash. */
export async function readJsonl<T>(dir: FileSystemDirectoryHandle, name: string): Promise<T[]> {
  const file = await existingFile(dir, name);
  if (!file) return [];
  return (await file.text()).split("\n").flatMap((line) => {
    try {
      const row: unknown = JSON.parse(line);
      return row && typeof row === "object" ? [row as T] : [];
    } catch {
      return [];
    }
  });
}

export async function appendJsonl(
  dir: FileSystemDirectoryHandle,
  name: string,
  rows: readonly object[],
): Promise<void> {
  if (rows.length === 0) return;
  const handle = await dir.getFileHandle(name, { create: true });
  const file = await handle.getFile();
  const isTorn = file.size > 0 && (await file.slice(-1).text()) !== "\n";
  const data = (isTorn ? "\n" : "") + rows.map((row) => `${JSON.stringify(row)}\n`).join("");
  const writable = await handle.createWritable({ keepExistingData: true });
  try {
    await writable.write({ type: "write", position: file.size, data });
    await writable.close();
  } catch (error) {
    await writable.abort().catch(() => {});
    throw error;
  }
}

/** Only one tab writes to a workspace at a time. Without Web Locks, serialize within this page. */
const localLocks = new Map<string, Promise<void>>();
export async function withWorkspaceLock<T>(workspaceId: string, work: () => Promise<T>): Promise<T> {
  if (typeof navigator !== "undefined" && navigator.locks) {
    return navigator.locks.request(`rinkrank-workspace-${workspaceId}`, work);
  }
  const next = (localLocks.get(workspaceId) ?? Promise.resolve()).then(work);
  const done = next.then(() => {}, () => {});
  localLocks.set(workspaceId, done);
  try {
    return await next;
  } finally {
    if (localLocks.get(workspaceId) === done) localLocks.delete(workspaceId);
  }
}

const readManifest = async (workspace: PhotoWorkspace) =>
  (await readJsonl<ImportedFile>(workspace.data, PHOTOS_FILE)).filter(
    (row) => typeof row.file === "string" && typeof row.photo === "string" && typeof row.original === "string",
  );

/** Original file times, because copies have the time of the import. */
export async function loadOriginalTimes(
  workspace: PhotoWorkspace,
): Promise<(relativePath: string) => number | undefined> {
  const times = new Map<string, number>();
  for (const row of await readManifest(workspace)) {
    const time = Date.parse(row.originalTime);
    if (Number.isFinite(time)) times.set(row.file.toUpperCase(), time);
  }
  return (path) => times.get(path.toUpperCase());
}

async function sha256(data: ArrayBuffer): Promise<string> {
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
  return Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function sampleHash(file: Blob): Promise<string> {
  const middle = Math.floor((file.size - SAMPLE_BYTES) / 2);
  return new Blob([
    file.slice(0, SAMPLE_BYTES),
    file.slice(middle, middle + SAMPLE_BYTES),
    file.slice(-SAMPLE_BYTES),
  ]).arrayBuffer().then(sha256);
}

async function findFile(root: FileSystemDirectoryHandle, path: string): Promise<File | null> {
  const parts = path.split("/");
  const name = parts.pop()!;
  try {
    let dir = root;
    for (const part of parts) dir = await dir.getDirectoryHandle(part);
    return await existingFile(dir, name);
  } catch (error) {
    if (isNotFound(error)) return null;
    throw error;
  }
}

const baseName = (path: string) => path.slice(path.lastIndexOf("/") + 1);
const sizeKey = (name: string, bytes: number) => `${name.toUpperCase()}|${bytes}`;

interface ImportOptions {
  workspace: PhotoWorkspace;
  source: FileSystemDirectoryHandle;
  /** All photos found in `source`. */
  assets: readonly DiscoveredAsset[];
  signal: AbortSignal;
  onProgress?: (progress: ImportProgress) => void;
}

/** Copies photos by game, without changing the source or replacing other content. */
export function importPhotos(options: ImportOptions): Promise<ImportSummary> {
  // Reserve names and update the manifest together, even when two tabs import.
  return withWorkspaceLock(`import-${options.workspace.id}`, () => copyPhotos(options));
}

async function copyPhotos({ workspace, source, assets, signal, onProgress }: ImportOptions): Promise<ImportSummary> {
  const transaction = crypto.randomUUID();
  const summary: ImportSummary = {
    transaction, source: source.name, photos: 0, files: 0, games: [], alreadyImported: 0,
    failedFiles: [], stopped: signal.aborted, error: null,
  };
  if (summary.stopped) return summary;
  if ((await workspace.root.resolve(source)) !== null || (await source.resolve(workspace.root)) !== null) {
    throw new Error("Choose a card or folder outside the workspace.");
  }

  const manifest = await readManifest(workspace);
  const latestByFile = new Map<string, ImportedFile>();
  const bySize = new Map<string, ImportedFile[]>();
  const timesByPhoto = new Map<string, number>();
  const remember = (row: ImportedFile) => {
    const key = sizeKey(baseName(row.file), row.bytes);
    const matches = bySize.get(key);
    if (matches) matches.push(row);
    else bySize.set(key, [row]);
    latestByFile.set(row.file, row);
    timesByPhoto.set(row.photo.toUpperCase(), Date.parse(row.originalTime));
  };
  manifest.forEach(remember);

  const gameOf = new Map<string, string>();
  const entries = [
    ...assets.map((asset, index) => ({
      id: `new:${index}`, fileName: asset.fileName, relativePath: asset.relativePath,
      lastModified: asset.lastModified, sizeBytes: asset.fileSize,
    })),
    ...manifest.map((row, index) => ({
      id: `old:${index}`, fileName: baseName(row.file), relativePath: row.file,
      lastModified: Date.parse(row.originalTime), sizeBytes: row.bytes,
    })),
  ].filter((entry) => entry.lastModified > 0);
  for (const session of detectGameSessions(entries)) {
    // Later photos of a game join the folder that it already has.
    const known = [...session.photoIds].find((id) => id.startsWith("old:"));
    const folder = known ? manifest[Number(known.slice(4))].game : gameFolderName(session.startTimeMs);
    for (const id of session.photoIds) gameOf.set(id, folder);
  }

  const sampledCopy = async (file: File, original: string, candidates: ImportedFile[]): Promise<ImportedFile | undefined> => {
    let sample: string | undefined;
    for (const row of candidates) {
      if (!row.sampleSha256 || row.original !== original || Date.parse(row.originalTime) !== file.lastModified) continue;
      sample ??= await sampleHash(file);
      if (sample !== row.sampleSha256) continue;
      const copy = await findFile(workspace.games, row.file);
      if (copy?.size === file.size && await sampleHash(copy) === sample) return row;
    }
  };

  const importedCopy = async (hash: string, candidates: ImportedFile[]): Promise<ImportedFile | undefined> => {
    for (const row of candidates) {
      if (row.sha256 !== hash) continue;
      const copy = await findFile(workspace.games, row.file);
      if (copy?.size === row.bytes && await sha256(await copy.arrayBuffer()) === hash) return row;
    }
  };

  let rows: ImportedFile[] = [];
  const saveRows = async () => {
    const batch = rows;
    try {
      await withWorkspaceLock(workspace.id, () => appendJsonl(workspace.data, PHOTOS_FILE, batch));
    } catch (error) {
      const detail = error instanceof Error ? error.message : String(error);
      throw new Error(
        `Could not record the copied photos in the workspace. Check the drive, then import them again. (${detail})`,
        { cause: error },
      );
    }
    rows = [];
  };

  const importAsset = async (asset: DiscoveredAsset, game: string): Promise<void> => {
    const found = [{ name: asset.fileName, file: asset.primaryFile, handle: asset.primaryHandle }];
    if (asset.rawFileName && asset.rawFileName !== asset.fileName) {
      found.push({ name: asset.rawFileName, file: asset.rawFile, handle: asset.rawHandle });
    }
    const folders = asset.relativePath.split("/").slice(0, -1);
    const files: Array<{ name: string; file: File; blob: Blob; hash: string; original: string }> = [];
    let companion: ImportedFile | undefined;
    for (const { name, file: snapshot, handle } of found) {
      const file = snapshot ?? await handle?.getFile();
      if (!file) throw new Error(`Cannot read "${name}".`);
      const original = [source.name, ...folders, name].join("/");
      const candidates = bySize.get(sizeKey(name, file.size)) ?? [];
      const sampled = await sampledCopy(file, original, candidates);
      if (sampled) {
        companion = sampled;
        continue;
      }
      const data = await file.arrayBuffer();
      const hash = await sha256(data);
      const existing = await importedCopy(hash, candidates);
      if (existing) companion = existing;
      else files.push({ name, file, blob: new Blob([data]), hash, original });
    }
    if (files.length === 0) return;

    // An earlier import may have put the matching JPEG in a collision folder.
    const parent = companion?.game === game
      ? companion.file.split("/").slice(1, -1).join("/")
      : folders[folders.length - 1] ?? "";
    const stem = withoutExtension(asset.fileName);
    const gameDir = await workspace.games.getDirectoryHandle(game, { create: true });
    for (let n = 1; ; n++) {
      const folder = n === 1 ? parent : `${parent || "photos"}-${n}`;
      const pathPrefix = folder ? `${game}/${folder}` : game;
      const photo = `${pathPrefix}/${stem}`;
      const claimed = timesByPhoto.get(photo.toUpperCase());
      if (claimed !== undefined && photo !== companion?.photo &&
          Math.abs(claimed - files[0].file.lastModified) > SAME_TIME_MS) continue;
      const dir = folder ? await gameDir.getDirectoryHandle(folder, { create: true }) : gameDir;

      const present = new Set<string>();
      let isTaken = false;
      for (const { name, hash } of files) {
        // Even a missing copy may have decisions tied to its recorded path.
        const recorded = latestByFile.get(`${pathPrefix}/${name}`);
        if (recorded && recorded.sha256 !== hash) {
          isTaken = true;
          break;
        }
        const existing = await existingFile(dir, name);
        // An interrupted copy leaves an empty file.
        if (!existing || existing.size === 0) continue;
        if ((await sha256(await existing.arrayBuffer())) === hash) present.add(name);
        else isTaken = true;
      }
      if (isTaken) continue;

      for (const { name, file, blob, hash, original } of files) {
        const path = `${pathPrefix}/${name}`;
        const recorded = latestByFile.get(path)?.sha256 === hash;
        const sampleSha256 = !recorded && blob.size > 3 * SAMPLE_BYTES ? await sampleHash(blob) : undefined;
        if (!present.has(name)) {
          try {
            await writeChunksToNewFile(dir, name, [blob]);
            if ((await existingFile(dir, name))?.size !== file.size) {
              throw new Error(`The copy of "${name}" is not complete.`);
            }
          } catch (error) {
            await dir.removeEntry(name).catch(() => {});
            throw error;
          }
        }
        summary.files++;
        // Restoring a missing copy does not need another manifest row.
        if (recorded) continue;
        const row: ImportedFile = {
          v: 1, photo, game, file: path,
          original,
          bytes: file.size, sha256: hash,
          sampleSha256,
          originalTime: new Date(file.lastModified).toISOString(),
          importedAt: new Date().toISOString(), transaction,
        };
        rows.push(row);
        remember(row);
      }
      return;
    }
  };

  const games = new Set<string>();
  let consecutiveFailures = 0;
  for (const [index, asset] of assets.entries()) {
    if (signal.aborted) {
      summary.stopped = true;
      break;
    }
    onProgress?.({ completed: index, total: assets.length, currentFile: asset.fileName });
    const game = gameOf.get(`new:${index}`) ?? UNSORTED;
    const before = summary.files;
    try {
      await importAsset(asset, game);
      if (summary.files === before) summary.alreadyImported++;
      consecutiveFailures = 0;
    } catch (error) {
      summary.failedFiles.push(summary.files > before && asset.rawFileName ? asset.rawFileName : asset.fileName);
      summary.error = error instanceof Error ? error.message : String(error);
      summary.stopped = ++consecutiveFailures >= MAX_CONSECUTIVE_FAILURES;
    }
    // A JPEG can succeed even when its RAW companion fails.
    if (summary.files > before) {
      summary.photos++;
      games.add(game);
    }
    if (summary.stopped) break;
    if (rows.length >= MANIFEST_BATCH) await saveRows();
  }
  await saveRows();
  summary.games = [...games].sort();
  return summary;
}
