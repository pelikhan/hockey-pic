import { deleteDB, openDB, type DBSchema, type IDBPDatabase } from "idb";
import { buildRepoIndexedDbName } from "../pipeline/storageNamespace";

const kinds = ["games", "historical", "features", "decisions", "models", "evaluations", "snapshots"] as const;
type Kind = (typeof kinds)[number];
type Bytes = Uint8Array<ArrayBuffer>;
export type LibraryEntry = { kind: Kind; id: string; gameId?: string; data: unknown };

interface Row {
  key: string;
  group: string;
  training: number;
  order: number;
  revision: number;
  body: Bytes;
}

interface State {
  revision: number;
  synced: number;
  bytes: number;
  dirty: string[];
  removed: string[];
  replacing: boolean;
  checksum?: string;
}

interface LibraryDB extends DBSchema {
  records: { key: string; value: Row; indexes: { group: string; training: number } };
  state: { key: string; value: State };
}

const LIBRARY_DB_NAME = buildRepoIndexedDbName("learning-v1");
let connection: Promise<IDBPDatabase<LibraryDB>> | undefined;
let deleted = false;
function database() {
  if (deleted) return Promise.reject(new Error("Browser data was cleared. Reload the page."));
  return connection ??= openDB<LibraryDB>(LIBRARY_DB_NAME, 1, {
    upgrade(db) {
      const records = db.createObjectStore("records", { keyPath: "key" });
      records.createIndex("group", "group");
      records.createIndex("training", "training");
      db.createObjectStore("state");
    },
    blocking(_current, next, event) {
      // A null version means another tab is deleting the database; never recreate it here.
      if (next === null) deleted = true;
      (event.target as IDBDatabase).close();
      connection = undefined;
    },
    terminated() { connection = undefined; },
  }).catch((error) => {
    connection = undefined;
    throw error;
  });
}

export async function deleteLearningDatabase(blocked: () => void) {
  deleted = true;
  (await connection?.catch(() => undefined))?.close();
  connection = undefined;
  await deleteDB(LIBRARY_DB_NAME, { blocked });
}

function initial(): State {
  return { revision: 0, synced: 0, bytes: 0, dirty: [], removed: [], replacing: false };
}

function verify(condition: unknown): asserts condition {
  if (!condition) throw new Error("Invalid or damaged Hockey Pic learning library");
}

// Group names never become paths. Split the largest collections into stable
// buckets so one changed vector doesn't require rewriting a whole game.
function groupOf(entry: LibraryEntry) {
  const { kind, id, gameId } = entry;
  verify(kinds.includes(kind) && typeof id === "string" && id.length &&
    (gameId === undefined || (typeof gameId === "string" && gameId.length)) && entry.data !== undefined);
  let bucket: number | string = kind === "snapshots" && id.startsWith("training:") ? id : 0;
  if (kind === "features" || kind === "historical") {
    bucket = 0;
    for (let i = 0; i < id.length; i++) bucket = (bucket * 31 + id.charCodeAt(i)) & 15;
  }
  return JSON.stringify([kind, gameId ?? (kind === "games" ? id : null), bucket]);
}

function invalidated(key: string, group: string, removed: string[]) {
  const [kind, game] = JSON.parse(group);
  return removed.length > 0 && (removed.includes(game) || kind === "models" || kind === "evaluations" ||
    (kind === "snapshots" && !game && JSON.parse(key)[1].startsWith("training:")));
}

const encoder = new TextEncoder();
const decoder = new TextDecoder("utf-8", { fatal: true });
const binary = (kind: Kind) => kind === "historical" || kind === "features" || kind === "snapshots";

function join(parts: Uint8Array[]): Bytes {
  const buffer = new Uint8Array(parts.reduce((n, part) => n + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    buffer.set(part, offset);
    offset += part.length;
  }
  return buffer;
}

// Only normalized vision coordinates use binary16. Numerical measurements,
// model coefficients and all other float arrays retain their original precision.
function halfEmbedding(values: Float32Array): Uint8Array {
  const result = new Uint16Array(values.length);
  const bits = new Uint32Array(values.buffer, values.byteOffset, values.length);
  for (let i = 0; i < bits.length; i++) {
    const sign = (bits[i] >>> 16) & 0x8000;
    const exponent = (bits[i] >>> 23) & 255;
    const fraction = bits[i] & 0x7fffff;
    const magnitude = exponent < 113 ? Math.round(Math.abs(values[i]) * 2 ** 24)
      : ((exponent - 112) << 10) + ((fraction + 4096) >>> 13);
    result[i] = sign | magnitude;
  }
  return new Uint8Array(result.buffer);
}

function expandEmbedding(bytes: Bytes) {
  return Float32Array.from(new Uint16Array(bytes.buffer), (bits) => {
    const sign = bits & 0x8000 ? -1 : 1;
    const exponent = (bits >>> 10) & 31;
    const fraction = bits & 1023;
    return sign * (exponent ? (1024 + fraction) * 2 ** (exponent - 25) : fraction * 2 ** -24);
  });
}

// Binary records: uint32 LE header length, JSON header, then raw array
// bytes in traversal order. Escape literal marker strings, including IDs.
function encode(entry: LibraryEntry): Row {
  const group = groupOf(entry);
  const packed = binary(entry.kind);
  const arrays: Uint8Array[] = [];
  const json = JSON.stringify(entry, (key, value) => {
    if (ArrayBuffer.isView(value)) {
      verify(packed && (value instanceof Float32Array || value instanceof Uint8Array));
      if ((key === "fullFrameEmbedding" || key === "playerEmbedding") &&
        value instanceof Float32Array && value.every((n) => Math.abs(n) <= 1)) {
        const bytes = halfEmbedding(value);
        arrays.push(bytes);
        return `\0h${bytes.byteLength}`;
      }
      arrays.push(new Uint8Array(value.buffer, value.byteOffset, value.byteLength));
      return `\0${value instanceof Float32Array ? "f" : "u"}${value.byteLength}`;
    }
    if (packed && typeof value === "string" && value.startsWith("\0")) return "\0" + value;
    return value;
  });
  let body = encoder.encode(json + (packed ? "" : "\n"));
  if (packed) {
    const prefix = new Uint8Array(4);
    new DataView(prefix.buffer).setUint32(0, body.length, true);
    body = join([prefix, body, ...arrays]);
  }
  const training = Number(entry.kind === "snapshots" && entry.id.startsWith("training:"));
  return { key: JSON.stringify([entry.kind, entry.id]), group, training, body, revision: 0, order: 0 };
}

function decode(bytes: Bytes, packed: boolean): LibraryEntry[] {
  if (!packed) return decoder.decode(bytes).trimEnd().split("\n").map((line) => JSON.parse(line));
  const entries: LibraryEntry[] = [];
  let offset = 0;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  while (offset < bytes.length) {
    const length = view.getUint32(offset, true);
    offset += 4;
    verify(offset + length <= bytes.length);
    const header = decoder.decode(bytes.subarray(offset, offset + length));
    offset += length;
    entries.push(JSON.parse(header, (_key, value) => {
      if (typeof value !== "string" || !value.startsWith("\0")) return value;
      if (value[1] === "\0") return value.slice(1);
      const end = offset + Number(value.slice(2));
      verify(/^\0[fuh]\d+$/.test(value) && end <= bytes.length);
      const raw = bytes.slice(offset, end);
      offset = end;
      if (value[1] === "h") return expandEmbedding(raw);
      return value[1] === "f" ? new Float32Array(raw.buffer) : raw;
    }));
  }
  return entries;
}

const byOrder = (a: Row, b: Row) => a.order - b.order;

// The journal and data always commit together. Never keep an IndexedDB
// transaction open while awaiting file I/O or Web Crypto.
export async function putEntries(entries: LibraryEntry[]): Promise<void> {
  if (!entries.length) return;
  const rows = new Map<string, Row>();
  for (const entry of entries) {
    const row = encode(entry);
    rows.set(row.key, row);
  }
  const tx = (await database()).transaction(["records", "state"], "readwrite");
  const records = tx.objectStore("records");
  const state = (await tx.objectStore("state").get("current")) ?? initial();
  const dirty = new Set(state.dirty);
  await Promise.all([...rows.values()].map(async (row) => {
    const previous = await records.get(row.key);
    if (previous) dirty.add(previous.group);
    dirty.add(row.group);
    state.bytes += row.body.length - (previous?.body.length ?? 0);
    row.revision = ++state.revision;
    row.order = previous?.order ?? row.revision;
    await records.put(row);
  }));
  state.dirty = [...dirty];
  await tx.objectStore("state").put(state, "current");
  await tx.done;
}

export async function readEntries(skipTraining = false): Promise<LibraryEntry[]> {
  const db = await database();
  const rows = skipTraining ? await db.getAllFromIndex("records", "training", 0) : await db.getAll("records");
  return rows.sort(byOrder).map((row) => decode(row.body, binary(JSON.parse(row.group)[0]))[0]);
}

export async function libraryStatus(): Promise<{ pending: number; bytes: number }> {
  const state = (await (await database()).get("state", "current")) ?? initial();
  return { pending: state.revision - state.synced, bytes: state.bytes };
}

export async function removeGame(gameId: string): Promise<void> {
  verify(typeof gameId === "string" && gameId.length);
  const tx = (await database()).transaction(["records", "state"], "readwrite");
  const records = tx.objectStore("records");
  const state = (await tx.objectStore("state").get("current")) ?? initial();
  const dirty = new Set(state.dirty);
  let cursor = await records.index("group").openKeyCursor();
  while (cursor) {
    if (invalidated(cursor.primaryKey, cursor.key, [gameId])) {
      const row = await records.get(cursor.primaryKey);
      if (row) {
        state.bytes -= row.body.length;
        dirty.add(row.group);
        await records.delete(row.key);
      }
    }
    cursor = await cursor.continue();
  }
  state.dirty = [...dirty];
  state.revision++;
  state.removed.push(gameId);
  await tx.objectStore("state").put(state, "current");
  await tx.done;
}

interface Part {
  group: string;
  sha256: string;
  count: number;
  bytes: number;
}

interface Manifest {
  format: "hockey-pic-learning";
  version: 1;
  files: Part[];
  retired: { kind: Kind; sha256: string }[];
  checksum: string;
}

async function digest(bytes: Bytes) {
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(hash, (b) => b.toString(16).padStart(2, "0")).join("");
}

function missing(error: unknown) {
  return error instanceof Error && error.name === "NotFoundError";
}

const manifestDigest = (files: Part[], retired: Manifest["retired"]) =>
  digest(encoder.encode(JSON.stringify({ files, retired })));

type Directory = FileSystemDirectoryHandle;
const manifestName = "manifest.json";

async function manifest(dir: Directory, allowEmpty = false): Promise<Manifest | undefined> {
  let handle: FileSystemFileHandle;
  try {
    handle = await dir.getFileHandle(manifestName);
  } catch (error) {
    if (allowEmpty && missing(error)) return;
    throw error;
  }
  const file = await handle.getFile();
  // Creating a handle can leave a zero-byte file before the first close.
  if (allowEmpty && !file.size) return;
  const value: Manifest = JSON.parse(await file.text());
  verify(value.format === "hockey-pic-learning" && value.version === 1 &&
    Array.isArray(value.files) && Array.isArray(value.retired));
  verify(value.checksum === await manifestDigest(value.files, value.retired));
  const seen = new Set<string>();
  for (const part of value.files) {
    verify(typeof part.group === "string" && !seen.has(part.group) &&
      kinds.includes(JSON.parse(part.group)[0]) && /^[a-f0-9]{64}$/.test(part.sha256) &&
      Number.isSafeInteger(part.count) && part.count > 0 && Number.isSafeInteger(part.bytes) && part.bytes > 0);
    seen.add(part.group);
  }
  const live = new Set(value.files.map((part) => part.sha256));
  for (const part of value.retired) {
    verify(kinds.includes(part.kind) && /^[a-f0-9]{64}$/.test(part.sha256) && !live.has(part.sha256));
  }
  return value;
}

const fileName = (kind: Kind, sha256: string) => `${sha256}.${binary(kind) ? "bin" : "jsonl"}`;

function path(part: Part) {
  const kind: Kind = JSON.parse(part.group)[0];
  return { kind, name: fileName(kind, part.sha256) };
}

async function load(dir: Directory, index: Manifest): Promise<Map<string, Row>> {
  const rows = new Map<string, Row>();
  for (const part of index.files) {
    const { kind, name } = path(part);
    const folder = await dir.getDirectoryHandle(kind);
    const file = await (await folder.getFileHandle(name)).getFile();
    verify(file.size === part.bytes);
    const bytes = new Uint8Array(await file.arrayBuffer());
    verify(await digest(bytes) === part.sha256);
    const entries = decode(bytes, binary(kind));
    verify(entries.length === part.count);
    for (const entry of entries) {
      const row = encode(entry);
      verify(row.group === part.group && !rows.has(row.key));
      row.order = rows.size + 1;
      rows.set(row.key, row);
    }
  }
  return rows;
}

export async function checkLibrary(dir: Directory): Promise<void> {
  const index = await manifest(dir);
  verify(index);
  await load(dir, index);
}

async function write(handle: FileSystemFileHandle, bytes: Bytes) {
  const stream = await handle.createWritable();
  try {
    await stream.write(bytes);
    await stream.close();
  } catch (error) {
    await stream.abort?.().catch(() => {});
    throw error;
  }
}

function grouped(rows: Row[]) {
  const groups = new Map<string, Row[]>();
  for (const row of rows.sort(byOrder)) {
    const bucket = groups.get(row.group) ?? [];
    bucket.push(row);
    groups.set(row.group, bucket);
  }
  return groups;
}

// Persist only the hashes of superseded parts until the next publication:
// a crash between manifest close and unlink must not lose a removal.
async function clean(dir: Directory, retired: Manifest["retired"]) {
  for (const { kind, sha256 } of retired) {
    const name = fileName(kind, sha256);
    try {
      const folder = await dir.getDirectoryHandle(kind);
      const file = await (await folder.getFileHandle(name)).getFile();
      if (await digest(new Uint8Array(await file.arrayBuffer())) === sha256) await folder.removeEntry(name);
    } catch (error) {
      if (!missing(error)) throw error;
    }
  }
}

// Immutable content-addressed parts keep the old manifest usable until
// the new manifest's atomic close. Interrupted uploads are safe to repeat.
async function publish(dir: Directory, old: Manifest | undefined, groups: Map<string, Row[]>, incremental = false) {
  if (old && !incremental) await clean(dir, old.retired);
  const files = new Map<string, Part>();
  if (incremental) for (const part of old?.files ?? []) files.set(part.group, part);
  for (const [group, rows] of groups) {
    if (!rows.length) {
      files.delete(group);
      continue;
    }
    const bytes = join(rows.map((row) => row.body));
    const part = { group, count: rows.length, bytes: bytes.length, sha256: await digest(bytes) };
    const { kind, name } = path(part);
    const folder = await dir.getDirectoryHandle(kind, { create: true });
    const handle = await folder.getFileHandle(name, { create: true });
    const existing = await handle.getFile();
    if (!existing.size) await write(handle, bytes);
    else verify(existing.size === bytes.length && await digest(new Uint8Array(await existing.arrayBuffer())) === part.sha256);
    files.set(group, part);
  }
  const parts = [...files.values()];
  if (old && JSON.stringify(old.files) === JSON.stringify(parts)) return old.checksum;
  const current = new Set(parts.map((part) => part.sha256));
  const retired = (old?.files ?? []).filter((part) => !current.has(part.sha256))
    .map((part) => ({ kind: path(part).kind, sha256: part.sha256 }));
  const checksum = await manifestDigest(parts, retired);
  const next: Manifest = { format: "hockey-pic-learning", version: 1, files: parts, retired, checksum };
  const handle = await dir.getFileHandle(manifestName, { create: true });
  await write(handle, encoder.encode(JSON.stringify(next, null, 2)));
  await clean(dir, retired);
  return checksum;
}

export async function backupLibrary(dir: Directory): Promise<void> {
  const old = await manifest(dir, true);
  await publish(dir, old, grouped(await (await database()).getAll("records")));
}

async function commit(state: State, rows?: Map<string, Row>, checksum?: string) {
  const tx = (await database()).transaction(["records", "state"], "readwrite");
  const store = tx.objectStore("state");
  const current = (await store.get("current")) ?? initial();
  if (current.revision !== state.revision) throw new Error("Library changed during sync; retry");
  if (rows) {
    const records = tx.objectStore("records");
    await records.clear();
    state.bytes = 0;
    for (const row of rows.values()) {
      state.bytes += row.body.length;
      state.revision = Math.max(state.revision, row.order);
    }
    await Promise.all([...rows.values()].map((row) => records.put(row)));
  }
  state.synced = state.revision;
  state.checksum = checksum;
  state.dirty = [];
  state.removed = [];
  // Restore is an explicit replacement, not a merge. Keep that intent
  // queued until the *active* directory has accepted the restored snapshot.
  state.replacing = checksum === undefined;
  if (state.replacing) state.revision++;
  await store.put(state, "current");
  await tx.done;
}

export async function restoreLibrary(dir: Directory): Promise<void> {
  const state = (await (await database()).get("state", "current")) ?? initial();
  const index = await manifest(dir);
  verify(index);
  await commit(state, await load(dir, index));
}

export async function syncLibrary(dir: Directory): Promise<void> {
  const db = await database();
  const state = (await db.get("state", "current")) ?? initial();
  const index = await manifest(dir, true);
  if (index && index.checksum === state.checksum && !state.replacing) {
    if (state.synced === state.revision) return;
    const groups = new Map<string, Row[]>();
    for (const group of state.dirty) {
      groups.set(group, (await db.getAllFromIndex("records", "group", group)).sort(byOrder));
    }
    await commit(state, undefined, await publish(dir, index, groups, true));
    return;
  }

  // New directory, changed manifest, or crash after manifest publication.
  // A pending local update wins conflicts; tombstones also cover disk-only rows.
  const remote = index && !state.replacing ? await load(dir, index) : new Map<string, Row>();
  for (const [key, row] of remote) {
    if (invalidated(key, row.group, state.removed)) remote.delete(key);
  }
  let order = index?.files.reduce((sum, part) => sum + part.count, 0) ?? 0;
  const local = (await db.getAll("records")).sort(byOrder);
  for (const row of local) {
    const other = remote.get(row.key);
    if (!other || row.revision > state.synced) {
      row.order = other?.order ?? ++order;
      remote.set(row.key, row);
    }
  }
  const checksum = await publish(dir, index, grouped([...remote.values()]));
  await commit(state, index && !state.replacing ? remote : undefined, checksum);
}
