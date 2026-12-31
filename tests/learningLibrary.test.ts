import { beforeEach, describe, expect, it, vi } from "vitest";
import type { LibraryEntry } from "../src/learning/library";

// Keep the simulated stores alive across module reloads like browser IDB.
const stores = vi.hoisted(() => ({
  records: new Map<string, { key: string; group: string; training: number }>(),
  state: new Map<string, unknown>(),
}));

vi.mock("idb", () => {
  const records = {
    get: (key: string) => structuredClone(stores.records.get(key)),
    put: (row: { key: string; group: string; training: number }) => stores.records.set(row.key, structuredClone(row)),
    clear: () => stores.records.clear(),
    delete: (key: string) => stores.records.delete(key),
    index: () => ({
      openKeyCursor() {
        const rows = stores.records.values();
        function next(): unknown {
          const row = rows.next().value;
          return row && { key: row.group, primaryKey: row.key, continue: next };
        }
        return next();
      },
    }),
  };
  const state = {
    get: (key: string) => structuredClone(stores.state.get(key)),
    put: (value: unknown, key: string) => stores.state.set(key, structuredClone(value)),
  };
  return {
    openDB: async () => ({
      transaction: () => ({ objectStore: (name: string) => name === "records" ? records : state }),
      get: (_store: string, key: string) => state.get(key),
      getAll: () => structuredClone([...stores.records.values()]),
      getAllFromIndex: (_store: string, index: "group" | "training", key: unknown) =>
        structuredClone([...stores.records.values()].filter((row) => row[index] === key)),
    }),
  };
});

class Folder {
  files = new Map<string, File>();
  writes: string[] = [];
  fail = "";
  directory(prefix = ""): FileSystemDirectoryHandle {
    return {
      getDirectoryHandle: async (name: string) => this.directory(`${prefix}${name}/`),
      removeEntry: async (name: string) => {
        if (this.fail === "remove") throw new Error("Could not remove");
        this.files.delete(prefix + name);
      },
      getFileHandle: async (name: string, options?: FileSystemGetFileOptions) => {
        const key = prefix + name;
        if (!this.files.has(key)) {
          if (!options?.create) throw new DOMException("Missing file", "NotFoundError");
          this.files.set(key, new File([], name));
        }
        return {
          getFile: async () => this.files.get(key),
          createWritable: async () => {
            let content: File;
            return {
              write: async (bytes: Uint8Array<ArrayBuffer>) => { content = new File([bytes], name); },
              close: async () => {
                if (this.fail && key.startsWith(this.fail)) throw new Error("Unavailable storage");
                this.files.set(key, content);
                this.writes.push(key);
              },
              abort: async () => {},
            };
          },
        };
      },
    } as unknown as FileSystemDirectoryHandle;
  }
  paths(kind: string) {
    return [...this.files.keys()].filter((key) => key.startsWith(`${kind}/`));
  }
}

const frames: LibraryEntry[] = ["frame1", "frame2"].map((id) => ({
  kind: "games", id, gameId: "../game", data: { photoId: id },
}));

const decision = (id: string): LibraryEntry => ({ kind: "decisions", id, gameId: "../game", data: { action: "pick" } });

describe("portable learning library", () => {
  let lib: typeof import("../src/learning/library");
  let disk: Folder;
  beforeEach(async () => {
    stores.records.clear();
    stores.state.clear();
    vi.resetModules();
    lib = await import("../src/learning/library");
    disk = new Folder();
  });

  it("keeps cosine error below 1e-5 for two normalized 768-D vectors in under 3.4 KB", async () => {
    const vector = (phase: number) => {
      const values = Float32Array.from({ length: 768 }, (_, i) => Math.sin(i + phase));
      values[1] = -1e-6;
      const norm = Math.hypot(...values);
      return values.map((n) => n / norm);
    };
    const fullFrameEmbedding = vector(0), playerEmbedding = vector(0.2);
    const data = { fullFrameEmbedding, playerEmbedding };
    await lib.putEntries([{ kind: "features", id: "image", gameId: "g", data }]);
    await lib.syncLibrary(disk.directory());
    expect(disk.files.get(disk.paths("features")[0])!.size).toBeLessThan(3400);
    await lib.restoreLibrary(disk.directory());
    const restored = (await lib.readEntries())[0].data as typeof data;
    for (const key of ["fullFrameEmbedding", "playerEmbedding"] as const) {
      const actual = restored[key];
      const cosine = data[key].reduce((sum, x, i) => sum + x * actual[i], 0) /
        (Math.hypot(...data[key]) * Math.hypot(...actual));
      expect(cosine).toBeGreaterThan(1 - 1e-5);
      expect(Math.abs(actual[1] - data[key][1])).toBeLessThan(3e-8);
    }
  });

  it("restores compact nested arrays, literal markers and offset views without numeric conversion", async () => {
    const embedding = new Float32Array(768).fill(0.125);
    embedding.set([-0, NaN, Infinity, -Infinity]);
    const thumb = new Uint8Array([0, 1, 2, 255, 7]).subarray(1, 4);
    const features = { embedding, nested: [{ thumb, marker: "\0f8" }] };
    const entries: LibraryEntry[] = [
      { kind: "historical", id: "a", gameId: "g", data: { thumb } },
      { kind: "features", id: "a", gameId: "g", data: features },
      { kind: "snapshots", id: "training:first", data: [features] },
      { kind: "snapshots", id: "training:second", data: [features] },
    ];
    await lib.putEntries(entries);
    await lib.backupLibrary(disk.directory());
    expect((await lib.libraryStatus()).pending).toBe(entries.length);
    expect(disk.paths("snapshots")).toHaveLength(2);
    expect(disk.files.get(disk.paths("features")[0])!.size).toBeLessThan(embedding.byteLength + 256);
    await lib.removeGame("g");
    await lib.restoreLibrary(disk.directory());
    expect(await lib.readEntries()).toStrictEqual(entries);
    expect(await lib.readEntries(true)).toStrictEqual(entries.slice(0, 2));
  });

  it("replays pending edits after failed manifest publication, preserving append order and untouched parts", async () => {
    await lib.putEntries([...frames, decision("z")]);
    await lib.syncLibrary(disk.directory());
    expect(disk.paths("games")).toHaveLength(1);
    const before = disk.files.get("manifest.json");
    disk.writes = [];
    disk.fail = "manifest";
    await lib.putEntries([decision("a")]);
    await expect(lib.syncLibrary(disk.directory())).rejects.toThrow("Unavailable");
    expect(disk.files.get("manifest.json")).toBe(before);
    await lib.checkLibrary(disk.directory());
    vi.resetModules();
    lib = await import("../src/learning/library");
    expect((await lib.libraryStatus()).pending).toBe(1);
    disk.fail = "";
    await lib.syncLibrary(disk.directory());
    expect(disk.writes).toEqual([expect.stringMatching(/^decisions\/.*\.jsonl$/), "manifest.json"]);
    expect(disk.paths("decisions")).toHaveLength(1);
    expect((await lib.libraryStatus()).pending).toBe(0);
    await lib.syncLibrary(disk.directory());
    expect(disk.writes).toHaveLength(2);
    stores.records.clear();
    stores.state.clear();
    await lib.syncLibrary(disk.directory());
    expect(await lib.readEntries()).toStrictEqual([...frames, decision("z"), decision("a")]);
  });

  it("merges offline edits, removes every frame and invalidates derived artifacts without deleting unrelated files", async () => {
    const remaining: LibraryEntry = { kind: "games", id: "other", gameId: "retained", data: 42 };
    const old: LibraryEntry[] = [
      ...frames, remaining, decision("event"),
      { kind: "models", id: "model", data: {} },
      { kind: "evaluations", id: "report", data: {} },
      { kind: "snapshots", id: "training:run", data: {} },
    ];
    disk.files.set("games/note.txt", new File(["untouched"], "note.txt"));
    await lib.putEntries(old);
    await lib.syncLibrary(disk.directory());
    stores.records.clear();
    stores.state.clear();
    await lib.putEntries([...frames, { ...remaining, data: 43 }]);
    await lib.removeGame("../game");
    expect(await lib.readEntries()).toEqual([{ ...remaining, data: 43 }]);
    await lib.syncLibrary(disk.directory());
    await lib.restoreLibrary(disk.directory());
    expect(await lib.readEntries()).toEqual([{ ...remaining, data: 43 }]);
    expect(await disk.files.get("games/note.txt")?.text()).toBe("untouched");
    expect(disk.paths("models")).toHaveLength(0);
    expect(disk.paths("decisions")).toHaveLength(0);
  });

  it("validates before replacing local data, and syncs an explicit empty restore without resurrecting removed data", async () => {
    const empty = new Folder();
    await lib.syncLibrary(empty.directory());
    await lib.putEntries(frames);
    await lib.syncLibrary(disk.directory());
    const file = disk.paths("games")[0];
    const original = disk.files.get(file)!;
    const raw = new Uint8Array(await original.arrayBuffer());
    raw[10] ^= 1;
    disk.files.set(file, new File([raw], file));
    await expect(lib.checkLibrary(disk.directory())).rejects.toThrow();
    await expect(lib.restoreLibrary(disk.directory())).rejects.toThrow();
    expect(await lib.readEntries()).toEqual(frames);
    disk.files.set(file, original);
    await lib.restoreLibrary(empty.directory());
    await lib.syncLibrary(disk.directory());
    expect(await lib.libraryStatus()).toEqual({ bytes: 0, pending: 0 });
    expect(disk.paths("games")).toHaveLength(0);
    await lib.checkLibrary(disk.directory());
  });

  it("finishes interrupted cleanup even after the new manifest was committed", async () => {
    await lib.putEntries(frames);
    await lib.syncLibrary(disk.directory());
    await lib.removeGame("../game");
    disk.fail = "remove";
    await expect(lib.syncLibrary(disk.directory())).rejects.toThrow("Could not remove");
    expect((await lib.libraryStatus()).pending).toBeGreaterThan(0);
    await lib.checkLibrary(disk.directory());
    disk.fail = "";
    await lib.syncLibrary(disk.directory());
    expect(await lib.readEntries()).toEqual([]);
    expect(disk.paths("games")).toHaveLength(0);
    expect((await lib.libraryStatus()).pending).toBe(0);
  });
});
