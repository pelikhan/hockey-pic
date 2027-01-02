import { describe, expect, it, vi } from "vitest";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import { applyEdits, decisionEdit, EMPTY_OPERATOR_HISTORY, recordEdits, undoEdits } from "../src/lib/operatorEdits";
import { injectOrientedExifApp1 } from "../src/lib/enhancePicks";
import { inspectPhotoContainer } from "../src/lib/canonContainer";
import { scanDirectoryHandle } from "../src/lib/sdScanner";
import {
  appendJsonl,
  importPhotos,
  loadOriginalTimes,
  openWorkspace,
  readJsonl,
  type ImportedFile,
  type ImportProgress,
  type PhotoWorkspace,
} from "../src/lib/workspace";
import { photoChangeRows, replayAnnotations, WorkspaceLog, type AnnotationRow } from "../src/lib/workspaceLog";
import { formatSpace, photoUsage, readDriveSpace } from "../src/lib/workspaceStorage";
import type { ExportEdits } from "../src/types";
import { resultTag, writeResultPreview } from "../src/lib/resultTags";

class MemoryFile {
  readonly kind = "file";
  failWrites = false;
  constructor(readonly name: string, public data = new Blob(), public lastModified = Date.now()) {}
  async getFile() {
    return new File([this.data], this.name, { lastModified: this.lastModified });
  }
  async createWritable(options?: { keepExistingData?: boolean }) {
    if (this.failWrites) throw new Error("Disk is full");
    let next = options?.keepExistingData ? this.data : new Blob();
    return {
      write: async (chunk: Blob | string | { position: number; data: string }) => {
        next = typeof chunk === "object" && "position" in chunk
          ? new Blob([next.slice(0, chunk.position), chunk.data])
          : new Blob([next, chunk as Blob]);
      },
      close: async () => {
        this.data = next;
        this.lastModified = Date.now();
      },
      abort: async () => {},
    };
  }
}

class MemoryDir {
  readonly kind = "directory";
  readonly children = new Map<string, MemoryDir | MemoryFile>();
  constructor(readonly name: string) {}
  private child<T>(name: string, type: new (name: string) => T, create?: boolean): T {
    if (!this.children.has(name) && create) this.children.set(name, new type(name) as never);
    const found = this.children.get(name);
    if (!found) throw new DOMException(name, "NotFoundError");
    return found as T;
  }
  async getDirectoryHandle(name: string, options?: { create?: boolean }) {
    return this.child(name, MemoryDir, options?.create);
  }
  async getFileHandle(name: string, options?: { create?: boolean }) {
    return this.child(name, MemoryFile, options?.create);
  }
  async removeEntry(name: string) { this.children.delete(name); }
  async *keys() { yield* this.children.keys(); }
  async *entries() { yield* this.children.entries(); }
  async resolve(target: unknown): Promise<string[] | null> {
    if (target === this) return [];
    for (const child of this.children.values()) {
      const path = child instanceof MemoryDir ? await child.resolve(target) : null;
      if (path) return [child.name, ...path];
    }
    return null;
  }
  /** Adds a file at a path. */
  add(path: string, content: string, time: number) {
    const parts = path.split("/");
    const name = parts.pop()!;
    let dir = this as MemoryDir;
    for (const part of parts) dir = dir.child(part, MemoryDir, true);
    // Game detection ignores files that are too small to be photos.
    dir.children.set(name, new MemoryFile(name, new Blob([content.padEnd(9000, ".")]), time));
  }
  paths(prefix = ""): string[] {
    return [...this.children.values()].flatMap((child) =>
      child instanceof MemoryDir ? child.paths(`${prefix}${child.name}/`) : [prefix + child.name],
    ).sort();
  }
  get handle() { return this as unknown as FileSystemDirectoryHandle; }
}

const GAME_1 = Date.UTC(2026, 0, 10, 18);
const GAME_2 = Date.UTC(2026, 0, 11, 20);

const open = async () => {
  const root = new MemoryDir("Season");
  return { root, workspace: await openWorkspace(root.handle) };
};
const importAll = async (
  workspace: PhotoWorkspace,
  source: MemoryDir,
  signal = new AbortController().signal,
  onProgress?: (progress: ImportProgress) => void,
) => importPhotos({ workspace, source: source.handle, assets: await scanDirectoryHandle(source.handle), signal, onProgress });
const manifest = (workspace: PhotoWorkspace) => readJsonl<ImportedFile>(workspace.data, "photos.jsonl");

const photoAt = (relativePath: string) =>
  buildInitialPhotoRecord({
    id: relativePath.replace(/\.\w+$/, "").toUpperCase(),
    relativePath, fileName: relativePath.split("/").pop()!, fileSize: 9000, lastModified: GAME_1,
  } as Parameters<typeof buildInitialPhotoRecord>[0], "session");

describe("photo workspace", () => {
  it("opens the same workspace again and refuses other folders", async () => {
    const { root, workspace } = await open();
    expect((await openWorkspace(root.handle)).id).toBe(workspace.id);
    expect([...root.children.keys()].sort()).toEqual(["data", "exports", "games", "rinkrank-workspace.json"]);

    const other = new MemoryDir("Holiday");
    other.add("beach.jpg", "x", GAME_1);
    await expect(openWorkspace(other.handle)).rejects.toThrow("is not empty");

    const drive = new MemoryDir("USB");
    for (const name of ["System Volume Information", "$RECYCLE.BIN", ".Trashes"]) {
      await drive.getDirectoryHandle(name, { create: true });
    }
    await expect(openWorkspace(drive as never)).resolves.toMatchObject({ name: "USB" });
    expect(other.paths()).toEqual(["beach.jpg"]);
  });

  it("sorts photos by game, keeps RAW pairs together and restores original times", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    card.add("DCIM/100CANON/IMG_0001.JPG", "one", GAME_1);
    card.add("DCIM/100CANON/IMG_0001.CR3", "one raw", GAME_1);
    card.add("DCIM/100CANON/IMG_0002.JPG", "two", GAME_2);
    const before = card.paths();

    const summary = await importAll(workspace, card);
    expect(summary).toMatchObject({ photos: 2, files: 3, failedFiles: [], stopped: false });
    expect((root.children.get("games") as MemoryDir).paths()).toEqual([
      "2026-01-10_18-00-00/100CANON/IMG_0001.CR3",
      "2026-01-10_18-00-00/100CANON/IMG_0001.JPG",
      "2026-01-11_20-00-00/100CANON/IMG_0002.JPG",
    ]);
    expect(card.paths()).toEqual(before);
    const rows = await manifest(workspace);
    expect(new Set(rows.map((row) => row.photo)).size).toBe(2);
    expect(rows[0]).toMatchObject({ original: "EOS/DCIM/100CANON/IMG_0001.JPG", bytes: 9000 });
    expect((await loadOriginalTimes(workspace))("2026-01-11_20-00-00/100CANON/IMG_0002.JPG")).toBe(GAME_2);
  });

  it("imports only new photos, adds them to their game and never replaces a file", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    card.add("100CANON/IMG_0001.JPG", "one", GAME_1);
    await importAll(workspace, card);

    card.add("100CANON/IMG_0002.JPG", "earlier", GAME_1 - 60_000);
    const second = new MemoryDir("Second camera");
    // Both cameras used the same name, size and timestamp for different photos.
    second.add("100CANON/IMG_0001.JPG", "other camera", GAME_1);
    expect(await importAll(workspace, card)).toMatchObject({ photos: 1, alreadyImported: 1 });
    expect(await importAll(workspace, second)).toMatchObject({ photos: 1, alreadyImported: 0 });
    expect(await importAll(workspace, second)).toMatchObject({ photos: 0, alreadyImported: 1 });
    second.add("100CANON/IMG_0001.CR3", "other raw", GAME_1 + 5000);
    expect(await importAll(workspace, second)).toMatchObject({ files: 1 });

    const games = root.children.get("games") as MemoryDir;
    expect(games.paths()).toEqual([
      "2026-01-10_18-00-00/100CANON-2/IMG_0001.CR3",
      "2026-01-10_18-00-00/100CANON-2/IMG_0001.JPG",
      "2026-01-10_18-00-00/100CANON/IMG_0001.JPG",
      "2026-01-10_18-00-00/100CANON/IMG_0002.JPG",
    ]);
  });

  it("counts the JPEG when its RAW companion cannot be copied", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    card.add("IMG_0001.JPG", "jpeg", GAME_1);
    card.add("IMG_0001.CR3", "raw", GAME_1);
    const game = await (await root.getDirectoryHandle("games"))
      .getDirectoryHandle("2026-01-10_18-00-00", { create: true });
    (await game.getFileHandle("IMG_0001.CR3", { create: true })).failWrites = true;
    expect(await importAll(workspace, card)).toMatchObject({
      photos: 1, files: 1, games: [game.name], failedFiles: ["IMG_0001.CR3"],
    });
    expect(await manifest(workspace)).toHaveLength(1);
    expect(await importAll(workspace, card)).toMatchObject({ files: 1, failedFiles: [] });
    expect(new Set((await manifest(workspace)).map((row) => row.photo)).size).toBe(1);
  });

  it("skips returning JPEG and RAW files using only bounded samples after reopening", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    card.add("IMG_0001.JPG", "jpeg".repeat(30_000), GAME_1);
    card.add("IMG_0001.CR3", "raw".repeat(60_000), GAME_1);
    await importAll(workspace, card);
    const rows = await manifest(workspace);
    const reopened = await openWorkspace(root.handle);

    const digest = vi.spyOn(crypto.subtle, "digest");
    const readWholePhoto = vi.spyOn(File.prototype, "arrayBuffer");
    const write = vi.spyOn(MemoryFile.prototype, "createWritable");
    try {
      expect(await importAll(reopened, card)).toMatchObject({ files: 0, alreadyImported: 1, failedFiles: [] });
      expect(readWholePhoto).not.toHaveBeenCalled();
      expect(digest.mock.calls.map(([, data]) => data.byteLength)).toEqual(Array(4).fill(12_288));
      expect(write).not.toHaveBeenCalled();
      expect(await manifest(reopened)).toEqual(rows);
    } finally {
      digest.mockRestore();
      readWholePhoto.mockRestore();
      write.mockRestore();
    }
  });

  it("keeps different files even when the source path, size and time match", async () => {
    const { workspace } = await open();
    const card = new MemoryDir("EOS");
    const padding = ".".repeat(100_000);
    card.add("IMG_0001.JPG", `${padding}first!${padding}`, GAME_1);
    await importAll(workspace, card);

    card.add("IMG_0001.JPG", `${padding}second${padding}`, GAME_1);
    expect(await importAll(workspace, card)).toMatchObject({ files: 1, alreadyImported: 0 });
    expect(await importAll(workspace, card)).toMatchObject({ files: 0, alreadyImported: 1 });
    expect((await manifest(workspace)).map((row) => row.file)).toEqual([
      "2026-01-10_18-00-00/IMG_0001.JPG",
      "2026-01-10_18-00-00/photos-2/IMG_0001.JPG",
    ]);
  });

  it("does not skip an import when the saved copy's sample has changed", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    const contents = "jpeg".repeat(30_000);
    card.add("IMG_0001.JPG", contents, GAME_1);
    await importAll(workspace, card);
    const [row] = await manifest(workspace);
    const game = await (await root.getDirectoryHandle("games")).getDirectoryHandle(row.game);
    const changed = `X${contents.slice(1)}`;
    game.add("IMG_0001.JPG", changed, GAME_1);

    expect(await importAll(workspace, card)).toMatchObject({ files: 1, alreadyImported: 0 });
    expect(await (await (await game.getFileHandle("IMG_0001.JPG")).getFile()).text()).toBe(changed);
    const collision = await game.getDirectoryHandle("photos-2");
    expect(await (await (await collision.getFileHandle("IMG_0001.JPG")).getFile()).text()).toBe(contents);
  });

  it("resumes a large card over several rounds, including across manifest batches and reopening", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    for (let index = 0; index < 70; index++) {
      const stem = `100CANON/IMG_${String(index).padStart(4, "0")}`;
      card.add(`${stem}.JPG`, `jpeg ${index}`, GAME_1 + index * 1000);
      if (index % 5 === 0) card.add(`${stem}.CR3`, `raw ${index}`, GAME_1 + index * 1000);
    }
    const round = async (target: PhotoWorkspace, stopAt: number) => {
      const controller = new AbortController();
      return importAll(target, card, controller.signal, ({ completed }) => {
        if (completed === stopAt) controller.abort();
      });
    };
    expect(await round(workspace, 28)).toMatchObject({ stopped: true, photos: 29, files: 35 });
    const first = await manifest(workspace);
    expect(first).toHaveLength(35);
    const reopened = await openWorkspace(root.handle);
    expect(await round(reopened, 50)).toMatchObject({ stopped: true, photos: 22, alreadyImported: 29 });
    expect(await importAll(reopened, card)).toMatchObject({ stopped: false, photos: 19, alreadyImported: 51 });
    const rows = await manifest(reopened);
    expect(rows.slice(0, first.length)).toEqual(first);
    expect(rows).toHaveLength(84);
    expect(new Set(rows.map((row) => row.photo)).size).toBe(70);
    expect((root.children.get("games") as MemoryDir).paths()).toEqual(rows.map((row) => row.file).sort());
    expect(await importAll(reopened, card)).toMatchObject({ files: 0, alreadyImported: 70 });
    expect(await manifest(reopened)).toEqual(rows);
  });

  it("recreates a missing original without duplicating its manifest record", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    card.add("IMG_0001.JPG", "jpeg".repeat(30_000), GAME_1);
    card.add("IMG_0001.CR3", "raw".repeat(60_000), GAME_1);
    await importAll(workspace, card);
    const rows = await manifest(workspace);
    const game = await (await root.getDirectoryHandle("games")).getDirectoryHandle(rows[0].game);
    await game.removeEntry("IMG_0001.JPG");

    expect(await importAll(workspace, card)).toMatchObject({ photos: 1, files: 1, alreadyImported: 0 });
    expect(game.paths()).toEqual(["IMG_0001.CR3", "IMG_0001.JPG"]);
    expect(await manifest(workspace)).toEqual(rows);
  });

  it("reserves missing photo paths for the original contents", async () => {
    const { root, workspace } = await open();
    const first = new MemoryDir("First camera");
    const second = new MemoryDir("Second camera");
    first.add("IMG_0001.JPG", "first", GAME_1);
    second.add("IMG_0001.JPG", "second", GAME_1);
    await importAll(workspace, first);
    const [original] = await manifest(workspace);
    const game = await (await root.getDirectoryHandle("games")).getDirectoryHandle(original.game);
    await game.removeEntry("IMG_0001.JPG");

    await importAll(workspace, second);
    expect(await importAll(workspace, first)).toMatchObject({ files: 1 });
    expect(game.paths()).toEqual(["IMG_0001.JPG", "photos-2/IMG_0001.JPG"]);
    expect(await (await (await game.getFileHandle("IMG_0001.JPG")).getFile()).text()).toMatch(/^first/);
    expect((await manifest(workspace)).map((row) => row.file)).toEqual([
      original.file, `${original.game}/photos-2/IMG_0001.JPG`,
    ]);
  });

  it("stops reading metadata when a large import is canceled during scanning", async () => {
    const controller = new AbortController();
    const card = new MemoryDir("EOS");
    const opened: string[] = [];
    for (let index = 0; index < 40; index++) {
      const name = `IMG_${index}.JPG`;
      card.add(name, name, GAME_1);
      const handle = await card.getFileHandle(name);
      const getFile = handle.getFile.bind(handle);
      handle.getFile = () => {
        opened.push(name);
        controller.abort();
        return getFile();
      };
    }
    await expect(scanDirectoryHandle(card.handle, undefined, { signal: controller.signal }))
      .rejects.toMatchObject({ name: "AbortError" });
    expect(opened).toEqual(["IMG_0.JPG"]);
  });

  it("says to import again when copies cannot be recorded, and then records them", async () => {
    const { root, workspace } = await open();
    const card = new MemoryDir("EOS");
    card.add("DCIM/100CANON/IMG_0001.JPG", "one", GAME_1);
    const list = new MemoryFile("photos.jsonl");
    list.failWrites = true;
    (root.children.get("data") as MemoryDir).children.set(list.name, list);
    await expect(importAll(workspace, card)).rejects.toThrow(/import them again\. \(Disk is full\)/);

    list.failWrites = false;
    await importAll(workspace, card);
    expect((root.children.get("games") as MemoryDir).paths()).toHaveLength(1);
    expect(await manifest(workspace)).toMatchObject([{ originalTime: new Date(GAME_1).toISOString() }]);
  });

  it("refuses to import from the workspace itself and stops when asked", async () => {
    const { root, workspace } = await open();
    await expect(importAll(workspace, root.children.get("games") as MemoryDir)).rejects.toThrow("outside the workspace");
    const card = new MemoryDir("EOS");
    card.add("IMG_0001.JPG", "one", GAME_1);
    expect(await importAll(workspace, card, AbortSignal.abort())).toMatchObject({ photos: 0, stopped: true });
    expect(await manifest(workspace)).toEqual([]);
  });
});

describe("workspace storage", () => {
  it("counts both files in a pair and only one copy of a RAW-only photo", async () => {
    const folder = new MemoryDir("games");
    folder.add("A/one.JPG", "one", GAME_1);
    folder.add("A/one.CR3", "raw", GAME_1);
    folder.add("B/two.CR2", "two", GAME_2);
    expect(photoUsage(await scanDirectoryHandle(folder.handle))).toEqual({
      photos: 2, files: 3, bytes: 27_000, incomplete: false,
    });
  });

  it("does not show stale or invalid drive readings, or round low space up to 10 GB", async () => {
    const { root, workspace } = await open();
    expect(await readDriveSpace(workspace)).toBeNull();
    const data = await root.getDirectoryHandle("data");
    const file = await data.getFileHandle("drive-space.json", { create: true });
    const sample = { workspaceId: workspace.id, freeBytes: 9_999_999_999, checkedAt: Date.now() };
    file.data = new Blob([JSON.stringify(sample)]);
    expect(await readDriveSpace(workspace)).toBe(sample.freeBytes);
    expect(formatSpace(sample.freeBytes)).toBe("9.99 GB");
    file.data = new Blob([JSON.stringify({ ...sample, checkedAt: Date.now() - 60_000 })]);
    expect(await readDriveSpace(workspace)).toBeNull();
    for (const change of [{ workspaceId: "another" }, { freeBytes: -1 }, { freeBytes: "0" }]) {
      file.data = new Blob([JSON.stringify({ ...sample, ...change })]);
      await expect(readDriveSpace(workspace)).rejects.toThrow("Invalid drive space reading");
    }
  });
});

describe("annotation log", () => {
  const photo = photoAt("game/100CANON/IMG_0001.JPG");
  const step = recordEdits(EMPTY_OPERATOR_HISTORY, () => photo, "Favorited", [decisionEdit(photo, "pick")])!;
  const edited = applyEdits([photo], step.edits, (p) => p.matchedPlayers);
  const favorite = photoChangeRows({
    type: "edit", action: "apply", label: "Favorited", before: [photo], after: edited, intents: step.entry.changes,
  });
  const rows = (workspace: PhotoWorkspace) => readJsonl<AnnotationRow>(workspace.data, "annotations.jsonl");

  it("saves one jersey default per folder and replays explicit clears and older logs", () => {
    const before = [photo, photoAt("game/IMG_0002.JPG"), photoAt("next/IMG_0003.JPG")];
    const after = before.map((item) => ({ ...item, teamJersey: "white" as const }));
    const set = photoChangeRows({ type: "jersey", before, after });
    expect(set.filter((row) => !row.photo).map((row) => row.game)).toEqual(["game", "next"]);
    expect(new Set(set.map((row) => row.transaction)).size).toBe(1);
    expect(replayAnnotations(set.filter((row) => row.photo)).jerseys.get("game")).toBe("white");
    const clear = photoChangeRows({ type: "jersey", before: after, after: [photo, before[1]] });
    const saved = replayAnnotations([...set, ...clear]);
    expect(saved.jerseys.get("game")).toBeNull();
    expect(saved.jerseys.get("next")).toBe("white");
    expect(saved.excludedGames.size).toBe(0);
  });

  it("records changed fields only, and replays an undo", () => {
    expect(favorite).toHaveLength(1);
    expect(favorite[0]).toMatchObject({
      game: "game", photo: "game/100CANON/IMG_0001", action: "apply",
      before: { operatorDecision: "auto", starRating: 0 }, after: { operatorDecision: "pick", starRating: 4 },
    });
    const undone = applyEdits(edited, undoEdits(step.history)!.edits, (p) => p.matchedPlayers);
    const undo = photoChangeRows({ type: "edit", action: "undo", before: edited, after: undone });
    const key = "GAME/100CANON/IMG_0001";
    expect(replayAnnotations(favorite).photos.get(key)).toMatchObject({ operatorDecision: "pick" });
    expect(replayAnnotations([...favorite, ...undo]).photos.get(key)).toMatchObject({
      operatorDecision: "auto", starRating: 0,
    });
  });

  it("restores review history, notes, flags and burst choices from the log alone", () => {
    const reviewed = { ...edited[0], reviewNote: "Check focus", reviewReconsider: true, burstChoice: "distinct" } as const;
    const changes = photoChangeRows({ type: "edit", before: [photo], after: [reviewed] });
    const key = "GAME/100CANON/IMG_0001";
    expect(replayAnnotations(changes).photos.get(key)).toMatchObject({
      humanReview: reviewed.humanReview, reviewNote: "Check focus", reviewReconsider: true, burstChoice: "distinct",
    });
    const undo = photoChangeRows({ type: "edit", action: "undo", before: [reviewed], after: [photo] });
    expect(replayAnnotations([...changes, ...undo]).photos.get(key)).toMatchObject({
      humanReview: undefined, reviewNote: undefined, reviewReconsider: undefined, burstChoice: undefined,
    });
  });

  it("keeps both tabs' disconnected decisions and does not replay them twice", async () => {
    const { workspace } = await open();
    const first = new WorkspaceLog(workspace.id);
    const second = new WorkspaceLog(workspace.id);
    const other = { ...favorite[0], id: crypto.randomUUID(), photo: "game/100CANON/IMG_0002" };
    first.append(favorite);
    second.append([other]);
    await Promise.all([first.flush(), second.flush()]);
    const reopened = new WorkspaceLog(workspace.id);
    await reopened.connect(workspace);
    expect((await rows(workspace)).map((row) => row.id).sort()).toEqual([favorite[0].id, other.id].sort());
    await Promise.all([first.connect(workspace), second.connect(workspace)]);
    expect(await rows(workspace)).toHaveLength(2);
  });

  it("keeps rows while the folder cannot be written, then writes each row once", async () => {
    const { workspace } = await open();
    const file = await workspace.data.getFileHandle("annotations.jsonl", { create: true }) as unknown as MemoryFile;
    file.failWrites = true;
    const log = new WorkspaceLog(workspace.id);
    log.append(favorite);
    await log.connect(workspace);
    expect(log.status).toMatchObject({ pending: 1, error: "Disk is full" });
    expect((await log.read()).photos.size).toBe(1);

    file.failWrites = false;
    await log.flush();
    await log.flush();
    expect(log.status).toMatchObject({ pending: 0, error: null });
    expect(await rows(workspace)).toHaveLength(1);
  });

  it("writes rows that waited for a page reload, and keeps rows after a damaged line", async () => {
    const { workspace } = await open();
    const file = await workspace.data.getFileHandle("annotations.jsonl", { create: true }) as unknown as MemoryFile;
    file.data = new Blob(['{"id":"torn']);
    const closedPage = new WorkspaceLog(workspace.id);
    closedPage.append(favorite);
    await expect.poll(() => closedPage.status.atRisk).toBe(false);
    await appendJsonl(workspace.data, "annotations.jsonl", favorite);

    const log = new WorkspaceLog(workspace.id);
    await log.connect(workspace);
    expect(log.status.pending).toBe(0);
    expect((await rows(workspace)).map((row) => row.id)).toEqual([favorite[0].id]);
  });
});

it("adds editing operations to EXIF and leaves the other fields unchanged", async () => {
  const jpeg = new Uint8Array([
    0xff, 0xd8, 0xff, 0xc0, 0, 11, 8, 0, 100, 0, 80, 1, 1, 0x11, 0, 0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 1, 0xff, 0xd9,
  ]);
  const edits: ExportEdits = {
    app: "RinkRank", v: 1, source: "Équipe_1.JPG", crop: null,
    whiteBalance: { red: 1.1, green: 1, blue: 0.9 }, toneBalanced: true, backgroundBlur: false,
  };
  const inspect = async (bytes: Uint8Array) =>
    (await inspectPhotoContainer(new Blob([bytes as BlobPart], { type: "image/jpeg" }), "a.jpg")).exif;
  const plain = injectOrientedExifApp1(jpeg, 80, 100);
  const annotated = injectOrientedExifApp1(jpeg, 80, 100, edits);
  expect(await inspect(annotated)).toEqual(await inspect(plain));

  const text = new TextDecoder("latin1").decode(annotated);
  const start = text.indexOf("ASCII\0\0\0") + 8;
  const view = new DataView(annotated.buffer, annotated.byteOffset);
  const segmentEnd = 4 + view.getUint16(4);
  expect(JSON.parse(text.slice(start, segmentEnd))).toEqual(edits);
  expect(annotated.slice(segmentEnd)).toEqual(plain.slice(4 + new DataView(plain.buffer, plain.byteOffset).getUint16(4)));
});

it("saves results in a labeled preview and leaves the original unchanged", async () => {
  const root = new MemoryDir("Season");
  root.add("games/game/100CANON/IMG_1.JPG", "original", GAME_1);
  const image = new Blob([new Uint8Array([
    0xff, 0xd8, 0xff, 0xc0, 0, 11, 8, 0, 100, 0, 80, 1, 1, 0x11, 0, 0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 1, 0xff, 0xd9,
  ])]);
  const photo = { ...photoAt("game/100CANON/IMG_1.JPG"), operatorDecision: "pick" as const };
  const write = () => writeResultPreview(root.handle, photo, image, resultTag(photo));

  expect(await write()).toBe("written");
  expect(await write()).toBe("unchanged");
  expect(root.paths()).toEqual([
    "games/game/100CANON/IMG_1.JPG", "previews/game/100CANON/IMG_1.preview.jpg",
  ]);
  const games = await root.getDirectoryHandle("games");
  const folder = await (await games.getDirectoryHandle("game")).getDirectoryHandle("100CANON");
  expect((await (await folder.getFileHandle("IMG_1.JPG")).getFile()).lastModified).toBe(GAME_1);
  const previews = await (await (await root.getDirectoryHandle("previews")).getDirectoryHandle("game"))
    .getDirectoryHandle("100CANON");
  const saved = await (await (await previews.getFileHandle("IMG_1.preview.jpg")).getFile()).text();
  expect(saved).toContain('"preview":true,"original":"games/game/100CANON/IMG_1.JPG","decision":"pick"');
});
