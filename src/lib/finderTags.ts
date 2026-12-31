import type { DiscoveredAsset, PhotoRecord, SavedFile } from "../types";

const MAILBOX = ".hockey-pic-finder.json";
const PROTOCOL = "hockey-pic-finder-v1";

interface TagTarget {
  path: string;
  selected: boolean;
  fileSize: number;
  lastModified: number;
}

interface FinderMessage {
  protocol: string;
  id: string;
  state: string;
  error?: string;
  tagged?: number;
  skipped?: string[];
}

/** The Mac helper creates this file only in the folder explicitly chosen by the user. */
export async function prepareFinderTags(
  sourceDir: FileSystemDirectoryHandle,
  photos: readonly PhotoRecord[],
  assets: ReadonlyMap<string, DiscoveredAsset>,
) {
  let mailbox: FileSystemFileHandle;
  try {
    mailbox = await sourceDir.getFileHandle(MAILBOX);
  } catch (err) {
    if (err instanceof DOMException && err.name === "NotFoundError") return null;
    throw err;
  }

  const read = async () => {
    const message: FinderMessage = JSON.parse(await (await mailbox.getFile()).text());
    if (message?.protocol !== PROTOCOL) throw new Error(`Unrecognized ${MAILBOX}.`);
    return message;
  };
  if ((await read()).state !== "idle") {
    throw new Error("The Finder helper is busy. Finish the other save or restart the helper.");
  }
  const id = crypto.randomUUID();
  const exchange = async (state: "prepare" | "apply", files: TagTarget[]) => {
    const writable = await mailbox.createWritable();
    await writable.write(JSON.stringify({ protocol: PROTOCOL, id, state, files }));
    await writable.close();
    const deadline = performance.now() + 30_000;
    while (performance.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 150));
      const reply = await read().catch((err) => {
        // The helper atomically replaced the reply between getFile() and text().
        if (err instanceof DOMException && err.name === "NotReadableError") return null;
        throw err;
      });
      if (!reply) continue;
      if (reply.id !== id) throw new Error("The Finder helper session changed.");
      if (reply.state === state) continue;
      if (reply.error) throw new Error(reply.error);
      if (reply.state === (state === "prepare" ? "prepared" : "idle")) return reply;
      throw new Error("Unexpected Finder helper response.");
    }
    throw new Error("The Finder helper did not respond. Check Terminal and restart the helper.");
  };

  // Browser writes can replace the inode and its extended attributes. Snapshot even
  // deselected JPEGs so the helper can restore their tags without adding Red.
  const candidates = new Map<string, TagTarget>();
  for (const photo of photos) {
    const asset = assets.get(photo.id);
    if (!asset?.jpegHandle) continue;
    candidates.set(photo.id, {
      path: asset.relativePath,
      selected: photo.selectedForGame,
      fileSize: asset.fileSize,
      lastModified: asset.lastModified,
    });
  }
  const prepared = await exchange("prepare", [...candidates.values()]);
  if (!Array.isArray(prepared.skipped)) throw new Error("Invalid Finder helper response.");
  const skipped = new Set(prepared.skipped);
  const completed: TagTarget[] = [];
  return {
    skipped,
    record(file: SavedFile) {
      const target = candidates.get(file.photoId);
      if (target) completed.push({ ...target, fileSize: file.fileSize, lastModified: file.lastModified });
    },
    async finish(): Promise<number> {
      const reply = await exchange("apply", completed);
      if (reply.tagged !== completed.filter((file) => file.selected).length) {
        throw new Error("The Finder helper did not confirm all tags.");
      }
      return reply.tagged;
    },
  };
}
