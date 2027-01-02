/**
 * Results saved in a workspace as small preview JPEGs, with the data in the EXIF UserComment.
 * The previews are derived copies for display and storage. The originals stay
 * authoritative and are never changed. Holds no player names.
 */
import type { PhotoRecord } from "../types";
import { writeUserComment } from "./evalLabels";

export const PREVIEW_FOLDER = "previews";

/** Where the preview of the original at `relativePath` (below `games`) goes. */
export const previewPath = (relativePath: string) =>
  `${relativePath.replace(/\.[^./]+$/, "")}.preview.jpg`;

/** `ranked` is the gallery's record, which has the current score and selection. */
export function resultTag(photo: PhotoRecord, ranked?: PhotoRecord) {
  const scored = ranked?.layer1 ? ranked : undefined;
  return {
    app: "RinkRank",
    type: "results",
    v: 1,
    preview: true,
    original: `games/${photo.relativePath}`,
    decision: photo.operatorDecision,
    stars: photo.starRating,
    jersey: photo.manualJerseyNumber ?? undefined,
    team: photo.teamJersey ?? undefined,
    score: scored ? Math.round(scored.finalScore * 10) / 10 : undefined,
    rank: scored?.globalRank,
    selected: scored?.selectedForGame,
    pick: scored?.selectionRank ?? undefined,
    reason: scored?.selectionReason,
  };
}

const sameBytes = (a: Uint8Array, b: Uint8Array) =>
  a.length === b.length && a.every((value, i) => value === b[i]);

export async function writeResultPreview(
  root: FileSystemDirectoryHandle,
  photo: PhotoRecord,
  image: Blob,
  tag: ReturnType<typeof resultTag>,
): Promise<"written" | "unchanged" | "unsupported"> {
  const source = new Uint8Array(await image.arrayBuffer());
  const result = writeUserComment(source, tag, () => true);
  if (!result.modified) return "unsupported";

  const parts = previewPath(photo.relativePath).split("/");
  const name = parts.pop()!;
  let folder = await root.getDirectoryHandle(PREVIEW_FOLDER, { create: true });
  for (const part of parts) folder = await folder.getDirectoryHandle(part, { create: true });
  const handle = await folder.getFileHandle(name, { create: true });
  const existing = new Uint8Array(await (await handle.getFile()).arrayBuffer());
  if (sameBytes(existing, result.bytes)) return "unchanged";

  const writable = await handle.createWritable();
  try {
    await writable.write(result.bytes as Uint8Array<ArrayBuffer>);
    await writable.close();
  } catch (error) {
    await writable.abort().catch(() => {});
    throw error;
  }
  return "written";
}
