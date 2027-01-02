import { useCallback, useEffect, useRef, useState } from "react";
import { resultTag, writeResultPreview } from "../lib/resultTags";
import type { PhotoRecord } from "../types";
import { useLatestCallback } from "./useLatestCallback";

/** Lets ranking start after an edit, and collects a burst of edits. */
const DEBOUNCE_MS = 1_500;
const BUSY_RETRY_MS = 500;

const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

interface Options {
  /** The open, writable workspace folder of the current photos, or null. */
  workspace: () => FileSystemDirectoryHandle | null;
  /** True while results are still changing, such as during a run or ranking. */
  isBusy: () => boolean;
  /** The live records, and the gallery's ranked records. */
  photos: () => readonly PhotoRecord[];
  ranked: () => readonly PhotoRecord[];
  /** A reduced JPEG of the photo, or null when it cannot be made. */
  image: (photo: PhotoRecord) => Promise<Blob | null>;
}

/**
 * Writes result previews into the workspace in the background, one at a time. The queue
 * holds only IDs, so it pins no records or image data.
 */
export function useResultTags(options: Options) {
  const [pending, setPending] = useState(0);
  const [failed, setFailed] = useState(0);
  const queue = useRef(new Set<string>());
  const running = useRef(false);
  const generation = useRef(0);
  const addedAt = useRef(0);
  const workspace = useLatestCallback(options.workspace);
  const isBusy = useLatestCallback(options.isBusy);
  const photos = useLatestCallback(options.photos);
  const ranked = useLatestCallback(options.ranked);
  const image = useLatestCallback(options.image);

  const drain = useCallback(async () => {
    if (running.current) return;
    running.current = true;
    let live: readonly PhotoRecord[] = [];
    let gallery: readonly PhotoRecord[] = [];
    let liveById = new Map<string, PhotoRecord>();
    let galleryById = new Map<string, PhotoRecord>();
    const index = (list: readonly PhotoRecord[]) => new Map(list.map((p) => [p.id, p]));
    try {
      while (queue.current.size > 0 && workspace()) {
        const quiet = addedAt.current + DEBOUNCE_MS - Date.now();
        if (quiet > 0 || isBusy()) {
          await wait(quiet > 0 ? quiet : BUSY_RETRY_MS);
          continue;
        }
        const id = queue.current.values().next().value!;
        queue.current.delete(id);
        const root = workspace()!;
        const started = generation.current;
        if (live !== photos()) liveById = index(live = photos());
        if (gallery !== ranked()) galleryById = index(gallery = ranked());
        const photo = liveById.get(id);
        if (photo) {
          const tag = resultTag(photo, galleryById.get(id));
          try {
            const preview = await image(photo);
            if (!preview) {
              setFailed((n) => n + 1);
            } else if (generation.current === started &&
                // The operator may have opened other photos while the preview loaded.
                await writeResultPreview(root, photo, preview, tag) === "unsupported") {
              setFailed((n) => n + 1);
            }
          } catch {
            setFailed((n) => n + 1);
          }
        }
        setPending(queue.current.size);
      }
    } finally {
      running.current = false;
      setPending(queue.current.size);
    }
  }, [image, isBusy, photos, ranked, workspace]);

  const add = useCallback((ids: Iterable<string>) => {
    if (!workspace()) return;
    for (const id of ids) queue.current.add(id);
    addedAt.current = Date.now();
    setPending(queue.current.size);
    setFailed(0);
    void drain();
  }, [drain, workspace]);

  const clear = useCallback(() => {
    generation.current++;
    queue.current.clear();
    setPending(0);
    setFailed(0);
  }, []);

  useEffect(() => {
    if (pending === 0) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [pending]);

  return { pending, failed, add, clear };
}
