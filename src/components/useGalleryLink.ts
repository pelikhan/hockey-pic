import { useLayoutEffect, useRef } from "react";
import { galleryHash, parseGalleryLink, type GalleryLink } from "./galleryLink";
import { useLatestCallback } from "./useLatestCallback";

/** Only operator changes write history. A browser traversal already has its own entry. */
export function useGalleryLink(
  view: GalleryLink,
  ready: boolean,
  busy: boolean,
  restore: (link: GalleryLink) => void,
) {
  const hash = galleryHash(view);
  const previous = useRef<string | null>(null);
  const deferred = useRef(false);
  const read = useLatestCallback(() => {
    const link = parseGalleryLink(history.state?.galleryDefault ?? location.hash);
    deferred.current = !!link && busy && (link.team !== view.team || link.game !== view.game);
    if (!link || deferred.current) return;
    const next = galleryHash(link);
    if (next === previous.current) return;
    previous.current = next;
    restore(link);
  });

  useLayoutEffect(() => {
    if (!ready) return;
    window.addEventListener("hashchange", read);
    return () => window.removeEventListener("hashchange", read);
  }, [ready, read]);

  useLayoutEffect(() => {
    if (!ready) return;
    const before = previous.current;
    if (!before && !parseGalleryLink(location.hash)) {
      // The original URL stays untouched. Back can still restore the local starting view.
      history.replaceState({ ...history.state, galleryDefault: hash }, "");
      previous.current = hash;
      return;
    }
    if (!before || deferred.current) {
      read();
      previous.current ??= hash;
      return;
    }
    if (hash === before) return;
    previous.current = hash;
    const wasPhoto = before.includes("&photo=");
    const isPhoto = hash.includes("&photo=");
    if (wasPhoto && !isPhoto && history.state?.galleryParent === hash) {
      // Closing a Loupe we pushed should not leave two identical gallery entries.
      history.back();
    } else if (wasPhoto) {
      history.replaceState(isPhoto ? history.state : null, "", hash);
    } else {
      history.pushState(isPhoto ? { galleryParent: before } : null, "", hash);
    }
  }, [ready, busy, hash, read]);
}
