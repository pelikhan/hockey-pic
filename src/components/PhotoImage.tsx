import { useEffect, useState, type SyntheticEvent } from "react";
import { ImageOff } from "lucide-react";
import type { PhotoRecord } from "../types";
import type { LoadPhotoImage } from "./photoPresentation";
import { useLatestCallback } from "./useLatestCallback";

export interface PhotoImageProps {
  photo: PhotoRecord;
  variant: "thumbnail" | "preview";
  loadImage: LoadPhotoImage;
  alt: string;
  onLoad?: (event: SyntheticEvent<HTMLImageElement>) => void;
}

/** Loads a photo blob on mount and releases its object URL on unmount. */
export function PhotoImage({ photo, variant, loadImage, alt, onLoad }: PhotoImageProps) {
  const load = useLatestCallback(loadImage);
  const [state, setState] = useState<{ url: string | null; failed: boolean }>({
    url: null,
    failed: false,
  });
  // Retried when Layer 1 finishes, because that is when thumbnails are created.
  const hasMetrics = photo.layer1 !== null;

  useEffect(() => {
    let cancelled = false;
    let url: string | null = null;
    setState({ url: null, failed: false });
    load(photo, variant).then(
      (blob) => {
        if (cancelled) return;
        url = blob && URL.createObjectURL(blob);
        setState({ url, failed: !blob });
      },
      () => {
        if (!cancelled) setState({ url: null, failed: true });
      },
    );
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
    // Score updates replace the record without changing its pixels.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [photo.id, photo.fingerprint, hasMetrics, variant, load]);

  if (state.url) {
    return (
      <img
        className="photo-image"
        src={state.url}
        alt={alt}
        decoding="async"
        draggable={false}
        onLoad={onLoad}
        onError={() => setState({ url: null, failed: true })}
      />
    );
  }
  return (
    <span
      className={`photo-image photo-image--empty ${state.failed ? "" : "shimmer"}`}
      role={alt ? "img" : undefined}
      aria-label={alt ? `${alt} (${state.failed ? "preview not available" : "loading"})` : undefined}
    >
      {state.failed && <ImageOff size={22} />}
    </span>
  );
}
