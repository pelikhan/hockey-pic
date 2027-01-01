import { useEffect, useState, type CSSProperties } from "react";
import { ImageOff } from "lucide-react";
import type { AutoCropResult, PhotoRecord } from "../types";
import type { LoadPhotoImage } from "./photoPresentation";
import { useLatestCallback } from "./useLatestCallback";

export interface ImageSize {
  width: number;
  height: number;
}

export interface PhotoImageProps {
  photo: PhotoRecord;
  variant: "thumbnail" | "preview";
  loadImage: LoadPhotoImage;
  alt: string;
  /** Optional active auto-crop to apply visually in the preview frame. */
  crop?: AutoCropResult | null;
  /** Called when the image is decoded and can be painted, or null when it failed. */
  onReady?: (photoId: string, size: ImageSize | null) => void;
}

export function croppedImageStyles(
  crop: AutoCropResult,
): { frameStyle: CSSProperties; imageStyle: CSSProperties } {
  const { x1, y1, x2, y2 } = crop.rect;
  const cw = Math.max(1e-4, x2 - x1);
  const ch = Math.max(1e-4, y2 - y1);
  return {
    frameStyle: {
      "--crop-ratio": String(crop.aspectRatio),
    } as CSSProperties,
    imageStyle: {
      width: `${(100 / cw).toFixed(4)}%`,
      height: `${(100 / ch).toFixed(4)}%`,
      left: `${((-x1 / cw) * 100).toFixed(4)}%`,
      top: `${((-y1 / ch) * 100).toFixed(4)}%`,
    },
  };
}

/** Loads a photo blob on mount and releases its object URL on unmount. */
export function PhotoImage({ photo, variant, loadImage, alt, crop, onReady }: PhotoImageProps) {
  const load = useLatestCallback(loadImage);
  const ready = useLatestCallback((size: ImageSize | null) => onReady?.(photo.id, size));
  const [state, setState] = useState<{ url: string | null; failed: boolean }>({
    url: null,
    failed: false,
  });
  // Retried when Layer 1 finishes, because that is when thumbnails are created.
  const hasMetrics = photo.layer1 !== null;

  const fail = useLatestCallback(() => {
    setState({ url: null, failed: true });
    ready(null);
  });

  useEffect(() => {
    let cancelled = false;
    let url: string | null = null;
    setState({ url: null, failed: false });
    load(photo, variant).then(
      (blob) => {
        if (cancelled) return;
        if (!blob) {
          if (photo.stageStatus !== "discovered" || hasMetrics) fail();
          return;
        }
        url = URL.createObjectURL(blob);
        setState({ url, failed: false });
      },
      () => {
        if (!cancelled) fail();
      },
    );
    return () => {
      cancelled = true;
      if (url) URL.revokeObjectURL(url);
    };
    // Score updates replace the record without changing its pixels.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [photo.id, photo.fingerprint, hasMetrics, variant, load, fail]);

  if (state.url) {
    const handleLoad = (event: React.SyntheticEvent<HTMLImageElement>) => {
      if (!onReady) return;
      const img = event.currentTarget;
      const done = () => ready({ width: img.naturalWidth, height: img.naturalHeight });
      img.decode().then(done, done);
    };

    if (crop?.applied) {
      const { frameStyle, imageStyle } = croppedImageStyles(crop);
      return (
        <span className="photo-crop-stage">
          <span className="photo-crop" style={frameStyle}>
            <img
              className="photo-image photo-image--cropped"
              style={imageStyle}
              src={state.url}
              alt={alt}
              decoding="async"
              draggable={false}
              onLoad={handleLoad}
              onError={fail}
            />
          </span>
        </span>
      );
    }

    return (
      <img
        className="photo-image"
        src={state.url}
        alt={alt}
        decoding="async"
        draggable={false}
        onLoad={handleLoad}
        onError={fail}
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
