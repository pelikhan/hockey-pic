import { useEffect, useState, type CSSProperties } from "react";
import { ImageOff } from "lucide-react";
import type { AutoCropResult, PhotoRecord } from "../types";
import type { LoadPhotoImage } from "./photoPresentation";
import { useLatestCallback } from "./useLatestCallback";

interface PreviewResource {
  variant: PhotoImageProps["variant"];
  promise: Promise<string | null>;
  url?: string;
  image?: HTMLImageElement;
  users: number;
  disposed?: boolean;
}

const previewResources = new Map<string, PreviewResource>();
/** Off-screen images kept for reuse. A decoded preview is over 10 MB; IndexedDB has the rest. */
const MAX_IDLE = { thumbnail: 64, preview: 6 };

function trimPreviews(variant: PhotoImageProps["variant"]) {
  const idle = [...previewResources].filter(([, r]) => r.users === 0 && r.variant === variant);
  for (const [key, resource] of idle.slice(0, Math.max(0, idle.length - MAX_IDLE[variant]))) {
    previewResources.delete(key);
    resource.disposed = true;
    if (resource.url) URL.revokeObjectURL(resource.url);
    resource.image?.removeAttribute("src");
  }
}

function acquirePreview(key: string, variant: PhotoImageProps["variant"], load: () => Promise<Blob | null>) {
  let resource = previewResources.get(key);
  if (!resource) {
    const entry: PreviewResource = { variant, users: 0, promise: Promise.resolve(null) };
    entry.promise = load().then(async (blob) => {
      if (entry.disposed) return null;
      if (!blob) {
        if (previewResources.get(key) === entry) previewResources.delete(key);
        return null;
      }
      entry.url = URL.createObjectURL(blob);
      const image = new Image();
      image.src = entry.url;
      await image.decode();
      // Only previews stay decoded, so stepping back to a neighbor needs no decode.
      if (variant === "preview") entry.image = image;
      if (entry.disposed) return null;
      return entry.url;
    }).catch((error: unknown) => {
      if (previewResources.get(key) === entry) previewResources.delete(key);
      if (entry.url) URL.revokeObjectURL(entry.url);
      throw error;
    });
    previewResources.set(key, entry);
    resource = entry;
  }
  // Map insertion order is the LRU order; decoded neighbors survive unmounts.
  previewResources.delete(key);
  previewResources.set(key, resource);
  resource.users++;
  return {
    resource,
    release: () => { resource.users--; trimPreviews(variant); },
  };
}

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

/** Keeps a bounded decoded working set so returning to a nearby frame needs no decode. */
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
    setState({ url: null, failed: false });
    const { resource, release } = acquirePreview(
      JSON.stringify([photo.sessionId, photo.id, photo.fingerprint, hasMetrics, variant]),
      variant,
      () => load(photo, variant),
    );
    resource.promise.then(
      (url) => {
        if (cancelled) return;
        if (!url) {
          if (photo.stageStatus !== "discovered" || hasMetrics) fail();
          return;
        }
        setState({ url, failed: false });
      },
      () => {
        if (!cancelled) fail();
      },
    );
    return () => {
      cancelled = true;
      release();
    };
    // Score updates replace the record without changing its pixels.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [photo.sessionId, photo.id, photo.fingerprint, hasMetrics, variant, load, fail]);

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
