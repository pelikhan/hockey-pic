import { useLayoutEffect, useRef, useState } from "react";
import type { PhotoRecord } from "../types";
import { measuredPlayerSharpness } from "../lib/photoAnalysis";
import { isHumanReviewed } from "../lib/review";
import { PhotoImage } from "./PhotoImage";
import type { LoadPhotoImage } from "./photoPresentation";

const WIDTH = 156;
const OVERSCAN = 3;

/** Scrollable, bounded DOM even for a whole game or an unusually long burst. */
export function ReviewFilmstrip({
  photos, activeId, loadImage, onSelect, burst = false, queueIds,
}: {
  photos: readonly PhotoRecord[];
  activeId: string;
  loadImage: LoadPhotoImage;
  onSelect: (photo: PhotoRecord) => void;
  burst?: boolean;
  queueIds?: ReadonlySet<string>;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const pendingScroll = useRef<number | null>(null);
  const [viewport, setViewport] = useState({ width: 800, left: 0 });
  const index = Math.max(0, photos.findIndex((p) => p.id === activeId));
  const padding = Math.max(0, (viewport.width - WIDTH) / 2);
  const scheduleMeasure = () => {
    if (pendingScroll.current !== null) return;
    pendingScroll.current = requestAnimationFrame(() => {
      pendingScroll.current = null;
      const el = ref.current;
      if (!el) return;
      setViewport((previous) => previous.width === el.clientWidth && previous.left === el.scrollLeft
        ? previous : { width: el.clientWidth, left: el.scrollLeft });
    });
  };
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(scheduleMeasure);
    observer.observe(el);
    return () => {
      observer.disconnect();
      if (pendingScroll.current !== null) cancelAnimationFrame(pendingScroll.current);
    };
  }, []);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el) el.scrollLeft = index * WIDTH;
  }, [index, viewport.width]);
  const start = Math.max(0, Math.floor((viewport.left - padding) / WIDTH) - OVERSCAN);
  const end = Math.min(photos.length, Math.ceil((viewport.left + viewport.width - padding) / WIDTH) + OVERSCAN);
  const indices = new Set(Array.from({ length: Math.max(0, end - start) }, (_, i) => start + i));
  indices.add(index);
  return (
    <div
      className={`review-filmstrip${burst ? " review-filmstrip--burst" : ""}`}
      ref={ref}
      role="region"
      aria-label={burst ? "Burst filmstrip including filtered alternatives" : "Review queue filmstrip"}
      onScroll={scheduleMeasure}
    >
      <ul role="list" style={{ width: photos.length * WIDTH + padding * 2 }}>
        {[...indices].sort((a, b) => a - b).map((i) => {
          const photo = photos[i];
          if (!photo) return null;
          const sharpness = measuredPlayerSharpness(photo) ?? photo.sharpnessSubScore;
          const filtered = burst && queueIds && !queueIds.has(photo.id);
          const badges = [
            photo.isBurstLeader && burst ? "AI recommendation" : "",
            photo.id === activeId ? "Current frame" : "",
            photo.operatorDecision === "pick" ? `Human ${photo.burstChoice ?? "favorite"}` : "",
            photo.operatorDecision === "reject" ? "Human excluded" : "",
            filtered ? "Outside queue" : "",
          ].filter(Boolean);
          return (
            <li
              key={photo.id}
              aria-posinset={i + 1}
              aria-setsize={photos.length}
              style={{ left: padding + i * WIDTH, width: WIDTH - 8 }}
            >
              <button
                type="button"
                tabIndex={photo.id === activeId ? 0 : -1}
                aria-current={photo.id === activeId ? "true" : undefined}
                aria-label={`${photo.fileName}, ${badges.join(", ")}, sharpness ${Math.round(sharpness ?? 0)}`}
                data-ai={photo.isBurstLeader && burst || undefined}
                data-human={photo.operatorDecision !== "auto" || isHumanReviewed(photo) || undefined}
                onClick={() => onSelect(photo)}
              >
                <PhotoImage photo={photo} variant="thumbnail" loadImage={loadImage} alt="" />
                <span>{i + 1}/{photos.length} · Sharp {Math.round(sharpness ?? 0)}</span>
                <span className="review-filmstrip__badges">{badges.join(" · ") || photo.fileName}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
