import { useId, useMemo } from "react";
import { orderCapturePhotos } from "../lib/captureTime";
import type { JerseyColor, PhotoRecord } from "../types";
import { ActionButton } from "./ActionButton";
import { PhotoImage } from "./PhotoImage";
import type { LoadPhotoImage } from "./photoPresentation";

interface JerseySetupProps {
  photos: readonly PhotoRecord[];
  gameLabel?: string;
  loadImage: LoadPhotoImage;
  sourceConnected: boolean;
  isSaving: boolean;
  onSelect: (jersey: JerseyColor) => void;
}

export function JerseySetup({ photos, gameLabel, loadImage, sourceConnected, isSaving, onSelect }: JerseySetupProps) {
  const headingId = useId();
  const samples = useMemo(() => {
    const ordered = orderCapturePhotos(photos);
    if (ordered.length <= 4) return ordered;
    // Space samples across the game rather than taking four frames from one burst.
    return Array.from({ length: 4 }, (_, index) => ordered[Math.floor((index + 0.5) * ordered.length / 4)]);
  }, [photos]);
  const disabledReason = isSaving ? "Wait for saving to finish." : null;

  return (
    <section className="jersey-setup" aria-labelledby={headingId}>
      <div>
        <h2 id={headingId}>{gameLabel ? `${gameLabel}: choose our jersey` : "Choose our jersey"}</h2>
        <p className="muted">Check the sample photos, then choose what your team is wearing to unlock Run.</p>
        {!sourceConnected && <p className="muted">If previews are unavailable, reopen the same card or folder.</p>}
        <div className="button-row">
          <ActionButton disabledReason={disabledReason} onClick={() => onSelect("white")}>White</ActionButton>
          <ActionButton disabledReason={disabledReason} onClick={() => onSelect("color")}>Color</ActionButton>
        </div>
      </div>
      <ul className="jersey-setup__samples" aria-label="Source photo previews">
        {samples.map((photo) => (
          <li key={photo.id}>
            <PhotoImage photo={photo} variant="thumbnail" loadImage={loadImage} alt={`Sample photo: ${photo.fileName}`} />
          </li>
        ))}
      </ul>
    </section>
  );
}
