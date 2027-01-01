import { useId } from "react";
import type { JerseyColor, PhotoRecord } from "../types";
import { ActionButton } from "./ActionButton";
import type { LoadPhotoImage } from "./photoPresentation";
import { SourcePhotoPreviews } from "./SourcePhotoPreviews";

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
      <SourcePhotoPreviews photos={photos} loadImage={loadImage} />
    </section>
  );
}
