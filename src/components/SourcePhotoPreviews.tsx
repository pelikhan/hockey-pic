import { useMemo } from "react";
import { orderCapturePhotos } from "../lib/captureTime";
import type { PhotoRecord } from "../types";
import { PhotoImage } from "./PhotoImage";
import type { LoadPhotoImage } from "./photoPresentation";

export function SourcePhotoPreviews({ photos, loadImage }: {
  photos: readonly PhotoRecord[];
  loadImage: LoadPhotoImage;
}) {
  const samples = useMemo(() => {
    const ordered = orderCapturePhotos(photos);
    if (ordered.length <= 4) return ordered;
    // Space samples across the game rather than taking four frames from one burst.
    return Array.from({ length: 4 }, (_, index) => ordered[Math.floor((index + 0.5) * ordered.length / 4)]);
  }, [photos]);

  return (
    <ul className="source-previews" aria-label="Source photo previews" role="list">
      {samples.map((photo) => (
        <li key={photo.id}>
          <PhotoImage photo={photo} variant="thumbnail" loadImage={loadImage} alt={`Sample photo: ${photo.fileName}`} />
        </li>
      ))}
    </ul>
  );
}
