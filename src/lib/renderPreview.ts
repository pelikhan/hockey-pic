import { inspectPhotoContainer } from "./canonContainer";
import { createCanvasSurface, drawOrientedImage, encodeSurfaceToJpeg } from "./imageMetrics";
import { loadAnalysisPreview, saveAnalysisPreview } from "./storage";
import { isRawFileName } from "./rawFormats";

export async function renderJpegPreview(
  file: Blob,
  fileName: string,
  cacheKey: string,
  pathname: string,
  maxDim?: number,
  persistToIdb = true,
): Promise<Blob | null> {
  const cached = persistToIdb
    ? await loadAnalysisPreview(cacheKey, pathname).catch((error: unknown) => {
      console.warn("Could not read the JPEG preview cache:", error);
      return null;
    })
    : null;
  if (cached) return cached;
  const inspection = await inspectPhotoContainer(file, fileName);
  if (isRawFileName(fileName) && inspection.previewBlob.type !== "image/jpeg") return null;
  const save = async (jpeg: Blob) => {
    if (persistToIdb) {
      await saveAnalysisPreview(cacheKey, jpeg, pathname).catch((error: unknown) => {
        console.warn("Could not write the JPEG preview cache:", error);
      });
    }
  };
  const orientation = inspection.previewHasOwnOrientation ? 1 : inspection.exif.orientation;
  if (!maxDim && orientation === 1 && inspection.previewBlob.type === "image/jpeg") {
    await save(inspection.previewBlob);
    return inspection.previewBlob;
  }
  const surface = await drawOrientedImage(inspection.previewBlob, orientation);
  try {
    const scale = maxDim ? Math.min(1, maxDim / Math.max(surface.canvas.width, surface.canvas.height)) : 1;
    const width = Math.max(1, Math.round(surface.canvas.width * scale));
    const height = Math.max(1, Math.round(surface.canvas.height * scale));
    const target = scale < 1 ? createCanvasSurface(width, height) : surface;
    try {
      if (target !== surface) target.ctx.drawImage(surface.canvas, 0, 0, width, height);
      const jpeg = await encodeSurfaceToJpeg(target.canvas, 0.95);
      await save(jpeg);
      return jpeg;
    } finally {
      if (target !== surface) target.canvas.width = 0;
    }
  } finally {
    surface.canvas.width = 0;
  }
}
