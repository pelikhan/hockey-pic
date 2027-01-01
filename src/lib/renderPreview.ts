import { inspectPhotoContainer } from "./canonContainer";
import { createCanvasSurface, drawOrientedImage, encodeSurfaceToJpeg } from "./imageMetrics";
import { loadAnalysisPreview, saveAnalysisPreview } from "./storage";

export async function renderJpegPreview(
  file: Blob,
  fileName: string,
  cacheKey: string,
  pathname: string,
  maxDim?: number,
  persistToIdb = true,
): Promise<Blob | null> {
  const cached = persistToIdb ? await loadAnalysisPreview(cacheKey, pathname) : null;
  if (cached) return cached;
  const inspection = await inspectPhotoContainer(file, fileName);
  if (inspection.previewBlob.type === "application/octet-stream") return null;
  const orientation = inspection.previewHasOwnOrientation ? 1 : inspection.exif.orientation;
  if (!maxDim && orientation === 1 && inspection.previewBlob.type === "image/jpeg") {
    if (persistToIdb) await saveAnalysisPreview(cacheKey, inspection.previewBlob, pathname);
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
      if (persistToIdb) await saveAnalysisPreview(cacheKey, jpeg, pathname);
      return jpeg;
    } finally {
      if (target !== surface) target.canvas.width = 0;
    }
  } finally {
    surface.canvas.width = 0;
  }
}
