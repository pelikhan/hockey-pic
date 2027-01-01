import type { FullResolutionImage } from "../types";
import { inspectPhotoContainer } from "./canonContainer";
import { createCanvasSurface, drawOrientedImage, encodeSurfaceToJpeg } from "./imageMetrics";
import { decodeRawToSurface } from "./rawDecoder";
import { isRawFileName } from "./rawFormats";

export async function renderFullResolutionImage(file: Blob, fileName: string): Promise<FullResolutionImage> {
  if (typeof document !== "undefined") {
    throw new Error("Full-resolution decoding requires a background worker.");
  }
  const { canvas } = isRawFileName(fileName)
    ? await decodeRawToSurface(file instanceof File ? file : new File([file], fileName))
    : await inspectPhotoContainer(file, fileName).then(({ previewBlob, previewHasOwnOrientation, exif }) =>
      drawOrientedImage(previewBlob, previewHasOwnOrientation ? 1 : exif.orientation));
  try {
    const { width, height } = canvas;
    const scale = Math.min(1, 2400 / Math.max(width, height));
    const preview = createCanvasSurface(Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale)));
    try {
      preview.ctx.drawImage(canvas, 0, 0, preview.canvas.width, preview.canvas.height);
      const previewBlob = await encodeSurfaceToJpeg(preview.canvas, 0.95);
      const bitmap = "transferToImageBitmap" in canvas
        ? canvas.transferToImageBitmap()
        : await createImageBitmap(canvas);
      return { bitmap, width, height, previewBlob };
    } finally {
      preview.canvas.width = 0;
    }
  } finally {
    canvas.width = 0;
  }
}
