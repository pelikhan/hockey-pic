import { createCanvasSurface } from "./imageMetrics";

export async function decodeRawToSurface(file: File) {
  if (typeof window !== "undefined") {
    throw new Error("RAW sensor decoding requires a background worker.");
  }
  const { FlashRaw } = await import("flashraw");
  await FlashRaw.init({ threads: false });
  const raw = await FlashRaw.open(file);
  try {
    const frame = await raw.decode({
      output: "rgba8",
      demosaic: "auto",
      crop: true,
      whiteBalance: "as-shot",
      colorSpace: "srgb",
      corruptionPolicy: "strict",
      previewFallback: false,
      zeroCopy: true,
    });
    try {
      if (frame.source !== "sensor" || frame.incomplete || frame.orientation !== 1) {
        throw new Error("RAW decoding requires complete, oriented sensor pixels.");
      }
      const surface = createCanvasSurface(frame.width, frame.height);
      try {
        surface.ctx.putImageData(frame.toImageData(), 0, 0);
        return surface;
      } catch (error) {
        surface.canvas.width = 0;
        throw error;
      }
    } finally {
      frame.free();
    }
  } finally {
    raw.close();
  }
}
