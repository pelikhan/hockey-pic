import type { DiscoveredAsset, PhotoRecord, SaveProgress, SaveSummary } from "../types";
import { inspectPhotoContainer } from "./canonContainer";
import { selectPhotosForExportScope, stripFinderPrefix, writeChunksToNewFile } from "./exporter";
import { drawOrientedImage, encodeSurfaceToJpeg, percentileFromHistogram } from "./imageMetrics";
import { isSameFile } from "./photoAnalysis";
import { lumaAt } from "./teamJersey";

/** Estimate white balance from rink neutrals, not the average jersey color. */
export function rebalancePixels(data: Uint8ClampedArray): void {
  const histogram = new Uint32Array(256);
  const stride = 4 * Math.max(1, Math.floor(data.length / (4 * 200_000)));
  let samples = 0;
  for (let i = 0; i < data.length; i += stride) {
    histogram[lumaAt(data, i)]++;
    samples++;
  }

  const bright = Math.max(80, percentileFromHistogram(histogram, samples, 0.7));
  let red = 0, green = 0, blue = 0, neutrals = 0;
  for (let i = 0; i < data.length; i += stride) {
    if (lumaAt(data, i) < bright) continue;
    const r = data[i], g = data[i + 1], b = data[i + 2];
    const max = Math.max(r, g, b);
    if (max >= 250 || Math.min(r, g, b) < 0.75 * max) continue;
    red += r;
    green += g;
    blue += b;
    neutrals++;
  }
  const gray = (red + green + blue) / 3;
  const gain = (sum: number) => neutrals < samples * 0.01 || !sum
    ? 1 : Math.max(0.88, Math.min(1.12, gray / sum));
  const gr = gain(red), gg = gain(green), gb = gain(blue);

  // Bounded percentile stretch with a soft toe and shoulder: retain detail
  // beyond both percentiles and don't stretch noise in nearly flat frames.
  const low = percentileFromHistogram(histogram, samples, 0.01);
  const median = percentileFromHistogram(histogram, samples, 0.5);
  const high = percentileFromHistogram(histogram, samples, 0.995);
  const black = low - Math.min(12, low * 0.35);
  const white = high + Math.min(35, high * 0.3, (255 - high) * 0.5);
  // Lift dark midtones without forcing naturally high-key ice to middle gray.
  const gamma = median >= 105 ? 1
    : Math.max(0.85, Math.log(105 / 255) / Math.log(Math.max(1, median) / 255));
  const scale = new Float32Array(256);
  scale[0] = 1;
  for (let y = 1; y < 256; y++) {
    if (high - low < 32) {
      scale[y] = 1;
      continue;
    }
    const target = y < low ? y * black / low
      : y > high ? white + (y - high) * (255 - white) / (255 - high)
      : black + (y - low) * (white - black) / (high - low);
    scale[y] = 255 * (target / 255) ** gamma / y;
  }
  for (let i = 0; i < data.length; i += 4) {
    const y = lumaAt(data, i);
    // Fade out color correction near clipped white, where no cast can be measured.
    const amount = Math.min(1, (255 - y) / 24);
    const r = data[i] * (1 + (gr - 1) * amount);
    const g = data[i + 1] * (1 + (gg - 1) * amount);
    const b = data[i + 2] * (1 + (gb - 1) * amount);
    // Scale all channels together to keep saturated jerseys in gamut.
    const factor = Math.min(scale[y], 255 / Math.max(1, r, g, b));
    data[i] = r * factor;
    data[i + 1] = g * factor;
    data[i + 2] = b * factor;
  }
}

async function enhancedJpeg(asset: DiscoveredAsset): Promise<Blob> {
  const file = asset.primaryHandle ? await asset.primaryHandle.getFile() : asset.primaryFile;
  if (!file || !isSameFile(asset, { fileSize: file.size, lastModified: file.lastModified })) {
    throw new Error("Original missing or changed. Reopen the source folder.");
  }
  const { previewBlob, previewHasOwnOrientation, exif } = await inspectPhotoContainer(file, asset.fileName);
  const { canvas, ctx } = await drawOrientedImage(previewBlob, previewHasOwnOrientation ? 1 : exif.orientation);
  try {
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    rebalancePixels(frame.data);
    ctx.putImageData(frame, 0, 0);
    return await encodeSurfaceToJpeg(canvas, 0.95);
  } finally {
    canvas.width = 0;
  }
}

async function availableName(dir: FileSystemDirectoryHandle, photo: PhotoRecord): Promise<string> {
  // Keep roster names out of shareable copies.
  const rank = String(photo.selectionRank ?? photo.globalRank).padStart(4, "0");
  const stem = stripFinderPrefix(photo.fileName).replace(/\.[^.]+$/, "");
  for (let n = 1; ; n++) {
    const candidate = `R${rank}_${stem}${n === 1 ? "" : `-${n}`}.jpg`;
    try {
      await dir.getFileHandle(candidate);
    } catch (error) {
      if (error instanceof DOMException && error.name === "NotFoundError") return candidate;
      throw error;
    }
  }
}

export async function enhancePicks(
  photos: PhotoRecord[],
  assets: ReadonlyMap<string, DiscoveredAsset>,
  destination: FileSystemDirectoryHandle,
  signal: AbortSignal,
  onProgress: (progress: SaveProgress) => void,
): Promise<SaveSummary> {
  const picks = selectPhotosForExportScope(photos, "selected_only");
  const summary: SaveSummary = {
    enhancedFolder: destination.name, saved: 0, unchanged: 0, skippedNoJpeg: 0,
    skippedOtherEdits: 0, failedFiles: [], stopped: false, error: null,
  };
  let consecutiveFailures = 0;
  for (const [index, photo] of picks.entries()) {
    if (signal.aborted) {
      summary.stopped = true;
      break;
    }
    try {
      const asset = assets.get(photo.id);
      if (!asset) throw new Error("Original not found. Reopen the source folder.");
      const jpeg = await enhancedJpeg(asset);
      const name = await availableName(destination, photo);
      await writeChunksToNewFile(destination, name, [jpeg]);
      summary.saved++;
      consecutiveFailures = 0;
    } catch (error) {
      summary.failedFiles.push(photo.fileName);
      summary.error = error instanceof Error ? error.message : String(error);
      if (++consecutiveFailures >= 3) {
        summary.stopped = true;
        break;
      }
    }
    onProgress({
      enhancedFolder: destination.name, completed: index + 1, total: picks.length, currentFile: photo.fileName,
    });
  }
  return summary;
}
