import type {
  BlurSubject,
  BoundingBoxNormalized,
  EnhancedPickResult,
  EnhancementMetrics,
  EnhancementPreviewOptions,
  EnhancementSource,
  ExportEdits,
  Layer2PoseAnalysis,
  WhiteBalanceGains,
} from "../types";
import { DEFAULT_CROP_AGGRESSIVENESS } from "../types";
import { blurBackground, hasDetailedRinkBackground } from "./backgroundBlur";
import { inspectPhotoContainer } from "./canonContainer";
import { isRawFileName } from "./rawFormats";
import { decodeRawToSurface } from "./rawDecoder";
import { stripFinderPrefix, writeChunksToNewFile } from "./exporter";
import {
  createCanvasSurface,
  drawOrientedImage,
  encodeSurfaceToJpeg,
  percentileFromHistogram,
} from "./imageMetrics";
import { isSameFile } from "./photoAnalysis";
import { computeSmartCrop, normalizedRectToPixelRect, type PixelCropRect } from "./smartCrop";
import { lumaAt } from "./teamJersey";

export type { EnhancementMetrics, WhiteBalanceGains };

export interface EnhancedPreviewResult {
  bitmap: ImageBitmap;
  width: number;
  height: number;
  metrics: EnhancementMetrics;
}

interface ToneCurve {
  scale: Float32Array;
  low: number;
  median: number;
  high: number;
  black: number;
  white: number;
  gamma: number;
  contrastStretched: boolean;
}

const DEFAULT_PREVIEW_MAX_DIM = 2048;

/**
 * Measure rink white-balance gains from bright neutral pixels (ice/boards).
 * Measured on the full oriented frame before cropping so tight dark-jersey
 * crops still retain an accurate rink neutral reference.
 */
export function measureRinkWhiteBalance(data: Uint8ClampedArray): WhiteBalanceGains {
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
  return { gr: gain(red), gg: gain(green), gb: gain(blue) };
}

function buildToneCurve(histogram: Uint32Array, samples: number): ToneCurve {
  // Bounded percentile stretch with a soft toe and shoulder: retain detail
  // beyond both percentiles and don't stretch noise in nearly flat frames.
  const low = percentileFromHistogram(histogram, samples, 0.01);
  const median = percentileFromHistogram(histogram, samples, 0.5);
  const high = percentileFromHistogram(histogram, samples, 0.995);
  const black = low - Math.min(12, low * 0.35);
  const white = high + Math.min(35, high * 0.3, (255 - high) * 0.5);
  const contrastStretched = high - low >= 32;
  // Lift dark midtones without forcing naturally high-key ice to middle gray.
  const rawGamma = median >= 105 ? 1
    : Math.max(0.85, Math.log(105 / 255) / Math.log(Math.max(1, median) / 255));
  const gamma = contrastStretched ? rawGamma : 1;
  const scale = new Float32Array(256);
  scale[0] = 1;
  for (let y = 1; y < 256; y++) {
    if (!contrastStretched) {
      scale[y] = 1;
      continue;
    }
    const target = y < low ? y * black / low
      : y > high ? white + (y - high) * (255 - white) / (255 - high)
      : black + (y - low) * (white - black) / (high - low);
    scale[y] = 255 * (target / 255) ** gamma / y;
  }
  return { scale, low, median, high, black, white, gamma, contrastStretched };
}

export function shadowGuardEyeBox(pose: Layer2PoseAnalysis | null | undefined): BoundingBoxNormalized | null {
  if (!pose?.eyesVisible || pose.fallbackReason ||
      (pose.faceOrientation !== "frontal" && pose.faceOrientation !== "three_quarter")) return null;
  return pose.eyeFocusBox;
}

interface EyeRegion extends PixelCropRect {
  stride: number;
}

function eyeRegion(
  box: BoundingBoxNormalized | null | undefined,
  width: number,
  height: number,
  crop?: PixelCropRect | null,
): EyeRegion | undefined {
  if (!box) return;
  const rect = normalizedRectToPixelRect(box, width, height);
  if (rect.sw < 12 || rect.sh < 12) return;
  if (crop && (rect.sx < crop.sx || rect.sy < crop.sy ||
      rect.sx + rect.sw > crop.sx + crop.sw || rect.sy + rect.sh > crop.sy + crop.sh)) return;
  return { ...rect, stride: width };
}

function eyeLight(data: Uint8ClampedArray, { sx, sy, sw, sh, stride }: EyeRegion) {
  const histogram = new Uint32Array(256);
  let sum = 0, count = 0;
  // The pose box includes helmet padding. Meter the central eye band rather than the shell.
  for (let y = Math.round(sh * 0.3); y < Math.round(sh * 0.7); y++) {
    for (let x = Math.round(sw * 0.2); x < Math.round(sw * 0.8); x++) {
      const luma = lumaAt(data, ((sy + y) * stride + sx + x) * 4);
      histogram[luma]++;
      sum += luma;
      count++;
    }
  }
  return { mean: sum / count, p90: percentileFromHistogram(histogram, count, 0.9) };
}

function smoothStep(value: number): number {
  const t = Math.max(0, Math.min(1, value));
  return t * t * (3 - 2 * t);
}

function guardEyeShadows(data: Uint8ClampedArray, region: EyeRegion, before: ReturnType<typeof eyeLight>) {
  const after = eyeLight(data, region);
  // Match the player exposure meter's 120 highlight threshold. Fade in over a five-level loss.
  const gain = 0.25 * smoothStep((120 - Math.max(before.p90, after.p90)) / 40) *
    smoothStep((before.mean - after.mean) / 5);
  if (!gain) return;
  const { sx, sy, sw, sh, stride } = region;
  for (let y = 0; y < sh; y++) {
    const dy = (2 * y + 1) / sh - 1;
    for (let x = 0; x < sw; x++) {
      const dx = (2 * x + 1) / sw - 1;
      const radius = Math.sqrt(dx * dx + dy * dy);
      if (radius >= 1) continue;
      const i = ((sy + y) * stride + sx + x) * 4;
      const luma = lumaAt(data, i);
      const lift = gain * smoothStep((1 - radius) / 0.43) *
        smoothStep(luma / 35) * smoothStep((155 - luma) / 65);
      const factor = Math.min(1 + lift, 255 / Math.max(1, data[i], data[i + 1], data[i + 2]));
      data[i] *= factor;
      data[i + 1] *= factor;
      data[i + 2] *= factor;
    }
  }
}

function applyRebalance(
  data: Uint8ClampedArray,
  whiteBalance: WhiteBalanceGains,
  scale: Float32Array,
  eyes?: EyeRegion,
): void {
  const before = eyes && eyeLight(data, eyes);
  const { gr, gg, gb } = whiteBalance;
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
  if (eyes && before && before.p90 < 120) guardEyeShadows(data, eyes, before);
}

/** Estimate white balance from rink neutrals, not the average jersey color. */
export function rebalancePixels(
  data: Uint8ClampedArray,
  whiteBalance?: WhiteBalanceGains,
  eyes?: EyeRegion,
): void {
  const histogram = new Uint32Array(256);
  const stride = 4 * Math.max(1, Math.floor(data.length / (4 * 200_000)));
  let samples = 0;
  for (let i = 0; i < data.length; i += stride) {
    histogram[lumaAt(data, i)]++;
    samples++;
  }

  const wb = whiteBalance ?? measureRinkWhiteBalance(data);
  const curve = buildToneCurve(histogram, samples);
  applyRebalance(data, wb, curve.scale, eyes);
}

/**
 * Rebalance a full-frame RGBA buffer in place using the exact export enhancement
 * math: rink white balance measured on the full frame, and the tone curve
 * measured on `cropRect` when an active crop reduces the frame. Eye metering
 * and background blur use the same oriented coordinates before cropping.
 */
export function enhanceFramePixels(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  cropRect?: BoundingBoxNormalized | null,
  eyeBox?: BoundingBoxNormalized | null,
  blurSubject?: BlurSubject,
  colorBalance = true,
): EnhancementMetrics {
  const whiteBalance = colorBalance ? measureRinkWhiteBalance(data) : { gr: 1, gg: 1, gb: 1 };
  const histogram = new Uint32Array(256);
  let samples = 0;

  const cropPixels = cropRect ? normalizedRectToPixelRect(cropRect, width, height) : null;
  if (colorBalance) {
    if (cropPixels && (cropPixels.sw < width || cropPixels.sh < height)) {
      const { sx, sy, sw, sh } = cropPixels;
      const cropPixelCount = sw * sh;
      const pixelStride = Math.max(1, Math.floor(cropPixelCount / 200_000));
      for (let p = 0; p < cropPixelCount; p += pixelStride) {
        const row = sy + Math.floor(p / sw);
        const col = sx + (p % sw);
        histogram[lumaAt(data, (row * width + col) * 4)]++;
        samples++;
      }
    } else {
      const stride = 4 * Math.max(1, Math.floor(data.length / (4 * 200_000)));
      for (let i = 0; i < data.length; i += stride) {
        histogram[lumaAt(data, i)]++;
        samples++;
      }
    }
  }

  const curve = colorBalance
    ? buildToneCurve(histogram, samples)
    : { scale: new Float32Array(256).fill(1), low: 0, median: 128, high: 255, black: 0, white: 255, gamma: 1, contrastStretched: false };
  if (colorBalance) {
    applyRebalance(data, whiteBalance, curve.scale, eyeRegion(eyeBox, width, height, cropPixels));
  }
  const otherBoxes = (blurSubject?.otherPlayers ?? []).map((p) => p.box);
  const backgroundBlurApplied = !!blurSubject && (blurSubject.mode === "on" ||
    hasDetailedRinkBackground(data, width, height, blurSubject.box, otherBoxes));
  if (backgroundBlurApplied) blurBackground(data, width, height, blurSubject);
  return {
    whiteBalance,
    backgroundBlurApplied,
    low: curve.low,
    median: curve.median,
    high: curve.high,
    black: curve.black,
    white: curve.white,
    gamma: curve.gamma,
    contrastStretched: curve.contrastStretched,
  };
}

export function formatWhiteBalanceSummary(wb: WhiteBalanceGains): string {
  const pct = (gain: number) => Math.round((gain - 1) * 100);
  const r = pct(wb.gr);
  const g = pct(wb.gg);
  const b = pct(wb.gb);
  if (r === 0 && g === 0 && b === 0) return "Neutral";
  const signed = (n: number) => (n > 0 ? `+${n}%` : `${n}%`);
  return `R ${signed(r)} · G ${signed(g)} · B ${signed(b)}`;
}

async function decodeOrientedBitmap(blob: Blob): Promise<ImageBitmap> {
  try {
    return await createImageBitmap(blob, { imageOrientation: "from-image" });
  } catch {
    return createImageBitmap(blob);
  }
}

/**
 * Decode an oriented photo blob and apply the export enhancement pipeline into
 * an `ImageBitmap` sized for fast, sharp display in the Loupe preview.
 */
export async function createEnhancedPreview(
  blob: Blob,
  options?: EnhancementPreviewOptions,
): Promise<EnhancedPreviewResult> {
  const bitmap = await decodeOrientedBitmap(blob);
  try {
    const maxDim = options?.maxDim ?? DEFAULT_PREVIEW_MAX_DIM;
    const scale = Math.min(1, maxDim / Math.max(1, bitmap.width, bitmap.height));
    const width = Math.max(1, Math.round(bitmap.width * scale));
    const height = Math.max(1, Math.round(bitmap.height * scale));
    const { canvas, ctx } = createCanvasSurface(width, height);
    try {
      ctx.drawImage(bitmap, 0, 0, width, height);
      const frame = ctx.getImageData(0, 0, width, height);
      const metrics = enhanceFramePixels(
        frame.data,
        width,
        height,
        options?.cropRect,
        options?.eyeBox,
        options?.blurSubject,
        options?.colorBalance ?? true,
      );
      ctx.putImageData(frame, 0, 0);
      const outBitmap =
        typeof OffscreenCanvas !== "undefined" &&
        canvas instanceof OffscreenCanvas &&
        typeof canvas.transferToImageBitmap === "function"
          ? canvas.transferToImageBitmap()
          : await createImageBitmap(canvas);
      return { bitmap: outBitmap, width, height, metrics };
    } finally {
      canvas.width = 0;
    }
  } finally {
    bitmap.close();
  }
}

const EXIF_APP1_PREFIX = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00] as const; // "Exif\0\0"

/** UserComment value: an 8-byte character code, then JSON in plain ASCII. */
function encodeEditComment(edits: ExportEdits): Uint8Array {
  const json = JSON.stringify(edits).replace(
    /[\u007f-\uffff]/g,
    (char) => `\\u${char.charCodeAt(0).toString(16).padStart(4, "0")}`,
  );
  return new TextEncoder().encode(`ASCII\0\0\0${json}`);
}

function buildOrientedExifApp1Segment(width: number, height: number, edits?: ExportEdits): Uint8Array {
  const w = Math.max(1, Math.round(width));
  const h = Math.max(1, Math.round(height));
  const comment = edits && encodeEditComment(edits);
  const commentEntryLen = comment ? 12 : 0;
  // TIFF payload: 8-byte header + IFD0 (4 entries = 54B) + ExifIFD (3 entries = 42B) = 104B,
  // plus one ExifIFD entry and its value when there are edits to record.
  const commentOffset = 104 + commentEntryLen;
  const tiffLen = commentOffset + (comment?.length ?? 0);
  const app1PayloadLen = 2 + EXIF_APP1_PREFIX.length + tiffLen; // 112B
  const out = new Uint8Array(2 + app1PayloadLen); // 114B
  out[0] = 0xff;
  out[1] = 0xe1; // APP1
  out[2] = (app1PayloadLen >> 8) & 0xff;
  out[3] = app1PayloadLen & 0xff;
  out.set(EXIF_APP1_PREFIX, 4);

  const tiffStart = 10;
  const view = new DataView(out.buffer, out.byteOffset + tiffStart, tiffLen);
  // Little-endian ("II") TIFF header
  out[tiffStart] = 0x49;
  out[tiffStart + 1] = 0x49;
  view.setUint16(2, 42, true);
  view.setUint32(4, 8, true); // IFD0 offset

  const writeEntry = (
    offset: number,
    tag: number,
    type: number,
    count: number,
    value: number,
    shortValue = false,
  ) => {
    view.setUint16(offset, tag, true);
    view.setUint16(offset + 2, type, true);
    view.setUint32(offset + 4, count, true);
    if (shortValue) {
      view.setUint16(offset + 8, value, true);
      view.setUint16(offset + 10, 0, true);
    } else {
      view.setUint32(offset + 8, value, true);
    }
  };

  // IFD0 @ offset 8 (tags strictly ascending per TIFF 6.0)
  const exifIfdOffset = 62;
  view.setUint16(8, 4, true);
  writeEntry(10, 0x0100, 4, 1, w); // ImageWidth (LONG)
  writeEntry(22, 0x0101, 4, 1, h); // ImageLength (LONG)
  writeEntry(34, 0x0112, 3, 1, 1, true); // Orientation = 1 (Top-left / upright)
  writeEntry(46, 0x8769, 4, 1, exifIfdOffset); // ExifIFDPointer (LONG)
  view.setUint32(58, 0, true); // Next IFD = 0

  // ExifIFD @ offset 62 (tags strictly ascending)
  view.setUint16(62, comment ? 4 : 3, true);
  // ExifVersion 0x9000 (UNDEFINED, count 4, "0232")
  view.setUint16(64, 0x9000, true);
  view.setUint16(66, 7, true);
  view.setUint32(68, 4, true);
  out[tiffStart + 72] = 0x30;
  out[tiffStart + 73] = 0x32;
  out[tiffStart + 74] = 0x33;
  out[tiffStart + 75] = 0x32;
  if (comment) {
    writeEntry(76, 0x9286, 7, comment.length, commentOffset); // UserComment (UNDEFINED)
    out.set(comment, tiffStart + commentOffset);
  }
  writeEntry(76 + commentEntryLen, 0xa002, 4, 1, w); // PixelXDimension (LONG)
  writeEntry(88 + commentEntryLen, 0xa003, 4, 1, h); // PixelYDimension (LONG)
  view.setUint32(100 + commentEntryLen, 0, true); // Next IFD = 0

  return out;
}

/**
 * Splice an upright EXIF APP1 header (`Orientation = 1`, `ImageWidth`, `ImageLength`,
 * `PixelXDimension`, `PixelYDimension`) into an encoded JPEG so portrait or landscape
 * crops always carry matching orientation and dimension metadata. `edits` is added as
 * `UserComment` and leaves the other fields as they are.
 * Non-JPEG inputs are returned unchanged.
 */
export function injectOrientedExifApp1(
  jpegBytes: Uint8Array,
  width: number,
  height: number,
  edits?: ExportEdits,
): Uint8Array {
  if (jpegBytes.length < 4 || jpegBytes[0] !== 0xff || jpegBytes[1] !== 0xd8) {
    return jpegBytes;
  }

  const leading: Uint8Array[] = [];
  let offset = 2;

  while (offset + 4 <= jpegBytes.length && jpegBytes[offset] === 0xff) {
    let markerPos = offset + 1;
    while (markerPos < jpegBytes.length && jpegBytes[markerPos] === 0xff) markerPos++;
    if (markerPos + 2 >= jpegBytes.length) break;
    const marker = jpegBytes[markerPos]!;
    if (marker === 0xda || marker === 0xd9 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      break;
    }
    const segLen = (jpegBytes[markerPos + 1]! << 8) | jpegBytes[markerPos + 2]!;
    const segEnd = markerPos + 1 + segLen;
    if (segLen < 2 || segEnd > jpegBytes.length) return jpegBytes;

    if (marker === 0xe0) {
      // Preserve JFIF APP0 immediately after SOI
      leading.push(jpegBytes.subarray(offset, segEnd));
      offset = segEnd;
      continue;
    }
    if (marker === 0xe1) {
      const payloadStart = markerPos + 3;
      const isExif =
        payloadStart + EXIF_APP1_PREFIX.length <= segEnd &&
        EXIF_APP1_PREFIX.every((b, idx) => jpegBytes[payloadStart + idx] === b);
      if (isExif) {
        // Drop any stale EXIF APP1 before inserting updated orientation & dimensions
        offset = segEnd;
        continue;
      }
    }
    break;
  }

  const exifApp1 = buildOrientedExifApp1Segment(width, height, edits);
  const rest = jpegBytes.subarray(offset);
  let totalLen = 2 + exifApp1.length + rest.length;
  for (const seg of leading) totalLen += seg.length;

  const result = new Uint8Array(totalLen);
  result[0] = 0xff;
  result[1] = 0xd8;
  let cursor = 2;
  for (const seg of leading) {
    result.set(seg, cursor);
    cursor += seg.length;
  }
  result.set(exifApp1, cursor);
  cursor += exifApp1.length;
  result.set(rest, cursor);
  return result;
}

async function encodeOrientedJpeg(
  canvas: OffscreenCanvas | HTMLCanvasElement,
  width: number,
  height: number,
  edits: ExportEdits,
): Promise<Blob> {
  const rawBlob = await encodeSurfaceToJpeg(canvas, 0.95);
  const rawBytes = new Uint8Array(await rawBlob.arrayBuffer());
  const withExif = injectOrientedExifApp1(rawBytes, width, height, edits);
  return withExif === rawBytes ? rawBlob : new Blob([withExif as BlobPart], { type: "image/jpeg" });
}

function describeEdits(
  fileName: string,
  { whiteBalance, backgroundBlurApplied }: Pick<EnhancementMetrics, "whiteBalance" | "backgroundBlurApplied">,
  crop: ExportEdits["crop"],
): ExportEdits {
  const gain = (value: number) => Number(value.toFixed(4));
  return {
    app: "RinkRank",
    v: 1,
    source: stripFinderPrefix(fileName),
    crop,
    whiteBalance: {
      red: gain(whiteBalance.gr), green: gain(whiteBalance.gg), blue: gain(whiteBalance.gb),
    },
    toneBalanced: true,
    backgroundBlur: backgroundBlurApplied,
  };
}

async function enhancedJpeg(
  source: EnhancementSource,
): Promise<Omit<EnhancedPickResult, "file"> & { blob: Blob }> {
  const file = source.original instanceof File ? source.original : await source.original.getFile();
  if (!isSameFile(source, { fileSize: file.size, lastModified: file.lastModified })) {
    throw new Error("Original missing or changed. Reopen the source folder.");
  }
  const surface = isRawFileName(file.name)
    ? await decodeRawToSurface(file)
    : await inspectPhotoContainer(file, file.name).then(({ previewBlob, previewHasOwnOrientation, exif }) =>
      drawOrientedImage(previewBlob, previewHasOwnOrientation ? 1 : exif.orientation));
  const { canvas, ctx } = surface;
  try {
    // Measure rink neutrals on the full frame before any tight crop removes the ice surface.
    const fullFrame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const decision = source.cropDecision ?? (source.crop
      ? computeSmartCrop(source.crop, canvas.width, canvas.height)
      : null);

    if (decision?.applied) {
      const crop = normalizedRectToPixelRect(
        decision.rect,
        canvas.width,
        canvas.height,
      );
      const { sx, sy, sw, sh } = crop;
      const round = (value: number) => Number(value.toFixed(5));
      if (sw < canvas.width || sh < canvas.height) {
        const target = createCanvasSurface(sw, sh);
        try {
          let metrics: Pick<EnhancementMetrics, "whiteBalance" | "backgroundBlurApplied">;
          if (source.blurSubject) {
            metrics = enhanceFramePixels(
              fullFrame.data, canvas.width, canvas.height, decision.rect, source.eyeBox, source.blurSubject,
            );
            target.ctx.putImageData(fullFrame, -sx, -sy);
          } else {
            const cropped = ctx.getImageData(sx, sy, sw, sh);
            const eyes = eyeRegion(source.eyeBox, canvas.width, canvas.height, crop);
            const whiteBalance = measureRinkWhiteBalance(fullFrame.data);
            metrics = { whiteBalance, backgroundBlurApplied: false };
            rebalancePixels(cropped.data, whiteBalance, eyes && {
              ...eyes, sx: eyes.sx - sx, sy: eyes.sy - sy, stride: sw,
            });
            target.ctx.putImageData(cropped, 0, 0);
          }
          const edits = describeEdits(file.name, metrics, {
            x: round(sx / canvas.width),
            y: round(sy / canvas.height),
            width: round(sw / canvas.width),
            height: round(sh / canvas.height),
            profile: decision.profile,
            mode: source.crop?.mode ?? null,
            aggressiveness: source.crop ? source.crop.aggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS : null,
            adjustment: source.crop ? source.crop.cropAdjustment ?? 0 : null,
          });
          return {
            blob: await encodeOrientedJpeg(target.canvas, sw, sh, edits),
            edits,
            cropped: true,
            panoramic: decision.profile === "panoramic_action",
          };
        } finally {
          target.canvas.width = 0;
        }
      }
    }

    const metrics = enhanceFramePixels(
      fullFrame.data, canvas.width, canvas.height, null, source.eyeBox, source.blurSubject,
    );
    ctx.putImageData(fullFrame, 0, 0);
    const edits = describeEdits(file.name, metrics, null);
    return {
      blob: await encodeOrientedJpeg(canvas, canvas.width, canvas.height, edits),
      edits,
      cropped: false,
      panoramic: false,
    };
  } finally {
    canvas.width = 0;
  }
}

async function availableName(dir: FileSystemDirectoryHandle, source: EnhancementSource): Promise<string> {
  // Keep roster names out of shareable copies.
  const rank = String(source.rank).padStart(4, "0");
  const stem = stripFinderPrefix(source.original.name).replace(/\.[^.]+$/, "");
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

export async function enhancePick(
  source: EnhancementSource,
  destination: FileSystemDirectoryHandle,
  options?: { organizePanoramicSubfolders?: boolean },
): Promise<EnhancedPickResult> {
  const { blob, ...result } = await enhancedJpeg(source);
  const folder = options?.organizePanoramicSubfolders
    ? (result.panoramic ? "Panoramic" : "Standard")
    : null;
  const targetDir = folder ? await destination.getDirectoryHandle(folder, { create: true }) : destination;
  const name = await availableName(targetDir, source);
  await writeChunksToNewFile(targetDir, name, [blob]);
  return { ...result, file: folder ? `${folder}/${name}` : name };
}
