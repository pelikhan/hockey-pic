import { describe, expect, it, vi } from "vitest";
import {
  computeFastFingerprint,
  defaultExifMetadata,
  inspectPhotoContainer,
  parseTiffExifBuffer,
} from "../src/lib/canonContainer.ts";
import {
  assignBursts,
  scanDirectoryHandle,
  scanFileList,
} from "../src/lib/sdScanner.ts";
import {
  computeLayer1MetricsFromRgba,
  decodeAndMeasureBlob,
  hammingDistanceHex,
} from "../src/lib/imageMetrics.ts";
import { handleMetricsWorkerRequest } from "../src/workers/metricsWorker.ts";
import { saveDirectoryHandle } from "../src/lib/storage";
import { resolveAssetBlob } from "../src/pipeline/phasePipeline";
import {
  discoverAssetsFromFiles,
  resolveLoupeFullResolution,
  resolveLoupeOriginal,
  resolvePhotoDisplayBlob,
} from "../src/pipeline/pipelineController";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  type PhotoRecord,
} from "../src/types.ts";

/* ---------------- Binary Fixture Builders ---------------- */

function concatBytes(...chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((acc, c) => acc + c.length, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.length;
  }
  return out;
}

function hexToBytes(hex: string): Uint8Array {
  const clean = hex.replace(/[^0-9a-fA-F]/g, "");
  const out = new Uint8Array(clean.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(clean.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function makeIsoBox(type: string, payload: Uint8Array, useLargeSize = false): Uint8Array {
  if (useLargeSize) {
    const total = 16 + payload.length;
    const out = new Uint8Array(total);
    const view = new DataView(out.buffer);
    view.setUint32(0, 1, false);
    for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
    view.setBigUint64(8, BigInt(total), false);
    out.set(payload, 16);
    return out;
  }
  const total = 8 + payload.length;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, total, false);
  for (let i = 0; i < 4; i++) out[4 + i] = type.charCodeAt(i);
  out.set(payload, 8);
  return out;
}

function makeUuidBox(uuidHex: string, payload: Uint8Array): Uint8Array {
  return makeIsoBox("uuid", concatBytes(hexToBytes(uuidHex), payload));
}

function buildMinimalJpeg(options?: {
  width?: number;
  height?: number;
  exifTiff?: Uint8Array;
  xmpPayload?: boolean;
  bodyBytes?: number;
}): Uint8Array {
  const width = options?.width ?? 1920;
  const height = options?.height ?? 1280;
  const segments: Uint8Array[] = [new Uint8Array([0xff, 0xd8])];

  if (options?.exifTiff) {
    const exifHeader = new Uint8Array([0x45, 0x78, 0x69, 0x66, 0x00, 0x00]);
    const segLen = 2 + exifHeader.length + options.exifTiff.length;
    const seg = new Uint8Array(2 + segLen);
    seg[0] = 0xff;
    seg[1] = 0xe1;
    new DataView(seg.buffer).setUint16(2, segLen, false);
    seg.set(exifHeader, 4);
    seg.set(options.exifTiff, 10);
    segments.push(seg);
  }

  if (options?.xmpPayload) {
    const xmpSig = new TextEncoder().encode("http://ns.adobe.com/xap/1.0/\0<x:xmpmeta/>");
    const segLen = 2 + xmpSig.length;
    const seg = new Uint8Array(2 + segLen);
    seg[0] = 0xff;
    seg[1] = 0xe1;
    new DataView(seg.buffer).setUint16(2, segLen, false);
    seg.set(xmpSig, 4);
    segments.push(seg);
  }

  // SOF0 marker (0xFFC0)
  const sof = new Uint8Array(2 + 17);
  const sv = new DataView(sof.buffer);
  sof[0] = 0xff;
  sof[1] = 0xc0;
  sv.setUint16(2, 17, false);
  sof[4] = 8;
  sv.setUint16(5, height, false);
  sv.setUint16(7, width, false);
  sof[9] = 3;
  segments.push(sof);

  // SOS + scan payload + EOI
  const body = new Uint8Array(options?.bodyBytes ?? 128);
  body.fill(0x5a);
  segments.push(new Uint8Array([0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00]));
  segments.push(body);
  segments.push(new Uint8Array([0xff, 0xd9]));

  return concatBytes(...segments);
}

function buildIfd0Cmt1Tiff(options: {
  littleEndian?: boolean;
  model: string;
  orientation: number;
  dateTime?: string;
}): Uint8Array {
  const le = options.littleEndian ?? true;
  const modelBytes = new TextEncoder().encode(`${options.model}\0`);
  const dtBytes = options.dateTime
    ? new TextEncoder().encode(`${options.dateTime}\0`)
    : null;
  const entryCount = dtBytes ? 3 : 2;
  const entriesEnd = 8 + 2 + entryCount * 12 + 4;
  const modelOff = entriesEnd;
  const dtOff = modelOff + modelBytes.length + (modelBytes.length % 2);
  const totalLen = dtBytes ? dtOff + dtBytes.length : modelOff + modelBytes.length;

  const buf = new ArrayBuffer(totalLen + 4);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  bytes[0] = le ? 0x49 : 0x4d;
  bytes[1] = le ? 0x49 : 0x4d;
  view.setUint16(2, 42, le);
  view.setUint32(4, 8, le);
  view.setUint16(8, entryCount, le);

  let ePos = 10;
  // Model (0x0110)
  view.setUint16(ePos, 0x0110, le);
  view.setUint16(ePos + 2, 2, le);
  view.setUint32(ePos + 4, modelBytes.length, le);
  view.setUint32(ePos + 8, modelOff, le);
  bytes.set(modelBytes, modelOff);
  ePos += 12;

  // Orientation (0x0112)
  view.setUint16(ePos, 0x0112, le);
  view.setUint16(ePos + 2, 3, le);
  view.setUint32(ePos + 4, 1, le);
  view.setUint16(ePos + 8, options.orientation, le);
  ePos += 12;

  if (dtBytes) {
    view.setUint16(ePos, 0x0132, le);
    view.setUint16(ePos + 2, 2, le);
    view.setUint32(ePos + 4, dtBytes.length, le);
    view.setUint32(ePos + 8, dtOff, le);
    bytes.set(dtBytes, dtOff);
    ePos += 12;
  }

  view.setUint32(ePos, 0, le);
  return bytes;
}

function buildExifCmt2Tiff(options: {
  littleEndian?: boolean;
  exposureNum: number;
  exposureDen: number;
  fNum: number;
  fDen: number;
  iso: number;
  dateTimeOriginal: string;
  subSecOriginal: string;
  focalNum: number;
  focalDen: number;
}): Uint8Array {
  const le = options.littleEndian ?? true;
  const dtBytes = new TextEncoder().encode(`${options.dateTimeOriginal}\0`);
  const subBytes = new TextEncoder().encode(`${options.subSecOriginal}\0`);
  const entryCount = 6;
  const dataStart = 8 + 2 + entryCount * 12 + 4; // 86

  const buf = new ArrayBuffer(dataStart + 64);
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  bytes[0] = le ? 0x49 : 0x4d;
  bytes[1] = le ? 0x49 : 0x4d;
  view.setUint16(2, 42, le);
  view.setUint32(4, 8, le);
  view.setUint16(8, entryCount, le);

  let ePos = 10;
  let dPos = dataStart;

  // ExposureTime 0x829A
  view.setUint16(ePos, 0x829a, le);
  view.setUint16(ePos + 2, 5, le);
  view.setUint32(ePos + 4, 1, le);
  view.setUint32(ePos + 8, dPos, le);
  view.setUint32(dPos, options.exposureNum, le);
  view.setUint32(dPos + 4, options.exposureDen, le);
  dPos += 8;
  ePos += 12;

  // FNumber 0x829D
  view.setUint16(ePos, 0x829d, le);
  view.setUint16(ePos + 2, 5, le);
  view.setUint32(ePos + 4, 1, le);
  view.setUint32(ePos + 8, dPos, le);
  view.setUint32(dPos, options.fNum, le);
  view.setUint32(dPos + 4, options.fDen, le);
  dPos += 8;
  ePos += 12;

  // ISO 0x8827
  view.setUint16(ePos, 0x8827, le);
  view.setUint16(ePos + 2, 3, le);
  view.setUint32(ePos + 4, 1, le);
  view.setUint16(ePos + 8, options.iso, le);
  ePos += 12;

  // DateTimeOriginal 0x9003
  view.setUint16(ePos, 0x9003, le);
  view.setUint16(ePos + 2, 2, le);
  view.setUint32(ePos + 4, dtBytes.length, le);
  view.setUint32(ePos + 8, dPos, le);
  bytes.set(dtBytes, dPos);
  dPos += dtBytes.length + (dtBytes.length % 2);
  ePos += 12;

  // FocalLength 0x920A
  view.setUint16(ePos, 0x920a, le);
  view.setUint16(ePos + 2, 5, le);
  view.setUint32(ePos + 4, 1, le);
  view.setUint32(ePos + 8, dPos, le);
  view.setUint32(dPos, options.focalNum, le);
  view.setUint32(dPos + 4, options.focalDen, le);
  dPos += 8;
  ePos += 12;

  // SubSecTimeOriginal 0x9291 (inline if <= 4 bytes)
  view.setUint16(ePos, 0x9291, le);
  view.setUint16(ePos + 2, 2, le);
  view.setUint32(ePos + 4, subBytes.length, le);
  if (subBytes.length <= 4) {
    bytes.set(subBytes, ePos + 8);
  } else {
    view.setUint32(ePos + 8, dPos, le);
    bytes.set(subBytes, dPos);
  }
  ePos += 12;

  view.setUint32(ePos, 0, le);
  return bytes;
}

function buildFullTiffWithExifAndPreview(options: {
  littleEndian: boolean;
  useJpegInterchangeTags?: boolean;
  model: string;
  orientation: number;
  iso: number;
  exposureDenom: number;
  fNumberTenths: number;
  focalMm: number;
  dateTimeOriginal: string;
  subSecOriginal: string;
  embeddedJpeg?: Uint8Array;
}): Uint8Array {
  const le = options.littleEndian;
  const modelBytes = new TextEncoder().encode(`${options.model}\0`);
  const dtBytes = new TextEncoder().encode(`${options.dateTimeOriginal}\0`);
  const subBytes = new TextEncoder().encode(`${options.subSecOriginal}\0`);

  const buf = new ArrayBuffer(512 + (options.embeddedJpeg?.length ?? 0));
  const view = new DataView(buf);
  const bytes = new Uint8Array(buf);

  bytes[0] = le ? 0x49 : 0x4d;
  bytes[1] = le ? 0x49 : 0x4d;
  view.setUint16(2, 42, le);
  view.setUint32(4, 8, le);

  const hasPreview = Boolean(options.embeddedJpeg);
  const ifd0Count = hasPreview ? 5 : 3;
  view.setUint16(8, ifd0Count, le);

  let ePos = 10;
  const writeShortOrLongInline = (pos: number, type: number, val: number) => {
    if (type === 3) {
      view.setUint16(pos, val, le);
    } else {
      view.setUint32(pos, val, le);
    }
  };

  const addEntry = (
    tag: number,
    type: number,
    count: number,
    valOrOff: number,
  ) => {
    view.setUint16(ePos, tag, le);
    view.setUint16(ePos + 2, type, le);
    view.setUint32(ePos + 4, count, le);
    writeShortOrLongInline(ePos + 8, type, valOrOff);
    ePos += 12;
  };

  const modelOffset = 120;
  const exifIfdOffset = 160;
  const previewOffset = 380;

  addEntry(0x0110, 2, modelBytes.length, modelOffset);
  addEntry(0x0112, 3, 1, options.orientation);
  if (hasPreview && options.embeddedJpeg) {
    if (options.useJpegInterchangeTags) {
      addEntry(0x0201, 4, 1, previewOffset);
      addEntry(0x0202, 4, 1, options.embeddedJpeg.length);
    } else {
      addEntry(0x0111, 4, 1, previewOffset);
      addEntry(0x0117, 4, 1, options.embeddedJpeg.length);
    }
  }
  addEntry(0x8769, 4, 1, exifIfdOffset);
  view.setUint32(ePos, 0, le);

  bytes.set(modelBytes, modelOffset);

  // ExifIFD @ 160
  view.setUint16(exifIfdOffset, 6, le);
  ePos = exifIfdOffset + 2;
  const ratStart = 260;

  addEntry(0x829a, 5, 1, ratStart);
  view.setUint32(ratStart, 1, le);
  view.setUint32(ratStart + 4, options.exposureDenom, le);

  addEntry(0x829d, 5, 1, ratStart + 8);
  view.setUint32(ratStart + 8, options.fNumberTenths, le);
  view.setUint32(ratStart + 12, 10, le);

  addEntry(0x8827, 3, 1, options.iso);
  addEntry(0x9003, 2, dtBytes.length, ratStart + 16);
  bytes.set(dtBytes, ratStart + 16);

  addEntry(0x920a, 5, 1, ratStart + 40);
  view.setUint32(ratStart + 40, options.focalMm, le);
  view.setUint32(ratStart + 44, 1, le);

  view.setUint16(ePos, 0x9291, le);
  view.setUint16(ePos + 2, 2, le);
  view.setUint32(ePos + 4, subBytes.length, le);
  bytes.set(subBytes.subarray(0, 4), ePos + 8);
  ePos += 12;
  view.setUint32(ePos, 0, le);

  if (options.embeddedJpeg) {
    bytes.set(options.embeddedJpeg, previewOffset);
    return bytes.subarray(0, previewOffset + options.embeddedJpeg.length);
  }
  return bytes.subarray(0, 340);
}

/* ---------------- Synthetic RGBA Test Frame Builders ---------------- */

function createHockeyRgbaFrame(options: {
  width?: number;
  height?: number;
  blurRadius?: number;
  panningBackground?: boolean;
  softBackground?: boolean;
  obstruction?: { edge: "left" | "right" | "bottom"; depth: number; crisp?: boolean };
  iceSpray?: boolean;
  exposureMode?: "bright_ice" | "eos7d_protect_highlights" | "blown_white" | "crushed_dark";
  skaterShiftX?: number;
}): { rgba: Uint8ClampedArray; width: number; height: number } {
  const width = options.width ?? 240;
  const height = options.height ?? 160;
  const rgba = new Uint8ClampedArray(width * height * 4);
  const mode = options.exposureMode ?? "bright_ice";
  const shiftX = options.skaterShiftX ?? 0;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y * width + x) * 4;
      let r: number;
      let g: number;
      let b: number;

      if (mode === "blown_white") {
        r = 255;
        g = 255;
        b = 255;
      } else if (mode === "crushed_dark") {
        r = 6;
        g = 7;
        b = 9;
      } else {
        // Upper arena stands vs bright white ice sheet
        const standsBoundary =
          mode === "eos7d_protect_highlights"
            ? Math.floor(height * 0.52)
            : Math.floor(height * 0.26);

        if (options.softBackground) {
          const level = 112 +
            65 * Math.sin(28 * x / width + 2 * y / height) * Math.sin(12 * y / height) +
            24 * Math.cos(23 * y / height);
          r = g = b = level;
        } else if (y < standsBoundary) {
          if (options.panningBackground) {
            // Horizontal streaks only (gy >> gx)
            const band = ((y >> 2) & 1) === 0 ? 48 : 22;
            r = band;
            g = band + 6;
            b = band + 16;
          } else {
            const checker = (((x >> 3) ^ (y >> 3)) & 1) === 0 ? 44 : 26;
            r = checker;
            g = checker + 4;
            b = checker + 10;
          }
        } else {
          // Unclipped white hockey ice L ~ 218..234
          r = 216;
          g = 224;
          b = 236;
        }

        // Foreground skater in North Stars navy (#162d59) with crisp white #14 stripes/detail
        const sx0 = Math.floor(width * 0.38) + shiftX;
        const sx1 = Math.floor(width * 0.62) + shiftX;
        const sy0 = Math.floor(height * 0.22);
        const sy1 = Math.floor(height * 0.82);

        if (x >= sx0 && x < sx1 && y >= sy0 && y < sy1) {
          r = 22;
          g = 45;
          b = 89;

          // Crisp high-frequency white jersey number / equipment edges inside subject
          const relX = x - sx0;
          const relY = y - sy0;
          if (
            relX >= 12 &&
            relX <= sx1 - sx0 - 12 &&
            relY >= 14 &&
            relY <= sy1 - sy0 - 18 &&
            (((relX >> 1) + (relY >> 1)) % 3 === 0)
          ) {
            r = 242;
            g = 244;
            b = 248;
          }
        }

        // High-frequency ice spray highlights in lower third
        if (options.iceSpray && y >= Math.floor(height * 0.66)) {
          if (x >= Math.floor(width * 0.22) && x <= Math.floor(width * 0.72)) {
            if (((x * 17 + y * 31) % 7) === 0) {
              r = 250;
              g = 252;
              b = 255;
            } else if (((x * 17 + y * 31) % 7) === 1) {
              r = 148;
              g = 162;
              b = 180;
            }
          }
        }
      }

      if (options.obstruction) {
        const { edge, depth, crisp } = options.obstruction;
        const distance =
          edge === "bottom" ? 1 - y / height : edge === "right" ? 1 - x / width : x / width;
        const along = edge === "bottom" ? x / width : y / height;
        const boundary = depth + 0.03 * Math.sin(5 * along);
        const opacity = crisp
          ? Number(distance < boundary)
          : 1 / (1 + Math.exp(55 * (distance - boundary)));
        const shade = 30 + 8 * Math.sin(10 * along) + (x * 13 + y * 7) % 11;
        r += (shade - r) * opacity;
        g += (shade - g) * opacity;
        b += (shade + 15 - b) * opacity;
      }

      rgba[idx] = r;
      rgba[idx + 1] = g;
      rgba[idx + 2] = b;
      rgba[idx + 3] = 255;
    }
  }

  const rad = options.blurRadius ?? 0;
  if (rad > 0) {
    // Two-pass separable box blur approximating strong out-of-focus / motion blur
    let current = rgba;
    for (let pass = 0; pass < 2; pass++) {
      const horiz = new Uint8ClampedArray(current.length);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          let sr = 0;
          let sg = 0;
          let sb = 0;
          let c = 0;
          for (let dx = -rad; dx <= rad; dx++) {
            const nx = Math.max(0, Math.min(width - 1, x + dx));
            const p = (y * width + nx) * 4;
            sr += current[p]!;
            sg += current[p + 1]!;
            sb += current[p + 2]!;
            c++;
          }
          const dst = (y * width + x) * 4;
          horiz[dst] = Math.round(sr / c);
          horiz[dst + 1] = Math.round(sg / c);
          horiz[dst + 2] = Math.round(sb / c);
          horiz[dst + 3] = 255;
        }
      }

      const vert = new Uint8ClampedArray(current.length);
      for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
          let sr = 0;
          let sg = 0;
          let sb = 0;
          let c = 0;
          for (let dy = -rad; dy <= rad; dy++) {
            const ny = Math.max(0, Math.min(height - 1, y + dy));
            const p = (ny * width + x) * 4;
            sr += horiz[p]!;
            sg += horiz[p + 1]!;
            sb += horiz[p + 2]!;
            c++;
          }
          const dst = (y * width + x) * 4;
          vert[dst] = Math.round(sr / c);
          vert[dst + 1] = Math.round(sg / c);
          vert[dst + 2] = Math.round(sb / c);
          vert[dst + 3] = 255;
        }
      }
      current = vert;
    }
    return { rgba: current, width, height };
  }

  return { rgba, width, height };
}

/* ---------------- Test Suites ---------------- */

describe("canonContainer — Fast Fingerprint & Binary Container Inspection", () => {
  it("pairs EXIF dates with their own subsecond and offset tags", () => {
    const makeTiff = (entries: Array<[number, string]>): ArrayBuffer => {
      const encoder = new TextEncoder();
      const encoded = entries.map(([, value]) => encoder.encode(`${value}\0`));
      const dataStart = 8 + 2 + entries.length * 12 + 4;
      const buffer = new ArrayBuffer(dataStart + encoded.reduce((sum, value) => sum + value.length, 0));
      const view = new DataView(buffer);
      const bytes = new Uint8Array(buffer);
      bytes.set([0x49, 0x49]);
      view.setUint16(2, 42, true);
      view.setUint32(4, 8, true);
      view.setUint16(8, entries.length, true);
      let dataOffset = dataStart;
      entries.forEach(([tag], index) => {
        const pos = 10 + index * 12;
        const value = encoded[index]!;
        view.setUint16(pos, tag, true);
        view.setUint16(pos + 2, 2, true);
        view.setUint32(pos + 4, value.length, true);
        if (value.length <= 4) {
          bytes.set(value, pos + 8);
        } else {
          view.setUint32(pos + 8, dataOffset, true);
          bytes.set(value, dataOffset);
          dataOffset += value.length;
        }
      });
      return buffer;
    };

    const original = parseTiffExifBuffer(makeTiff([
      [0x9003, "2026:12:31 18:42:12"],
      [0x9291, "08"],
      [0x9011, "+05:30"],
      [0x9292, "99"],
      [0x9012, "-04:00"],
    ]));
    expect(original.captureTime).toEqual({
      timestampMs: Date.UTC(2026, 11, 31, 13, 12, 12, 80),
      source: "exif_original",
      precisionMs: 10,
      confidence: "high",
      originalValue: "2026:12:31 18:42:12",
      subsecondValue: "08",
      utcOffsetMinutes: 330,
    });
    expect(original.captureTimeMs).toBe(original.captureTime?.timestampMs);

    const digitized = parseTiffExifBuffer(makeTiff([
      [0x9004, "2026:12:31 18:42:12"],
      [0x9291, "99"],
      [0x9011, "+05:30"],
      [0x9292, "0008"],
      [0x9012, "-04:00"],
    ]));
    expect(digitized.captureTime).toMatchObject({
      timestampMs: Date.UTC(2026, 11, 31, 22, 42, 12),
      source: "exif_digitized",
      precisionMs: 0.1,
      subsecondValue: "0008",
      utcOffsetMinutes: -240,
    });

    const unpaired = parseTiffExifBuffer(makeTiff([
      [0x9003, "2026:12:31 18:42:12"],
      [0x9292, "99"],
      [0x9010, "+05:30"],
    ]));
    expect(unpaired.captureTime).toEqual({
      timestampMs: Date.UTC(2026, 11, 31, 18, 42, 12),
      source: "exif_original",
      precisionMs: 1000,
      confidence: "high",
      originalValue: "2026:12:31 18:42:12",
    });

    const invalidOriginal = parseTiffExifBuffer(makeTiff([
      [0x9003, "2026:02:31 18:42:12"],
      [0x9004, "2026:03:01 18:42:12"],
    ]));
    expect(invalidOriginal.captureTime).toMatchObject({
      source: "exif_digitized",
      timestampMs: Date.UTC(2026, 2, 1, 18, 42, 12),
      precisionMs: 1000,
    });
  });
  it("computes fast fingerprints reading only first 4KB and last 4KB slices", async () => {
    const bigPayload = new Uint8Array(128 * 1024);
    bigPayload.fill(0x33);
    bigPayload[12] = 0xaa;
    bigPayload[bigPayload.length - 9] = 0xee;

    const blob = new Blob([bigPayload.buffer as ArrayBuffer]);
    const sliceRanges: Array<[number, number]> = [];
    const origSlice = blob.slice.bind(blob);
    vi.spyOn(blob, "slice").mockImplementation((start?: number, end?: number, contentType?: string) => {
      sliceRanges.push([start ?? 0, end ?? blob.size]);
      return origSlice(start, end, contentType);
    });

    const fp1 = await computeFastFingerprint(blob, "DCIM/100CANON/IMG_0001.CR3", 1700000000000);
    expect(fp1).toMatch(/^[0-9a-f]{32}$/);
    expect(sliceRanges).toEqual([
      [0, 4096],
      [bigPayload.length - 4096, bigPayload.length],
    ]);

    // Mutating middle byte (outside head 4KB / tail 4KB) keeps fast slice fingerprint identical,
    // while mutating tail or metadata produces a distinct fingerprint.
    const mutatedTail = new Uint8Array(bigPayload);
    mutatedTail[mutatedTail.length - 1] = 0x99;
    const fp2 = await computeFastFingerprint(
      new Blob([mutatedTail.buffer as ArrayBuffer]),
      "DCIM/100CANON/IMG_0001.CR3",
      1700000000000,
    );
    expect(fp2).not.toBe(fp1);
  });

  it("parses Canon .CR3 ISOBMFF boxes (ftypcrx , moov CMT1/CMT2, 64-bit largesize, PRVW UUID)", async () => {
    const ftyp = makeIsoBox(
      "ftyp",
      new TextEncoder().encode("crx \x00\x00\x00\x01crx isom"),
    );

    const cmt1 = makeIsoBox(
      "CMT1",
      buildIfd0Cmt1Tiff({
        model: "Canon EOS R7",
        orientation: 6,
        dateTime: "2026:11:21 15:42:10",
      }),
    );
    const cmt2 = makeIsoBox(
      "CMT2",
      buildExifCmt2Tiff({
        exposureNum: 1,
        exposureDen: 1250,
        fNum: 28,
        fDen: 10,
        iso: 3200,
        dateTimeOriginal: "2026:11:21 15:42:10",
        subSecOriginal: "37",
        focalNum: 135,
        focalDen: 1,
      }),
    );
    const canonExifUuid = makeUuidBox(
      "85c0b687-820f-11e0-8111-f4ce462b6a48",
      concatBytes(cmt1, cmt2),
    );
    const moov = makeIsoBox("moov", canonExifUuid);

    const previewJpeg = buildMinimalJpeg({ width: 1620, height: 1080, bodyBytes: 240 });
    // Canon PRVW header: 8-byte prefix inside UUID + PRVW box with 16-byte Canon metadata before JPEG
    const prvwMeta = new Uint8Array(16);
    const pmv = new DataView(prvwMeta.buffer);
    pmv.setUint16(6, 1620, false);
    pmv.setUint16(8, 1080, false);
    pmv.setUint32(12, previewJpeg.length, false);
    const prvwBox = makeIsoBox("PRVW", concatBytes(prvwMeta, previewJpeg));
    const uuidPrefix = new Uint8Array([0, 0, 0, 0, 0, 0, 0, 1]);
    const previewUuid = makeUuidBox(
      "eaf42b5e-1c98-4b88-b9fb-b7dc406e4d16",
      concatBytes(uuidPrefix, prvwBox),
    );

    // 64-bit largesize===1 mdat box representing raw sensor payload
    const mdat = makeIsoBox("mdat", new Uint8Array(512), true);

    const cr3Bytes = concatBytes(ftyp, moov, previewUuid, mdat);
    const cr3Blob = new Blob([cr3Bytes.buffer as ArrayBuffer]);

    const info = await inspectPhotoContainer(cr3Blob, "IMG_4012.CR3");
    expect(info.kind).toBe("cr3");
    expect(info.exif.cameraModel).toBe("Canon EOS R7");
    expect(info.exif.orientation).toBe(6);
    expect(info.exif.exposureTimeSec).toBeCloseTo(1 / 1250, 7);
    expect(info.exif.shutterLabel).toBe("1/1250");
    expect(info.exif.fNumber).toBe(2.8);
    expect(info.exif.iso).toBe(3200);
    expect(info.exif.focalLengthMm).toBe(135);
    expect(info.exif.captureTimeMs).toBe(Date.UTC(2026, 10, 21, 15, 42, 10) + 370);
    expect(info.exif.width).toBe(1620);
    expect(info.exif.height).toBe(1080);
    expect(info.previewHasOwnOrientation).toBe(false);
    expect(info.previewByteLength).toBe(previewJpeg.length);

    const extractedBytes = new Uint8Array(await info.previewBlob.arrayBuffer());
    expect(extractedBytes[0]).toBe(0xff);
    expect(extractedBytes[1]).toBe(0xd8);
    expect(extractedBytes[extractedBytes.length - 2]).toBe(0xff);
    expect(extractedBytes[extractedBytes.length - 1]).toBe(0xd9);
    expect(extractedBytes.length).toBe(previewJpeg.length);
  });

  it("prefers a full-resolution CR3 JPEG over the smaller PRVW image", async () => {
    const preview = buildMinimalJpeg({ width: 1620, height: 1080 });
    const full = buildMinimalJpeg({ width: 6720, height: 4480 });
    const ftyp = makeIsoBox("ftyp", new TextEncoder().encode("crx "));
    const uuid = makeUuidBox(
      "eaf42b5e1c984b88b9fbb7dc406e4d16",
      makeIsoBox("PRVW", preview),
    );
    const raw = new Blob([concatBytes(ftyp, uuid, makeIsoBox("mdat", full)).slice()]);
    const inspection = await inspectPhotoContainer(raw, "full-resolution.CR3");
    expect(await inspection.previewBlob.arrayBuffer()).toEqual(full.slice().buffer);
    expect(inspection.exif).toMatchObject({ width: 6720, height: 4480 });
  });

  it("parses Canon .CR2 containers in both Little-Endian (II*\\0) and Big-Endian (MM\\0*)", async () => {
    const previewJpeg = buildMinimalJpeg({ width: 2048, height: 1365, bodyBytes: 180 });

    // Little-endian CR2 using StripOffsets (0x0111) + StripByteCounts (0x0117)
    const cr2LeBytes = buildFullTiffWithExifAndPreview({
      littleEndian: true,
      useJpegInterchangeTags: false,
      model: "Canon EOS 7D Mark II",
      orientation: 1,
      iso: 2500,
      exposureDenom: 1000,
      fNumberTenths: 28,
      focalMm: 200,
      dateTimeOriginal: "2026:11:15 14:22:05",
      subSecOriginal: "08",
      embeddedJpeg: previewJpeg,
    });

    const leInfo = await inspectPhotoContainer(
      new Blob([cr2LeBytes.slice().buffer]),
      "0Q2A7930.CR2",
    );
    expect(leInfo.kind).toBe("cr2");
    expect(leInfo.exif.cameraModel).toBe("Canon EOS 7D Mark II");
    expect(leInfo.exif.shutterLabel).toBe("1/1000");
    expect(leInfo.exif.iso).toBe(2500);
    expect(leInfo.exif.focalLengthMm).toBe(200);
    expect(leInfo.exif.captureTimeMs).toBe(Date.UTC(2026, 10, 15, 14, 22, 5) + 80);
    expect(leInfo.previewByteLength).toBe(previewJpeg.length);

    // Big-endian CR2 using JPEGInterchangeFormat (0x0201) + (0x0202)
    const cr2BeBytes = buildFullTiffWithExifAndPreview({
      littleEndian: false,
      useJpegInterchangeTags: true,
      model: "Canon EOS-1D X Mark II",
      orientation: 8,
      iso: 4000,
      exposureDenom: 1600,
      fNumberTenths: 40,
      focalMm: 70,
      dateTimeOriginal: "2026:11:15 14:22:06",
      subSecOriginal: "5",
      embeddedJpeg: previewJpeg,
    });

    const beInfo = await inspectPhotoContainer(
      new Blob([cr2BeBytes.slice().buffer]),
      "IMG_9001.CR2",
    );
    expect(beInfo.kind).toBe("cr2");
    expect(beInfo.exif.cameraModel).toBe("Canon EOS-1D X Mark II");
    expect(beInfo.exif.orientation).toBe(8);
    expect(beInfo.exif.shutterLabel).toBe("1/1600");
    expect(beInfo.exif.fNumber).toBe(4);
    expect(beInfo.exif.captureTimeMs).toBe(Date.UTC(2026, 10, 15, 14, 22, 6) + 500);
    expect(beInfo.previewByteLength).toBe(previewJpeg.length);
  });

  it("parses .JPG APP1 Exif alongside secondary XMP APP1 segments and graceful PNG/HEIC fallbacks", async () => {
    const tiff = buildFullTiffWithExifAndPreview({
      littleEndian: true,
      model: "Canon EOS 7D Mark II",
      orientation: 1,
      iso: 5000,
      exposureDenom: 800,
      fNumberTenths: 28,
      focalMm: 135,
      dateTimeOriginal: "2026:11:15 05:44:39",
      subSecOriginal: "24",
    });

    const jpgBytes = buildMinimalJpeg({
      width: 5472,
      height: 3648,
      exifTiff: tiff,
      xmpPayload: true,
    });
    const jpgFile = new Blob([jpgBytes.buffer as ArrayBuffer], { type: "image/jpeg" });

    const parsedDirect = parseTiffExifBuffer(tiff.slice().buffer, 0);
    expect(parsedDirect.cameraModel).toBe("Canon EOS 7D Mark II");
    expect(parsedDirect.iso).toBe(5000);

    const info = await inspectPhotoContainer(jpgFile, "0Q2A7931.JPG");
    expect(info.kind).toBe("jpeg");
    expect(info.previewBlob).toBe(jpgFile);
    expect(info.previewHasOwnOrientation).toBe(true);
    expect(info.exif.width).toBe(5472);
    expect(info.exif.height).toBe(3648);
    expect(info.exif.shutterLabel).toBe("1/800");

    // HEIC graceful fallback
    const heicFtyp = makeIsoBox("ftyp", new TextEncoder().encode("heic\x00\x00\x00\x00mif1"));
    const heicBlob = new Blob([heicFtyp.buffer as ArrayBuffer]);
    const heicInfo = await inspectPhotoContainer(heicBlob, "IMG_0100.HEIC");
    expect(heicInfo.kind).toBe("heic");
    expect(heicInfo.previewBlob).toBe(heicBlob);
    expect(heicInfo.exif.orientation).toBe(1);
  });
});

describe("sdScanner — Directory Traversal, RAW+JPG Pairing, Rollover & Burst Sub-Clustering", () => {
  function mockFileHandle(name: string, size: number, lastModified: number): FileSystemFileHandle {
    const file = new File([new Uint8Array(size)], name, { lastModified });
    return {
      kind: "file",
      name,
      getFile: async () => file,
    } as unknown as FileSystemFileHandle;
  }

  function mockDirHandle(
    name: string,
    children: Array<FileSystemFileHandle | FileSystemDirectoryHandle>,
  ): FileSystemDirectoryHandle {
    return {
      kind: "directory",
      name,
      async *entries() {
        for (const child of children) {
          yield [child.name, child] as [
            string,
            FileSystemFileHandle | FileSystemDirectoryHandle,
          ];
        }
      },
      async *values() {
        for (const child of children) {
          yield child;
        }
      },
    } as unknown as FileSystemDirectoryHandle;
  }

  it("recursively scans DCIM, skips AppleDouble ._* / EOSMISC / MISC / dot-dirs, pairs RAW+JPG, and preserves 9999-rollover stems", async () => {
    const root = mockDirHandle("EOS_DIGITAL", [
      mockDirHandle(".Spotlight-V100", [mockFileHandle("Store-V2.JPG", 100, 1000)]),
      mockDirHandle(".fseventsd", [mockFileHandle("000001", 64, 1000)]),
      mockDirHandle("MISC", [mockFileHandle("AUTPRINT.MRK", 128, 1000)]),
      mockFileHandle(".DS_Store", 4096, 1000),
      mockDirHandle("DCIM", [
        mockDirHandle("EOSMISC", [mockFileHandle("M2100.CTG", 2048, 1000)]),
        mockDirHandle("101EOS7D", [
          mockFileHandle("._0Q2A0001.JPG", 4096, 1000),
          mockFileHandle("0Q2A0001.CR3", 28_000, 5000),
          mockFileHandle("0Q2A0001.JPG", 6_500, 5000),
          mockFileHandle("0Q2A0002.CR2", 24_000, 5100),
          mockFileHandle("0Q2A0002.THM", 1_024, 5100),
        ]),
        mockDirHandle("102EOS7D", [
          mockFileHandle("0Q2A0001.JPG", 6_700, 9000),
        ]),
      ]),
    ]);

    const progressCounts: number[] = [];
    const discovered = await scanDirectoryHandle(root, (n) => progressCounts.push(n));

    expect(discovered).toHaveLength(3);
    expect(progressCounts.length).toBeGreaterThan(0);

    // Paired RAW + JPG in 101EOS7D: prefer the JPG and keep only handles and metadata.
    const paired = discovered.find((a) => a.stemKey === "dcim/101eos7d/0q2a0001")!;
    expect(paired).toBeDefined();
    expect(paired.fileName).toBe("0Q2A0001.JPG");
    expect(paired.rawFileName).toBe("0Q2A0001.CR3");
    expect(paired.primaryHandle?.name).toBe("0Q2A0001.JPG");
    expect(paired.jpegHandle?.name).toBe("0Q2A0001.JPG");
    expect(paired.rawHandle?.name).toBe("0Q2A0001.CR3");
    expect(paired).toMatchObject({ rawFileSize: 28_000, rawLastModified: 5000 });
    expect(paired.fileSize).toBe(6_500);

    // Standalone RAW in 101EOS7D
    const rawOnly = discovered.find((a) => a.stemKey === "dcim/101eos7d/0q2a0002")!;
    expect(rawOnly).toBeDefined();
    expect(rawOnly.fileName).toBe("0Q2A0002.CR2");
    expect(rawOnly.rawFileName).toBe("0Q2A0002.CR2");
    expect(rawOnly.jpegFile).toBeUndefined();

    // Rollover 0Q2A0001.JPG in 102EOS7D does NOT collide with 101EOS7D/0Q2A0001.JPG
    const rollover = discovered.find((a) => a.stemKey === "dcim/102eos7d/0q2a0001")!;
    expect(rollover).toBeDefined();
    expect(rollover.id).not.toBe(paired.id);
    expect(rollover.fileSize).toBe(6_700);
  });

  it("keeps only handles and metadata for a 15,000-photo folder and opens originals on demand", async () => {
    const getFile = vi.fn(async () => new File(["test photo"], "original.JPG", { lastModified: 1000 }));
    const files = Array.from({ length: 15_000 }, (_, index) => ({
      kind: "file" as const,
      name: `IMG_${index}.JPG`,
      getFile,
    } as unknown as FileSystemFileHandle));
    const assets = await scanDirectoryHandle(mockDirHandle("Test card", files));
    expect(assets).toHaveLength(15_000);
    expect(assets.every(asset => asset.primaryHandle && !asset.primaryFile && !asset.jpegFile && !asset.rawFile)).toBe(true);
    expect(getFile).toHaveBeenCalledTimes(15_000);
    expect(await (await resolveAssetBlob(assets[0]!))?.text()).toBe("test photo");
    expect(getFile).toHaveBeenCalledTimes(15_001);
    getFile.mockResolvedValueOnce(new File(["changed"], "original.JPG", { lastModified: 1000 }));
    await expect(resolveAssetBlob(assets[0]!)).rejects.toThrow("Original missing or changed");
  });

  it("only opens the first requested photo groups, in filename order with RAW pairs", async () => {
    const tracks = (name: string) => {
      const file = mockFileHandle(name, 100, 1000);
      return { ...file, getFile: vi.fn(file.getFile) };
    };
    const ignored = tracks("IMG_10.JPG");
    const jpg = tracks("IMG_2.JPG");
    const raw = tracks("IMG_2.CR3");
    const first = tracks("IMG_1.JPG");
    const root = mockDirHandle("Test card", [ignored, jpg, raw, first]);
    const signal = new AbortController().signal;

    const assets = await scanDirectoryHandle(root, undefined, { maxPhotos: 2, signal });

    expect(assets.map(asset => asset.fileName)).toEqual(["IMG_1.JPG", "IMG_2.JPG"]);
    expect(assets[1]?.rawFileName).toBe("IMG_2.CR3");
    expect(raw.getFile).toHaveBeenCalledOnce();
    expect(ignored.getFile).not.toHaveBeenCalled();
  });

  it("pairs RAW+JPG and filters AppleDouble entries in scanFileList", async () => {
    const makeRelFile = (relPath: string, size: number) => {
      const name = relPath.split("/").pop()!;
      const f = new File([new Uint8Array(size)], name, { lastModified: 2000 });
      Object.defineProperty(f, "webkitRelativePath", { value: relPath });
      return f;
    };

    const assets = await scanFileList([
      makeRelFile("EOS_DIGITAL/DCIM/100CANON/._IMG_0010.CR3", 4096),
      makeRelFile("EOS_DIGITAL/DCIM/100CANON/IMG_0010.CR3", 25000),
      makeRelFile("EOS_DIGITAL/DCIM/100CANON/IMG_0010.JPG", 5500),
      makeRelFile("EOS_DIGITAL/.Trashes/501/IMG_0099.JPG", 5500),
    ]);

    expect(assets).toHaveLength(1);
    expect(assets[0]!.fileName).toBe("IMG_0010.JPG");
    expect(assets[0]!.rawFileName).toBe("IMG_0010.CR3");
    expect(assets[0]!.primaryFile?.name).toBe("IMG_0010.JPG");
    expect(assets[0]!.rawFile?.name).toBe("IMG_0010.CR3");
  });

  it("uses the original JPEG for Loupe review without replacing the cached preview or thumbnail", async () => {
    const jpeg = new File([buildMinimalJpeg({ width: 6000, height: 4000 }).slice()], "A.JPG");
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles(
      [new File(["raw"], "A.CR3"), jpeg],
      "review",
    );
    const photo = initialPhotos[0]!;
    const preview = new Blob(["analysis"]);
    const thumbnail = new Blob(["thumbnail"]);
    const cache = {
      previews: new Map([[photo.id, preview]]),
      thumbnails: new Map([[photo.id, thumbnail]]),
    };
    expect(await resolveLoupeOriginal(photo, assetMap)).toBe(jpeg);
    expect(await resolvePhotoDisplayBlob(photo, "preview", null, cache)).toBe(preview);
    expect(await resolvePhotoDisplayBlob(photo, "thumbnail", null, cache)).toBe(thumbnail);
    expect(await resolvePhotoDisplayBlob(photo, "preview", null)).toBeNull();
  });

  it("uses the camera-rendered JPEG, not the RAW container, for a standalone CR2", async () => {
    const jpeg = buildMinimalJpeg({ width: 2048, height: 1365 });
    const tiff = buildIfd0Cmt1Tiff({ model: "Canon", orientation: 1 });
    const raw = new File([tiff.slice(), jpeg.slice()], "A.CR2");
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles([raw], "review");
    const original = await resolveLoupeOriginal(initialPhotos[0]!, assetMap);
    expect(original?.type).toBe("image/jpeg");
    expect(await original?.arrayBuffer()).toEqual(jpeg.slice().buffer);
  });

  it.each(["DNG", "NEF", "NRW", "ARW", "RAF", "ORF", "RW2", "PEF", "SRW"])(
    "discovers %s photos and uses the highest-resolution embedded JPEG for review",
    async (extension) => {
      const thumbnail = buildMinimalJpeg({ width: 160, height: 120, bodyBytes: 10000 });
      const preview = buildMinimalJpeg({ width: 3000, height: 2000, bodyBytes: 100 });
      const raw = new File([new Uint8Array(64), thumbnail.slice(), preview.slice()], `A.${extension}`);
      const { initialPhotos, assetMap, games } = await discoverAssetsFromFiles([raw], "review");
      expect(initialPhotos).toHaveLength(1);
      expect(games).toHaveLength(1);
      const original = await resolveLoupeOriginal(initialPhotos[0]!, assetMap);
      expect(original?.type).toBe("image/jpeg");
      expect(await original?.arrayBuffer()).toEqual(preview.slice().buffer);
    },
  );

  it("pairs a non-Canon RAW with its JPEG and rejects RAW files without a preview for review", async () => {
    const raw = new File([new Uint8Array(9000)], "A.NEF");
    const jpeg = new File([buildMinimalJpeg().slice()], "A.JPG");
    const pair = await scanFileList([raw, jpeg]);
    expect(pair).toHaveLength(1);
    expect(pair[0]).toMatchObject({ rawFileName: "A.NEF", jpegFile: jpeg });
    const { initialPhotos, assetMap } = await discoverAssetsFromFiles([raw], "review");
    expect(await resolveLoupeOriginal(initialPhotos[0]!, assetMap)).toBeNull();
  });

  it("does not truncate a RAW preview at the end of its embedded EXIF thumbnail", async () => {
    const thumbnail = buildMinimalJpeg({ width: 160, height: 120 });
    const preview = buildMinimalJpeg({ width: 3000, height: 2000, exifTiff: thumbnail });
    const raw = new File([new Uint8Array(64), preview.slice()], "A.RAF");
    const inspection = await inspectPhotoContainer(raw, raw.name);
    expect(await inspection.previewBlob.arrayBuffer()).toEqual(preview.slice().buffer);
  });

  it("ignores marker-like bytes in JPEG metadata after the frame header", async () => {
    const jpeg = buildMinimalJpeg({ width: 3000, height: 2000 });
    const metadata = new Uint8Array([0xff, 0xe2, 0, 8, 0xff, 0xd9, 0xff, 0xd8, 0xff, 0xd9]);
    const preview = concatBytes(jpeg.subarray(0, 21), metadata, jpeg.subarray(21));
    const raw = new File([new Uint8Array(64), preview.slice()], "metadata.RAF");
    const inspection = await inspectPhotoContainer(raw, raw.name);
    expect(await inspection.previewBlob.arrayBuffer()).toEqual(preview.slice().buffer);
  });

  it.each([256 * 1024 - 1, 256 * 1024 - 3])("handles JPEG marker boundaries at byte %i", async (offset) => {
    const preview = buildMinimalJpeg({ width: 3000, height: 2000, bodyBytes: 300_000 });
    const raw = new File([new Uint8Array(offset), preview.slice()], "boundary.NEF");
    const inspection = await inspectPhotoContainer(raw, raw.name);
    expect(await inspection.previewBlob.arrayBuffer()).toEqual(preview.slice().buffer);
  });

  it("only reads a restored Loupe file with existing permission and matching file metadata", async () => {
    const file = new File(["photo"], "A.JPG", { lastModified: 1000 });
    const { initialPhotos } = await discoverAssetsFromFiles([file], "review");
    const photo = { ...initialPhotos[0]!, relativePath: "DCIM/A.JPG" };
    const root = mockDirHandle("card", []);
    const dcim = mockDirHandle("DCIM", []);
    root.getDirectoryHandle = vi.fn(async () => dcim);
    dcim.getFileHandle = vi.fn(async () => mockFileHandle("A.JPG", file.size, file.lastModified));
    root.queryPermission = async () => "prompt";
    await saveDirectoryHandle("source_dir", root);
    expect(await resolveLoupeOriginal(photo, new Map())).toBeNull();
    expect(root.getDirectoryHandle).not.toHaveBeenCalled();
    root.queryPermission = async () => "granted";
    expect(await resolveLoupeOriginal(photo, new Map())).toMatchObject({ name: "A.JPG" });
    expect(root.getDirectoryHandle).toHaveBeenCalledWith("DCIM");
    expect(dcim.getFileHandle).toHaveBeenCalledWith("A.JPG");
    expect(await resolveLoupeOriginal({ ...photo, fileSize: 22 }, new Map())).toBeNull();
  });

  it("records and checks the paired RAW identity when a Loupe session is restored", async () => {
    const raw = new File(["sensor original"], "A.CR3", { lastModified: 1_000 });
    const jpeg = new File([buildMinimalJpeg().slice()], "A.JPG", { lastModified: 1_000 });
    const { initialPhotos } = await discoverAssetsFromFiles([raw, jpeg], "review");
    const photo = initialPhotos[0]!;
    expect(photo).toMatchObject({ rawFileName: raw.name, rawFileSize: raw.size, rawLastModified: raw.lastModified });
    const root = mockDirHandle("card", []);
    root.queryPermission = async () => "granted";
    root.getFileHandle = vi.fn(async (name) => {
      const file = name === jpeg.name ? jpeg : new File(["replaced sensor data"], raw.name, { lastModified: 1_000 });
      return { name, getFile: async () => file } as FileSystemFileHandle;
    });
    await saveDirectoryHandle("source_dir", root);
    await expect(resolveLoupeFullResolution(photo, new Map())).rejects.toThrow("Original missing or changed");
    await expect(resolveLoupeFullResolution({ ...photo, rawFileSize: undefined }, new Map()))
      .rejects.toThrow("RAW source metadata missing");
    root.getFileHandle = vi.fn(async (name) => {
      const file = name === jpeg.name ? jpeg : raw;
      return { name, getFile: async () => file } as FileSystemFileHandle;
    });
    const workerRequest = vi.fn();
    const bitmap = { close: vi.fn() };
    vi.stubGlobal("Worker", class {
      onmessage: ((event: { data: unknown }) => void) | null = null;
      onerror = null;
      terminate() {}
      postMessage(request: { requestId: string; file: File }) {
        workerRequest(request);
        queueMicrotask(() => this.onmessage?.({ data: {
          type: "decode_original_result", requestId: request.requestId, ok: true,
          bitmap, width: 10, height: 10, previewBlob: jpeg,
        } }));
      }
    });
    try {
      const image = await resolveLoupeFullResolution(photo, new Map());
      expect(workerRequest).toHaveBeenCalledWith(expect.objectContaining({ file: raw }));
      expect(image?.bitmap).toBe(bitmap);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("groups bursts within 450ms, splits on dHash distance > 14, and keeps the two sharpest players", () => {
    const makeRecord = (
      id: string,
      captureTimeMs: number,
      playerSharpnessScore: number,
      dHashHex: string,
      isBlurry = false,
    ): PhotoRecord => ({
      id,
      sessionId: "s1",
      stemKey: id,
      fileName: `${id}.JPG`,
      rawFileName: null,
      relativePath: `DCIM/100CANON/${id}.JPG`,
      fingerprint: `fp_${id}`,
      fileSize: 5000,
      lastModified: captureTimeMs,
      stageStatus: isBlurry ? "rejected_blur" : "layer2_scored",
      burstId: "",
      burstIndex: 0,
      burstSize: 1,
      isBurstLeader: false,
      exif: { ...defaultExifMetadata(), captureTimeMs },
      layer1: {
        width: 768,
        height: 512,
        opticalMotionScore: 50,
        exposureScore: 92,
        technicalQuality: 100 - playerSharpnessScore,
        dHashHex,
        dominantSwatchHex: "#162d59",
      },
      layer2: {
        playerCount: 1, primarySubjectBox: null, jerseyCropBox: null, eyeFocusBox: null, primaryKeypoints: null,
        faceEyeScore: 70, eyesVisible: true, faceOrientation: "frontal", poseMovementScore: 60,
        framingType: "whole_body", framingScore: 80, playerSharpnessScore, playerSharpnessChecked: true,
      },
      layer3: null,
      matchedPlayers: [],
      manualJerseyNumber: null,
      manualPlayerName: null,
      operatorDecision: "auto",
      starRating: 0,
      sharpnessSubScore: 0,
      faceEyeSubScore: 0,
      movementSubScore: 0,
      framingSubScore: 0,
      editorialSubScore: 0,
      finalScore: 0,
      globalRank: 0,
      selectedForGame: false,
      selectionRank: null,
      selectionReason: "not_selected",
    });

    // Sub-burst 1: 4 frames 100ms apart with very close dHashes (distance <= 2), 1 blurry + 3 sharp
    const p1 = makeRecord("IMG_0001", 10_000, 62, "f0f0f0f0f0f0f0f0", false);
    const p2 = makeRecord("IMG_0002", 10_100, 88, "f0f0f0f0f0f0f0f1", false); // #1 sharpest -> leader
    const p3 = makeRecord("IMG_0003", 10_200, 74, "f0f0f0f0f0f0f0f3", false); // #2 sharpest -> survivor
    const p4 = makeRecord("IMG_0004", 10_300, 18, "f0f0f0f0f0f0f0f3", true);  // blurry -> rejected_blur
    // Frame 5 is only 150ms after p4, BUT dHash flips 60 bits (> 14) -> must split into a new sub-burst!
    const p5 = makeRecord("IMG_0005", 10_450, 79, "0f0f0f0f0f0f0f0f", false);

    // Input intentionally unsorted to verify chronological sort (control policy keeps top-2 sharpest)
    const out = assignBursts([p4, p2, p5, p1, p3], 450, 14, 2, "control");

    expect(out.map((p) => p.id)).toEqual([
      "IMG_0001",
      "IMG_0002",
      "IMG_0003",
      "IMG_0004",
      "IMG_0005",
    ]);

    // First 4 belong to burst_0001
    expect(out[0]!.burstId).toBe("burst_0001");
    expect(out[3]!.burstId).toBe("burst_0001");
    expect(out[0]!.burstSize).toBe(4);

    // Player focus wins even though the preview priority is in reverse order.
    expect(out[1]!.isBurstLeader).toBe(true);
    expect(out[1]!.stageStatus).toBe("layer2_scored");
    expect(out[2]!.isBurstLeader).toBe(false);
    expect(out[2]!.stageStatus).toBe("layer2_scored");
    expect(out[0]!.isBurstLeader).toBe(false);
    expect(out[0]!.stageStatus).toBe("burst_duplicate");
    expect(out[3]!.stageStatus).toBe("rejected_blur");

    // IMG_0005 was split into burst_0002 due to dHash Hamming distance > 14
    expect(out[4]!.burstId).toBe("burst_0002");
    expect(out[4]!.burstSize).toBe(1);
    expect(out[4]!.isBurstLeader).toBe(true);
    expect(out[4]!.stageStatus).toBe("layer2_scored");
  });
});

describe("imageMetrics & metricsWorker — Layer 1 Vision Math", () => {
  it("measures a large soft foreground silhouette", () => {
    const measure = (depth: number, edge: "left" | "right" | "bottom" = "left") => {
      const { rgba, width, height } = createHockeyRgbaFrame({
        width: 768, height: 512, obstruction: { edge, depth },
      });
      const metrics = computeLayer1MetricsFromRgba(rgba, width, height, defaultExifMetadata());
      return metrics.foregroundObstructionRatio!;
    };
    expect(measure(0.07)).toBeLessThanOrEqual(0.1);
    const partial = measure(0.21);
    expect(partial).toBeGreaterThan(0.15);
    const large = measure(0.33);
    expect(large).toBeGreaterThan(partial + 0.06);
    expect(measure(0.38)).toBeGreaterThan(large);
    expect(measure(0.33, "right")).toBeGreaterThan(0.2);
    expect(measure(0.33, "bottom")).toBeGreaterThan(0.2);
  });

  it("does not mistake smooth ice, background bokeh, or a sharply outlined dark jersey for an obstruction", () => {
    for (const { rgba, width, height } of [
      createHockeyRgbaFrame({}),
      createHockeyRgbaFrame({ softBackground: true }),
      createHockeyRgbaFrame({ obstruction: { edge: "left", depth: 0.33, crisp: true } }),
    ]) {
      const metrics = computeLayer1MetricsFromRgba(rgba, width, height, defaultExifMetadata());
      expect(metrics.foregroundObstructionRatio).toBeLessThanOrEqual(0.1);
    }
  });

  it("leaves focus unjudged until the player is located, even for a soft preview", () => {
    const { rgba, width, height } = createHockeyRgbaFrame({ blurRadius: 5 });
    const preview = computeLayer1MetricsFromRgba(rgba, width, height, defaultExifMetadata());
    expect(preview).not.toHaveProperty("sharpnessScore");
    expect(preview).not.toHaveProperty("globalSharpnessScore");
    expect(preview).not.toHaveProperty("backgroundBlurRatio");
    expect(preview).not.toHaveProperty("isBlurry");
  });

  it("ranks detailed white-on-ice above dim or clipped versions", () => {
    const { rgba, width, height } = createHockeyRgbaFrame({});
    // White gear on cool ice with only a narrow navy stripe and dark helmet.
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        if (y < 40) rgba.set([220, 229, 255], i);
        if (y >= 58 && x > 90 && x < 150 && rgba[i] === 22 && x % 8 > 1) {
          rgba.set([198, 202, 205], i);
        }
      }
    }
    const measure = (gain: number) => computeLayer1MetricsFromRgba(
      rgba.map((value, i) => i % 4 === 3 ? value : value * gain),
      width, height, defaultExifMetadata(),
    );
    const normal = measure(1);
    const dim = measure(0.65);
    const dark = measure(0.45);
    const clipped = measure(1.25);
    expect(normal.exposureScore).toBeGreaterThanOrEqual(90);
    expect(dim.exposureScore).toBeLessThan(normal.exposureScore - 12);
    expect(dark.exposureScore).toBeLessThan(dim.exposureScore);
    expect(clipped.exposureScore).toBeLessThan(30);
    expect(normal.technicalQuality).toBeGreaterThan(dim.technicalQuality);
    expect(normal.technicalQuality).toBeGreaterThan(clipped.technicalQuality);
  });

  it("tolerates unclipped white ice AND -0.7 EV EOS 7D dark-jersey rink exposure while penalizing blown/crushed frames", () => {
    const exif = defaultExifMetadata();
    const whiteIce = createHockeyRgbaFrame({ exposureMode: "bright_ice" });
    const eos7dProtect = createHockeyRgbaFrame({
      exposureMode: "eos7d_protect_highlights",
    });
    const blown = createHockeyRgbaFrame({ exposureMode: "blown_white" });
    const crushed = createHockeyRgbaFrame({ exposureMode: "crushed_dark" });

    const mIce = computeLayer1MetricsFromRgba(whiteIce.rgba, whiteIce.width, whiteIce.height, exif);
    const mEos7d = computeLayer1MetricsFromRgba(
      eos7dProtect.rgba,
      eos7dProtect.width,
      eos7dProtect.height,
      exif,
    );
    const mBlown = computeLayer1MetricsFromRgba(blown.rgba, blown.width, blown.height, exif);
    const mCrushed = computeLayer1MetricsFromRgba(
      crushed.rgba,
      crushed.width,
      crushed.height,
      exif,
    );

    expect(mIce.exposureScore).toBeGreaterThanOrEqual(90);
    expect(mEos7d.exposureScore).toBeGreaterThanOrEqual(90);
    expect(mBlown.exposureScore).toBeLessThan(25);
    expect(mCrushed.exposureScore).toBeLessThan(25);

    // Dominant swatch captures navy blue skater jersey (#162d59 family), not gray/white ice
    const r = parseInt(mIce.dominantSwatchHex.slice(1, 3), 16);
    const b = parseInt(mIce.dominantSwatchHex.slice(5, 7), 16);
    expect(b).toBeGreaterThan(r + 35);
    expect(r).toBeLessThan(80);
  });

  it("ignores cool-LED blue-cast arena ice (#cec4fa) when extracting dominantSwatchHex", () => {
    const w = 160;
    const h = 120;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        // 85% of frame is cool LED-cast rink ice (#cec4fa: L ~ 206, sat ~ 0.216)
        let r = 206;
        let g = 196;
        let b = 250;
        // 15% center skater in deep navy (#162850)
        if (x >= 64 && x < 96 && y >= 32 && y < 92) {
          r = 22;
          g = 40;
          b = 80;
        }
        rgba[idx] = r;
        rgba[idx + 1] = g;
        rgba[idx + 2] = b;
        rgba[idx + 3] = 255;
      }
    }

    const m = computeLayer1MetricsFromRgba(rgba, w, h, defaultExifMetadata());
    const r = parseInt(m.dominantSwatchHex.slice(1, 3), 16);
    const g = parseInt(m.dominantSwatchHex.slice(3, 5), 16);
    const b = parseInt(m.dominantSwatchHex.slice(5, 7), 16);
    expect(r).toBeLessThan(60);
    expect(g).toBeLessThan(70);
    expect(b).toBeLessThan(120);
    expect(b).toBeGreaterThan(r + 25);
  });

  it("boosts opticalMotionScore for panning + lower-third ice spray", () => {
    const panningExif = { ...defaultExifMetadata(), exposureTimeSec: 1 / 160 };
    const staticExif = { ...defaultExifMetadata(), exposureTimeSec: 1 / 40 };

    const actionFrame = createHockeyRgbaFrame({
      panningBackground: true,
      iceSpray: true,
    });
    const staticFrame = createHockeyRgbaFrame({
      panningBackground: false,
      iceSpray: false,
    });

    const mAction = computeLayer1MetricsFromRgba(
      actionFrame.rgba,
      actionFrame.width,
      actionFrame.height,
      panningExif,
    );
    const mStatic = computeLayer1MetricsFromRgba(
      staticFrame.rgba,
      staticFrame.width,
      staticFrame.height,
      staticExif,
    );

    expect(mAction.opticalMotionScore).toBeGreaterThan(mStatic.opticalMotionScore + 25);
  });

  it("computes 16-char dHashHex and exact Hamming distances", () => {
    expect(hammingDistanceHex("0000000000000000", "0000000000000000")).toBe(0);
    expect(hammingDistanceHex("ffffffffffffffff", "0000000000000000")).toBe(64);
    expect(hammingDistanceHex("f0f0f0f0f0f0f0f0", "f0f0f0f0f0f0f0f3")).toBe(2);

    const exif = defaultExifMetadata();
    const f1 = createHockeyRgbaFrame({ skaterShiftX: 0 });
    const f2 = createHockeyRgbaFrame({ skaterShiftX: 2 });
    const m1 = computeLayer1MetricsFromRgba(f1.rgba, f1.width, f1.height, exif);
    const m2 = computeLayer1MetricsFromRgba(f2.rgba, f2.width, f2.height, exif);

    expect(m1.dHashHex).toMatch(/^[0-9a-f]{16}$/);
    expect(hammingDistanceHex(m1.dHashHex, m2.dHashHex)).toBeLessThanOrEqual(8);
  });

  it("handles EXIF orientation 6 axis-swap and closes ImageBitmap in decodeAndMeasureBlob / metricsWorker", async () => {
    const closeSpy = vi.fn();
    const canvases: Array<{ width: number }> = [];
    const sharp = createHockeyRgbaFrame({ width: 120, height: 80 });

    const origCreateImageBitmap = globalThis.createImageBitmap;
    const origOffscreenCanvas = globalThis.OffscreenCanvas;

    class MockOffscreenCanvas {
      width: number;
      height: number;
      constructor(w: number, h: number) {
        this.width = w;
        this.height = h;
        canvases.push(this);
      }
      getContext() {
        return {
          setTransform: vi.fn(),
          drawImage: vi.fn(),
          getImageData: (_x: number, _y: number, w: number, h: number) => {
            const total = w * h * 4;
            const buf = new Uint8ClampedArray(total);
            for (let i = 0; i < total; i++) {
              buf[i] = sharp.rgba[i % sharp.rgba.length]!;
            }
            return { data: buf, width: w, height: h };
          },
        };
      }
      async convertToBlob() {
        return new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])], {
          type: "image/jpeg",
        });
      }
    }

    globalThis.createImageBitmap = vi.fn(async () => ({
      width: 120,
      height: 80,
      close: closeSpy,
    })) as unknown as typeof createImageBitmap;
    globalThis.OffscreenCanvas =
      MockOffscreenCanvas as unknown as typeof OffscreenCanvas;

    try {
      const exif = { ...defaultExifMetadata(), orientation: 6 };
      const decoded = await decodeAndMeasureBlob(
        new Blob([new Uint8Array([0xff, 0xd8, 0xff, 0xd9])]),
        exif,
        true,
        64,
        120,
      );

      // Orientation 6 rotates 120x80 -> 80x120 upright!
      expect(decoded.layer1.width).toBe(80);
      expect(decoded.layer1.height).toBe(120);
      expect(closeSpy).toHaveBeenCalledTimes(1);
      expect(canvases.map(canvas => canvas.width)).toEqual([0, 0]);

      const workerRes = await handleMetricsWorkerRequest({
        type: "analyze_file",
        requestId: "req_1",
        file: new Blob([buildMinimalJpeg({ width: 120, height: 80 }).buffer as ArrayBuffer]),
        fileName: "IMG_0001.JPG",
        relativePath: "DCIM/100CANON/IMG_0001.JPG",
        lastModified: 1700000000000,
      });

      expect(workerRes.ok).toBe(true);
      if (workerRes.ok && workerRes.type === "analyze_result") {
        expect(workerRes.containerKind).toBe("jpeg");
        expect(workerRes.fingerprint).toHaveLength(32);
      }
    } finally {
      globalThis.createImageBitmap = origCreateImageBitmap;
      globalThis.OffscreenCanvas = origOffscreenCanvas;
    }
  });

  it("ignores cool-LED shadowed lavender boards (#7773a8) when picking dominant jersey swatch", () => {
    const w = 160;
    const h = 120;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = (y * w + x) * 4;
        const inJersey = x >= 60 && x < 100 && y >= 40 && y < 85;
        if (inJersey) {
          // Sno-King kelly-green trim patch
          rgba[idx] = 24;
          rgba[idx + 1] = 152;
          rgba[idx + 2] = 68;
        } else {
          // Shadowed cool-LED lavender rink boards (#7773a8)
          rgba[idx] = 119;
          rgba[idx + 1] = 115;
          rgba[idx + 2] = 168;
        }
        rgba[idx + 3] = 255;
      }
    }

    const m = computeLayer1MetricsFromRgba(rgba, w, h, defaultExifMetadata());
    const r = parseInt(m.dominantSwatchHex.slice(1, 3), 16);
    const g = parseInt(m.dominantSwatchHex.slice(3, 5), 16);
    const b = parseInt(m.dominantSwatchHex.slice(5, 7), 16);
    expect(g).toBeGreaterThan(r + 60);
    expect(g).toBeGreaterThan(b + 30);
  });

  it("uses EOS 7D Mark II calibrated defaults", () => {
    expect(DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate).toBe(44);
    expect(DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance).toBe(28);
  });
});
