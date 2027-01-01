import type {
  CaptureTime,
  ContainerInspection,
  ExifMetadata,
  SupportedContainerKind,
} from "../types.ts";
import { readXmpCaptureTime } from "./xmpCaptureTime";
import { isRawFileName } from "./rawFormats";

const CANON_CR3_EXIF_UUID_HEX = "85c0b687820f11e08111f4ce462b6a48";
const CANON_CR3_PREVIEW_UUID_HEX = "eaf42b5e1c984b88b9fb-b7dc406e4d16".replace(/-/g, "");

const FAST_FINGERPRINT_SLICE_BYTES = 4096;
const HEADER_INSPECT_BYTES = 65536;
const MAX_MOOV_READ_BYTES = 4 * 1024 * 1024;
const FALLBACK_SCAN_WINDOW_BYTES = 256 * 1024;

const TIFF_TYPE_SIZES: Readonly<Record<number, number>> = {
  1: 1, // BYTE
  2: 1, // ASCII
  3: 2, // SHORT
  4: 4, // LONG
  5: 8, // RATIONAL
  6: 1, // SBYTE
  7: 1, // UNDEFINED
  8: 2, // SSHORT
  9: 4, // SLONG
  10: 8, // SRATIONAL
  11: 4, // FLOAT
  12: 8, // DOUBLE
};

export function defaultExifMetadata(): ExifMetadata {
  return {
    captureTimeMs: null,
    exposureTimeSec: null,
    shutterLabel: null,
    fNumber: null,
    iso: null,
    focalLengthMm: null,
    orientation: 1,
    cameraModel: null,
    width: null,
    height: null,
  };
}

function bytesToHex(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i]!.toString(16).padStart(2, "0");
  }
  return out;
}

function readAscii(bytes: Uint8Array, start: number, length: number): string {
  const end = Math.min(bytes.length, start + length);
  let out = "";
  for (let i = start; i < end; i++) {
    const code = bytes[i]!;
    if (code === 0) break;
    out += String.fromCharCode(code);
  }
  return out;
}

function fallbackFnv128Hex(bytes: Uint8Array): string {
  let h1 = 0x811c9dc5;
  let h2 = 0xcbf29ce4;
  let h3 = 0x84222325;
  let h4 = 0x1b873593;
  for (let i = 0; i < bytes.length; i++) {
    const b = bytes[i]!;
    h1 = Math.imul(h1 ^ b, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ ((b + i) & 0xff), 0x01000193) >>> 0;
    h3 = Math.imul(h3 ^ ((b ^ (i & 0xff)) & 0xff), 0x85ebca6b) >>> 0;
    h4 = Math.imul(h4 ^ ((b * 31) & 0xff), 0xc2b2ae35) >>> 0;
  }
  return [h1, h2, h3, h4]
    .map((v) => (v >>> 0).toString(16).padStart(8, "0"))
    .join("");
}

/**
 * Fast content fingerprint reading only first 4KB + last 4KB via Blob.slice()
 * combined with relative path, file size, and lastModified timestamp.
 */
export async function computeFastFingerprint(
  file: Blob,
  relativePath: string,
  lastModified: number,
): Promise<string> {
  const size = file.size;
  const headEnd = Math.min(FAST_FINGERPRINT_SLICE_BYTES, size);
  const tailStart = Math.max(headEnd, size - FAST_FINGERPRINT_SLICE_BYTES);

  const [headBuf, tailBuf] = await Promise.all([
    file.slice(0, headEnd).arrayBuffer(),
    tailStart < size ? file.slice(tailStart, size).arrayBuffer() : Promise.resolve(new ArrayBuffer(0)),
  ]);

  const metaBytes = new TextEncoder().encode(
    `${relativePath}|${size}|${Math.trunc(lastModified)}|`,
  );
  const headBytes = new Uint8Array(headBuf);
  const tailBytes = new Uint8Array(tailBuf);

  const combined = new Uint8Array(metaBytes.length + headBytes.length + tailBytes.length);
  combined.set(metaBytes, 0);
  combined.set(headBytes, metaBytes.length);
  combined.set(tailBytes, metaBytes.length + headBytes.length);

  if (globalThis.crypto?.subtle) {
    const digest = await globalThis.crypto.subtle.digest("SHA-256", combined);
    return bytesToHex(new Uint8Array(digest)).slice(0, 32);
  }
  return fallbackFnv128Hex(combined);
}

export function formatShutterLabel(exposureTimeSec: number): string | null {
  if (!Number.isFinite(exposureTimeSec) || exposureTimeSec <= 0) {
    return null;
  }
  if (exposureTimeSec >= 1) {
    const rounded = Math.round(exposureTimeSec * 10) / 10;
    return Number.isInteger(rounded) ? `${rounded}s` : `${rounded.toFixed(1)}s`;
  }
  const denom = Math.round(1 / exposureTimeSec);
  if (denom >= 2) {
    return `1/${denom}`;
  }
  return `${exposureTimeSec.toFixed(2)}s`;
}

function parseExifCaptureTime(
  dateStr: string | null,
  subSecStr: string | null,
  offsetStr: string | null,
  source: "exif_original" | "exif_digitized" | "exif_datetime",
): CaptureTime | null {
  if (!dateStr) return null;
  const m = /^(\d{4})[:-](\d{2})[:-](\d{2})\s+(\d{2}):(\d{2}):(\d{2})/.exec(
    dateStr.trim(),
  );
  if (!m) return null;

  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  const hour = Number(m[4]);
  const minute = Number(m[5]);
  const second = Number(m[6]);

  if (
    month < 1 ||
    month > 12 ||
    day < 1 ||
    day > 31 ||
    hour > 23 ||
    minute > 59 ||
    second > 60
  ) {
    return null;
  }

  let baseMs = Date.UTC(year, month - 1, day, hour, minute, second);
  const parsedDate = new Date(baseMs);
  if (
    parsedDate.getUTCFullYear() !== year ||
    parsedDate.getUTCMonth() !== month - 1 ||
    parsedDate.getUTCDate() !== day
  ) return null;
  const cleanOffset = offsetStr?.trim() ?? "";
  const offsetMatch = /^([+-])(\d{2}):(\d{2})$/.exec(cleanOffset);
  let utcOffsetMinutes: number | undefined;
  if (offsetMatch && Number(offsetMatch[2]) <= 23 && Number(offsetMatch[3]) <= 59) {
    utcOffsetMinutes = (offsetMatch[1] === "-" ? -1 : 1) *
      (Number(offsetMatch[2]) * 60 + Number(offsetMatch[3]));
    baseMs -= utcOffsetMinutes * 60_000;
  }

  const digits = subSecStr?.trim();
  const subsecondValue = digits && /^\d+$/.test(digits) ? digits : undefined;
  const subSecMs = subsecondValue ? Number((subsecondValue + "000").slice(0, 3)) : 0;
  return {
    timestampMs: baseMs + subSecMs,
    source,
    precisionMs: subsecondValue ? 10 ** (3 - subsecondValue.length) : 1000,
    confidence: source === "exif_datetime" ? "medium" : "high",
    originalValue: dateStr,
    ...(subsecondValue ? { subsecondValue } : {}),
    ...(utcOffsetMinutes !== undefined ? { utcOffsetMinutes } : {}),
  };
}

interface ParsedTiffInternal {
  exif: Partial<ExifMetadata>;
  hasExplicitOrientation: boolean;
  previewCandidates: Array<{ offset: number; length: number }>;
}

function parseTiffInternal(
  buffer: ArrayBuffer,
  byteOffset = 0,
): ParsedTiffInternal {
  const result: Partial<ExifMetadata> = {};
  const previewCandidates: Array<{ offset: number; length: number }> = [];
  let hasExplicitOrientation = false;

  if (byteOffset < 0 || byteOffset + 8 > buffer.byteLength) {
    return { exif: result, hasExplicitOrientation, previewCandidates };
  }

  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const b0 = bytes[byteOffset];
  const b1 = bytes[byteOffset + 1];

  let le: boolean;
  if (b0 === 0x49 && b1 === 0x49) {
    le = true;
  } else if (b0 === 0x4d && b1 === 0x4d) {
    le = false;
  } else {
    return { exif: result, hasExplicitOrientation, previewCandidates };
  }

  const magic = view.getUint16(byteOffset + 2, le);
  if (magic !== 42) {
    return { exif: result, hasExplicitOrientation, previewCandidates };
  }

  const ifd0Rel = view.getUint32(byteOffset + 4, le);

  const readEntryValueOffset = (
    entryPos: number,
    type: number,
    count: number,
  ): { pos: number; byteLen: number } | null => {
    const unit = TIFF_TYPE_SIZES[type];
    if (!unit || count <= 0 || count > 0x100000) return null;
    const byteLen = unit * count;
    if (byteLen <= 4) {
      return { pos: entryPos + 8, byteLen };
    }
    const rel = view.getUint32(entryPos + 8, le);
    const abs = byteOffset + rel;
    if (abs < byteOffset || abs + byteLen > buffer.byteLength) {
      return null;
    }
    return { pos: abs, byteLen };
  };

  const readUintValues = (
    entryPos: number,
    type: number,
    count: number,
  ): number[] => {
    const loc = readEntryValueOffset(entryPos, type, count);
    if (!loc) return [];
    const out: number[] = [];
    const maxItems = Math.min(count, 64);
    for (let i = 0; i < maxItems; i++) {
      if (type === 1 || type === 7) {
        out.push(view.getUint8(loc.pos + i));
      } else if (type === 3) {
        out.push(view.getUint16(loc.pos + i * 2, le));
      } else if (type === 4) {
        out.push(view.getUint32(loc.pos + i * 4, le));
      } else if (type === 8) {
        out.push(view.getInt16(loc.pos + i * 2, le));
      } else if (type === 9) {
        out.push(view.getInt32(loc.pos + i * 4, le));
      }
    }
    return out;
  };

  const readRational = (
    entryPos: number,
    type: number,
    count: number,
  ): number | null => {
    if (count < 1 || (type !== 5 && type !== 10)) return null;
    const loc = readEntryValueOffset(entryPos, type, count);
    if (!loc || loc.pos + 8 > buffer.byteLength) return null;
    const num =
      type === 5
        ? view.getUint32(loc.pos, le)
        : view.getInt32(loc.pos, le);
    const den =
      type === 5
        ? view.getUint32(loc.pos + 4, le)
        : view.getInt32(loc.pos + 4, le);
    if (den === 0) return null;
    const val = num / den;
    return Number.isFinite(val) ? val : null;
  };

  const readString = (
    entryPos: number,
    type: number,
    count: number,
  ): string | null => {
    if (type !== 2 && type !== 7) return null;
    const loc = readEntryValueOffset(entryPos, type, count);
    if (!loc) return null;
    const s = readAscii(bytes, loc.pos, loc.byteLen).trim();
    return s.length > 0 ? s : null;
  };

  let dateTimeIfd0: string | null = null;
  let dateTimeOriginal: string | null = null;
  let dateTimeDigitized: string | null = null;
  let subSecOriginal: string | null = null;
  let subSecDigitized: string | null = null;
  let subSecIfd0: string | null = null;
  let offsetOriginal: string | null = null;
  let offsetDigitized: string | null = null;
  let offsetIfd0: string | null = null;
  let ifdWidth: number | null = null;
  let ifdHeight: number | null = null;
  let exifWidth: number | null = null;
  let exifHeight: number | null = null;
  let isoShort: number | null = null;
  let recommendedIso: number | null = null;

  const visitedIfds = new Set<number>();
  const exifSubIfds: number[] = [];

  const walkIfd = (ifdRelOffset: number, allowNextIfdChain: boolean): void => {
    let currentRel = ifdRelOffset;
    let chainDepth = 0;

    while (currentRel > 0 && chainDepth < 4) {
      if (visitedIfds.has(currentRel)) break;
      visitedIfds.add(currentRel);

      const ifdAbs = byteOffset + currentRel;
      if (ifdAbs < byteOffset || ifdAbs + 2 > buffer.byteLength) break;

      const entryCount = view.getUint16(ifdAbs, le);
      if (entryCount > 4096) break;

      let stripOffsets: number[] = [];
      let stripByteCounts: number[] = [];
      let jpegOffset: number | null = null;
      let jpegLength: number | null = null;

      const entriesEnd = ifdAbs + 2 + entryCount * 12;
      const safeEntries = Math.min(
        entryCount,
        Math.floor((buffer.byteLength - (ifdAbs + 2)) / 12),
      );

      for (let i = 0; i < safeEntries; i++) {
        const entryPos = ifdAbs + 2 + i * 12;
        const tag = view.getUint16(entryPos, le);
        const type = view.getUint16(entryPos + 2, le);
        const count = view.getUint32(entryPos + 4, le);

        switch (tag) {
          case 0x0100: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v && v > 0 && ifdWidth === null) ifdWidth = v;
            break;
          }
          case 0x0101: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v && v > 0 && ifdHeight === null) ifdHeight = v;
            break;
          }
          case 0x0110: {
            const model = readString(entryPos, type, count);
            if (model && !result.cameraModel) {
              result.cameraModel = model;
            }
            break;
          }
          case 0x0111: {
            stripOffsets = readUintValues(entryPos, type, count);
            break;
          }
          case 0x0112: {
            const orient = readUintValues(entryPos, type, count)[0];
            if (orient !== undefined && orient >= 1 && orient <= 8) {
              if (!hasExplicitOrientation) {
                result.orientation = orient;
                hasExplicitOrientation = true;
              }
            }
            break;
          }
          case 0x0117: {
            stripByteCounts = readUintValues(entryPos, type, count);
            break;
          }
          case 0x0132: {
            const dt = readString(entryPos, type, count);
            if (dt && !dateTimeIfd0) dateTimeIfd0 = dt;
            break;
          }
          case 0x0201: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v !== undefined && v > 0) jpegOffset = v;
            break;
          }
          case 0x0202: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v !== undefined && v > 0) jpegLength = v;
            break;
          }
          case 0x8769: {
            const subRel = readUintValues(entryPos, type, count)[0];
            if (subRel !== undefined && subRel > 0) {
              exifSubIfds.push(subRel);
            }
            break;
          }
          case 0x829a: {
            const exp = readRational(entryPos, type, count);
            if (exp !== null && exp > 0) {
              result.exposureTimeSec = exp;
              result.shutterLabel = formatShutterLabel(exp);
            }
            break;
          }
          case 0x829d: {
            const fn = readRational(entryPos, type, count);
            if (fn !== null && fn > 0) {
              result.fNumber = Math.round(fn * 100) / 100;
            }
            break;
          }
          case 0x8827: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v !== undefined && v > 0) isoShort = v;
            break;
          }
          case 0x8832: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v !== undefined && v > 0) recommendedIso = v;
            break;
          }
          case 0x9003: {
            const dt = readString(entryPos, type, count);
            if (dt) dateTimeOriginal = dt;
            break;
          }
          case 0x9004: {
            const dt = readString(entryPos, type, count);
            if (dt) dateTimeDigitized = dt;
            break;
          }
          case 0x9010: {
            const off = readString(entryPos, type, count);
            if (off) offsetIfd0 = off;
            break;
          }
          case 0x9011: {
            const off = readString(entryPos, type, count);
            if (off) offsetOriginal = off;
            break;
          }
          case 0x9012: {
            const off = readString(entryPos, type, count);
            if (off) offsetDigitized = off;
            break;
          }
          case 0x920a: {
            const fl = readRational(entryPos, type, count);
            if (fl !== null && fl > 0) {
              result.focalLengthMm = Math.round(fl * 10) / 10;
            }
            break;
          }
          case 0x9290: {
            const ss = readString(entryPos, type, count);
            if (ss) subSecIfd0 = ss;
            break;
          }
          case 0x9292: {
            const ss = readString(entryPos, type, count);
            if (ss) subSecDigitized = ss;
            break;
          }
          case 0x9291: {
            const ss = readString(entryPos, type, count);
            if (ss) subSecOriginal = ss;
            break;
          }
          case 0xa002: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v && v > 0) exifWidth = v;
            break;
          }
          case 0xa003: {
            const v = readUintValues(entryPos, type, count)[0];
            if (v && v > 0) exifHeight = v;
            break;
          }
          default:
            break;
        }
      }

      if (stripOffsets.length > 0 && stripByteCounts.length > 0) {
        const firstOffset = byteOffset + stripOffsets[0]!;
        let contiguousLen = stripByteCounts[0]!;
        let expectedNext = stripOffsets[0]! + stripByteCounts[0]!;
        const n = Math.min(stripOffsets.length, stripByteCounts.length);
        for (let i = 1; i < n; i++) {
          if (stripOffsets[i] === expectedNext) {
            contiguousLen += stripByteCounts[i]!;
            expectedNext += stripByteCounts[i]!;
          } else {
            break;
          }
        }
        if (firstOffset > 0 && contiguousLen > 0) {
          previewCandidates.push({ offset: firstOffset, length: contiguousLen });
        }
      }

      if (jpegOffset !== null && jpegLength !== null) {
        previewCandidates.push({
          offset: byteOffset + jpegOffset,
          length: jpegLength,
        });
      }

      if (!allowNextIfdChain || entriesEnd + 4 > buffer.byteLength) {
        break;
      }
      currentRel = view.getUint32(entriesEnd, le);
      chainDepth++;
    }
  };

  walkIfd(ifd0Rel, true);
  for (const subRel of exifSubIfds) {
    walkIfd(subRel, false);
  }

  if (isoShort !== null && isoShort !== 65535) {
    result.iso = isoShort;
  } else if (recommendedIso !== null) {
    result.iso = recommendedIso;
  } else if (isoShort !== null) {
    result.iso = isoShort;
  }

  const captureTime =
    parseExifCaptureTime(dateTimeOriginal, subSecOriginal, offsetOriginal, "exif_original") ??
    parseExifCaptureTime(dateTimeDigitized, subSecDigitized, offsetDigitized, "exif_digitized") ??
    parseExifCaptureTime(dateTimeIfd0, subSecIfd0, offsetIfd0, "exif_datetime");
  if (captureTime) {
    result.captureTime = captureTime;
    result.captureTimeMs = captureTime.timestampMs;
  }

  const resolvedWidth = exifWidth ?? ifdWidth;
  const resolvedHeight = exifHeight ?? ifdHeight;
  if (resolvedWidth !== null) result.width = resolvedWidth;
  if (resolvedHeight !== null) result.height = resolvedHeight;

  return { exif: result, hasExplicitOrientation, previewCandidates };
}

/**
 * Parse a TIFF header + IFD0 + ExifIFD from an ArrayBuffer at `byteOffset`.
 * Exported for direct unit testing and reusable across CR3 CMT1/CMT2, CR2, and JPEG APP1.
 */
export function parseTiffExifBuffer(
  buffer: ArrayBuffer,
  byteOffset = 0,
): Partial<ExifMetadata> {
  return parseTiffInternal(buffer, byteOffset).exif;
}

interface JpegHeaderInspection {
  exif: Partial<ExifMetadata>;
  hasOwnOrientation: boolean;
  sofWidth: number | null;
  sofHeight: number | null;
}

async function inspectJpegHeader(blob: Blob): Promise<JpegHeaderInspection> {
  const initialLen = Math.min(HEADER_INSPECT_BYTES, blob.size);
  let buf = await blob.slice(0, initialLen).arrayBuffer();
  let bytes = new Uint8Array(buf);
  let view = new DataView(buf);

  const out: JpegHeaderInspection = {
    exif: {},
    hasOwnOrientation: false,
    sofWidth: null,
    sofHeight: null,
  };

  if (bytes.length < 4 || bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return out;
  }

  let pos = 2;
  let parsedExif = false;
  let xmpCapture: CaptureTime | null = null;

  while (pos + 4 <= blob.size) {
    if (pos + 4 > bytes.length) {
      const nextLength = Math.min(blob.size, 4 * 1024 * 1024, Math.max(pos + 4, bytes.length * 2));
      if (nextLength <= bytes.length) break;
      buf = await blob.slice(0, nextLength).arrayBuffer();
      bytes = new Uint8Array(buf);
      view = new DataView(buf);
    }
    if (bytes[pos] !== 0xff) {
      pos++;
      continue;
    }
    while (pos + 1 < bytes.length && bytes[pos + 1] === 0xff) {
      pos++;
    }
    if (pos + 2 > bytes.length) break;

    const marker = bytes[pos + 1]!;
    if (marker === 0xd9 || marker === 0xda) {
      break;
    }
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd8)) {
      pos += 2;
      continue;
    }
    if (pos + 4 > bytes.length) break;

    const segLen = view.getUint16(pos + 2, false);
    if (segLen < 2) break;

    const payloadStart = pos + 4;
    const segEnd = pos + 2 + segLen;

    if (segEnd > bytes.length && segEnd <= Math.min(blob.size, 4 * 1024 * 1024)) {
      buf = await blob.slice(0, segEnd).arrayBuffer();
      bytes = new Uint8Array(buf);
      view = new DataView(buf);
    }

    if (
      marker === 0xe1 &&
      !parsedExif &&
      payloadStart + 6 <= bytes.length &&
      bytes[payloadStart] === 0x45 && // E
      bytes[payloadStart + 1] === 0x78 && // x
      bytes[payloadStart + 2] === 0x69 && // i
      bytes[payloadStart + 3] === 0x66 && // f
      bytes[payloadStart + 4] === 0x00 &&
      bytes[payloadStart + 5] === 0x00
    ) {
      const parsed = parseTiffInternal(buf, payloadStart + 6);
      out.exif = parsed.exif;
      out.hasOwnOrientation = parsed.hasExplicitOrientation;
      parsedExif = true;
    } else if (marker === 0xe1 && segEnd <= bytes.length) {
      const xmpHeader = "http://ns.adobe.com/xap/1.0/\0";
      if (readAscii(bytes, payloadStart, xmpHeader.length - 1) === xmpHeader.slice(0, -1) &&
          bytes[payloadStart + xmpHeader.length - 1] === 0) {
        const xml = new TextDecoder().decode(bytes.subarray(payloadStart + xmpHeader.length, segEnd));
        xmpCapture ??= readXmpCaptureTime(xml);
      }
    } else if (
      (marker === 0xc0 || marker === 0xc1 || marker === 0xc2) &&
      payloadStart + 5 <= bytes.length
    ) {
      const h = view.getUint16(payloadStart + 1, false);
      const w = view.getUint16(payloadStart + 3, false);
      if (w > 0 && h > 0) {
        out.sofWidth = w;
        out.sofHeight = h;
      }
    }

    pos = segEnd;
  }

  const exifCapture = out.exif.captureTime;
  if (xmpCapture?.source === "xmp_original" && exifCapture?.timestampMs != null &&
      xmpCapture.timestampMs != null &&
      (xmpCapture.utcOffsetMinutes === undefined) === (exifCapture.utcOffsetMinutes === undefined)) {
    const difference = Math.abs(xmpCapture.timestampMs - exifCapture.timestampMs);
    if (difference > Math.max(xmpCapture.precisionMs ?? 1000, exifCapture.precisionMs ?? 1000)) {
      out.exif.timestampConflictMs = difference;
    }
  }
  if (xmpCapture && (!out.exif.captureTime || out.exif.captureTime.source === "exif_datetime")) {
    out.exif.captureTime = xmpCapture;
    out.exif.captureTimeMs = xmpCapture.timestampMs;
  }
  return out;
}

interface IsoBoxHeader {
  offset: number;
  size: number;
  headerSize: number;
  type: string;
  uuidHex: string | null;
}

function readBoxHeaderFromView(
  view: DataView,
  bytes: Uint8Array,
  relOffset: number,
  containerRemaining: number,
  absOffset: number,
): IsoBoxHeader | null {
  if (relOffset + 8 > bytes.length || containerRemaining < 8) {
    return null;
  }
  const rawSize = view.getUint32(relOffset, false);
  const type = String.fromCharCode(
    bytes[relOffset + 4]!,
    bytes[relOffset + 5]!,
    bytes[relOffset + 6]!,
    bytes[relOffset + 7]!,
  );

  let size: number;
  let headerSize = 8;
  if (rawSize === 1) {
    if (relOffset + 16 > bytes.length || containerRemaining < 16) {
      return null;
    }
    const bigSize = view.getBigUint64(relOffset + 8, false);
    size = Number(bigSize);
    headerSize = 16;
  } else if (rawSize === 0) {
    size = containerRemaining;
  } else {
    size = rawSize;
  }

  if (!Number.isFinite(size) || size < headerSize || size > containerRemaining) {
    if (size > containerRemaining && rawSize > headerSize) {
      size = containerRemaining;
    } else {
      return null;
    }
  }

  let uuidHex: string | null = null;
  if (type === "uuid") {
    if (relOffset + headerSize + 16 <= bytes.length && size >= headerSize + 16) {
      uuidHex = bytesToHex(
        bytes.subarray(relOffset + headerSize, relOffset + headerSize + 16),
      );
    }
  }

  return {
    offset: absOffset,
    size,
    headerSize,
    type,
    uuidHex,
  };
}

function parseCr3MoovBuffer(moovPayload: ArrayBuffer): {
  exif: Partial<ExifMetadata>;
  thmbJpegSlice: { relStart: number; relEnd: number } | null;
} {
  const bytes = new Uint8Array(moovPayload);
  const view = new DataView(moovPayload);
  let cmt1Exif: Partial<ExifMetadata> = {};
  let cmt2Exif: Partial<ExifMetadata> = {};
  let thmbJpegSlice: { relStart: number; relEnd: number } | null = null;

  let pos = 0;
  while (pos + 8 <= bytes.length) {
    const box = readBoxHeaderFromView(view, bytes, pos, bytes.length - pos, pos);
    if (!box) break;

    if (box.type === "uuid" && box.uuidHex === CANON_CR3_EXIF_UUID_HEX) {
      let innerPos = pos + box.headerSize + 16;
      const innerEnd = pos + box.size;
      while (innerPos + 8 <= innerEnd) {
        const child = readBoxHeaderFromView(
          view,
          bytes,
          innerPos,
          innerEnd - innerPos,
          innerPos,
        );
        if (!child) break;
        const childPayloadStart = innerPos + child.headerSize;
        if (child.type === "CMT1") {
          cmt1Exif = parseTiffExifBuffer(moovPayload, childPayloadStart);
        } else if (child.type === "CMT2") {
          cmt2Exif = parseTiffExifBuffer(moovPayload, childPayloadStart);
        }
        innerPos += child.size;
      }
    } else if (box.type === "THMB") {
      const payloadStart = pos + box.headerSize;
      const boxEnd = pos + box.size;
      for (let s = payloadStart; s + 3 <= Math.min(boxEnd, payloadStart + 32); s++) {
        if (bytes[s] === 0xff && bytes[s + 1] === 0xd8 && bytes[s + 2] === 0xff) {
          thmbJpegSlice = { relStart: s, relEnd: boxEnd };
          break;
        }
      }
    }

    pos += box.size;
  }

  const mergedExif: Partial<ExifMetadata> = { ...cmt1Exif, ...cmt2Exif };
  if (cmt1Exif.cameraModel && !mergedExif.cameraModel) {
    mergedExif.cameraModel = cmt1Exif.cameraModel;
  }
  if (cmt1Exif.orientation !== undefined && cmt2Exif.orientation === undefined) {
    mergedExif.orientation = cmt1Exif.orientation;
  }
  if (cmt2Exif.captureTimeMs !== undefined) {
    mergedExif.captureTimeMs = cmt2Exif.captureTimeMs;
  } else if (cmt1Exif.captureTimeMs !== undefined) {
    mergedExif.captureTimeMs = cmt1Exif.captureTimeMs;
  }

  return { exif: mergedExif, thmbJpegSlice };
}

async function trimTrailingPaddingToEoi(
  file: Blob,
  start: number,
  end: number,
): Promise<number> {
  const length = end - start;
  if (length <= 4) return end;
  const tailRead = Math.min(128, length);
  const tailBytes = new Uint8Array(
    await file.slice(end - tailRead, end).arrayBuffer(),
  );
  for (let i = tailBytes.length - 2; i >= 0; i--) {
    if (tailBytes[i] === 0xff && tailBytes[i + 1] === 0xd9) {
      return end - tailRead + i + 2;
    }
  }
  return end;
}

async function locatePrvwInCanonUuidBox(
  file: Blob,
  uuidPayloadStart: number,
  uuidBoxEnd: number,
): Promise<{ offset: number; length: number } | null> {
  const probeLen = Math.min(256, uuidBoxEnd - uuidPayloadStart);
  if (probeLen < 12) return null;

  const probeBuf = await file
    .slice(uuidPayloadStart, uuidPayloadStart + probeLen)
    .arrayBuffer();
  const probe = new Uint8Array(probeBuf);
  const view = new DataView(probeBuf);

  let prvwRelPos = -1;
  let prvwBoxSize = 0;
  let prvwHeaderLen = 8;

  for (let i = 0; i + 8 <= probe.length; i++) {
    if (
      probe[i + 4] === 0x50 && // P
      probe[i + 5] === 0x52 && // R
      probe[i + 6] === 0x56 && // V
      probe[i + 7] === 0x57 // W
    ) {
      const box = readBoxHeaderFromView(
        view,
        probe,
        i,
        uuidBoxEnd - (uuidPayloadStart + i),
        uuidPayloadStart + i,
      );
      if (box) {
        prvwRelPos = i;
        prvwBoxSize = box.size;
        prvwHeaderLen = box.headerSize;
        break;
      }
    }
  }

  const searchRelStart = prvwRelPos >= 0 ? prvwRelPos + prvwHeaderLen : 0;
  const prvwAbsEnd =
    prvwRelPos >= 0 ? uuidPayloadStart + prvwRelPos + prvwBoxSize : uuidBoxEnd;

  for (let s = searchRelStart; s + 3 <= probe.length; s++) {
    if (probe[s] === 0xff && probe[s + 1] === 0xd8 && probe[s + 2] === 0xff) {
      const jpegAbsStart = uuidPayloadStart + s;
      let jpegAbsEnd = prvwAbsEnd;

      if (s >= searchRelStart + 4) {
        const declaredLen = view.getUint32(s - 4, false);
        if (
          declaredLen >= 4 &&
          jpegAbsStart + declaredLen <= prvwAbsEnd &&
          jpegAbsStart + declaredLen >= prvwAbsEnd - 64
        ) {
          jpegAbsEnd = jpegAbsStart + declaredLen;
        }
      }

      jpegAbsEnd = await trimTrailingPaddingToEoi(file, jpegAbsStart, jpegAbsEnd);
      if (jpegAbsEnd > jpegAbsStart) {
        return { offset: jpegAbsStart, length: jpegAbsEnd - jpegAbsStart };
      }
    }
  }

  return null;
}

/**
 * Chunked Blob.slice() scan for embedded JPEGs `FF D8 FF` .. `FF D9`
 * without allocating the entire multi-megabyte RAW file in RAM.
 */
async function scanLargestEmbeddedJpeg(
  file: Blob,
  startOffset = 0,
): Promise<{ offset: number; length: number } | null> {
  const size = file.size;
  let best: { offset: number; length: number } | null = null;
  let fallback: { offset: number; length: number } | null = null;
  let bestArea = 0;
  let activeSoi: number | null = null;
  let inScan = false;
  let nextByte = Math.max(0, startOffset);
  let pos = Math.max(0, startOffset);

  while (pos < size) {
    const chunkEnd = Math.min(size, pos + FALLBACK_SCAN_WINDOW_BYTES);
    const bytes = new Uint8Array(await file.slice(pos, chunkEnd).arrayBuffer());

    for (let i = 0; i < bytes.length; i++) {
      const absolute = pos + i;
      if (absolute < nextByte) continue;
      if (bytes[i] !== 0xff) {
        if (!inScan) activeSoi = null;
        continue;
      }
      if (i + 1 >= bytes.length) break;
      const marker = bytes[i + 1]!;

      if (marker === 0xd8) {
        if (i + 2 >= bytes.length) break;
        if (bytes[i + 2] !== 0xff) {
          activeSoi = null;
          continue;
        }
        activeSoi = absolute;
        inScan = false;
        nextByte = absolute + 2;
        continue;
      }
      if (activeSoi === null) continue;
      if (marker === 0xff) {
        nextByte = absolute + 1;
        continue;
      }
      if ((inScan && marker === 0x00) || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
        nextByte = absolute + 2;
        continue;
      }

      if (marker === 0xd9) {
        const eoiEnd = absolute + 2;
        const candidateLen = eoiEnd - activeSoi;
        if (candidateLen >= 32) {
          const candidate = { offset: activeSoi, length: candidateLen };
          const header = await inspectJpegHeader(file.slice(candidate.offset, eoiEnd));
          const area = (header.sofWidth ?? 0) * (header.sofHeight ?? 0);
          if (!area) {
            if (!fallback || candidate.length > fallback.length) fallback = candidate;
          } else if (!best || area > bestArea || (area === bestArea && candidateLen > best.length)) {
            best = candidate;
            bestArea = area;
          }
        }
        activeSoi = null;
        nextByte = eoiEnd;
        continue;
      }

      // Segment payloads can contain thumbnails or arbitrary marker-like bytes.
      if (marker < 0xc0) {
        activeSoi = null;
        continue;
      }
      if (i + 3 >= bytes.length) break;
      const segmentLength = (bytes[i + 2]! << 8) | bytes[i + 3]!;
      if (segmentLength < 2 || absolute + 2 + segmentLength > size) {
        activeSoi = null;
        continue;
      }
      nextByte = absolute + 2 + segmentLength;
      inScan = marker === 0xda;
    }

    if (chunkEnd >= size) break;
    pos = chunkEnd - 4;
  }

  return best ?? fallback;
}

export function detectContainerKind(
  headerBytes: Uint8Array,
  fileName: string,
): SupportedContainerKind {
  const ext = fileName.toLowerCase().split(".").pop() ?? "";

  if (isRawFileName(fileName) && ext !== "cr2" && ext !== "cr3") {
    return "raw";
  }

  if (
    headerBytes.length >= 3 &&
    headerBytes[0] === 0xff &&
    headerBytes[1] === 0xd8 &&
    headerBytes[2] === 0xff
  ) {
    return "jpeg";
  }

  if (
    headerBytes.length >= 12 &&
    headerBytes[4] === 0x66 && // f
    headerBytes[5] === 0x74 && // t
    headerBytes[6] === 0x79 && // y
    headerBytes[7] === 0x70 // p
  ) {
    const brand = readAscii(headerBytes, 8, 4);
    if (brand === "crx " || ext === "cr3") {
      return "cr3";
    }
    if (
      brand === "heic" ||
      brand === "heix" ||
      brand === "mif1" ||
      brand === "msf1" ||
      ext === "heic" ||
      ext === "heif"
    ) {
      return "heic";
    }
  }

  if (
    headerBytes.length >= 4 &&
    ((headerBytes[0] === 0x49 &&
      headerBytes[1] === 0x49 &&
      headerBytes[2] === 0x2a &&
      headerBytes[3] === 0x00) ||
      (headerBytes[0] === 0x4d &&
        headerBytes[1] === 0x4d &&
        headerBytes[2] === 0x00 &&
        headerBytes[3] === 0x2a))
  ) {
    return "cr2";
  }

  if (
    headerBytes.length >= 8 &&
    headerBytes[0] === 0x89 &&
    headerBytes[1] === 0x50 &&
    headerBytes[2] === 0x4e &&
    headerBytes[3] === 0x47
  ) {
    return "png";
  }

  if (
    headerBytes.length >= 12 &&
    readAscii(headerBytes, 0, 4) === "RIFF" &&
    readAscii(headerBytes, 8, 4) === "WEBP"
  ) {
    return "webp";
  }

  if (ext === "cr3") return "cr3";
  if (ext === "cr2") return "cr2";
  if (ext === "png") return "png";
  if (ext === "webp") return "webp";
  if (ext === "heic" || ext === "heif") return "heic";
  return "jpeg";
}

async function inspectCr3Container(file: Blob): Promise<ContainerInspection> {
  const exif = defaultExifMetadata();
  let previewSlice: { offset: number; length: number } | null = null;
  let fallbackThumbSlice: { offset: number; length: number } | null = null;

  let offset = 0;
  let guard = 0;
  while (offset + 8 <= file.size && guard < 256) {
    guard++;
    const headerReadLen = Math.min(32, file.size - offset);
    const headerBuf = await file
      .slice(offset, offset + headerReadLen)
      .arrayBuffer();
    const headerBytes = new Uint8Array(headerBuf);
    const headerView = new DataView(headerBuf);

    const box = readBoxHeaderFromView(
      headerView,
      headerBytes,
      0,
      file.size - offset,
      offset,
    );
    if (!box) break;

    if (box.type === "moov") {
      const payloadStart = offset + box.headerSize;
      const payloadLen = Math.min(
        MAX_MOOV_READ_BYTES,
        Math.max(0, box.size - box.headerSize),
      );
      if (payloadLen >= 8) {
        const moovBuf = await file
          .slice(payloadStart, payloadStart + payloadLen)
          .arrayBuffer();
        const moovParsed = parseCr3MoovBuffer(moovBuf);
        Object.assign(exif, moovParsed.exif);
        if (moovParsed.thmbJpegSlice) {
          fallbackThumbSlice = {
            offset: payloadStart + moovParsed.thmbJpegSlice.relStart,
            length:
              moovParsed.thmbJpegSlice.relEnd -
              moovParsed.thmbJpegSlice.relStart,
          };
        }
      }
    } else if (
      box.type === "uuid" &&
      box.uuidHex === CANON_CR3_PREVIEW_UUID_HEX
    ) {
      const uuidPayloadStart = offset + box.headerSize + 16;
      const uuidBoxEnd = Math.min(file.size, offset + box.size);
      previewSlice = await locatePrvwInCanonUuidBox(
        file,
        uuidPayloadStart,
        uuidBoxEnd,
      );
    }

    offset += box.size;
  }

  const scanned = await scanLargestEmbeddedJpeg(file, 0);
  if (scanned) {
    const [currentHeader, scannedHeader] = await Promise.all([
      previewSlice
        ? inspectJpegHeader(file.slice(previewSlice.offset, previewSlice.offset + previewSlice.length))
        : Promise.resolve(null),
      inspectJpegHeader(file.slice(scanned.offset, scanned.offset + scanned.length)),
    ]);
    const currentArea = (currentHeader?.sofWidth ?? 0) * (currentHeader?.sofHeight ?? 0);
    const scannedArea = (scannedHeader.sofWidth ?? 0) * (scannedHeader.sofHeight ?? 0);
    if (!previewSlice || scannedArea > currentArea ||
        (scannedArea === currentArea && scanned.length > previewSlice.length)) {
      previewSlice = scanned;
    }
  }
  previewSlice ??= fallbackThumbSlice;

  if (!previewSlice) {
    return {
      kind: "cr3",
      exif,
      previewBlob: file.slice(0, file.size, "application/octet-stream"),
      previewHasOwnOrientation: false,
      previewByteOffset: 0,
      previewByteLength: file.size,
    };
  }

  const previewBlob = file.slice(
    previewSlice.offset,
    previewSlice.offset + previewSlice.length,
    "image/jpeg",
  );
  const innerJpeg = await inspectJpegHeader(previewBlob);

  if (exif.width === null && innerJpeg.sofWidth !== null) {
    exif.width = innerJpeg.sofWidth;
  }
  if (exif.height === null && innerJpeg.sofHeight !== null) {
    exif.height = innerJpeg.sofHeight;
  }

  return {
    kind: "cr3",
    exif,
    previewBlob,
    previewHasOwnOrientation: innerJpeg.hasOwnOrientation,
    previewByteOffset: previewSlice.offset,
    previewByteLength: previewSlice.length,
  };
}

async function inspectTiffRawContainer(file: Blob, kind: "cr2" | "raw"): Promise<ContainerInspection> {
  const exif = defaultExifMetadata();
  const headLen = Math.min(HEADER_INSPECT_BYTES, file.size);
  const headBuf = await file.slice(0, headLen).arrayBuffer();
  const parsed = parseTiffInternal(headBuf, 0);
  Object.assign(exif, parsed.exif);

  const validCandidates = parsed.previewCandidates
    .filter((c) => c.offset >= 0 && c.length > 0 && c.offset + c.length <= file.size)
    .sort((a, b) => b.length - a.length);

  let chosenSlice: { offset: number; length: number } | null = null;
  let chosenArea = 0;
  for (const cand of validCandidates) {
    const soi = new Uint8Array(
      await file
        .slice(cand.offset, Math.min(file.size, cand.offset + 4))
        .arrayBuffer(),
    );
    if (soi.length >= 3 && soi[0] === 0xff && soi[1] === 0xd8 && soi[2] === 0xff) {
      const trimmedEnd = await trimTrailingPaddingToEoi(
        file,
        cand.offset,
        cand.offset + cand.length,
      );
      const candidate = {
        offset: cand.offset,
        length: Math.max(4, trimmedEnd - cand.offset),
      };
      const header = await inspectJpegHeader(file.slice(candidate.offset, candidate.offset + candidate.length));
      const area = (header.sofWidth ?? 0) * (header.sofHeight ?? 0);
      if (!chosenSlice || area > chosenArea || (area === chosenArea && candidate.length > chosenSlice.length)) {
        chosenSlice = candidate;
        chosenArea = area;
      }
    }
  }

  if (!chosenSlice || kind === "raw") {
    const scanned = await scanLargestEmbeddedJpeg(file, 0);
    if (scanned) {
      const header = await inspectJpegHeader(file.slice(scanned.offset, scanned.offset + scanned.length));
      const area = (header.sofWidth ?? 0) * (header.sofHeight ?? 0);
      if (!chosenSlice || area > chosenArea || (area === chosenArea && scanned.length > chosenSlice.length)) {
        chosenSlice = scanned;
      }
    }
  }

  if (!chosenSlice) {
    return {
      kind,
      exif,
      previewBlob: file.slice(0, file.size, "application/octet-stream"),
      previewHasOwnOrientation: false,
      previewByteOffset: 0,
      previewByteLength: file.size,
    };
  }

  const previewBlob = file.slice(
    chosenSlice.offset,
    chosenSlice.offset + chosenSlice.length,
    "image/jpeg",
  );
  const innerJpeg = await inspectJpegHeader(previewBlob);

  if (exif.width === null && innerJpeg.sofWidth !== null) {
    exif.width = innerJpeg.sofWidth;
  }
  if (exif.height === null && innerJpeg.sofHeight !== null) {
    exif.height = innerJpeg.sofHeight;
  }

  return {
    kind,
    exif,
    previewBlob,
    previewHasOwnOrientation: innerJpeg.hasOwnOrientation,
    previewByteOffset: chosenSlice.offset,
    previewByteLength: chosenSlice.length,
  };
}

/**
 * Inspect camera containers using embedded JPEG previews without loading the entire RAW file.
 */
export async function inspectPhotoContainer(
  file: Blob,
  fileName: string,
): Promise<ContainerInspection> {
  const probeLen = Math.min(32, file.size);
  const probeBuf = await file.slice(0, probeLen).arrayBuffer();
  const probeBytes = new Uint8Array(probeBuf);
  const kind = detectContainerKind(probeBytes, fileName);

  if (kind === "cr3") {
    return inspectCr3Container(file);
  }

  if (kind === "cr2" || kind === "raw") {
    return inspectTiffRawContainer(file, kind);
  }

  if (kind === "jpeg") {
    const exif = defaultExifMetadata();
    const jpegInfo = await inspectJpegHeader(file);
    Object.assign(exif, jpegInfo.exif);
    if (exif.width === null && jpegInfo.sofWidth !== null) {
      exif.width = jpegInfo.sofWidth;
    }
    if (exif.height === null && jpegInfo.sofHeight !== null) {
      exif.height = jpegInfo.sofHeight;
    }
    return {
      kind: "jpeg",
      exif,
      previewBlob: file,
      previewHasOwnOrientation: true,
      previewByteOffset: 0,
      previewByteLength: file.size,
    };
  }

  const exif = defaultExifMetadata();
  if (kind === "png" && probeBytes.length >= 24) {
    const view = new DataView(probeBuf);
    const w = view.getUint32(16, false);
    const h = view.getUint32(20, false);
    if (w > 0 && h > 0) {
      exif.width = w;
      exif.height = h;
    }
  }

  return {
    kind,
    exif,
    previewBlob: file,
    previewHasOwnOrientation: true,
    previewByteOffset: 0,
    previewByteLength: file.size,
  };
}
