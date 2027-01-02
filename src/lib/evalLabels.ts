import { inspectPhotoContainer } from "./canonContainer";
import { injectXmpIntoJpeg, inspectJpegHeaderFromBlob } from "./exporter";
import { HOCKEY_PIC_XMP_NAMESPACE, hasPreservedCaptureProperties, xmpCaptureAttributes } from "./xmpCaptureTime";

export const EVAL_LABEL_SCHEMA = "hockey-pic-eval-label/v1" as const;

export type EvalVerdict = "good" | "bad" | "maybe";

export const EVAL_VERDICTS: readonly EvalVerdict[] = ["good", "bad", "maybe"];

export const EVAL_DEFECT_TAGS = [
  "blurry",
  "back_focused",
  "facing_away",
  "occluded",
  "bad_framing",
  "wrong_team",
  "empty_ice",
  "exposure",
] as const;

export const EVAL_POSITIVE_TAGS = [
  "sharp_face",
  "peak_action",
  "goalie_save",
  "celebration",
  "portrait",
  "panoramic",
  "group_interaction",
  "off_balance",
  "unsafe",
] as const;

export type EvalDefectTag = (typeof EVAL_DEFECT_TAGS)[number];
export type EvalPositiveTag = (typeof EVAL_POSITIVE_TAGS)[number];
export type EvalReasonTag = EvalDefectTag | EvalPositiveTag;

export const ALL_EVAL_TAGS: readonly EvalReasonTag[] = [
  ...EVAL_DEFECT_TAGS,
  ...EVAL_POSITIVE_TAGS,
];

const VALID_TAG_SET = new Set<string>(ALL_EVAL_TAGS);
const VALID_VERDICT_SET = new Set<string>(EVAL_VERDICTS);

export interface EvalTagMeta {
  id: EvalReasonTag;
  label: string;
  shortcut: string;
  group: "defect" | "positive";
  description: string;
}

export const EVAL_TAG_META: readonly EvalTagMeta[] = [
  // Defect / negative tags
  {
    id: "blurry",
    label: "Blurry",
    shortcut: "Q",
    group: "defect",
    description: "Subject is out of focus or has motion blur",
  },
  {
    id: "back_focused",
    label: "Back-focused",
    shortcut: "W",
    group: "defect",
    description: "Background is sharp while the skater is soft",
  },
  {
    id: "facing_away",
    label: "Facing away",
    shortcut: "E",
    group: "defect",
    description: "Back of helmet only; face not visible",
  },
  {
    id: "occluded",
    label: "Occluded",
    shortcut: "R",
    group: "defect",
    description: "Blocked by glass, boards, referee, or another player",
  },
  {
    id: "bad_framing",
    label: "Bad framing",
    shortcut: "T",
    group: "defect",
    description: "Cut-off limbs, too distant, or awkward composition",
  },
  {
    id: "wrong_team",
    label: "Wrong team",
    shortcut: "Y",
    group: "defect",
    description: "Opponent-only or referee-only frame",
  },
  {
    id: "empty_ice",
    label: "Empty ice",
    shortcut: "I",
    group: "defect",
    description: "No active subject or dead play",
  },
  {
    id: "exposure",
    label: "Exposure",
    shortcut: "O",
    group: "defect",
    description: "Severe underexposure or blown highlights",
  },
  // Positive / eval-slice tags
  {
    id: "sharp_face",
    label: "Sharp face",
    shortcut: "F",
    group: "positive",
    description: "Crisp focus on face or eyes",
  },
  {
    id: "peak_action",
    label: "Peak action",
    shortcut: "P",
    group: "positive",
    description: "Loaded shot, check, battle, or explosive stride",
  },
  {
    id: "goalie_save",
    label: "Goalie save",
    shortcut: "S",
    group: "positive",
    description: "Active goalie save or crease drama",
  },
  {
    id: "celebration",
    label: "Celebration",
    shortcut: "C",
    group: "positive",
    description: "Goal celebration, raised arms, or bench emotion",
  },
  {
    id: "portrait",
    label: "Portrait",
    shortcut: "D",
    group: "positive",
    description: "Strong close-up or upper-body portrait",
  },
  {
    id: "panoramic",
    label: "Panoramic",
    shortcut: "V",
    group: "positive",
    description: "Wide shooter-to-goalie panoramic action frame",
  },
  {
    id: "group_interaction",
    label: "Group play",
    shortcut: "H",
    group: "positive",
    description: "Strong multi-player interaction or battle",
  },
  {
    id: "off_balance",
    label: "Off-balance",
    shortcut: "L",
    group: "positive",
    description: "Clear non-contact loss of control (off-balance eval)",
  },
  {
    id: "unsafe",
    label: "Unsafe / foul",
    shortcut: "U",
    group: "positive",
    description: "Possible injury or foul (withhold in off-balance eval)",
  },
];

export const EVAL_VERDICT_META: Readonly<
  Record<EvalVerdict, { label: string; shortcut: string; description: string }>
> = {
  good: {
    label: "Good",
    shortcut: "G",
    description: "Keeper-quality photo that should rank high",
  },
  bad: {
    label: "Bad",
    shortcut: "B",
    description: "Reject photo that should be culled or ranked low",
  },
  maybe: {
    label: "Maybe",
    shortcut: "M",
    description: "Borderline or ambiguous photo for eval calibration",
  },
};

export type EvalPrimaryBox = [number, number, number, number];

export interface EvalPhotoLabel {
  schema: typeof EVAL_LABEL_SCHEMA;
  verdict: EvalVerdict;
  rating?: number;
  tags: EvalReasonTag[];
  jersey?: string;
  primaryBox?: EvalPrimaryBox;
  notes?: string;
  updatedAt: string;
}

/**
 * Normalizes a single primary player jersey number for Labelling Mode.
 * - Empty / whitespace returns `""` (clears the number).
 * - Strips leading `#` and whitespace.
 * - Accepts `"00"`, `"0"`, or `"1"`–`"99"` (normalizing `"07"` → `"7"`).
 * - Returns `null` for non-numeric or multi-player inputs.
 */
export function normalizePrimaryPlayerNumber(raw: string): string | null {
  const cleaned = raw.trim().replace(/^#+\s*/, "").trim();
  if (!cleaned) return "";
  if (cleaned === "00") return "00";
  if (!/^\d{1,2}$/.test(cleaned)) return null;
  const num = Number.parseInt(cleaned, 10);
  if (!Number.isFinite(num) || num < 0 || num > 99) return null;
  return String(num);
}

function normalizePrimaryBox(raw: unknown): EvalPrimaryBox | undefined {
  if (!Array.isArray(raw) || raw.length !== 4) return undefined;
  const nums = raw.map((v) => (typeof v === "number" && Number.isFinite(v) ? v : Number.NaN));
  if (nums.some((n) => Number.isNaN(n))) return undefined;
  const [x1, y1, x2, y2] = nums.map((n) => Math.round(Math.max(0, Math.min(1, n)) * 10000) / 10000) as EvalPrimaryBox;
  if (x2 <= x1 || y2 <= y1) return undefined;
  return [x1, y1, x2, y2];
}

export interface EvalLabelSummary {
  total: number;
  labeled: number;
  unlabeled: number;
  verdicts: Record<EvalVerdict, number>;
  ratings: Record<number, number>;
  tags: Partial<Record<EvalReasonTag, number>>;
}

export function normalizeEvalLabel(raw: unknown): EvalPhotoLabel | null {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const obj = raw as Record<string, unknown>;
  if (obj.schema !== EVAL_LABEL_SCHEMA) return null;
  if (typeof obj.verdict !== "string" || !VALID_VERDICT_SET.has(obj.verdict)) {
    return null;
  }

  const verdict = obj.verdict as EvalVerdict;
  const tags: EvalReasonTag[] = [];
  if (Array.isArray(obj.tags)) {
    for (const item of obj.tags) {
      if (typeof item === "string" && VALID_TAG_SET.has(item)) {
        const tag = item as EvalReasonTag;
        if (!tags.includes(tag)) tags.push(tag);
      }
    }
  }

  let rating: number | undefined;
  if (typeof obj.rating === "number" && Number.isFinite(obj.rating)) {
    const rounded = Math.round(obj.rating);
    if (rounded >= 1 && rounded <= 5) rating = rounded;
  }

  let jersey: string | undefined;
  if (typeof obj.jersey === "string") {
    const clean = obj.jersey.trim().slice(0, 16);
    if (clean) jersey = clean;
  }

  const primaryBox = normalizePrimaryBox(obj.primaryBox);

  let notes: string | undefined;
  if (typeof obj.notes === "string") {
    const clean = obj.notes.trim().slice(0, 500);
    if (clean) notes = clean;
  }

  const updatedAt =
    typeof obj.updatedAt === "string" && obj.updatedAt.trim().length > 0
      ? obj.updatedAt.trim()
      : new Date().toISOString();

  const out: EvalPhotoLabel = {
    schema: EVAL_LABEL_SCHEMA,
    verdict,
    tags,
    updatedAt,
  };
  if (rating !== undefined) out.rating = rating;
  if (jersey !== undefined) out.jersey = jersey;
  if (primaryBox !== undefined) out.primaryBox = primaryBox;
  if (notes !== undefined) out.notes = notes;
  return out;
}

export function createEvalLabel(
  verdict: EvalVerdict,
  overrides?: Partial<Omit<EvalPhotoLabel, "schema" | "verdict">>,
): EvalPhotoLabel {
  const normalized = normalizeEvalLabel({
    schema: EVAL_LABEL_SCHEMA,
    verdict,
    tags: overrides?.tags ?? [],
    rating: overrides?.rating,
    jersey: overrides?.jersey,
    primaryBox: overrides?.primaryBox,
    notes: overrides?.notes,
    updatedAt: overrides?.updatedAt ?? new Date().toISOString(),
  });
  return (
    normalized ?? {
      schema: EVAL_LABEL_SCHEMA,
      verdict,
      tags: [],
      updatedAt: new Date().toISOString(),
    }
  );
}

export function applyVerdictToLabel(
  current: EvalPhotoLabel | null,
  verdict: EvalVerdict,
  now = new Date().toISOString(),
): EvalPhotoLabel {
  if (!current) {
    return createEvalLabel(verdict, { updatedAt: now });
  }
  return createEvalLabel(verdict, {
    rating: current.rating,
    tags: current.tags,
    jersey: current.jersey,
    primaryBox: current.primaryBox,
    notes: current.notes,
    updatedAt: now,
  });
}

export function applyRatingToLabel(
  current: EvalPhotoLabel | null,
  rating: number,
  now = new Date().toISOString(),
): EvalPhotoLabel {
  const clamped = Math.max(1, Math.min(5, Math.round(rating)));
  const inferredVerdict: EvalVerdict =
    current?.verdict ?? (clamped >= 4 ? "good" : clamped === 3 ? "maybe" : "bad");
  return createEvalLabel(inferredVerdict, {
    rating: clamped,
    tags: current?.tags ?? [],
    jersey: current?.jersey,
    primaryBox: current?.primaryBox,
    notes: current?.notes,
    updatedAt: now,
  });
}

export function toggleTagOnLabel(
  current: EvalPhotoLabel | null,
  tag: EvalReasonTag,
  now = new Date().toISOString(),
): EvalPhotoLabel {
  const existing = current?.tags ?? [];
  const has = existing.includes(tag);
  const nextTags = has ? existing.filter((t) => t !== tag) : [...existing, tag];
  const isDefect = (EVAL_DEFECT_TAGS as readonly string[]).includes(tag);
  const verdict: EvalVerdict =
    current?.verdict ?? (isDefect || tag === "unsafe" ? "bad" : "good");
  return createEvalLabel(verdict, {
    rating: current?.rating,
    tags: nextTags,
    jersey: current?.jersey,
    primaryBox: current?.primaryBox,
    notes: current?.notes,
    updatedAt: now,
  });
}

export function updateLabelMetadata(
  current: EvalPhotoLabel | null,
  patch: { jersey?: string; primaryBox?: EvalPrimaryBox; notes?: string },
  now = new Date().toISOString(),
): EvalPhotoLabel | null {
  const jersey = patch.jersey !== undefined ? patch.jersey.trim() : current?.jersey;
  const primaryBox = patch.primaryBox !== undefined ? patch.primaryBox : current?.primaryBox;
  const notes = patch.notes !== undefined ? patch.notes.trim() : current?.notes;
  if (!current && !jersey && !notes) return null;
  return createEvalLabel(current?.verdict ?? "maybe", {
    rating: current?.rating,
    tags: current?.tags ?? [],
    jersey: jersey || undefined,
    primaryBox,
    notes: notes || undefined,
    updatedAt: now,
  });
}

export type EvalShortcutAction =
  | { type: "verdict"; verdict: EvalVerdict }
  | { type: "clear" }
  | { type: "rating"; rating: number }
  | { type: "tag"; tag: EvalReasonTag }
  | { type: "navigate"; delta: -1 | 1 }
  | { type: "jump"; target: "first" | "last" | "next_unlabeled" }
  | { type: "toggle_zoom" }
  | { type: "toggle_auto_advance" }
  | { type: "toggle_pose_overlay" }
  | { type: "focus"; field: "jersey" | "notes" }
  | { type: "toggle_help" };

const TAG_BY_SHORTCUT = new Map<string, EvalReasonTag>(
  EVAL_TAG_META.map((meta) => [meta.shortcut.toLowerCase(), meta.id]),
);

export function resolveEvalShortcut(key: string): EvalShortcutAction | null {
  if (key === "ArrowLeft") return { type: "navigate", delta: -1 };
  if (key === "ArrowRight") return { type: "navigate", delta: 1 };
  if (key === "Home") return { type: "jump", target: "first" };
  if (key === "End") return { type: "jump", target: "last" };
  if (key === "#") return { type: "focus", field: "jersey" };
  if (key === "/") return { type: "focus", field: "notes" };
  if (key === "?") return { type: "toggle_help" };

  const lower = key.toLowerCase();
  if (lower === "g") return { type: "verdict", verdict: "good" };
  if (lower === "b") return { type: "verdict", verdict: "bad" };
  if (lower === "m") return { type: "verdict", verdict: "maybe" };
  if (lower === "x" || lower === "0") return { type: "clear" };
  if (lower >= "1" && lower <= "5") {
    return { type: "rating", rating: Number(lower) };
  }
  if (lower === "n") return { type: "jump", target: "next_unlabeled" };
  if (lower === "z") return { type: "toggle_zoom" };
  if (lower === "a") return { type: "toggle_auto_advance" };
  if (lower === "k") return { type: "toggle_pose_overlay" };
  if (lower === "j") return { type: "focus", field: "jersey" };

  const tag = TAG_BY_SHORTCUT.get(lower);
  if (tag) return { type: "tag", tag };
  return null;
}

/* ============================================================================
 * Lossless JPEG EXIF APP1 UserComment (Tag 0x9286) Reader & Writer
 * ========================================================================== */

const EXIF_HEADER_BYTES = new Uint8Array([0x45, 0x78, 0x69, 0x66, 0x00, 0x00]); // "Exif\0\0"
const USER_COMMENT_ASCII_PREFIX = new Uint8Array([
  0x41, 0x53, 0x43, 0x49, 0x49, 0x00, 0x00, 0x00,
]); // "ASCII\0\0\0"

const TAG_ORIENTATION = 0x0112;
const TAG_EXIF_IFD_POINTER = 0x8769;
const TAG_USER_COMMENT = 0x9286;

const TIFF_TYPE_SHORT = 3;
const TIFF_TYPE_LONG = 4;
const TIFF_TYPE_UNDEFINED = 7;

const TIFF_TYPE_SIZES: Readonly<Record<number, number>> = {
  1: 1,
  2: 1,
  3: 2,
  4: 4,
  5: 8,
  6: 1,
  7: 1,
  8: 2,
  9: 4,
  10: 8,
  11: 4,
  12: 8,
};

const DEFAULT_USER_COMMENT_SLOT_BYTES = 2048;
const MAX_APP1_SEGMENT_LENGTH = 0xffff;
const MAX_EXIF_TIFF_BYTES = MAX_APP1_SEGMENT_LENGTH - 2 - EXIF_HEADER_BYTES.length;
const INITIAL_HEADER_READ_BYTES = 65_536;
const MAX_HEADER_READ_BYTES = 4 * 1024 * 1024;

function startsWithBytes(
  haystack: Uint8Array,
  offset: number,
  needle: Uint8Array,
): boolean {
  if (offset < 0 || offset + needle.length > haystack.length) return false;
  for (let i = 0; i < needle.length; i += 1) {
    if (haystack[offset + i] !== needle[i]) return false;
  }
  return true;
}

function encodeAsciiJson(value: unknown): Uint8Array {
  const raw = JSON.stringify(value);
  let escaped = "";
  for (let i = 0; i < raw.length; i += 1) {
    const code = raw.charCodeAt(i);
    if (code >= 0x80) {
      escaped += `\\u${code.toString(16).padStart(4, "0")}`;
    } else {
      escaped += raw[i]!;
    }
  }
  const out = new Uint8Array(escaped.length);
  for (let i = 0; i < escaped.length; i += 1) {
    out[i] = escaped.charCodeAt(i);
  }
  return out;
}

function encodeUserCommentRaw(label: object): Uint8Array {
  const jsonBytes = encodeAsciiJson(label);
  const out = new Uint8Array(USER_COMMENT_ASCII_PREFIX.length + jsonBytes.length);
  out.set(USER_COMMENT_ASCII_PREFIX, 0);
  out.set(jsonBytes, USER_COMMENT_ASCII_PREFIX.length);
  return out;
}

function padUserComment(raw: Uint8Array, targetLength: number): Uint8Array {
  if (targetLength <= raw.length) return raw;
  const out = new Uint8Array(targetLength);
  out.fill(0x20); // ASCII space (valid trailing JSON whitespace)
  out.set(raw, 0);
  return out;
}

function encodeBlankUserComment(length: number): Uint8Array {
  const out = new Uint8Array(length);
  if (length >= USER_COMMENT_ASCII_PREFIX.length) {
    out.set(USER_COMMENT_ASCII_PREFIX, 0);
    out.fill(0x20, USER_COMMENT_ASCII_PREFIX.length);
  }
  return out;
}

function decodeAsciiBytes(bytes: Uint8Array): string {
  let out = "";
  for (let i = 0; i < bytes.length; i += 1) {
    const b = bytes[i]!;
    if (b === 0) continue;
    out += String.fromCharCode(b);
  }
  return out;
}

function isBlankUserCommentBytes(bytes: Uint8Array): boolean {
  const payload = startsWithBytes(bytes, 0, USER_COMMENT_ASCII_PREFIX)
    ? bytes.subarray(USER_COMMENT_ASCII_PREFIX.length)
    : bytes;
  for (let i = 0; i < payload.length; i += 1) {
    const b = payload[i]!;
    if (b !== 0x00 && b !== 0x20 && b !== 0x09 && b !== 0x0a && b !== 0x0d) {
      return false;
    }
  }
  return true;
}

function parseUserCommentLabel(bytes: Uint8Array): EvalPhotoLabel | null {
  if (bytes.length === 0) return null;
  const payload = startsWithBytes(bytes, 0, USER_COMMENT_ASCII_PREFIX)
    ? bytes.subarray(USER_COMMENT_ASCII_PREFIX.length)
    : bytes;
  const text = decodeAsciiBytes(payload).trim();
  if (!text.startsWith("{") || !text.includes(EVAL_LABEL_SCHEMA)) {
    return null;
  }
  try {
    return normalizeEvalLabel(JSON.parse(text));
  } catch {
    return null;
  }
}

interface JpegSegmentSpan {
  segStart: number;
  segEnd: number;
  marker: number;
  dataOffset: number;
  isExifApp1: boolean;
  isApp0: boolean;
}

interface ParsedJpegExifLayout {
  sosOffset: number;
  segments: JpegSegmentSpan[];
  exifSegmentIndex: number;
}

type JpegScanResult =
  | { status: "invalid" }
  | { status: "need_more_bytes"; minRequiredBytes: number }
  | ({ status: "ok" } & ParsedJpegExifLayout);

function scanJpegSegmentsForExif(
  bytes: Uint8Array,
  isCompleteFile: boolean,
): JpegScanResult {
  if (bytes.byteLength < 4) {
    return isCompleteFile
      ? { status: "invalid" }
      : { status: "need_more_bytes", minRequiredBytes: 4 };
  }
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return { status: "invalid" };
  }

  const segments: JpegSegmentSpan[] = [];
  let exifSegmentIndex = -1;
  let offset = 2;

  while (offset < bytes.byteLength) {
    const segStart = offset;
    if (bytes[offset] !== 0xff) {
      return { status: "invalid" };
    }
    let markerPos = offset + 1;
    while (markerPos < bytes.byteLength && bytes[markerPos] === 0xff) {
      markerPos += 1;
    }
    if (markerPos >= bytes.byteLength) {
      return isCompleteFile
        ? { status: "invalid" }
        : { status: "need_more_bytes", minRequiredBytes: markerPos + 16 };
    }

    const marker = bytes[markerPos]!;
    if (marker === 0x00) return { status: "invalid" };

    if (marker === 0xda || marker === 0xd9) {
      return {
        status: "ok",
        sosOffset: segStart,
        segments,
        exifSegmentIndex,
      };
    }

    if (marker === 0x01 || marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) {
      segments.push({
        segStart,
        segEnd: markerPos + 1,
        marker,
        dataOffset: markerPos + 1,
        isExifApp1: false,
        isApp0: false,
      });
      offset = markerPos + 1;
      continue;
    }

    if (markerPos + 2 >= bytes.byteLength) {
      return isCompleteFile
        ? { status: "invalid" }
        : { status: "need_more_bytes", minRequiredBytes: markerPos + 4 };
    }

    const segLength = (bytes[markerPos + 1]! << 8) | bytes[markerPos + 2]!;
    if (segLength < 2) return { status: "invalid" };

    const segEnd = markerPos + 1 + segLength;
    if (segEnd > bytes.byteLength) {
      return isCompleteFile
        ? { status: "invalid" }
        : { status: "need_more_bytes", minRequiredBytes: segEnd + 16 };
    }

    const dataOffset = markerPos + 3;
    const isExifApp1 =
      marker === 0xe1 && startsWithBytes(bytes, dataOffset, EXIF_HEADER_BYTES);
    if (isExifApp1 && exifSegmentIndex === -1) {
      exifSegmentIndex = segments.length;
    }
    segments.push({
      segStart,
      segEnd,
      marker,
      dataOffset,
      isExifApp1,
      isApp0: marker === 0xe0,
    });
    offset = segEnd;
  }

  return isCompleteFile
    ? { status: "invalid" }
    : { status: "need_more_bytes", minRequiredBytes: bytes.byteLength + 16 };
}

interface RawIfdEntry {
  tag: number;
  type: number;
  count: number;
  rawValueField: Uint8Array; // 4 bytes
  entryRelOffset: number;
}

interface ParsedIfd {
  relOffset: number;
  entries: RawIfdEntry[];
  nextIfdOffset: number;
}

interface ParsedTiffInfo {
  le: boolean;
  ifd0Offset: number;
  ifd0: ParsedIfd;
  exifPointerEntry: RawIfdEntry | null;
  exifIfdOffset: number | null;
  exifIfd: ParsedIfd | null;
  userCommentEntry: RawIfdEntry | null;
  userCommentValueRelOffset: number | null;
  userCommentByteLength: number;
}

function parseIfd(
  tiffBytes: Uint8Array,
  view: DataView,
  relOffset: number,
  le: boolean,
): ParsedIfd | null {
  if (relOffset < 8 || relOffset + 2 > tiffBytes.byteLength) return null;
  const count = view.getUint16(relOffset, le);
  if (count > 4096) return null;
  const tableEnd = relOffset + 2 + count * 12;
  if (tableEnd > tiffBytes.byteLength) return null;

  const entries: RawIfdEntry[] = [];
  for (let i = 0; i < count; i += 1) {
    const entryRelOffset = relOffset + 2 + i * 12;
    const tag = view.getUint16(entryRelOffset, le);
    const type = view.getUint16(entryRelOffset + 2, le);
    const itemCount = view.getUint32(entryRelOffset + 4, le);
    const rawValueField = tiffBytes.slice(entryRelOffset + 8, entryRelOffset + 12);
    entries.push({
      tag,
      type,
      count: itemCount,
      rawValueField,
      entryRelOffset,
    });
  }
  const nextIfdOffset =
    tableEnd + 4 <= tiffBytes.byteLength ? view.getUint32(tableEnd, le) : 0;
  return { relOffset, entries, nextIfdOffset };
}

function parseTiffForUserComment(tiffBytes: Uint8Array): ParsedTiffInfo | null {
  if (tiffBytes.byteLength < 8) return null;
  const b0 = tiffBytes[0];
  const b1 = tiffBytes[1];
  let le: boolean;
  if (b0 === 0x49 && b1 === 0x49) {
    le = true;
  } else if (b0 === 0x4d && b1 === 0x4d) {
    le = false;
  } else {
    return null;
  }

  const view = new DataView(
    tiffBytes.buffer,
    tiffBytes.byteOffset,
    tiffBytes.byteLength,
  );
  if (view.getUint16(2, le) !== 42) return null;

  const ifd0Offset = view.getUint32(4, le);
  const ifd0 = parseIfd(tiffBytes, view, ifd0Offset, le);
  if (!ifd0) return null;

  const exifPointerEntry =
    ifd0.entries.find((e) => e.tag === TAG_EXIF_IFD_POINTER) ?? null;
  let exifIfdOffset: number | null = null;
  let exifIfd: ParsedIfd | null = null;
  let userCommentEntry: RawIfdEntry | null = null;
  let userCommentValueRelOffset: number | null = null;
  let userCommentByteLength = 0;

  if (exifPointerEntry) {
    const ptrView = new DataView(
      exifPointerEntry.rawValueField.buffer,
      exifPointerEntry.rawValueField.byteOffset,
      4,
    );
    const candidateOffset = ptrView.getUint32(0, le);
    const parsedExif = parseIfd(tiffBytes, view, candidateOffset, le);
    if (parsedExif) {
      exifIfdOffset = candidateOffset;
      exifIfd = parsedExif;
      userCommentEntry =
        parsedExif.entries.find((e) => e.tag === TAG_USER_COMMENT) ?? null;
      if (userCommentEntry) {
        const unit = TIFF_TYPE_SIZES[userCommentEntry.type] ?? 1;
        const byteLen = userCommentEntry.count * unit;
        if (byteLen > 0 && byteLen <= tiffBytes.byteLength) {
          if (byteLen <= 4) {
            userCommentValueRelOffset = userCommentEntry.entryRelOffset + 8;
            userCommentByteLength = byteLen;
          } else {
            const valView = new DataView(
              userCommentEntry.rawValueField.buffer,
              userCommentEntry.rawValueField.byteOffset,
              4,
            );
            const rel = valView.getUint32(0, le);
            if (rel >= 8 && rel + byteLen <= tiffBytes.byteLength) {
              userCommentValueRelOffset = rel;
              userCommentByteLength = byteLen;
            }
          }
        }
      }
    }
  }

  return {
    le,
    ifd0Offset,
    ifd0,
    exifPointerEntry,
    exifIfdOffset,
    exifIfd,
    userCommentEntry,
    userCommentValueRelOffset,
    userCommentByteLength,
  };
}

export type JpegPrefixLabelResult =
  | { status: "ok"; label: EvalPhotoLabel | null }
  | { status: "need_more_bytes"; minRequiredBytes: number }
  | { status: "invalid" };

/**
 * Segment-aware prefix reader for streaming/chunked JPEG reads (Blob slices or Node fd reads).
 */
export function readEvalLabelFromJpegPrefix(
  bytes: Uint8Array,
  isCompleteFile: boolean,
): JpegPrefixLabelResult {
  const scan = scanJpegSegmentsForExif(bytes, isCompleteFile);
  if (scan.status !== "ok") return scan;
  if (scan.exifSegmentIndex === -1) return { status: "ok", label: null };
  const seg = scan.segments[scan.exifSegmentIndex]!;
  const tiffStart = seg.dataOffset + EXIF_HEADER_BYTES.length;
  if (tiffStart >= seg.segEnd) return { status: "ok", label: null };
  const tiffBytes = bytes.subarray(tiffStart, seg.segEnd);
  const parsed = parseTiffForUserComment(tiffBytes);
  if (
    !parsed ||
    parsed.userCommentValueRelOffset === null ||
    parsed.userCommentByteLength <= 0
  ) {
    return { status: "ok", label: null };
  }
  return {
    status: "ok",
    label: parseUserCommentLabel(
      tiffBytes.subarray(
        parsed.userCommentValueRelOffset,
        parsed.userCommentValueRelOffset + parsed.userCommentByteLength,
      ),
    ),
  };
}

/**
 * Reads an EvalPhotoLabel stored in a JPEG's EXIF UserComment (tag 0x9286).
 * Returns null if the JPEG has no EXIF eval label.
 */
export function readEvalLabelFromJpegBytes(
  bytes: Uint8Array,
): EvalPhotoLabel | null {
  const result = readEvalLabelFromJpegPrefix(bytes, true);
  return result.status === "ok" ? result.label : null;
}

/**
 * Reads an EvalPhotoLabel from a Blob/File by slicing only the JPEG header.
 */
export async function readEvalLabelFromBlob(
  blob: Blob,
): Promise<EvalPhotoLabel | null> {
  if (blob.size < 4) return null;
  let windowBytes = Math.min(blob.size, INITIAL_HEADER_READ_BYTES);
  while (windowBytes <= blob.size) {
    const isComplete = windowBytes === blob.size;
    const buf = await blob.slice(0, windowBytes).arrayBuffer();
    const result = readEvalLabelFromJpegPrefix(new Uint8Array(buf), isComplete);
    if (result.status === "ok") return result.label;
    if (
      result.status === "invalid" ||
      isComplete ||
      windowBytes >= MAX_HEADER_READ_BYTES
    ) {
      return null;
    }
    windowBytes = Math.min(
      blob.size,
      Math.min(
        MAX_HEADER_READ_BYTES,
        Math.max(windowBytes * 2, result.minRequiredBytes),
      ),
    );
  }
  return null;
}

function makeUint32Field(value: number, le: boolean): Uint8Array {
  const out = new Uint8Array(4);
  new DataView(out.buffer).setUint32(0, value >>> 0, le);
  return out;
}

function makeUint16Field(value: number, le: boolean): Uint8Array {
  const out = new Uint8Array(4);
  new DataView(out.buffer).setUint16(0, value & 0xffff, le);
  return out;
}

function serializeIfd(
  entries: RawIfdEntry[],
  nextIfdOffset: number,
  le: boolean,
): Uint8Array {
  const sorted = [...entries].sort((a, b) => a.tag - b.tag);
  const out = new Uint8Array(2 + sorted.length * 12 + 4);
  const view = new DataView(out.buffer);
  view.setUint16(0, sorted.length, le);
  for (let i = 0; i < sorted.length; i += 1) {
    const entry = sorted[i]!;
    const pos = 2 + i * 12;
    view.setUint16(pos, entry.tag, le);
    view.setUint16(pos + 2, entry.type, le);
    view.setUint32(pos + 4, entry.count, le);
    out.set(entry.rawValueField, pos + 8);
  }
  view.setUint32(2 + sorted.length * 12, nextIfdOffset >>> 0, le);
  return out;
}

function buildMinimalExifTiffWithUserComment(slotBytes: Uint8Array): Uint8Array {
  const le = true;
  const ifd0Offset = 8;
  const ifd0Size = 2 + 2 * 12 + 4; // 2 entries: Orientation, ExifIFD
  const exifIfdOffset = ifd0Offset + ifd0Size;
  const exifIfdSize = 2 + 1 * 12 + 4; // 1 entry: UserComment
  const userCommentOffset = exifIfdOffset + exifIfdSize;
  const totalSize = userCommentOffset + slotBytes.byteLength;

  const tiff = new Uint8Array(totalSize);
  const view = new DataView(tiff.buffer);
  tiff[0] = 0x49; // "II"
  tiff[1] = 0x49;
  view.setUint16(2, 42, le);
  view.setUint32(4, ifd0Offset, le);

  const ifd0Bytes = serializeIfd(
    [
      {
        tag: TAG_ORIENTATION,
        type: TIFF_TYPE_SHORT,
        count: 1,
        rawValueField: makeUint16Field(1, le),
        entryRelOffset: 0,
      },
      {
        tag: TAG_EXIF_IFD_POINTER,
        type: TIFF_TYPE_LONG,
        count: 1,
        rawValueField: makeUint32Field(exifIfdOffset, le),
        entryRelOffset: 0,
      },
    ],
    0,
    le,
  );
  tiff.set(ifd0Bytes, ifd0Offset);

  const exifIfdBytes = serializeIfd(
    [
      {
        tag: TAG_USER_COMMENT,
        type: TIFF_TYPE_UNDEFINED,
        count: slotBytes.byteLength,
        rawValueField: makeUint32Field(userCommentOffset, le),
        entryRelOffset: 0,
      },
    ],
    0,
    le,
  );
  tiff.set(exifIfdBytes, exifIfdOffset);
  tiff.set(slotBytes, userCommentOffset);
  return tiff;
}

function buildExifApp1Segment(tiffBytes: Uint8Array): Uint8Array | null {
  const segLength = 2 + EXIF_HEADER_BYTES.length + tiffBytes.byteLength;
  if (segLength > MAX_APP1_SEGMENT_LENGTH) return null;
  const out = new Uint8Array(2 + segLength);
  out[0] = 0xff;
  out[1] = 0xe1;
  out[2] = (segLength >> 8) & 0xff;
  out[3] = segLength & 0xff;
  out.set(EXIF_HEADER_BYTES, 4);
  out.set(tiffBytes, 4 + EXIF_HEADER_BYTES.length);
  return out;
}

function buildAppendedExifTiff(
  oldTiffBytes: Uint8Array,
  parsed: ParsedTiffInfo,
  rawPayload: Uint8Array,
): Uint8Array | null {
  const le = parsed.le;
  const appendStart = (oldTiffBytes.byteLength + 1) & ~1;

  if (parsed.exifIfd && parsed.exifPointerEntry) {
    const keptExifEntries = parsed.exifIfd.entries.filter(
      (e) => e.tag !== TAG_USER_COMMENT,
    );
    const newExifIfdSize = 2 + (keptExifEntries.length + 1) * 12 + 4;
    const minNeeded = appendStart + newExifIfdSize + rawPayload.byteLength;
    if (minNeeded > MAX_EXIF_TIFF_BYTES) return null;

    const preferredSlotLen = Math.max(
      rawPayload.byteLength,
      Math.min(
        DEFAULT_USER_COMMENT_SLOT_BYTES,
        MAX_EXIF_TIFF_BYTES - appendStart - newExifIfdSize,
      ),
    );
    const slotBytes = padUserComment(rawPayload, preferredSlotLen);
    const newExifIfdRel = appendStart;
    const newUserCommentRel = newExifIfdRel + newExifIfdSize;
    const newTiff = new Uint8Array(newUserCommentRel + slotBytes.byteLength);
    newTiff.set(oldTiffBytes, 0);

    // Update IFD0's ExifIFDPointer value in place to point to the appended ExifIFD
    const view = new DataView(newTiff.buffer);
    view.setUint32(parsed.exifPointerEntry.entryRelOffset + 8, newExifIfdRel, le);

    const newExifIfdBytes = serializeIfd(
      [
        ...keptExifEntries,
        {
          tag: TAG_USER_COMMENT,
          type: TIFF_TYPE_UNDEFINED,
          count: slotBytes.byteLength,
          rawValueField: makeUint32Field(newUserCommentRel, le),
          entryRelOffset: 0,
        },
      ],
      parsed.exifIfd.nextIfdOffset,
      le,
    );
    newTiff.set(newExifIfdBytes, newExifIfdRel);
    newTiff.set(slotBytes, newUserCommentRel);
    return newTiff;
  }

  // No ExifIFD yet: append a new IFD0 (with ExifIFD pointer) + new ExifIFD + UserComment
  const keptIfd0Entries = parsed.ifd0.entries.filter(
    (e) => e.tag !== TAG_EXIF_IFD_POINTER,
  );
  const newIfd0Size = 2 + (keptIfd0Entries.length + 1) * 12 + 4;
  const newExifIfdSize = 2 + 1 * 12 + 4;
  const minNeeded =
    appendStart + newIfd0Size + newExifIfdSize + rawPayload.byteLength;
  if (minNeeded > MAX_EXIF_TIFF_BYTES) return null;

  const preferredSlotLen = Math.max(
    rawPayload.byteLength,
    Math.min(
      DEFAULT_USER_COMMENT_SLOT_BYTES,
      MAX_EXIF_TIFF_BYTES - appendStart - newIfd0Size - newExifIfdSize,
    ),
  );
  const slotBytes = padUserComment(rawPayload, preferredSlotLen);
  const newIfd0Rel = appendStart;
  const newExifIfdRel = newIfd0Rel + newIfd0Size;
  const newUserCommentRel = newExifIfdRel + newExifIfdSize;
  const newTiff = new Uint8Array(newUserCommentRel + slotBytes.byteLength);
  newTiff.set(oldTiffBytes, 0);

  // Update TIFF header's IFD0 offset to point to the appended IFD0
  const view = new DataView(newTiff.buffer);
  view.setUint32(4, newIfd0Rel, le);

  const newIfd0Bytes = serializeIfd(
    [
      ...keptIfd0Entries,
      {
        tag: TAG_EXIF_IFD_POINTER,
        type: TIFF_TYPE_LONG,
        count: 1,
        rawValueField: makeUint32Field(newExifIfdRel, le),
        entryRelOffset: 0,
      },
    ],
    parsed.ifd0.nextIfdOffset,
    le,
  );
  const newExifIfdBytes = serializeIfd(
    [
      {
        tag: TAG_USER_COMMENT,
        type: TIFF_TYPE_UNDEFINED,
        count: slotBytes.byteLength,
        rawValueField: makeUint32Field(newUserCommentRel, le),
        entryRelOffset: 0,
      },
    ],
    0,
    le,
  );

  newTiff.set(newIfd0Bytes, newIfd0Rel);
  newTiff.set(newExifIfdBytes, newExifIfdRel);
  newTiff.set(slotBytes, newUserCommentRel);
  return newTiff;
}

function buildSplicedJpegHeader(
  sourceHeaderBytes: Uint8Array,
  layout: ParsedJpegExifLayout,
  newExifSegment: Uint8Array,
): Uint8Array {
  let totalHeaderBytes = 2; // SOI
  let replaced = false;
  let insertAfterApp0 = -1;

  for (let i = 0; i < layout.segments.length; i += 1) {
    const seg = layout.segments[i]!;
    if (i === layout.exifSegmentIndex) {
      totalHeaderBytes += newExifSegment.byteLength;
      replaced = true;
    } else {
      totalHeaderBytes += seg.segEnd - seg.segStart;
      if (seg.isApp0) insertAfterApp0 = i;
    }
  }
  if (!replaced) {
    totalHeaderBytes += newExifSegment.byteLength;
  }

  const out = new Uint8Array(totalHeaderBytes);
  out[0] = 0xff;
  out[1] = 0xd8;
  let writePos = 2;

  if (!replaced && insertAfterApp0 === -1) {
    out.set(newExifSegment, writePos);
    writePos += newExifSegment.byteLength;
  }

  for (let i = 0; i < layout.segments.length; i += 1) {
    const seg = layout.segments[i]!;
    if (i === layout.exifSegmentIndex) {
      out.set(newExifSegment, writePos);
      writePos += newExifSegment.byteLength;
    } else {
      const slice = sourceHeaderBytes.subarray(seg.segStart, seg.segEnd);
      out.set(slice, writePos);
      writePos += slice.byteLength;
      if (!replaced && i === insertAfterApp0) {
        out.set(newExifSegment, writePos);
        writePos += newExifSegment.byteLength;
      }
    }
  }

  return out;
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) return false;
  for (let i = 0; i < a.byteLength; i += 1) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

export interface ExifLabelWriteResult {
  bytes: Uint8Array;
  modified: boolean;
  strategy: "in_place_exif_patch" | "header_splice" | "unchanged" | "unsupported";
  patchOffset?: number;
  patchBytes?: Uint8Array;
}

/**
 * Losslessly writes (or clears when `label` is null) an EvalPhotoLabel into a
 * JPEG's EXIF UserComment (tag 0x9286). Preserves all existing camera EXIF tags,
 * MakerNote offsets, XMP/ICC segments, and compressed SOS scan bytes untouched.
 */
export function writeEvalLabelToJpegBytes(
  jpegBytes: Uint8Array,
  label: EvalPhotoLabel | null,
): ExifLabelWriteResult {
  return writeUserComment(jpegBytes, label, (slice) => parseUserCommentLabel(slice) !== null);
}

/**
 * Writes `value` as ASCII JSON into the UserComment. An existing slot is patched in
 * place when `isOwn` accepts its current content (or it is blank) and it is large enough.
 */
export function writeUserComment(
  jpegBytes: Uint8Array,
  label: object | null,
  isOwn: (slice: Uint8Array) => boolean,
): ExifLabelWriteResult {
  const scan = scanJpegSegmentsForExif(jpegBytes, true);
  if (scan.status !== "ok") {
    return { bytes: jpegBytes, modified: false, strategy: "unsupported" };
  }

  const exifSeg =
    scan.exifSegmentIndex !== -1 ? scan.segments[scan.exifSegmentIndex]! : null;

  if (exifSeg) {
    const tiffStart = exifSeg.dataOffset + EXIF_HEADER_BYTES.length;
    const oldTiffBytes = jpegBytes.subarray(tiffStart, exifSeg.segEnd);
    const parsed = parseTiffForUserComment(oldTiffBytes);

    if (label === null) {
      if (
        !parsed ||
        parsed.userCommentValueRelOffset === null ||
        parsed.userCommentByteLength <= 0
      ) {
        return { bytes: jpegBytes, modified: false, strategy: "unchanged" };
      }
      const existingSlice = oldTiffBytes.subarray(
        parsed.userCommentValueRelOffset,
        parsed.userCommentValueRelOffset + parsed.userCommentByteLength,
      );
      if (!isOwn(existingSlice)) {
        return { bytes: jpegBytes, modified: false, strategy: "unchanged" };
      }
      const blank = encodeBlankUserComment(parsed.userCommentByteLength);
      const patchOffset = tiffStart + parsed.userCommentValueRelOffset;
      const patched = jpegBytes.slice();
      patched.set(blank, patchOffset);
      return {
        bytes: patched,
        modified: true,
        strategy: "in_place_exif_patch",
        patchOffset,
        patchBytes: blank,
      };
    }

    const rawPayload = encodeUserCommentRaw(label);

    // Case 1: In-place overwrite inside an existing UserComment slot
    if (
      parsed &&
      parsed.userCommentValueRelOffset !== null &&
      parsed.userCommentByteLength >= rawPayload.byteLength
    ) {
      const existingSlice = oldTiffBytes.subarray(
        parsed.userCommentValueRelOffset,
        parsed.userCommentValueRelOffset + parsed.userCommentByteLength,
      );
      const canOverwriteInPlace =
        isOwn(existingSlice) ||
        isBlankUserCommentBytes(existingSlice);

      if (canOverwriteInPlace) {
        const fitted = padUserComment(rawPayload, parsed.userCommentByteLength);
        if (bytesEqual(existingSlice, fitted)) {
          return { bytes: jpegBytes, modified: false, strategy: "unchanged" };
        }
        const patchOffset = tiffStart + parsed.userCommentValueRelOffset;
        const patched = jpegBytes.slice();
        patched.set(fitted, patchOffset);
        return {
          bytes: patched,
          modified: true,
          strategy: "in_place_exif_patch",
          patchOffset,
          patchBytes: fitted,
        };
      }
    }

    // Case 2: Append new ExifIFD / UserComment to existing TIFF without shifting original offsets
    if (parsed) {
      const newTiff = buildAppendedExifTiff(oldTiffBytes, parsed, rawPayload);
      if (!newTiff) {
        return { bytes: jpegBytes, modified: false, strategy: "unsupported" };
      }
      const newExifSeg = buildExifApp1Segment(newTiff);
      if (!newExifSeg) {
        return { bytes: jpegBytes, modified: false, strategy: "unsupported" };
      }
      const newHeader = buildSplicedJpegHeader(jpegBytes, scan, newExifSeg);
      const tail = jpegBytes.subarray(scan.sosOffset);
      const output = new Uint8Array(newHeader.byteLength + tail.byteLength);
      output.set(newHeader, 0);
      output.set(tail, newHeader.byteLength);
      return { bytes: output, modified: true, strategy: "header_splice" };
    }
  }

  // No EXIF segment yet
  if (label === null) {
    return { bytes: jpegBytes, modified: false, strategy: "unchanged" };
  }

  // Case 3: Insert a fresh EXIF APP1 segment
  const rawPayload = encodeUserCommentRaw(label);
  const slotBytes = padUserComment(
    rawPayload,
    Math.max(rawPayload.byteLength, DEFAULT_USER_COMMENT_SLOT_BYTES),
  );
  const newTiff = buildMinimalExifTiffWithUserComment(slotBytes);
  const newExifSeg = buildExifApp1Segment(newTiff);
  if (!newExifSeg) {
    return { bytes: jpegBytes, modified: false, strategy: "unsupported" };
  }
  const newHeader = buildSplicedJpegHeader(jpegBytes, scan, newExifSeg);
  const tail = jpegBytes.subarray(scan.sosOffset);
  const output = new Uint8Array(newHeader.byteLength + tail.byteLength);
  output.set(newHeader, 0);
  output.set(tail, newHeader.byteLength);
  return { bytes: output, modified: true, strategy: "header_splice" };
}

export interface ExifLabelFileWriteResult {
  modified: boolean;
  strategy: ExifLabelWriteResult["strategy"];
  fileSize: number;
  lastModified: number;
}

/**
 * Persists an EvalPhotoLabel into a JPEG file via the File System Access API.
 * Uses in-place byte patching when the UserComment slot already fits, or splices
 * the EXIF APP1 header while preserving all SOS scan bytes losslessly.
 */
export async function writeEvalLabelToFileHandle(
  handle: FileSystemFileHandle,
  label: EvalPhotoLabel | null,
): Promise<ExifLabelFileWriteResult> {
  const file = await handle.getFile();
  const fullBytes = new Uint8Array(await file.arrayBuffer());
  let result = writeEvalLabelToJpegBytes(fullBytes, label);
  if (result.strategy === "unsupported") {
    throw new Error("Could not write EXIF label into this JPEG file.");
  }
  if (!result.modified) {
    return {
      modified: false,
      strategy: result.strategy,
      fileSize: file.size,
      lastModified: file.lastModified,
    };
  }

  const inspection = await inspectPhotoContainer(file, file.name);
  if (!inspection.exif.captureTime || inspection.exif.captureTime.source === "exif_datetime") {
    const header = await inspectJpegHeaderFromBlob(file);
    if (!header.ok || header.layout.existingXmpSegments.length > 1) {
      throw new Error("Cannot safely preserve the original file time in XMP.");
    }
    const segment = header.layout.existingXmpSegments[0];
    let packet = segment
      ? new TextDecoder().decode(header.headerBytes.subarray(segment.xmlOffset, segment.segEnd))
      : `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""/></rdf:RDF></x:xmpmeta>`;
    const hpNamespace = /\bxmlns:hp\s*=\s*(["'])(.*?)\1/.exec(packet);
    if (hpNamespace && hpNamespace[2] !== HOCKEY_PIC_XMP_NAMESPACE) {
      throw new Error("Cannot safely preserve the original file time in XMP.");
    }
    if (hasPreservedCaptureProperties(packet)) {
      throw new Error("Invalid preserved capture time in XMP.");
    }
    const time = inspection.exif.captureTime ?? {
      timestampMs: file.lastModified,
      source: "filesystem" as const,
      precisionMs: null,
      confidence: "low" as const,
    };
    const attributes = xmpCaptureAttributes(time, file.lastModified);
    if (!/<rdf:Description(?=[\s/>])/.test(packet)) {
      throw new Error("Cannot safely preserve the original file time in XMP.");
    }
    packet = packet.replace(/<rdf:Description(?=[\s/>])/, `<rdf:Description ${attributes}`);
    const withXmp = injectXmpIntoJpeg(result.bytes, packet);
    if (withXmp === result.bytes) {
      throw new Error("Cannot safely preserve the original file time in XMP.");
    }
    result = { bytes: withXmp, modified: true, strategy: "header_splice" };
  }

  if (
    result.strategy === "in_place_exif_patch" &&
    result.patchOffset !== undefined &&
    result.patchBytes
  ) {
    const writable = await handle.createWritable({ keepExistingData: true });
    try {
      await writable.write({
        type: "write",
        position: result.patchOffset,
        data: result.patchBytes as Uint8Array<ArrayBuffer>,
      });
      await writable.close();
    } catch (err) {
      await writable.abort().catch(() => {});
      throw err;
    }
  } else {
    const writable = await handle.createWritable({ keepExistingData: false });
    try {
      await writable.write(result.bytes as Uint8Array<ArrayBuffer>);
      await writable.close();
    } catch (err) {
      await writable.abort().catch(() => {});
      throw err;
    }
  }

  const after = await handle.getFile();
  return {
    modified: true,
    strategy: result.strategy,
    fileSize: after.size,
    lastModified: after.lastModified,
  };
}

/* ============================================================================
 * Aggregation & Script Export Helpers
 * ========================================================================== */

export function summarizeEvalLabels(
  entries: Iterable<{ relativePath: string; label: EvalPhotoLabel | null }>,
): EvalLabelSummary {
  const summary: EvalLabelSummary = {
    total: 0,
    labeled: 0,
    unlabeled: 0,
    verdicts: { good: 0, bad: 0, maybe: 0 },
    ratings: { 1: 0, 2: 0, 3: 0, 4: 0, 5: 0 },
    tags: {},
  };

  for (const { label } of entries) {
    summary.total += 1;
    if (!label) {
      summary.unlabeled += 1;
      continue;
    }
    summary.labeled += 1;
    summary.verdicts[label.verdict] += 1;
    if (label.rating && label.rating >= 1 && label.rating <= 5) {
      summary.ratings[label.rating] = (summary.ratings[label.rating] ?? 0) + 1;
    }
    for (const tag of label.tags) {
      summary.tags[tag] = (summary.tags[tag] ?? 0) + 1;
    }
  }
  return summary;
}

/**
 * Converts EXIF eval labels into the `{ [relativePath]: "off_balance" | "controlled" | "unsafe" }`
 * map consumed by `scripts/eval-off-balance.mjs --labels`.
 */
export function toOffBalanceLabelsMap(
  entries: Iterable<{ relativePath: string; label: EvalPhotoLabel | null }>,
): Record<string, "off_balance" | "controlled" | "unsafe"> {
  const out: Record<string, "off_balance" | "controlled" | "unsafe"> = {};
  for (const { relativePath, label } of entries) {
    if (!label) continue;
    const key = relativePath.replace(/\\/g, "/");
    if (label.tags.includes("unsafe")) {
      out[key] = "unsafe";
    } else if (label.tags.includes("off_balance")) {
      out[key] = "off_balance";
    } else {
      out[key] = "controlled";
    }
  }
  return out;
}
