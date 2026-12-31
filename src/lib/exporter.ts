import type {
  DiscoveredAsset,
  ExportOptions,
  ExportSummary,
  MatchedPlayer,
  PhotoRecord,
} from "../types";
import { normalizeJerseyNumber } from "./roster";

const XMP_APP1_HEADER_ASCII = "http://ns.adobe.com/xap/1.0/\0";
const EXIF_APP1_HEADER_ASCII = "Exif\0\0";
const MAX_XMP_PAYLOAD_BYTES = 65_500;

const UTF8_ENCODER = new TextEncoder();
const XMP_HEADER_BYTES = UTF8_ENCODER.encode(XMP_APP1_HEADER_ASCII);
const EXIF_HEADER_BYTES = UTF8_ENCODER.encode(EXIF_APP1_HEADER_ASCII);

const KNOWN_ACTION_TAGS = new Set([
  "skating",
  "shooting",
  "passing",
  "stickhandling",
  "battle",
  "checking",
  "goalie-save",
  "goalie_save",
  "goal",
  "celebration",
  "faceoff",
  "portrait",
  "team",
  "whole-body",
  "portrait-closeup",
  "three-quarter",
]);

const ACTION_TAG_PATTERN = [...KNOWN_ACTION_TAGS]
  .sort((a, b) => b.length - a.length)
  .join("|");

const BRACKET_PREFIX_RE = /^\[[RG]\d{3,6}_S\d{1,3}(?:_[^\]]*)?\]_/;
const RANK_FIRST_PREFIX_RE = new RegExp(
  `^[RG]\\d{3,6}_S\\d{1,3}(?:_#[A-Za-z0-9-]+)?(?:_(?:${ACTION_TAG_PATTERN}))?_`,
);
const SCORE_FIRST_PREFIX_RE = new RegExp(
  `^S\\d{1,3}_[RG]\\d{3,6}(?:_#[A-Za-z0-9-]+)?(?:_(?:${ACTION_TAG_PATTERN}))?_`,
);

export interface ExportPhotosParams {
  targetDirHandle: FileSystemDirectoryHandle;
  sourceDirHandle?: FileSystemDirectoryHandle | null;
  photos: PhotoRecord[];
  assetMap: Map<string, DiscoveredAsset>;
  getFallbackPreviewBlob?: (photoId: string) => Promise<Blob | null>;
  options: ExportOptions;
  onProgress?: (done: number, total: number, currentFile: string) => void;
}

function stripXmlControlChars(raw: string): string {
  let out = "";
  for (let i = 0; i < raw.length; i += 1) {
    const code = raw.charCodeAt(i);
    if (
      code === 0x09 ||
      code === 0x0a ||
      code === 0x0d ||
      code >= 0x20
    ) {
      out += raw[i];
    }
  }
  return out;
}

export function escapeXml(raw: string): string {
  return stripXmlControlChars(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&apos;");
}

function deriveXmpStarRating(photo: PhotoRecord): number {
  if (photo.starRating >= 1 && photo.starRating <= 5) {
    return Math.round(photo.starRating);
  }
  if (
    photo.selectedForGame &&
    ((photo.selectionRank !== null && photo.selectionRank <= 25) ||
      photo.finalScore >= 88)
  ) {
    return 5;
  }
  if (photo.selectedForGame || photo.finalScore >= 78) {
    return 4;
  }
  if (photo.finalScore >= 62) {
    return 3;
  }
  if (photo.finalScore >= 40) {
    return 2;
  }
  return 1;
}

function deriveXmpColorLabel(photo: PhotoRecord): "Green" | "Blue" | "Yellow" {
  if (photo.selectedForGame) {
    return "Green";
  }
  if (photo.finalScore >= 65 && photo.selectionReason !== "excluded_blurry") {
    return "Blue";
  }
  return "Yellow";
}

function getPrimaryDisplayPlayer(photo: PhotoRecord): MatchedPlayer | null {
  const targetPrimary = photo.matchedPlayers.find(
    (p) => p.isTargetTeam && p.isPrimary,
  );
  if (targetPrimary) {
    return targetPrimary;
  }
  const anyTarget = photo.matchedPlayers.find((p) => p.isTargetTeam);
  if (anyTarget) {
    return anyTarget;
  }
  const anyPrimary = photo.matchedPlayers.find((p) => p.isPrimary);
  return anyPrimary ?? photo.matchedPlayers[0] ?? null;
}

function buildXmpWithCaptionLimit(
  photo: PhotoRecord,
  includeXmlWrapper: boolean,
  maxCaptionChars: number,
): string {
  const rating = deriveXmpStarRating(photo);
  const label = deriveXmpColorLabel(photo);
  const primaryPlayer = getPrimaryDisplayPlayer(photo);

  const rankValue =
    photo.selectedForGame && photo.selectionRank !== null
      ? photo.selectionRank
      : Math.max(1, photo.globalRank);
  const rankTag = `Rank-${String(rankValue).padStart(4, "0")}`;
  const scoreRounded = Math.max(0, Math.min(100, Math.round(photo.finalScore)));
  const scoreTag = `Score-${String(scoreRounded).padStart(2, "0")}`;

  const playerTitlePart = primaryPlayer
    ? [
        primaryPlayer.jerseyNumber ? `#${primaryPlayer.jerseyNumber}` : "",
        primaryPlayer.playerName ?? "",
      ]
        .filter(Boolean)
        .join(" ")
    : "";

  const titleText = playerTitlePart
    ? `${playerTitlePart} — ${photo.selectedForGame ? `Top #${rankValue}` : `Global #${photo.globalRank}`} (Score ${scoreRounded})`
    : `${photo.selectedForGame ? `Top #${rankValue}` : `Global #${photo.globalRank}`} (Score ${scoreRounded}) — ${stripFinderPrefix(photo.fileName)}`;

  const rawCaption = (photo.layer3?.caption ?? "").trim();
  const truncatedCaption =
    rawCaption.length > maxCaptionChars
      ? `${rawCaption.slice(0, Math.max(0, maxCaptionChars - 1))}…`
      : rawCaption;

  const scoreBreakdown = [
    `Final: ${photo.finalScore.toFixed(1)}`,
    `Sharpness: ${photo.sharpnessSubScore.toFixed(0)}`,
    `Face/Eyes: ${photo.faceEyeSubScore.toFixed(0)}`,
    `Movement: ${photo.movementSubScore.toFixed(0)}`,
    `Framing: ${photo.framingSubScore.toFixed(0)}`,
    `Editorial: ${photo.editorialSubScore.toFixed(0)}`,
    `Reason: ${photo.selectionReason}`,
  ].join(" | ");

  const descriptionText = truncatedCaption
    ? `${truncatedCaption} [${scoreBreakdown}]`
    : scoreBreakdown;

  const subjectTags: string[] = [];
  const addTag = (tag: string | null | undefined): void => {
    const clean = (tag ?? "").trim();
    if (clean && !subjectTags.includes(clean)) {
      subjectTags.push(clean);
    }
  };

  for (const mp of photo.matchedPlayers) {
    if (mp.playerName) {
      addTag(mp.playerName);
    }
    if (mp.jerseyNumber) {
      addTag(`#${normalizeJerseyNumber(mp.jerseyNumber)}`);
    }
    if (mp.team && mp.team !== "Unknown") {
      addTag(mp.team);
    }
  }

  for (const action of photo.layer3?.actions ?? []) {
    if (action && action !== "unknown") {
      addTag(action);
    }
  }

  if (photo.layer2?.framingType && photo.layer2.framingType !== "no_subject") {
    addTag(photo.layer2.framingType);
  }

  addTag(rankTag);
  addTag(scoreTag);
  if (photo.selectedForGame) {
    addTag("Selected-Top-200");
  }

  const subjectItemsXml = subjectTags
    .map((tag) => `          <rdf:li>${escapeXml(tag)}</rdf:li>`)
    .join("\n");

  const coreXml = [
    `<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Hockey Pic Studio 2.0">`,
    `  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">`,
    `    <rdf:Description rdf:about=""`,
    `      xmlns:xmp="http://ns.adobe.com/xap/1.0/"`,
    `      xmlns:dc="http://purl.org/dc/elements/1.1/"`,
    `      xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"`,
    `      xmp:Rating="${rating}"`,
    `      xmp:Label="${label}">`,
    `      <dc:title>`,
    `        <rdf:Alt>`,
    `          <rdf:li xml:lang="x-default">${escapeXml(titleText)}</rdf:li>`,
    `        </rdf:Alt>`,
    `      </dc:title>`,
    `      <dc:description>`,
    `        <rdf:Alt>`,
    `          <rdf:li xml:lang="x-default">${escapeXml(descriptionText)}</rdf:li>`,
    `        </rdf:Alt>`,
    `      </dc:description>`,
    `      <dc:subject>`,
    `        <rdf:Bag>`,
    subjectItemsXml,
    `        </rdf:Bag>`,
    `      </dc:subject>`,
    `    </rdf:Description>`,
    `  </rdf:RDF>`,
    `</x:xmpmeta>`,
  ].join("\n");

  if (!includeXmlWrapper) {
    return coreXml;
  }

  return [
    `<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>`,
    coreXml,
    `<?xpacket end="w"?>`,
  ].join("\n");
}

/**
 * Generates an Adobe / macOS Spotlight compatible XMP packet for a PhotoRecord.
 */
export function generateXmpPacket(
  photo: PhotoRecord,
  includeXmlWrapper = true,
): string {
  const xml = buildXmpWithCaptionLimit(photo, includeXmlWrapper, 2_000);
  if (
    UTF8_ENCODER.encode(xml).byteLength + XMP_HEADER_BYTES.byteLength <=
    MAX_XMP_PAYLOAD_BYTES
  ) {
    return xml;
  }
  return buildXmpWithCaptionLimit(photo, includeXmlWrapper, 240);
}

/**
 * Generates a standalone .xmp sidecar XML document for RAW/JPEG workflows.
 */
export function generateXmpSidecar(photo: PhotoRecord): string {
  return `<?xml version="1.0" encoding="UTF-8"?>\n${generateXmpPacket(photo, false)}\n`;
}

function startsWithBytes(
  haystack: Uint8Array,
  offset: number,
  needle: Uint8Array,
): boolean {
  if (offset + needle.byteLength > haystack.byteLength) {
    return false;
  }
  for (let i = 0; i < needle.byteLength; i += 1) {
    if (haystack[offset + i] !== needle[i]) {
      return false;
    }
  }
  return true;
}

function truncateXmpDescriptionIfOversized(xmpXml: string): string | null {
  const shortened = xmpXml.replace(
    /(<dc:description>[\s\S]*?<rdf:li[^>]*>)([\s\S]*?)(<\/rdf:li>[\s\S]*?<\/dc:description>)/,
    (_match, open: string, content: string, close: string) =>
      `${open}${content.slice(0, 256)}${close}`,
  );
  const totalBytes =
    XMP_HEADER_BYTES.byteLength + UTF8_ENCODER.encode(shortened).byteLength;
  return totalBytes <= MAX_XMP_PAYLOAD_BYTES ? shortened : null;
}

/**
 * Zero-generation-loss binary JPEG APP1 XMP injector:
 * - Verifies JPEG SOI (0xFF 0xD8)
 * - Walks markers prior to SOS (0xFF 0xDA)
 * - Removes any existing Adobe XMP APP1 segment (idempotent re-tagging)
 * - Preserves original Canon Exif APP1, ICC APP2, DQT, DHT, SOF, and SOS scan bytes untouched
 * - Inserts the new XMP APP1 segment right after APP0/Exif APP1 (or right after SOI)
 */
export function injectXmpIntoJpeg(
  jpegBytes: Uint8Array,
  xmpPacketXml: string,
): Uint8Array {
  if (
    jpegBytes.byteLength < 4 ||
    jpegBytes[0] !== 0xff ||
    jpegBytes[1] !== 0xd8
  ) {
    return jpegBytes;
  }

  let xmlBytes = UTF8_ENCODER.encode(xmpPacketXml);
  if (XMP_HEADER_BYTES.byteLength + xmlBytes.byteLength > MAX_XMP_PAYLOAD_BYTES) {
    const truncated = truncateXmpDescriptionIfOversized(xmpPacketXml);
    if (!truncated) {
      return jpegBytes;
    }
    xmlBytes = UTF8_ENCODER.encode(truncated);
  }

  const payloadLength = XMP_HEADER_BYTES.byteLength + xmlBytes.byteLength;
  const app1SegmentLengthField = 2 + payloadLength;
  if (app1SegmentLengthField > 0xffff) {
    return jpegBytes;
  }

  interface ByteSpan {
    start: number;
    end: number;
  }

  const keptHeaderSegments: ByteSpan[] = [];
  let insertAfterIndex = -1;
  let offset = 2;
  let tailStart = -1;

  while (offset < jpegBytes.byteLength) {
    const segStart = offset;
    if (jpegBytes[offset] !== 0xff) {
      // Malformed header before SOS; return original untouched
      return jpegBytes;
    }

    let markerPos = offset + 1;
    while (markerPos < jpegBytes.byteLength && jpegBytes[markerPos] === 0xff) {
      markerPos += 1;
    }
    if (markerPos >= jpegBytes.byteLength) {
      return jpegBytes;
    }

    const marker = jpegBytes[markerPos];
    if (marker === 0x00) {
      return jpegBytes;
    }

    // Start of Scan (0xDA) or End of Image (0xD9): everything from segStart to EOF is untouched
    if (marker === 0xda || marker === 0xd9) {
      tailStart = segStart;
      break;
    }

    // Standalone markers without length (TEM 0x01, RST0..RST7 0xD0..0xD7, SOI 0xD8)
    if (marker === 0x01 || marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) {
      keptHeaderSegments.push({ start: segStart, end: markerPos + 1 });
      offset = markerPos + 1;
      continue;
    }

    if (markerPos + 2 >= jpegBytes.byteLength) {
      return jpegBytes;
    }

    const segLength =
      (jpegBytes[markerPos + 1] << 8) | jpegBytes[markerPos + 2];
    if (segLength < 2) {
      return jpegBytes;
    }

    const segEnd = markerPos + 1 + segLength;
    if (segEnd > jpegBytes.byteLength) {
      return jpegBytes;
    }

    const dataOffset = markerPos + 3;
    const isExistingXmpApp1 =
      marker === 0xe1 &&
      startsWithBytes(jpegBytes, dataOffset, XMP_HEADER_BYTES);

    if (!isExistingXmpApp1) {
      keptHeaderSegments.push({ start: segStart, end: segEnd });
      const isApp0 = marker === 0xe0;
      const isExifApp1 =
        marker === 0xe1 &&
        startsWithBytes(jpegBytes, dataOffset, EXIF_HEADER_BYTES);
      if (isApp0 || isExifApp1) {
        insertAfterIndex = keptHeaderSegments.length - 1;
      }
    }

    offset = segEnd;
  }

  if (tailStart === -1) {
    return jpegBytes;
  }

  const newXmpSegment = new Uint8Array(2 + app1SegmentLengthField);
  newXmpSegment[0] = 0xff;
  newXmpSegment[1] = 0xe1;
  newXmpSegment[2] = (app1SegmentLengthField >> 8) & 0xff;
  newXmpSegment[3] = app1SegmentLengthField & 0xff;
  newXmpSegment.set(XMP_HEADER_BYTES, 4);
  newXmpSegment.set(xmlBytes, 4 + XMP_HEADER_BYTES.byteLength);

  const tailLength = jpegBytes.byteLength - tailStart;
  let keptHeaderTotalBytes = 0;
  for (const span of keptHeaderSegments) {
    keptHeaderTotalBytes += span.end - span.start;
  }

  const totalOutputLength =
    2 + keptHeaderTotalBytes + newXmpSegment.byteLength + tailLength;
  const output = new Uint8Array(totalOutputLength);

  // Write SOI (0xFF 0xD8)
  output[0] = 0xff;
  output[1] = 0xd8;
  let writePos = 2;

  if (insertAfterIndex === -1) {
    output.set(newXmpSegment, writePos);
    writePos += newXmpSegment.byteLength;
  }

  for (let i = 0; i < keptHeaderSegments.length; i += 1) {
    const span = keptHeaderSegments[i];
    const slice = jpegBytes.subarray(span.start, span.end);
    output.set(slice, writePos);
    writePos += slice.byteLength;

    if (i === insertAfterIndex) {
      output.set(newXmpSegment, writePos);
      writePos += newXmpSegment.byteLength;
    }
  }

  output.set(jpegBytes.subarray(tailStart), writePos);
  return output;
}

/**
 * Scans a Canon .CR3 / .CR2 container buffer and extracts the largest valid embedded preview JPEG.
 */
export function extractLargestEmbeddedJpeg(
  rawBytes: Uint8Array,
): Uint8Array | null {
  let bestStart = -1;
  let bestEnd = -1;

  for (let i = 0; i + 4 < rawBytes.byteLength; i += 1) {
    if (
      rawBytes[i] !== 0xff ||
      rawBytes[i + 1] !== 0xd8 ||
      rawBytes[i + 2] !== 0xff
    ) {
      continue;
    }
    const thirdMarker = rawBytes[i + 3];
    // Embedded JPEGs start with APPn (0xE0..0xEF), DQT (0xDB), SOF0 (0xC0), or DHT (0xC4)
    if (
      !(
        (thirdMarker >= 0xe0 && thirdMarker <= 0xef) ||
        thirdMarker === 0xdb ||
        thirdMarker === 0xc0 ||
        thirdMarker === 0xc4
      )
    ) {
      continue;
    }

    const end = findMatchingJpegEnd(rawBytes, i);
    if (end !== -1) {
      const length = end - i;
      if (length > bestEnd - bestStart) {
        bestStart = i;
        bestEnd = end;
      }
      // Advance past this valid JPEG to avoid O(N^2) scanning
      i = end - 1;
    }
  }

  if (bestStart !== -1 && bestEnd > bestStart) {
    return rawBytes.slice(bestStart, bestEnd);
  }
  return null;
}

function findMatchingJpegEnd(bytes: Uint8Array, soiOffset: number): number {
  let pos = soiOffset + 2;
  let sawSos = false;

  while (pos < bytes.byteLength) {
    if (bytes[pos] !== 0xff) {
      return -1;
    }
    let markerIdx = pos + 1;
    while (markerIdx < bytes.byteLength && bytes[markerIdx] === 0xff) {
      markerIdx += 1;
    }
    if (markerIdx >= bytes.byteLength) {
      return -1;
    }

    const marker = bytes[markerIdx];
    if (marker === 0x00) {
      return -1;
    }
    if (marker === 0xd9) {
      return sawSos ? markerIdx + 1 : -1;
    }
    if (marker === 0x01 || (marker >= 0xd0 && marker <= 0xd7)) {
      pos = markerIdx + 1;
      continue;
    }

    if (markerIdx + 2 >= bytes.byteLength) {
      return -1;
    }
    const segLen = (bytes[markerIdx + 1] << 8) | bytes[markerIdx + 2];
    if (segLen < 2 || markerIdx + 1 + segLen > bytes.byteLength) {
      return -1;
    }

    if (marker === 0xda) {
      sawSos = true;
      // Scan entropy-coded bitstream until unstuffed EOI (0xFF 0xD9)
      let scanPos = markerIdx + 1 + segLen;
      while (scanPos + 1 < bytes.byteLength) {
        if (bytes[scanPos] === 0xff) {
          const next = bytes[scanPos + 1];
          if (next === 0x00 || (next >= 0xd0 && next <= 0xd7) || next === 0xff) {
            scanPos += next === 0xff ? 1 : 2;
            continue;
          }
          if (next === 0xd9) {
            return scanPos + 2;
          }
          // Another marker inside multi-scan progressive JPEG
          pos = scanPos;
          break;
        }
        scanPos += 1;
      }
      if (pos < markerIdx + 1 + segLen) {
        return -1;
      }
      continue;
    }

    pos = markerIdx + 1 + segLen;
  }

  return -1;
}

function sanitizeFinderToken(raw: string): string {
  return raw
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .replace(/[^A-Za-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

function buildPlayerSlug(photo: PhotoRecord): string | null {
  const player = getPrimaryDisplayPlayer(photo);
  if (!player) {
    return null;
  }
  const jersey = player.jerseyNumber
    ? sanitizeFinderToken(normalizeJerseyNumber(player.jerseyNumber))
    : "";
  const name = player.playerName ? sanitizeFinderToken(player.playerName) : "";

  if (jersey && name) {
    return `#${jersey}-${name}`;
  }
  if (jersey) {
    return `#${jersey}`;
  }
  if (name) {
    return `#${name}`;
  }
  return null;
}

function buildActionOrFramingSlug(photo: PhotoRecord): string | null {
  const firstAction = photo.layer3?.actions?.find((a) => a !== "unknown");
  if (firstAction) {
    return firstAction.replace(/_/g, "-");
  }
  if (photo.layer2?.framingType === "portrait_closeup") {
    return "portrait";
  }
  if (photo.layer2?.framingType === "whole_body") {
    return "whole-body";
  }
  return null;
}

/**
 * Strips any previously generated Finder rank/score/bracket prefix so re-running
 * export or in-place rename on an already-tagged folder is 100% idempotent.
 */
export function stripFinderPrefix(fileName: string): string {
  let clean = fileName.trim();
  let changed = true;

  while (changed) {
    changed = false;
    for (const pattern of [
      BRACKET_PREFIX_RE,
      RANK_FIRST_PREFIX_RE,
      SCORE_FIRST_PREFIX_RE,
    ]) {
      const next = clean.replace(pattern, "");
      if (next !== clean && next.length > 0) {
        clean = next;
        changed = true;
      }
    }
  }
  return clean;
}

/**
 * Formats a Finder-sortable filename across rank_first, score_first, and bracket_prefix modes.
 */
export function formatFinderFileName(
  photo: PhotoRecord,
  ext: string,
  mode: "rank_first" | "score_first" | "bracket_prefix" = "rank_first",
): string {
  const normalizedExt = ext.startsWith(".") ? ext : `.${ext}`;
  const cleanOriginal = stripFinderPrefix(photo.fileName);
  const originalStem = cleanOriginal.replace(/\.[^./\\]+$/, "") || photo.stemKey || photo.id;

  const rankCode =
    photo.selectedForGame && photo.selectionRank !== null
      ? `R${String(photo.selectionRank).padStart(4, "0")}`
      : `G${String(Math.max(1, photo.globalRank)).padStart(4, "0")}`;

  const scoreInt = Math.max(0, Math.min(100, Math.round(photo.finalScore)));
  const scoreCode = `S${String(scoreInt).padStart(2, "0")}`;

  const playerSlug = buildPlayerSlug(photo);
  const actionSlug = buildActionOrFramingSlug(photo);

  if (mode === "bracket_prefix") {
    const innerParts = [rankCode, scoreCode];
    if (playerSlug) {
      innerParts.push(playerSlug);
    }
    return `[${innerParts.join("_")}]_${originalStem}${normalizedExt}`;
  }

  if (mode === "score_first") {
    const parts = [scoreCode, rankCode];
    if (actionSlug) {
      parts.push(actionSlug);
    }
    parts.push(originalStem);
    return `${parts.join("_")}${normalizedExt}`;
  }

  const parts = [rankCode, scoreCode];
  if (playerSlug) {
    parts.push(playerSlug);
  }
  if (actionSlug) {
    parts.push(actionSlug);
  }
  parts.push(originalStem);
  return `${parts.join("_")}${normalizedExt}`;
}

function escapeCsvField(value: string | number | boolean | null | undefined): string {
  const str = value === null || value === undefined ? "" : String(value);
  if (/[",\r\n]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/**
 * Generates an RFC-4180 CSV manifest of all ranked photos with ranks, player matches,
 * actions, framing, and all sub-scores.
 */
export function generateResultsCsv(photos: PhotoRecord[]): string {
  const sorted = [...photos].sort((a, b) => a.globalRank - b.globalRank);
  const headers = [
    "global_rank",
    "selection_rank",
    "selected",
    "selection_reason",
    "operator_decision",
    "star_rating",
    "file_name",
    "raw_file_name",
    "relative_path",
    "final_score",
    "sharpness_score",
    "face_eye_score",
    "movement_score",
    "framing_score",
    "editorial_score",
    "players",
    "jersey_numbers",
    "teams",
    "actions",
    "framing_type",
    "burst_id",
    "caption",
  ];

  const lines = [headers.join(",")];
  for (const p of sorted) {
    const playerNames = p.matchedPlayers
      .map((mp) => mp.playerName)
      .filter((n): n is string => Boolean(n))
      .join("; ");
    const jerseyNums = p.matchedPlayers
      .map((mp) => (mp.jerseyNumber ? `#${mp.jerseyNumber}` : ""))
      .filter(Boolean)
      .join("; ");
    const teams = Array.from(
      new Set(p.matchedPlayers.map((mp) => mp.team).filter(Boolean)),
    ).join("; ");
    const actions = (p.layer3?.actions ?? [])
      .filter((a) => a !== "unknown")
      .join("; ");

    const row = [
      p.globalRank,
      p.selectionRank ?? "",
      p.selectedForGame ? "true" : "false",
      p.selectionReason,
      p.operatorDecision,
      p.starRating,
      p.fileName,
      p.rawFileName ?? "",
      p.relativePath,
      p.finalScore.toFixed(2),
      p.sharpnessSubScore.toFixed(2),
      p.faceEyeSubScore.toFixed(2),
      p.movementSubScore.toFixed(2),
      p.framingSubScore.toFixed(2),
      p.editorialSubScore.toFixed(2),
      playerNames,
      jerseyNums,
      teams,
      actions,
      p.layer2?.framingType ?? "",
      p.burstId,
      p.layer3?.caption ?? "",
    ].map(escapeCsvField);

    lines.push(row.join(","));
  }

  return `${lines.join("\n")}\n`;
}

function getFileExtension(fileName: string, fallback: string): string {
  const match = /\.([^./\\]+)$/.exec(fileName);
  return match ? `.${match[1]}` : fallback;
}

function isJpegExtension(fileName: string): boolean {
  const lower = fileName.toLowerCase();
  return lower.endsWith(".jpg") || lower.endsWith(".jpeg");
}

function isRawExtension(fileName: string): boolean {
  const lower = fileName.toLowerCase();
  return lower.endsWith(".cr3") || lower.endsWith(".cr2");
}

function formatPlayerFolderName(player: MatchedPlayer): string {
  const jersey = player.jerseyNumber
    ? sanitizeFinderToken(normalizeJerseyNumber(player.jerseyNumber))
    : "Unknown";
  const name = player.playerName
    ? sanitizeFinderToken(player.playerName)
    : "Player";
  return `#${jersey}_${name}`;
}

async function writeChunkToFile(
  dirHandle: FileSystemDirectoryHandle,
  fileName: string,
  chunk: Uint8Array | string,
): Promise<void> {
  const fileHandle = await dirHandle.getFileHandle(fileName, { create: true });
  const writable = await fileHandle.createWritable();
  try {
    if (typeof chunk === "string") {
      await writable.write(chunk);
    } else {
      const safeBuffer =
        chunk.byteOffset === 0 &&
        chunk.byteLength === chunk.buffer.byteLength &&
        chunk.buffer instanceof ArrayBuffer
          ? chunk
          : chunk.slice();
      await writable.write(safeBuffer as unknown as BufferSource);
    }
    await writable.close();
  } catch (error) {
    if (typeof writable.abort === "function") {
      await writable.abort().catch(() => {});
    }
    throw error;
  }
}

async function resolveContainingDirectory(
  rootDir: FileSystemDirectoryHandle,
  relativePath: string,
): Promise<{ dir: FileSystemDirectoryHandle; leafName: string }> {
  const normalized = relativePath.replace(/\\/g, "/").replace(/^\/+/, "");
  const parts = normalized.split("/").filter(Boolean);
  if (parts.length <= 1) {
    return { dir: rootDir, leafName: parts[0] ?? "" };
  }

  let current = rootDir;
  for (let i = 0; i < parts.length - 1; i += 1) {
    try {
      current = await current.getDirectoryHandle(parts[i], { create: false });
    } catch {
      return { dir: rootDir, leafName: parts[parts.length - 1] };
    }
  }
  return { dir: current, leafName: parts[parts.length - 1] };
}

async function readBlobOrFileBytes(
  file?: File,
  handle?: FileSystemFileHandle,
): Promise<Uint8Array | null> {
  const resolvedFile = file ?? (handle ? await handle.getFile() : null);
  if (!resolvedFile) {
    return null;
  }
  return new Uint8Array(await resolvedFile.arrayBuffer());
}

export async function resolveSourceJpegBytesAndMeta(
  photo: PhotoRecord,
  asset: DiscoveredAsset | undefined,
  sourceRoot: FileSystemDirectoryHandle | null,
  getFallbackPreviewBlob?: (photoId: string) => Promise<Blob | null>,
): Promise<{
  bytes: Uint8Array | null;
  originalJpegName: string | null;
}> {
  if (asset?.jpegFile || asset?.jpegHandle) {
    const name =
      asset.jpegFile?.name ?? asset.jpegHandle?.name ?? photo.fileName;
    const bytes = await readBlobOrFileBytes(asset.jpegFile, asset.jpegHandle);
    if (bytes) {
      return { bytes, originalJpegName: name };
    }
  }

  if (
    (asset?.primaryFile || asset?.primaryHandle) &&
    isJpegExtension(asset.fileName)
  ) {
    const name =
      asset.primaryFile?.name ?? asset.primaryHandle?.name ?? asset.fileName;
    const bytes = await readBlobOrFileBytes(
      asset.primaryFile,
      asset.primaryHandle,
    );
    if (bytes) {
      return { bytes, originalJpegName: name };
    }
  }

  // Try locating file directly in sourceRoot if asset handle was not in memory (e.g., resumed session)
  if (sourceRoot && isJpegExtension(photo.fileName)) {
    const { dir, leafName } = await resolveContainingDirectory(
      sourceRoot,
      photo.relativePath || photo.fileName,
    );
    const candidateName = leafName || photo.fileName;
    try {
      const fh = await dir.getFileHandle(candidateName, { create: false });
      const file = await fh.getFile();
      return {
        bytes: new Uint8Array(await file.arrayBuffer()),
        originalJpegName: candidateName,
      };
    } catch {
      // Fall through to RAW / preview fallback
    }
  }

  // RAW-only (.CR3 / .CR2): extract embedded full-resolution Canon preview JPEG first
  const rawBytes = await resolveSourceRawBytes(photo, asset, sourceRoot);
  if (rawBytes) {
    const embedded = extractLargestEmbeddedJpeg(rawBytes.bytes);
    if (embedded) {
      return { bytes: embedded, originalJpegName: null };
    }
  }

  if (getFallbackPreviewBlob) {
    const fallbackBlob = await getFallbackPreviewBlob(photo.id);
    if (fallbackBlob) {
      return {
        bytes: new Uint8Array(await fallbackBlob.arrayBuffer()),
        originalJpegName: null,
      };
    }
  }

  return { bytes: null, originalJpegName: null };
}

async function resolveSourceRawBytes(
  photo: PhotoRecord,
  asset: DiscoveredAsset | undefined,
  sourceRoot: FileSystemDirectoryHandle | null,
): Promise<{ bytes: Uint8Array; rawName: string } | null> {
  if (asset?.rawFile || asset?.rawHandle) {
    const rawName =
      asset.rawFile?.name ??
      asset.rawHandle?.name ??
      asset.rawFileName ??
      photo.rawFileName ??
      `${photo.stemKey}.CR3`;
    const bytes = await readBlobOrFileBytes(asset.rawFile, asset.rawHandle);
    if (bytes) {
      return { bytes, rawName };
    }
  }

  if (
    (asset?.primaryFile || asset?.primaryHandle) &&
    isRawExtension(asset.fileName)
  ) {
    const rawName =
      asset.primaryFile?.name ?? asset.primaryHandle?.name ?? asset.fileName;
    const bytes = await readBlobOrFileBytes(
      asset.primaryFile,
      asset.primaryHandle,
    );
    if (bytes) {
      return { bytes, rawName };
    }
  }

  const candidateRawName = asset?.rawFileName ?? photo.rawFileName;
  if (sourceRoot && candidateRawName) {
    const { dir } = await resolveContainingDirectory(
      sourceRoot,
      photo.relativePath || candidateRawName,
    );
    try {
      const fh = await dir.getFileHandle(candidateRawName, { create: false });
      const file = await fh.getFile();
      return {
        bytes: new Uint8Array(await file.arrayBuffer()),
        rawName: candidateRawName,
      };
    } catch {
      return null;
    }
  }

  return null;
}

export function selectPhotosForExportScope(
  photos: PhotoRecord[],
  scope: ExportOptions["exportScope"],
): PhotoRecord[] {
  const selected = photos
    .filter((p) => p.selectedForGame)
    .sort((a, b) => {
      const ra = a.selectionRank ?? a.globalRank;
      const rb = b.selectionRank ?? b.globalRank;
      return ra - rb;
    });

  if (scope === "selected_only") {
    return selected;
  }

  if (scope === "selected_plus_alternates") {
    const alternates = photos
      .filter(
        (p) =>
          !p.selectedForGame &&
          p.operatorDecision !== "reject" &&
          p.selectionReason !== "excluded_blurry",
      )
      .sort((a, b) => a.globalRank - b.globalRank)
      .slice(0, 200);
    return [...selected, ...alternates];
  }

  return [...photos].sort((a, b) => a.globalRank - b.globalRank);
}

/**
 * Reads original photos via File System Access API, losslessly injects Adobe/macOS XMP
 * ratings & player keywords into JPEGs, and writes Finder-sortable files/folders back to disk.
 */
export async function exportPhotosToFinder(
  params: ExportPhotosParams,
): Promise<ExportSummary> {
  const {
    targetDirHandle,
    sourceDirHandle = null,
    photos,
    assetMap,
    getFallbackPreviewBlob,
    options,
    onProgress,
  } = params;

  const isInPlaceMode =
    options.writeMode === "in_place_subfolder" ||
    options.writeMode === "in_place_rename";
  const rootDir =
    isInPlaceMode && sourceDirHandle ? sourceDirHandle : targetDirHandle;

  const summary: ExportSummary = {
    exportedPhotos: 0,
    copiedFiles: 0,
    modifiedJpegs: 0,
    sidecarsWritten: 0,
    byPlayerFilesWritten: 0,
    manifestWritten: false,
    destinationName: rootDir.name,
  };

  const scopedPhotos = selectPhotosForExportScope(photos, options.exportScope);
  const total = scopedPhotos.length;

  // Prepare sub-directories lazily so empty folders are never created unnecessarily
  let topRankedDir: FileSystemDirectoryHandle | null = null;
  let alternatesDir: FileSystemDirectoryHandle | null = null;
  let byPlayerRootDir: FileSystemDirectoryHandle | null = null;
  const playerDirCache = new Map<string, FileSystemDirectoryHandle>();

  const getPrimaryOutputDir = async (
    photo: PhotoRecord,
  ): Promise<FileSystemDirectoryHandle> => {
    if (options.writeMode === "flat_ranked") {
      return rootDir;
    }
    if (options.writeMode === "organized_folder") {
      if (photo.selectedForGame) {
        if (!topRankedDir) {
          topRankedDir = await rootDir.getDirectoryHandle("01_Top-200_Ranked", {
            create: true,
          });
        }
        return topRankedDir;
      }
      if (!alternatesDir) {
        alternatesDir = await rootDir.getDirectoryHandle(
          "03_Alternates_Ranked",
          { create: true },
        );
      }
      return alternatesDir;
    }
    if (options.writeMode === "in_place_subfolder") {
      if (photo.selectedForGame) {
        if (!topRankedDir) {
          topRankedDir = await rootDir.getDirectoryHandle("Selected-Top-200", {
            create: true,
          });
        }
        return topRankedDir;
      }
      if (!alternatesDir) {
        alternatesDir = await rootDir.getDirectoryHandle("Alternates-Ranked", {
          create: true,
        });
      }
      return alternatesDir;
    }
    const resolved = await resolveContainingDirectory(
      rootDir,
      photo.relativePath || photo.fileName,
    );
    return resolved.dir;
  };

  const getPlayerSubDir = async (
    player: MatchedPlayer,
  ): Promise<FileSystemDirectoryHandle> => {
    const folderName = formatPlayerFolderName(player);
    const cached = playerDirCache.get(folderName);
    if (cached) {
      return cached;
    }
    if (!byPlayerRootDir) {
      const parentName =
        options.writeMode === "organized_folder" ||
        options.writeMode === "flat_ranked"
          ? "02_By-Player"
          : "By-Player";
      byPlayerRootDir = await rootDir.getDirectoryHandle(parentName, {
        create: true,
      });
    }
    const subDir = await byPlayerRootDir.getDirectoryHandle(folderName, {
      create: true,
    });
    playerDirCache.set(folderName, subDir);
    return subDir;
  };

  for (let idx = 0; idx < scopedPhotos.length; idx += 1) {
    const photo = scopedPhotos[idx];
    const asset = assetMap.get(photo.id);
    const destDir = await getPrimaryOutputDir(photo);
    let wroteAnyForPhoto = false;
    let currentDisplayFileName = photo.fileName;
    let finalJpegBytes: Uint8Array | null = null;
    let primaryBaseStem = stripFinderPrefix(photo.fileName).replace(
      /\.[^./\\]+$/,
      "",
    );

    if (options.includeJpeg) {
      const { bytes: rawJpegBytes, originalJpegName } =
        await resolveSourceJpegBytesAndMeta(
          photo,
          asset,
          sourceDirHandle ?? (isInPlaceMode ? rootDir : null),
          getFallbackPreviewBlob,
        );

      if (rawJpegBytes) {
        let jpegToWrite = rawJpegBytes;
        if (options.embedXmpInJpeg) {
          const xmpPacket = generateXmpPacket(photo, true);
          const injected = injectXmpIntoJpeg(rawJpegBytes, xmpPacket);
          if (injected !== rawJpegBytes) {
            summary.modifiedJpegs += 1;
          }
          jpegToWrite = injected;
        }
        finalJpegBytes = jpegToWrite;

        const origExt = originalJpegName
          ? getFileExtension(originalJpegName, ".jpg")
          : ".jpg";

        let targetJpegName: string;
        if (options.writeMode === "in_place_rename") {
          targetJpegName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, origExt, "bracket_prefix")
            : originalJpegName ?? `${primaryBaseStem}${origExt}`;
        } else {
          targetJpegName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, ".jpg", "rank_first")
            : `${stripFinderPrefix(originalJpegName ?? photo.fileName).replace(/\.[^./\\]+$/, "")}.jpg`;
        }

        primaryBaseStem = targetJpegName.replace(/\.[^./\\]+$/, "");
        currentDisplayFileName = targetJpegName;

        await writeChunkToFile(destDir, targetJpegName, jpegToWrite);
        summary.copiedFiles += 1;
        wroteAnyForPhoto = true;

        // Atomic safe in-place rename: remove old file ONLY after new file write succeeded
        if (
          options.writeMode === "in_place_rename" &&
          originalJpegName &&
          originalJpegName !== targetJpegName
        ) {
          await destDir.removeEntry(originalJpegName).catch(() => {});
        }
      }
    }

    if (options.includeRaw) {
      const resolvedRaw = await resolveSourceRawBytes(
        photo,
        asset,
        sourceDirHandle ?? (isInPlaceMode ? rootDir : null),
      );
      if (resolvedRaw) {
        const rawExt = getFileExtension(resolvedRaw.rawName, ".CR3");
        let targetRawName: string;
        if (options.writeMode === "in_place_rename") {
          targetRawName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, rawExt, "bracket_prefix")
            : resolvedRaw.rawName;
        } else {
          targetRawName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, rawExt, "rank_first")
            : stripFinderPrefix(resolvedRaw.rawName);
        }

        if (!wroteAnyForPhoto) {
          primaryBaseStem = targetRawName.replace(/\.[^./\\]+$/, "");
          currentDisplayFileName = targetRawName;
        }

        if (
          !(
            options.writeMode === "in_place_rename" &&
            targetRawName === resolvedRaw.rawName
          )
        ) {
          await writeChunkToFile(destDir, targetRawName, resolvedRaw.bytes);
          summary.copiedFiles += 1;
          if (
            options.writeMode === "in_place_rename" &&
            resolvedRaw.rawName !== targetRawName
          ) {
            await destDir.removeEntry(resolvedRaw.rawName).catch(() => {});
          }
        }
        wroteAnyForPhoto = true;
      }
    }

    if (options.writeXmpSidecars && wroteAnyForPhoto) {
      const sidecarXml = generateXmpSidecar(photo);
      const sidecarName = `${primaryBaseStem}.xmp`;
      await writeChunkToFile(destDir, sidecarName, sidecarXml);
      summary.sidecarsWritten += 1;
    }

    if (
      options.createByPlayerFolders &&
      finalJpegBytes &&
      photo.selectionReason !== "excluded_blurry" &&
      photo.operatorDecision !== "reject"
    ) {
      const targetPlayers = photo.matchedPlayers.filter(
        (mp) => mp.isTargetTeam && (mp.jerseyNumber || mp.playerName),
      );
      const seenFolders = new Set<string>();
      for (const mp of targetPlayers) {
        const folderKey = formatPlayerFolderName(mp);
        if (seenFolders.has(folderKey)) {
          continue;
        }
        seenFolders.add(folderKey);
        const playerDir = await getPlayerSubDir(mp);
        const byPlayerFileName = options.renameWithRankAndPlayer
          ? formatFinderFileName(photo, ".jpg", "score_first")
          : `${stripFinderPrefix(photo.fileName).replace(/\.[^./\\]+$/, "")}.jpg`;
        await writeChunkToFile(playerDir, byPlayerFileName, finalJpegBytes);
        summary.byPlayerFilesWritten += 1;
      }
    }

    if (wroteAnyForPhoto) {
      summary.exportedPhotos += 1;
    }

    onProgress?.(idx + 1, total, currentDisplayFileName);
  }

  if (options.writeCsvManifest) {
    const csvText = generateResultsCsv(photos);
    await writeChunkToFile(rootDir, "ranked-manifest.csv", csvText);
    summary.manifestWritten = true;
  }

  return summary;
}

export const writePhotosWithFileSystemAccess = exportPhotosToFinder;
