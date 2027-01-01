import type {
  DiscoveredAsset,
  ExportOptions,
  ExportSummary,
  MatchedPlayer,
  PhotoRecord,
} from "../types";
import { inspectPhotoContainer } from "./canonContainer";
import { measuredPlayerSharpness } from "./photoAnalysis";
import { normalizeJerseyNumber } from "./roster";
import { prepareMetadataPacket } from "./prepareMetadata";

const XMP_APP1_HEADER_ASCII = "http://ns.adobe.com/xap/1.0/\0";
const EXIF_APP1_HEADER_ASCII = "Exif\0\0";
const MAX_XMP_PAYLOAD_BYTES = 65_500;
const DEFAULT_PADDED_XMP_XML_BYTES = 4_096;
const INITIAL_JPEG_HEADER_SLICE_BYTES = 65_536;
const MAX_JPEG_HEADER_SLICE_BYTES = 4 * 1024 * 1024;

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
  onPhotoRenamed?: (rename: {
    photoId: string;
    newFileName: string;
    newRelativePath: string;
    newRawFileName?: string | null;
  }) => void;
}

export interface InPlaceMetadataUpdateResult {
  modified: boolean;
  strategy:
    | "in_place_xmp_patch"
    | "header_splice"
    | "unchanged"
    | "unsupported";
  bytesRead: number;
  bytesWritten: number;
  totalFileSize: number;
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
  if (photo.operatorDecision === "reject" || photo.selectionReason === "excluded_review") {
    return 1;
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
  if (
    photo.finalScore >= 65 &&
    photo.selectionReason !== "excluded_blurry" &&
    photo.selectionReason !== "excluded_review" &&
    photo.selectionReason !== "excluded_wrong_team"
  ) {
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
    `Player sharpness: ${measuredPlayerSharpness(photo)?.toFixed(0) ?? "not measured"}`,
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

function shrinkXmpDescriptionContent(xmpXml: string, maxChars: number): string {
  return xmpXml.replace(
    /(<dc:description>[\s\S]*?<rdf:li[^>]*>)([\s\S]*?)(<\/rdf:li>[\s\S]*?<\/dc:description>)/,
    (_match, open: string, content: string, close: string) =>
      `${open}${content.slice(0, maxChars)}${close}`,
  );
}

function truncateXmpDescriptionIfOversized(xmpXml: string): string | null {
  const shortened = shrinkXmpDescriptionContent(xmpXml, 256);
  const totalBytes =
    XMP_HEADER_BYTES.byteLength + UTF8_ENCODER.encode(shortened).byteLength;
  return totalBytes <= MAX_XMP_PAYLOAD_BYTES ? shortened : null;
}

function bytesEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.byteLength !== b.byteLength) {
    return false;
  }
  for (let i = 0; i < a.byteLength; i += 1) {
    if (a[i] !== b[i]) {
      return false;
    }
  }
  return true;
}

/**
 * Pads an Adobe XMP packet with legal ASCII whitespace immediately before
 * `<?xpacket end="w"?>` (or after `</x:xmpmeta>`) to reach an exact target byte length.
 * This enables fixed-offset in-place XMP updates without moving JPEG SOS scan data.
 */
export function padXmpPacketToByteLength(
  xmpPacketXml: string,
  targetByteLength: number,
): Uint8Array | null {
  const rawBytes = UTF8_ENCODER.encode(xmpPacketXml);
  if (rawBytes.byteLength > targetByteLength) {
    return null;
  }
  if (rawBytes.byteLength === targetByteLength) {
    return rawBytes;
  }

  const endIdx = xmpPacketXml.lastIndexOf("<?xpacket end=");
  if (endIdx !== -1) {
    const prefixBytes = UTF8_ENCODER.encode(xmpPacketXml.slice(0, endIdx));
    const trailerBytes = UTF8_ENCODER.encode(xmpPacketXml.slice(endIdx));
    const padLen =
      targetByteLength - prefixBytes.byteLength - trailerBytes.byteLength;
    if (padLen < 0) {
      return null;
    }
    const padded = new Uint8Array(targetByteLength);
    padded.set(prefixBytes, 0);
    const padStart = prefixBytes.byteLength;
    for (let i = 0; i < padLen; i += 1) {
      const isLineBreak = i === padLen - 1 || (i > 0 && i % 100 === 99);
      padded[padStart + i] = isLineBreak ? 0x0a : 0x20;
    }
    padded.set(trailerBytes, padStart + padLen);
    return padded;
  }

  const padded = new Uint8Array(targetByteLength);
  padded.fill(0x20);
  padded.set(rawBytes, 0);
  return padded;
}

function fitXmpPacketIntoCapacity(
  xmpPacketXml: string,
  capacityBytes: number,
): Uint8Array | null {
  const maxXmlBytes = MAX_XMP_PAYLOAD_BYTES - XMP_HEADER_BYTES.byteLength;
  if (capacityBytes <= 0 || capacityBytes > maxXmlBytes) {
    return null;
  }

  const directFit = padXmpPacketToByteLength(xmpPacketXml, capacityBytes);
  if (directFit) {
    return directFit;
  }

  if (capacityBytes >= 768) {
    for (const maxChars of [512, 256, 128, 64, 0]) {
      const shrunk = shrinkXmpDescriptionContent(xmpPacketXml, maxChars);
      const fitted = padXmpPacketToByteLength(shrunk, capacityBytes);
      if (fitted) {
        return fitted;
      }
    }
  }

  return null;
}

function encodeXmpXmlForNewSegment(xmpPacketXml: string): Uint8Array | null {
  const maxXmlBytes = MAX_XMP_PAYLOAD_BYTES - XMP_HEADER_BYTES.byteLength;
  let xmlBytes = UTF8_ENCODER.encode(xmpPacketXml);
  let candidateXml = xmpPacketXml;

  if (xmlBytes.byteLength > maxXmlBytes) {
    const truncated = truncateXmpDescriptionIfOversized(xmpPacketXml);
    if (!truncated) {
      return null;
    }
    candidateXml = truncated;
    xmlBytes = UTF8_ENCODER.encode(truncated);
  }

  // Reserve writable padding on xpacket-wrapped metadata so subsequent updates patch in place
  if (
    candidateXml.includes("<?xpacket") &&
    xmlBytes.byteLength < DEFAULT_PADDED_XMP_XML_BYTES
  ) {
    const targetBytes = Math.min(maxXmlBytes, DEFAULT_PADDED_XMP_XML_BYTES);
    const padded = padXmpPacketToByteLength(candidateXml, targetBytes);
    if (padded) {
      return padded;
    }
  }

  return xmlBytes;
}

interface JpegByteSpan {
  start: number;
  end: number;
}

interface ExistingXmpSegmentSpan {
  segStart: number;
  segEnd: number;
  dataOffset: number;
  xmlOffset: number;
  xmlByteLength: number;
}

interface JpegHeaderLayout {
  sosOffset: number;
  keptHeaderSegments: JpegByteSpan[];
  insertAfterIndex: number;
  existingXmpSegments: ExistingXmpSegmentSpan[];
}

type JpegHeaderParseResult =
  | { status: "invalid" }
  | { status: "need_more_bytes"; minRequiredBytes: number }
  | ({ status: "ok" } & JpegHeaderLayout);

function parseJpegHeaderLayout(
  bytes: Uint8Array,
  isCompleteFile: boolean,
): JpegHeaderParseResult {
  if (bytes.byteLength < 4) {
    return isCompleteFile
      ? { status: "invalid" }
      : { status: "need_more_bytes", minRequiredBytes: 4 };
  }
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) {
    return { status: "invalid" };
  }

  const keptHeaderSegments: JpegByteSpan[] = [];
  const existingXmpSegments: ExistingXmpSegmentSpan[] = [];
  let insertAfterIndex = -1;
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

    const marker = bytes[markerPos];
    if (marker === 0x00) {
      return { status: "invalid" };
    }

    // Start of Scan (0xDA) or End of Image (0xD9): everything from segStart to EOF is untouched
    if (marker === 0xda || marker === 0xd9) {
      return {
        status: "ok",
        sosOffset: segStart,
        keptHeaderSegments,
        insertAfterIndex,
        existingXmpSegments,
      };
    }

    // Standalone markers without length (TEM 0x01, RST0..RST7 0xD0..0xD7, SOI 0xD8)
    if (marker === 0x01 || marker === 0xd8 || (marker >= 0xd0 && marker <= 0xd7)) {
      keptHeaderSegments.push({ start: segStart, end: markerPos + 1 });
      offset = markerPos + 1;
      continue;
    }

    if (markerPos + 2 >= bytes.byteLength) {
      return isCompleteFile
        ? { status: "invalid" }
        : { status: "need_more_bytes", minRequiredBytes: markerPos + 4 };
    }

    const segLength = (bytes[markerPos + 1] << 8) | bytes[markerPos + 2];
    if (segLength < 2) {
      return { status: "invalid" };
    }

    const segEnd = markerPos + 1 + segLength;
    if (segEnd > bytes.byteLength) {
      return isCompleteFile
        ? { status: "invalid" }
        : { status: "need_more_bytes", minRequiredBytes: segEnd + 16 };
    }

    const dataOffset = markerPos + 3;
    const isExistingXmpApp1 =
      marker === 0xe1 && startsWithBytes(bytes, dataOffset, XMP_HEADER_BYTES);

    if (isExistingXmpApp1) {
      const xmlOffset = dataOffset + XMP_HEADER_BYTES.byteLength;
      existingXmpSegments.push({
        segStart,
        segEnd,
        dataOffset,
        xmlOffset,
        xmlByteLength: Math.max(0, segEnd - xmlOffset),
      });
    } else {
      keptHeaderSegments.push({ start: segStart, end: segEnd });
      const isApp0 = marker === 0xe0;
      const isExifApp1 =
        marker === 0xe1 && startsWithBytes(bytes, dataOffset, EXIF_HEADER_BYTES);
      if (isApp0 || isExifApp1) {
        insertAfterIndex = keptHeaderSegments.length - 1;
      }
    }

    offset = segEnd;
  }

  return isCompleteFile
    ? { status: "invalid" }
    : { status: "need_more_bytes", minRequiredBytes: bytes.byteLength + 16 };
}

function buildXmpApp1Segment(xmlBytes: Uint8Array): Uint8Array | null {
  const payloadLength = XMP_HEADER_BYTES.byteLength + xmlBytes.byteLength;
  const app1SegmentLengthField = 2 + payloadLength;
  if (app1SegmentLengthField > 0xffff) {
    return null;
  }
  const seg = new Uint8Array(2 + app1SegmentLengthField);
  seg[0] = 0xff;
  seg[1] = 0xe1;
  seg[2] = (app1SegmentLengthField >> 8) & 0xff;
  seg[3] = app1SegmentLengthField & 0xff;
  seg.set(XMP_HEADER_BYTES, 4);
  seg.set(xmlBytes, 4 + XMP_HEADER_BYTES.byteLength);
  return seg;
}

function buildJpegHeaderWithXmp(
  sourceHeaderBytes: Uint8Array,
  layout: JpegHeaderLayout,
  xmlBytes: Uint8Array,
): Uint8Array | null {
  const newXmpSegment = buildXmpApp1Segment(xmlBytes);
  if (!newXmpSegment) {
    return null;
  }

  let keptHeaderTotalBytes = 0;
  for (const span of layout.keptHeaderSegments) {
    keptHeaderTotalBytes += span.end - span.start;
  }

  const headerLength = 2 + keptHeaderTotalBytes + newXmpSegment.byteLength;
  const headerOut = new Uint8Array(headerLength);
  headerOut[0] = 0xff;
  headerOut[1] = 0xd8;
  let writePos = 2;

  if (layout.insertAfterIndex === -1) {
    headerOut.set(newXmpSegment, writePos);
    writePos += newXmpSegment.byteLength;
  }

  for (let i = 0; i < layout.keptHeaderSegments.length; i += 1) {
    const span = layout.keptHeaderSegments[i];
    const slice = sourceHeaderBytes.subarray(span.start, span.end);
    headerOut.set(slice, writePos);
    writePos += slice.byteLength;

    if (i === layout.insertAfterIndex) {
      headerOut.set(newXmpSegment, writePos);
      writePos += newXmpSegment.byteLength;
    }
  }

  return headerOut;
}

export async function inspectJpegHeaderFromBlob(blob: Blob): Promise<
  | {
      ok: true;
      headerBytes: Uint8Array;
      layout: JpegHeaderLayout;
      bytesRead: number;
    }
  | {
      ok: false;
      bytesRead: number;
    }
> {
  if (blob.size < 4) {
    return { ok: false, bytesRead: 0 };
  }

  let windowBytes = Math.min(blob.size, INITIAL_JPEG_HEADER_SLICE_BYTES);
  let totalBytesRead = 0;

  while (windowBytes <= blob.size) {
    const isComplete = windowBytes === blob.size;
    const headerBuf = await blob.slice(0, windowBytes).arrayBuffer();
    totalBytesRead += headerBuf.byteLength;
    const headerBytes = new Uint8Array(headerBuf);
    const parsed = parseJpegHeaderLayout(headerBytes, isComplete);

    if (parsed.status === "ok") {
      return {
        ok: true,
        headerBytes,
        layout: parsed,
        bytesRead: totalBytesRead,
      };
    }

    if (
      parsed.status === "invalid" ||
      isComplete ||
      windowBytes >= MAX_JPEG_HEADER_SLICE_BYTES
    ) {
      return { ok: false, bytesRead: totalBytesRead };
    }

    const nextTarget = Math.max(windowBytes * 2, parsed.minRequiredBytes);
    windowBytes = Math.min(
      blob.size,
      Math.min(MAX_JPEG_HEADER_SLICE_BYTES, nextTarget),
    );
  }

  return { ok: false, bytesRead: totalBytesRead };
}

/**
 * Zero-generation-loss binary JPEG APP1 XMP injector:
 * - Verifies JPEG SOI (0xFF 0xD8)
 * - Walks markers prior to SOS (0xFF 0xDA)
 * - When an existing Adobe/Canon XMP APP1 segment can hold the packet, overwrites
 *   only the XML payload in place so SOS offset and total file length never shift
 * - Preserves original Canon Exif APP1, ICC APP2, DQT, DHT, SOF, and SOS scan bytes untouched
 * - Inserts a padded writable XMP APP1 segment right after APP0/Exif APP1 when none exists
 */
export function injectXmpIntoJpeg(
  jpegBytes: Uint8Array,
  xmpPacketXml: string,
): Uint8Array {
  const parsed = parseJpegHeaderLayout(jpegBytes, true);
  if (parsed.status !== "ok") {
    return jpegBytes;
  }

  if (parsed.existingXmpSegments.length === 1) {
    const existing = parsed.existingXmpSegments[0];
    const fittedXml = fitXmpPacketIntoCapacity(
      xmpPacketXml,
      existing.xmlByteLength,
    );
    if (fittedXml) {
      const currentSlice = jpegBytes.subarray(
        existing.xmlOffset,
        existing.segEnd,
      );
      if (bytesEqual(currentSlice, fittedXml)) {
        return jpegBytes;
      }
      const patched = jpegBytes.slice();
      patched.set(fittedXml, existing.xmlOffset);
      return patched;
    }
  }

  const xmlBytes = encodeXmpXmlForNewSegment(xmpPacketXml);
  if (!xmlBytes) {
    return jpegBytes;
  }

  const newHeader = buildJpegHeaderWithXmp(jpegBytes, parsed, xmlBytes);
  if (!newHeader) {
    return jpegBytes;
  }

  const tail = jpegBytes.subarray(parsed.sosOffset);
  const output = new Uint8Array(newHeader.byteLength + tail.byteLength);
  output.set(newHeader, 0);
  output.set(tail, newHeader.byteLength);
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
      measuredPlayerSharpness(p)?.toFixed(2) ?? "",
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

function toOwnedUint8Array(bytes: Uint8Array): Uint8Array<ArrayBuffer> {
  if (
    bytes.byteOffset === 0 &&
    bytes.byteLength === bytes.buffer.byteLength &&
    bytes.buffer instanceof ArrayBuffer
  ) {
    return bytes as Uint8Array<ArrayBuffer>;
  }
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return copy;
}

function supportsPositionedWritable(
  writable: FileSystemWritableFileStream,
): boolean {
  return (
    typeof writable.seek === "function" &&
    typeof writable.truncate === "function"
  );
}

/**
 * Updates JPEG XMP metadata directly through Browser File System Access APIs
 * (`FileSystemFileHandle.createWritable({ keepExistingData: true })` + `Blob.slice()`),
 * avoiding full-file `arrayBuffer()` reads and avoiding rewriting compressed SOS pixel data:
 *
 * 1. Fast path (`"in_place_xmp_patch"`): When the JPEG already contains a single XMP APP1
 *    segment (such as Canon EOS camera XMP or a previously padded export) large enough for
 *    the updated packet, seeks directly to `xmlOffset` and overwrites ONLY those ~2.5–4 KB
 *    metadata bytes in place. Compressed image bytes are neither read nor written.
 * 2. Header-splice path (`"header_splice"`): When no existing XMP slot can hold the packet,
 *    builds only the ~32 KB JPEG header with a 4,096-byte writable `<?xpacket end="w"?>` slot
 *    and streams `file.slice(sosOffset)` via browser `Blob` slicing so subsequent updates
 *    take the fast path.
 */
export async function updateJpegMetadataInPlace(
  fileHandle: FileSystemFileHandle,
  xmpPacketXml: string,
): Promise<InPlaceMetadataUpdateResult> {
  const file = await fileHandle.getFile();
  const inspected = await inspectJpegHeaderFromBlob(file);
  if (!inspected.ok) {
    return {
      modified: false,
      strategy: "unsupported",
      bytesRead: inspected.bytesRead,
      bytesWritten: 0,
      totalFileSize: file.size,
    };
  }

  // Fast path: overwrite ONLY the existing XMP XML payload at its fixed file offset
  if (inspected.layout.existingXmpSegments.length === 1) {
    const existing = inspected.layout.existingXmpSegments[0];
    const fittedXml = fitXmpPacketIntoCapacity(
      xmpPacketXml,
      existing.xmlByteLength,
    );
    if (fittedXml) {
      const currentOnDiskXml = inspected.headerBytes.subarray(
        existing.xmlOffset,
        existing.segEnd,
      );
      if (bytesEqual(currentOnDiskXml, fittedXml)) {
        return {
          modified: false,
          strategy: "unchanged",
          bytesRead: inspected.bytesRead,
          bytesWritten: 0,
          totalFileSize: file.size,
        };
      }

      const writable = await fileHandle.createWritable({
        keepExistingData: true,
      });
      try {
        if (supportsPositionedWritable(writable)) {
          await writable.write({
            type: "write",
            position: existing.xmlOffset,
            data: toOwnedUint8Array(fittedXml),
          });
          await writable.close();
          return {
            modified: true,
            strategy: "in_place_xmp_patch",
            bytesRead: inspected.bytesRead,
            bytesWritten: fittedXml.byteLength,
            totalFileSize: file.size,
          };
        }

        // Fallback only for minimal test mocks lacking FileSystemWritableFileStream.seek/truncate
        const patchedPrefix = inspected.headerBytes
          .subarray(0, inspected.layout.sosOffset)
          .slice();
        patchedPrefix.set(fittedXml, existing.xmlOffset);
        const tailBlob = file.slice(inspected.layout.sosOffset);
        await writable.write(toOwnedUint8Array(patchedPrefix));
        await writable.write(tailBlob);
        await writable.close();
        return {
          modified: true,
          strategy: "header_splice",
          bytesRead: inspected.bytesRead,
          bytesWritten: patchedPrefix.byteLength + tailBlob.size,
          totalFileSize: patchedPrefix.byteLength + tailBlob.size,
        };
      } catch (error) {
        if (typeof writable.abort === "function") {
          await writable.abort().catch(() => {});
        }
        throw error;
      }
    }
  }

  // Header-splice path: insert a 4 KB writable XMP APP1 header and stream the untouched SOS Blob slice
  const xmlBytes = encodeXmpXmlForNewSegment(xmpPacketXml);
  if (!xmlBytes) {
    return {
      modified: false,
      strategy: "unsupported",
      bytesRead: inspected.bytesRead,
      bytesWritten: 0,
      totalFileSize: file.size,
    };
  }

  const newHeaderBytes = buildJpegHeaderWithXmp(
    inspected.headerBytes,
    inspected.layout,
    xmlBytes,
  );
  if (!newHeaderBytes) {
    return {
      modified: false,
      strategy: "unsupported",
      bytesRead: inspected.bytesRead,
      bytesWritten: 0,
      totalFileSize: file.size,
    };
  }

  const tailBlob = file.slice(inspected.layout.sosOffset);
  const newTotalSize = newHeaderBytes.byteLength + tailBlob.size;

  const writable = await fileHandle.createWritable({
    keepExistingData: true,
  });
  try {
    const ownedHeader = toOwnedUint8Array(newHeaderBytes);
    if (supportsPositionedWritable(writable)) {
      await writable.write({
        type: "write",
        position: 0,
        data: ownedHeader,
      });
      await writable.write({
        type: "write",
        position: ownedHeader.byteLength,
        data: tailBlob,
      });
      if (newTotalSize < file.size) {
        await writable.truncate(newTotalSize);
      }
    } else {
      await writable.write(ownedHeader);
      await writable.write(tailBlob);
    }
    await writable.close();
  } catch (error) {
    if (typeof writable.abort === "function") {
      await writable.abort().catch(() => {});
    }
    throw error;
  }

  return {
    modified: true,
    strategy: "header_splice",
    bytesRead: inspected.bytesRead,
    bytesWritten: newTotalSize,
    totalFileSize: newTotalSize,
  };
}

interface StreamableJpegSource {
  sourceBlob: Blob;
  originalJpegName: string | null;
}

export async function writeChunksToNewFile(
  dirHandle: FileSystemDirectoryHandle,
  fileName: string,
  chunks: Array<Uint8Array | Blob | string>,
): Promise<void> {
  const fileHandle = await dirHandle.getFileHandle(fileName, { create: true });
  const writable = await fileHandle.createWritable();
  try {
    for (const chunk of chunks) {
      if (typeof chunk === "string" || chunk instanceof Blob) {
        await writable.write(chunk);
      } else {
        await writable.write(toOwnedUint8Array(chunk));
      }
    }
    await writable.close();
  } catch (error) {
    if (typeof writable.abort === "function") {
      await writable.abort().catch(() => {});
    }
    throw error;
  }
}

async function canPatchExistingTargetJpegInPlace(
  existingHandle: FileSystemFileHandle,
  sourceBlob: Blob,
  sourceSosOffset: number,
): Promise<boolean> {
  try {
    const existingFile = await existingHandle.getFile();
    const existingHeader = await inspectJpegHeaderFromBlob(existingFile);
    if (!existingHeader.ok) {
      return false;
    }
    const existingTailLen = existingFile.size - existingHeader.layout.sosOffset;
    const sourceTailLen = sourceBlob.size - sourceSosOffset;
    if (existingTailLen <= 0 || existingTailLen !== sourceTailLen) {
      return false;
    }
    const probeLen = Math.min(64, sourceTailLen);
    const [existingProbeBuf, sourceProbeBuf] = await Promise.all([
      existingFile
        .slice(
          existingHeader.layout.sosOffset,
          existingHeader.layout.sosOffset + probeLen,
        )
        .arrayBuffer(),
      sourceBlob
        .slice(sourceSosOffset, sourceSosOffset + probeLen)
        .arrayBuffer(),
    ]);
    return bytesEqual(
      new Uint8Array(existingProbeBuf),
      new Uint8Array(sourceProbeBuf),
    );
  } catch {
    return false;
  }
}

async function writeOrPatchJpegInDirectory(
  dirHandle: FileSystemDirectoryHandle,
  fileName: string,
  sourceBlob: Blob,
  xmpPacketXml: string | null,
  photo: PhotoRecord,
): Promise<{ modifiedMetadata: boolean }> {
  if (!xmpPacketXml) {
    await writeChunksToNewFile(dirHandle, fileName, [sourceBlob]);
    return { modifiedMetadata: false };
  }

  const inspected = await inspectJpegHeaderFromBlob(sourceBlob);
  if (!inspected.ok) {
    await writeChunksToNewFile(dirHandle, fileName, [sourceBlob]);
    return { modifiedMetadata: false };
  }
  const prepared = await prepareMetadataPacket(photo, sourceBlob, xmpPacketXml,
    inspected.layout.existingXmpSegments.map(({ xmlOffset, segEnd }) =>
      new TextDecoder().decode(inspected.headerBytes.subarray(xmlOffset, segEnd))));
  if (!prepared) throw new Error("Cannot replace metadata edited by another application.");

  // If destination file already exists with identical scan data, update only its XMP metadata in place
  let existingDestHandle: FileSystemFileHandle | null;
  try {
    existingDestHandle = await dirHandle.getFileHandle(fileName, {
      create: false,
    });
  } catch {
    existingDestHandle = null;
  }

  if (
    existingDestHandle &&
    (await canPatchExistingTargetJpegInPlace(
      existingDestHandle,
      sourceBlob,
      inspected.layout.sosOffset,
    ))
  ) {
    const destination = await existingDestHandle.getFile();
    const destHeader = await inspectJpegHeaderFromBlob(destination);
    if (!destHeader.ok) throw new Error("Cannot inspect destination JPEG metadata.");
    const destPrepared = await prepareMetadataPacket(photo, destination, xmpPacketXml,
      destHeader.layout.existingXmpSegments.map(({ xmlOffset, segEnd }) =>
        new TextDecoder().decode(destHeader.headerBytes.subarray(xmlOffset, segEnd))));
    if (!destPrepared) throw new Error("Cannot replace metadata edited by another application.");
    const updated = await updateJpegMetadataInPlace(
      existingDestHandle,
      destPrepared.packet,
    );
    return { modifiedMetadata: updated.modified };
  }

  const xmlBytes = encodeXmpXmlForNewSegment(prepared.packet);
  if (!xmlBytes) {
    await writeChunksToNewFile(dirHandle, fileName, [sourceBlob]);
    return { modifiedMetadata: false };
  }

  const newHeader = buildJpegHeaderWithXmp(
    inspected.headerBytes,
    inspected.layout,
    xmlBytes,
  );
  if (!newHeader) {
    await writeChunksToNewFile(dirHandle, fileName, [sourceBlob]);
    return { modifiedMetadata: false };
  }

  const scanTailBlob = sourceBlob.slice(inspected.layout.sosOffset);
  await writeChunksToNewFile(dirHandle, fileName, [newHeader, scanTailBlob]);
  return { modifiedMetadata: true };
}

async function renameFileHandleInPlace(
  dirHandle: FileSystemDirectoryHandle,
  fileHandle: FileSystemFileHandle,
  currentName: string,
  targetName: string,
): Promise<FileSystemFileHandle> {
  if (currentName === targetName) {
    return fileHandle;
  }
  if (typeof fileHandle.move === "function") {
    await fileHandle.move(targetName);
    return fileHandle;
  }

  // Fallback for environments/mocks without FileSystemFileHandle.move()
  const currentBlob = await fileHandle.getFile();
  await writeChunksToNewFile(dirHandle, targetName, [currentBlob]);
  await dirHandle.removeEntry(currentName).catch(() => {});
  return dirHandle.getFileHandle(targetName, { create: false });
}

async function resolveContainingDirectory(
  rootDir: FileSystemDirectoryHandle,
  relativePath: string,
): Promise<{
  dir: FileSystemDirectoryHandle;
  dirPrefix: string;
  leafName: string;
}> {
  const normalized = relativePath.replace(/\\/g, "/").replace(/^\/+/, "");
  const parts = normalized.split("/").filter(Boolean);
  if (parts.length <= 1) {
    return { dir: rootDir, dirPrefix: "", leafName: parts[0] ?? "" };
  }

  let current = rootDir;
  const resolvedParts: string[] = [];
  for (let i = 0; i < parts.length - 1; i += 1) {
    try {
      current = await current.getDirectoryHandle(parts[i], { create: false });
      resolvedParts.push(parts[i]);
    } catch {
      return {
        dir: rootDir,
        dirPrefix: "",
        leafName: parts[parts.length - 1],
      };
    }
  }
  return {
    dir: current,
    dirPrefix: resolvedParts.join("/"),
    leafName: parts[parts.length - 1],
  };
}

async function findInPlaceHandleInDirectory(
  dirHandle: FileSystemDirectoryHandle,
  candidateNames: Array<string | null | undefined>,
  fallbackHandle: FileSystemFileHandle | undefined,
  extensionPredicate: (name: string) => boolean,
): Promise<{ handle: FileSystemFileHandle; currentName: string } | null> {
  const tried = new Set<string>();
  for (const rawName of candidateNames) {
    const name = rawName?.trim();
    if (!name || tried.has(name)) {
      continue;
    }
    tried.add(name);
    try {
      const fh = await dirHandle.getFileHandle(name, { create: false });
      return { handle: fh, currentName: name };
    } catch {
      // Try next candidate
    }
  }

  // Check if an earlier in-place run already renamed this file with a Finder prefix
  const cleanTargetLower = candidateNames
    .map((n) => (n ? stripFinderPrefix(n).toLowerCase() : ""))
    .find(Boolean);

  if (cleanTargetLower && typeof dirHandle.entries === "function") {
    try {
      for await (const [entryName, entryHandle] of dirHandle.entries()) {
        if (
          entryHandle.kind === "file" &&
          extensionPredicate(entryName) &&
          stripFinderPrefix(entryName).toLowerCase() === cleanTargetLower
        ) {
          return {
            handle: entryHandle as FileSystemFileHandle,
            currentName: entryName,
          };
        }
      }
    } catch {
      // Ignore directory iteration errors
    }
  }

  if (fallbackHandle) {
    return {
      handle: fallbackHandle,
      currentName: fallbackHandle.name,
    };
  }

  return null;
}

async function readLiveBlobFromAssetOrHandle(
  handle?: FileSystemFileHandle,
  fileSnapshot?: File,
): Promise<{ blob: Blob; name: string } | null> {
  if (handle) {
    try {
      const liveFile = await handle.getFile();
      return { blob: liveFile, name: liveFile.name || handle.name };
    } catch {
      // Fall back to snapshot File if handle read fails
    }
  }
  if (fileSnapshot) {
    return { blob: fileSnapshot, name: fileSnapshot.name };
  }
  return null;
}

async function extractEmbeddedJpegBlobFromRaw(
  rawBlob: Blob,
  rawName: string,
): Promise<Blob | null> {
  try {
    const container = await inspectPhotoContainer(rawBlob, rawName);
    if (
      (container.kind === "cr3" || container.kind === "cr2") &&
      container.previewByteLength >= 32 &&
      container.previewByteLength < rawBlob.size
    ) {
      const headerCheck = await inspectJpegHeaderFromBlob(
        container.previewBlob,
      );
      if (
        headerCheck.ok &&
        headerCheck.layout.sosOffset < container.previewBlob.size
      ) {
        return container.previewBlob;
      }
    }
  } catch {
    // Fall through to full-buffer scan for synthetic test containers
  }

  const rawBytes = new Uint8Array(await rawBlob.arrayBuffer());
  const extracted = extractLargestEmbeddedJpeg(rawBytes);
  if (!extracted) {
    return null;
  }
  return new Blob([toOwnedUint8Array(extracted)], { type: "image/jpeg" });
}

async function resolveSourceRawBlobAndMeta(
  photo: PhotoRecord,
  asset: DiscoveredAsset | undefined,
  sourceRoot: FileSystemDirectoryHandle | null,
): Promise<{
  blob: Blob;
  rawName: string;
  handle?: FileSystemFileHandle;
} | null> {
  if (asset?.rawHandle || asset?.rawFile) {
    const resolved = await readLiveBlobFromAssetOrHandle(
      asset.rawHandle,
      asset.rawFile,
    );
    if (resolved) {
      return {
        blob: resolved.blob,
        rawName:
          resolved.name ||
          asset.rawFileName ||
          photo.rawFileName ||
          `${photo.stemKey}.CR3`,
        handle: asset.rawHandle,
      };
    }
  }

  if (
    (asset?.primaryHandle || asset?.primaryFile) &&
    isRawExtension(asset.fileName)
  ) {
    const resolved = await readLiveBlobFromAssetOrHandle(
      asset.primaryHandle,
      asset.primaryFile,
    );
    if (resolved) {
      return {
        blob: resolved.blob,
        rawName: resolved.name || asset.fileName,
        handle: asset.primaryHandle,
      };
    }
  }

  const candidateRawName = asset?.rawFileName ?? photo.rawFileName;
  if (sourceRoot && candidateRawName) {
    const { dir } = await resolveContainingDirectory(
      sourceRoot,
      photo.relativePath || candidateRawName,
    );
    const located = await findInPlaceHandleInDirectory(
      dir,
      [candidateRawName, stripFinderPrefix(candidateRawName)],
      undefined,
      isRawExtension,
    );
    if (located) {
      const file = await located.handle.getFile();
      return {
        blob: file,
        rawName: located.currentName,
        handle: located.handle,
      };
    }
  }

  return null;
}

async function resolveSourceJpegBlobAndMeta(
  photo: PhotoRecord,
  asset: DiscoveredAsset | undefined,
  sourceRoot: FileSystemDirectoryHandle | null,
  getFallbackPreviewBlob?: (photoId: string) => Promise<Blob | null>,
): Promise<StreamableJpegSource | null> {
  if (asset?.jpegHandle || asset?.jpegFile) {
    const resolved = await readLiveBlobFromAssetOrHandle(
      asset.jpegHandle,
      asset.jpegFile,
    );
    if (resolved) {
      return {
        sourceBlob: resolved.blob,
        originalJpegName: resolved.name || photo.fileName,
      };
    }
  }

  if (
    (asset?.primaryHandle || asset?.primaryFile) &&
    isJpegExtension(asset.fileName)
  ) {
    const resolved = await readLiveBlobFromAssetOrHandle(
      asset.primaryHandle,
      asset.primaryFile,
    );
    if (resolved) {
      return {
        sourceBlob: resolved.blob,
        originalJpegName: resolved.name || asset.fileName,
      };
    }
  }

  // Try locating file directly in sourceRoot if asset handle was not in memory (e.g., resumed session)
  if (sourceRoot && isJpegExtension(photo.fileName)) {
    const { dir, leafName } = await resolveContainingDirectory(
      sourceRoot,
      photo.relativePath || photo.fileName,
    );
    const located = await findInPlaceHandleInDirectory(
      dir,
      [leafName, photo.fileName, stripFinderPrefix(photo.fileName)],
      undefined,
      isJpegExtension,
    );
    if (located) {
      const file = await located.handle.getFile();
      return {
        sourceBlob: file,
        originalJpegName: located.currentName,
      };
    }
  }

  // RAW-only (.CR3 / .CR2): slice embedded full-resolution Canon preview JPEG via Blob.slice()
  const rawSource = await resolveSourceRawBlobAndMeta(photo, asset, sourceRoot);
  if (rawSource) {
    const previewBlob = await extractEmbeddedJpegBlobFromRaw(
      rawSource.blob,
      rawSource.rawName,
    );
    if (previewBlob) {
      return { sourceBlob: previewBlob, originalJpegName: null };
    }
  }

  if (getFallbackPreviewBlob) {
    const fallbackBlob = await getFallbackPreviewBlob(photo.id);
    if (fallbackBlob) {
      return {
        sourceBlob: fallbackBlob,
        originalJpegName: null,
      };
    }
  }

  return null;
}

export async function resolveSourceJpegBytesAndMeta(
  photo: PhotoRecord,
  asset: DiscoveredAsset | undefined,
  sourceRoot: FileSystemDirectoryHandle | null,
  getFallbackPreviewBlob?: (photoId: string) => Promise<Blob | null>,
): Promise<{ bytes: Uint8Array | null; originalJpegName: string | null }> {
  const resolved = await resolveSourceJpegBlobAndMeta(
    photo,
    asset,
    sourceRoot,
    getFallbackPreviewBlob,
  );
  if (!resolved) {
    return { bytes: null, originalJpegName: null };
  }
  return {
    bytes: new Uint8Array(await resolved.sourceBlob.arrayBuffer()),
    originalJpegName: resolved.originalJpegName,
  };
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
          p.selectionReason !== "excluded_review" &&
          p.selectionReason !== "excluded_blurry",
      )
      .sort((a, b) => a.globalRank - b.globalRank)
      .slice(0, 200);
    return [...selected, ...alternates];
  }

  return [...photos].sort((a, b) => a.globalRank - b.globalRank);
}

/**
 * Updates image XMP metadata and Finder-sortable filenames through Browser File System Access APIs:
 * - In `in_place_rename`, patches XMP metadata directly inside existing JPEGs via
 *   `FileSystemFileHandle.createWritable({ keepExistingData: true })` positioned writes and
 *   renames via native `FileSystemFileHandle.move()` without rewriting compressed image or RAW bytes.
 * - In folder export modes, inspects headers via `Blob.slice()`, streams untouched JPEG scan
 *   slices without full-file `arrayBuffer()` copies, and patches existing destination JPEGs in place.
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
    onPhotoRenamed,
  } = params;

  const isInPlaceMode =
    options.writeMode === "in_place_subfolder" ||
    options.writeMode === "in_place_rename";
  // Prefer targetDirHandle when caller explicitly supplied a readwrite-granted handle
  const rootDir = targetDirHandle ?? sourceDirHandle!;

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
  ): Promise<{ dir: FileSystemDirectoryHandle; dirPrefix: string }> => {
    if (options.writeMode === "flat_ranked") {
      return { dir: rootDir, dirPrefix: "" };
    }
    if (options.writeMode === "organized_folder") {
      if (photo.selectedForGame) {
        if (!topRankedDir) {
          topRankedDir = await rootDir.getDirectoryHandle("01_Top-200_Ranked", {
            create: true,
          });
        }
        return { dir: topRankedDir, dirPrefix: "01_Top-200_Ranked" };
      }
      if (!alternatesDir) {
        alternatesDir = await rootDir.getDirectoryHandle(
          "03_Alternates_Ranked",
          { create: true },
        );
      }
      return { dir: alternatesDir, dirPrefix: "03_Alternates_Ranked" };
    }
    if (options.writeMode === "in_place_subfolder") {
      if (photo.selectedForGame) {
        if (!topRankedDir) {
          topRankedDir = await rootDir.getDirectoryHandle("Selected-Top-200", {
            create: true,
          });
        }
        return { dir: topRankedDir, dirPrefix: "Selected-Top-200" };
      }
      if (!alternatesDir) {
        alternatesDir = await rootDir.getDirectoryHandle("Alternates-Ranked", {
          create: true,
        });
      }
      return { dir: alternatesDir, dirPrefix: "Alternates-Ranked" };
    }
    const resolved = await resolveContainingDirectory(
      rootDir,
      photo.relativePath || photo.fileName,
    );
    return { dir: resolved.dir, dirPrefix: resolved.dirPrefix };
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
    const { dir: destDir, dirPrefix } = await getPrimaryOutputDir(photo);
    let wroteAnyForPhoto = false;
    let currentDisplayFileName = photo.fileName;
    let streamableJpegBlobForByPlayer: Blob | null = null;
    const xmpPacketForPhoto = options.embedXmpInJpeg
      ? generateXmpPacket(photo, true)
      : null;
    let primaryBaseStem = stripFinderPrefix(photo.fileName).replace(
      /\.[^./\\]+$/,
      "",
    );
    let staleInPlaceSidecarStem: string | null = null;
    let renamedJpegFileName: string | null = null;
    let renamedRawFileName: string | null = null;

    if (options.includeJpeg) {
      if (options.writeMode === "in_place_rename") {
        const leafCandidate = (photo.relativePath || photo.fileName)
          .replace(/\\/g, "/")
          .split("/")
          .pop();
        const fallbackJpegHandle =
          asset?.jpegHandle ??
          (asset?.primaryHandle && isJpegExtension(asset.fileName)
            ? asset.primaryHandle
            : undefined);

        const inPlaceJpeg = await findInPlaceHandleInDirectory(
          destDir,
          [
            asset?.jpegHandle?.name,
            leafCandidate,
            photo.fileName,
            stripFinderPrefix(photo.fileName),
          ],
          fallbackJpegHandle,
          isJpegExtension,
        );

        if (inPlaceJpeg) {
          let activeHandle = inPlaceJpeg.handle;
          if (xmpPacketForPhoto) {
            const file = await activeHandle.getFile();
            const header = await inspectJpegHeaderFromBlob(file);
            if (!header.ok) throw new Error("Cannot inspect JPEG metadata.");
            const prepared = await prepareMetadataPacket(photo, file, xmpPacketForPhoto,
              header.layout.existingXmpSegments.map(({ xmlOffset, segEnd }) =>
                new TextDecoder().decode(header.headerBytes.subarray(xmlOffset, segEnd))));
            if (!prepared) throw new Error("Cannot replace metadata edited by another application.");
            const updateRes = await updateJpegMetadataInPlace(
              activeHandle,
              prepared.packet,
            );
            if (updateRes.strategy === "unsupported") throw new Error("Cannot write JPEG metadata.");
            if (updateRes.modified) {
              summary.modifiedJpegs += 1;
            }
          }

          const origExt = getFileExtension(inPlaceJpeg.currentName, ".jpg");
          const targetJpegName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, origExt, "bracket_prefix")
            : inPlaceJpeg.currentName;

          if (targetJpegName !== inPlaceJpeg.currentName) {
            staleInPlaceSidecarStem = inPlaceJpeg.currentName.replace(
              /\.[^./\\]+$/,
              "",
            );
            activeHandle = await renameFileHandleInPlace(
              destDir,
              activeHandle,
              inPlaceJpeg.currentName,
              targetJpegName,
            );
            renamedJpegFileName = targetJpegName;
          }

          primaryBaseStem = targetJpegName.replace(/\.[^./\\]+$/, "");
          currentDisplayFileName = targetJpegName;
          wroteAnyForPhoto = true;

          if (options.createByPlayerFolders) {
            streamableJpegBlobForByPlayer = await activeHandle.getFile();
          }
        } else {
          // RAW-only photo in in_place_rename mode: extract embedded preview JPEG if requested
          const resolvedJpeg = await resolveSourceJpegBlobAndMeta(
            photo,
            asset,
            sourceDirHandle ?? rootDir,
            getFallbackPreviewBlob,
          );
          if (resolvedJpeg) {
            const targetJpegName = options.renameWithRankAndPlayer
              ? formatFinderFileName(photo, ".jpg", "bracket_prefix")
              : `${primaryBaseStem}.jpg`;
            const { modifiedMetadata } = await writeOrPatchJpegInDirectory(
              destDir,
              targetJpegName,
              resolvedJpeg.sourceBlob,
              xmpPacketForPhoto,
              photo,
            );
            if (modifiedMetadata) {
              summary.modifiedJpegs += 1;
            }
            summary.copiedFiles += 1;
            primaryBaseStem = targetJpegName.replace(/\.[^./\\]+$/, "");
            currentDisplayFileName = targetJpegName;
            streamableJpegBlobForByPlayer = resolvedJpeg.sourceBlob;
            wroteAnyForPhoto = true;
          }
        }
      } else {
        const resolvedJpeg = await resolveSourceJpegBlobAndMeta(
          photo,
          asset,
          sourceDirHandle ?? (isInPlaceMode ? rootDir : null),
          getFallbackPreviewBlob,
        );

        if (resolvedJpeg) {
          const targetJpegName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, ".jpg", "rank_first")
            : `${stripFinderPrefix(resolvedJpeg.originalJpegName ?? photo.fileName).replace(/\.[^./\\]+$/, "")}.jpg`;

          const { modifiedMetadata } = await writeOrPatchJpegInDirectory(
            destDir,
            targetJpegName,
            resolvedJpeg.sourceBlob,
            xmpPacketForPhoto,
            photo,
          );
          if (modifiedMetadata) {
            summary.modifiedJpegs += 1;
          }

          primaryBaseStem = targetJpegName.replace(/\.[^./\\]+$/, "");
          currentDisplayFileName = targetJpegName;
          streamableJpegBlobForByPlayer = resolvedJpeg.sourceBlob;
          summary.copiedFiles += 1;
          wroteAnyForPhoto = true;
        }
      }
    }

    if (options.includeRaw) {
      if (options.writeMode === "in_place_rename") {
        const candidateRawName =
          asset?.rawHandle?.name ??
          asset?.rawFileName ??
          photo.rawFileName ??
          (isRawExtension(photo.fileName) ? photo.fileName : null);
        const fallbackRawHandle =
          asset?.rawHandle ??
          (asset?.primaryHandle && isRawExtension(asset.fileName)
            ? asset.primaryHandle
            : undefined);

        const inPlaceRaw = candidateRawName
          ? await findInPlaceHandleInDirectory(
              destDir,
              [candidateRawName, stripFinderPrefix(candidateRawName)],
              fallbackRawHandle,
              isRawExtension,
            )
          : null;

        if (inPlaceRaw) {
          const rawExt = getFileExtension(inPlaceRaw.currentName, ".CR3");
          const targetRawName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, rawExt, "bracket_prefix")
            : inPlaceRaw.currentName;

          if (!wroteAnyForPhoto) {
            primaryBaseStem = targetRawName.replace(/\.[^./\\]+$/, "");
            currentDisplayFileName = targetRawName;
          }

          if (targetRawName !== inPlaceRaw.currentName) {
            if (!staleInPlaceSidecarStem) {
              staleInPlaceSidecarStem = inPlaceRaw.currentName.replace(
                /\.[^./\\]+$/,
                "",
              );
            }
            await renameFileHandleInPlace(
              destDir,
              inPlaceRaw.handle,
              inPlaceRaw.currentName,
              targetRawName,
            );
            renamedRawFileName = targetRawName;
          }
          wroteAnyForPhoto = true;
        }
      } else {
        const resolvedRaw = await resolveSourceRawBlobAndMeta(
          photo,
          asset,
          sourceDirHandle ?? (isInPlaceMode ? rootDir : null),
        );
        if (resolvedRaw) {
          const rawExt = getFileExtension(resolvedRaw.rawName, ".CR3");
          const targetRawName = options.renameWithRankAndPlayer
            ? formatFinderFileName(photo, rawExt, "rank_first")
            : stripFinderPrefix(resolvedRaw.rawName);

          if (!wroteAnyForPhoto) {
            primaryBaseStem = targetRawName.replace(/\.[^./\\]+$/, "");
            currentDisplayFileName = targetRawName;
          }

          await writeChunksToNewFile(destDir, targetRawName, [resolvedRaw.blob]);
          summary.copiedFiles += 1;
          wroteAnyForPhoto = true;
        }
      }
    }

    if (options.writeXmpSidecars && wroteAnyForPhoto) {
      const sidecarXml = generateXmpSidecar(photo);
      const sidecarName = `${primaryBaseStem}.xmp`;
      await writeChunksToNewFile(destDir, sidecarName, [sidecarXml]);
      if (
        staleInPlaceSidecarStem &&
        staleInPlaceSidecarStem !== primaryBaseStem
      ) {
        await destDir
          .removeEntry(`${staleInPlaceSidecarStem}.xmp`)
          .catch(() => {});
      }
      summary.sidecarsWritten += 1;
    }

    if (
      options.createByPlayerFolders &&
      streamableJpegBlobForByPlayer &&
      photo.selectionReason !== "excluded_blurry" &&
      photo.selectionReason !== "excluded_review" &&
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
        await writeOrPatchJpegInDirectory(
          playerDir,
          byPlayerFileName,
          streamableJpegBlobForByPlayer,
          xmpPacketForPhoto,
          photo,
        );
        summary.byPlayerFilesWritten += 1;
      }
    }

    if (
      options.writeMode === "in_place_rename" &&
      (renamedJpegFileName !== null || renamedRawFileName !== null)
    ) {
      const updatedPrimaryName =
        renamedJpegFileName ??
        (isRawExtension(photo.fileName) && renamedRawFileName
          ? renamedRawFileName
          : photo.fileName);
      const updatedRelPath = dirPrefix
        ? `${dirPrefix}/${updatedPrimaryName}`
        : updatedPrimaryName;
      onPhotoRenamed?.({
        photoId: photo.id,
        newFileName: updatedPrimaryName,
        newRelativePath: updatedRelPath,
        newRawFileName: renamedRawFileName ?? photo.rawFileName,
      });
    }

    if (wroteAnyForPhoto) {
      summary.exportedPhotos += 1;
    }

    onProgress?.(idx + 1, total, currentDisplayFileName);
  }

  if (options.writeCsvManifest) {
    const csvText = generateResultsCsv(photos);
    await writeChunksToNewFile(rootDir, "ranked-manifest.csv", [csvText]);
    summary.manifestWritten = true;
  }

  return summary;
}

export const writePhotosWithFileSystemAccess = exportPhotosToFinder;
