import type { CaptureTime } from "../types";

/** Stable namespace for original file-time evidence, version 1. */
export const HOCKEY_PIC_XMP_NAMESPACE = "https://github.com/pelikhan/hockey-pic/ns/1.0/";

const NAMESPACES = {
  xmp: "http://ns.adobe.com/xap/1.0/",
  exif: "http://ns.adobe.com/exif/1.0/",
  photoshop: "http://ns.adobe.com/photoshop/1.0/",
  hp: HOCKEY_PIC_XMP_NAMESPACE,
} as const;

const DATE_PROPERTIES = [
  "xmp:CreateDate", "xmp:ModifyDate", "xmp:MetadataDate",
  "exif:DateTimeOriginal", "exif:DateTimeDigitized", "photoshop:DateCreated",
] as const;

export type XmpDateProperties = Partial<Record<(typeof DATE_PROPERTIES)[number], string>>;

const STRUCTURE_PREFIXES = new Set(["xmlns", "xml", "x", "rdf"]);
const CAMERA_PROPERTIES = new Set([
  "xmp:Rating", "xmp:CreatorTool", ...DATE_PROPERTIES,
  "hp:OriginalCaptureTimeMs", "hp:OriginalCaptureTimeSource",
  "hp:OriginalCaptureTimePrecisionMs", "hp:OriginalFileModifiedTimeMs",
]);
const HOCKEY_PIC_PROPERTIES = new Set([
  ...CAMERA_PROPERTIES, "xmp:Label", "dc:title", "dc:description", "dc:subject",
  "hp:OriginalCaptureTimeMs", "hp:OriginalCaptureTimeSource",
  "hp:OriginalCaptureTimePrecisionMs", "hp:OriginalFileModifiedTimeMs",
]);

export function hasOtherAppEdits(xmp: string): boolean {
  for (const [prefix, expected] of Object.entries(NAMESPACES)) {
    if (!new RegExp(`[<\\s]${prefix}:[\\w.-]+`).test(xmp)) continue;
    const declarations = [...xmp.matchAll(new RegExp(`\\bxmlns:${prefix}\\s*=\\s*(["'])(.*?)\\1`, "g"))];
    if (!declarations.length || declarations.some((match) => decodeXml(match[2]!) !== expected)) return true;
  }
  // Keep recognizing metadata written by releases before the rename.
  const allowed = /\bx:xmptk="(?:RinkRank|Hockey Pic Studio)(?= |")/.test(xmp)
    ? HOCKEY_PIC_PROPERTIES : CAMERA_PROPERTIES;
  return Array.from(xmp.matchAll(/[<\s]([\w-]+):([\w-]+)/g)).some(
    ([, prefix, name]) =>
      !STRUCTURE_PREFIXES.has(prefix!) && !allowed.has(`${prefix}:${name}`),
  );
}

function decodeXml(value: string): string {
  return value.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (match, entity: string) => {
    if (entity[0] === "#") {
      const code = entity[1]?.toLowerCase() === "x"
        ? Number.parseInt(entity.slice(2), 16) : Number.parseInt(entity.slice(1), 10);
      return code >= 0 && code <= 0x10ffff ? String.fromCodePoint(code) : match;
    }
    return ({ amp: "&", lt: "<", gt: ">", quot: '"', apos: "'" } as Record<string, string>)[entity] ?? match;
  });
}

export function escapeXmpValue(value: string): string {
  return value.replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&apos;");
}

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Read simple RDF properties in either attribute or element form. */
export function readXmpProperty(xml: string, namespace: string, localName: string, strict = false): string | null {
  const prefixes = [...xml.matchAll(/\bxmlns:([\w.-]+)\s*=\s*(["'])(.*?)\2/g)]
    .filter((match) => decodeXml(match[3]!) === namespace)
    .map((match) => match[1]!);
  const values = new Set<string>();
  for (const prefix of prefixes) {
    const name = `${escapeRegex(prefix)}:${escapeRegex(localName)}`;
    const attribute = new RegExp(`(?:\\s)${name}\\s*=\\s*(["'])(.*?)\\1`, "gs");
    const element = new RegExp(`<${name}\\s*>([^<]*)<\\/${name}\\s*>`, "gs");
    for (const match of xml.matchAll(attribute)) {
      values.add(decodeXml(match[2]!));
    }
    for (const match of xml.matchAll(element)) {
      values.add(decodeXml(match[1]!.trim()));
    }
    if (strict && new RegExp(`(?:<|\\s)${name}(?:\\s|=|/|>)`).test(xml.replace(attribute, "").replace(element, ""))) {
      throw new Error(`Unsupported XMP ${localName} representation`);
    }
  }
  if (values.size > 1) {
    if (strict) throw new Error(`Conflicting XMP ${localName} values`);
    return null;
  }
  return values.values().next().value ?? null;
}

export function readXmpDates(xml: string, strict = false): XmpDateProperties {
  const result: XmpDateProperties = {};
  for (const name of DATE_PROPERTIES) {
    const [prefix, local] = name.split(":") as [keyof typeof NAMESPACES, string];
    const value = readXmpProperty(xml, NAMESPACES[prefix], local, strict);
    if (value !== null) result[name] = value;
  }
  return result;
}

function parseXmpDate(value: string): CaptureTime | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})?$/.exec(value);
  if (!match) return null;
  const localMs = Date.UTC(Number(match[1]), Number(match[2]) - 1, Number(match[3]),
    Number(match[4]), Number(match[5]), Number(match[6]));
  const date = new Date(localMs);
  if (date.getUTCFullYear() !== Number(match[1]) || date.getUTCMonth() !== Number(match[2]) - 1 ||
      date.getUTCDate() !== Number(match[3]) || Number(match[4]) > 23 ||
      Number(match[5]) > 59 || Number(match[6]) > 59) return null;
  let offset: number | undefined;
  if (match[8] === "Z") offset = 0;
  else if (match[8]) {
    const hours = Number(match[8].slice(1, 3));
    const minutes = Number(match[8].slice(4, 6));
    if (hours > 23 || minutes > 59) return null;
    offset = (match[8][0] === "-" ? -1 : 1) * (hours * 60 + minutes);
  }
  return {
    timestampMs: localMs - (offset ?? 0) * 60_000 + Number(((match[7] ?? "") + "000").slice(0, 3)),
    source: "xmp_original",
    precisionMs: match[7] ? 10 ** (3 - match[7].length) : 1000,
    confidence: "medium",
    originalValue: value,
    ...(match[7] ? { subsecondValue: match[7] } : {}),
    ...(offset !== undefined ? { utcOffsetMinutes: offset } : {}),
  };
}

export function readXmpCaptureTime(xml: string): CaptureTime | null {
  const dates = readXmpDates(xml);
  for (const value of [dates["exif:DateTimeOriginal"], dates["photoshop:DateCreated"], dates["xmp:CreateDate"]]) {
    if (value) {
      const time = parseXmpDate(value);
      if (time) return time;
    }
  }
  return readPreservedCaptureTime(xml);
}

export function readPreservedCaptureTime(xml: string, strict = false): CaptureTime | null {
  const rawTime = readXmpProperty(xml, NAMESPACES.hp, "OriginalCaptureTimeMs", strict);
  const rawPrecision = readXmpProperty(xml, NAMESPACES.hp, "OriginalCaptureTimePrecisionMs", strict);
  const source = readXmpProperty(xml, NAMESPACES.hp, "OriginalCaptureTimeSource", strict);
  const rawFileTime = readXmpProperty(xml, NAMESPACES.hp, "OriginalFileModifiedTimeMs", strict);
  if (!rawTime || !/^-?\d+$/.test(rawTime) || !source) return null;
  const timestampMs = Number(rawTime);
  const precisionMs = rawPrecision === null || rawPrecision === "" ? null : Number(rawPrecision);
  const fileTime = rawFileTime !== null && /^-?\d+$/.test(rawFileTime) ? Number(rawFileTime) : undefined;
  const validSources = new Set(["exif_original", "exif_digitized", "xmp_original", "preserved_original", "exif_datetime", "filesystem", "unknown"]);
  if (!Number.isSafeInteger(timestampMs) || !validSources.has(source) ||
      (fileTime !== undefined && !Number.isSafeInteger(fileTime)) ||
      (precisionMs !== null && (!Number.isFinite(precisionMs) || precisionMs <= 0))) return null;
  return {
    timestampMs,
    source: "preserved_original",
    precisionMs,
    confidence: "low",
    preservedSource: source as CaptureTime["source"],
    ...(fileTime !== undefined ? { originalFileModifiedTimeMs: fileTime } : {}),
  };
}

export function hasPreservedCaptureProperties(xml: string): boolean {
  return ["OriginalCaptureTimeMs", "OriginalCaptureTimeSource", "OriginalCaptureTimePrecisionMs", "OriginalFileModifiedTimeMs"]
    .some((name) => readXmpProperty(xml, HOCKEY_PIC_XMP_NAMESPACE, name, true) !== null);
}

export function addXmpCaptureEvidence(
  packet: string,
  dates: XmpDateProperties,
  time: CaptureTime | null,
  originalFileModifiedTimeMs: number,
): string {
  const attributes = Object.entries(dates).map(([name, value]) => `${name}="${escapeXmpValue(value)}"`);
  if (Object.keys(dates).some((name) => name.startsWith("exif:"))) {
    attributes.push(`xmlns:exif="${NAMESPACES.exif}"`);
  }
  if (time?.timestampMs !== null && time !== null) {
    attributes.push(xmpCaptureAttributes(time, originalFileModifiedTimeMs));
  }
  if (attributes.length === 0) return packet;
  const marker = '<rdf:Description rdf:about=""';
  if (!packet.includes(marker)) throw new Error("Cannot preserve XMP capture evidence");
  return packet.replace(marker, `${marker}\n      ${attributes.join("\n      ")}`);
}

export function xmpCaptureAttributes(time: CaptureTime, originalFileModifiedTimeMs: number): string {
  return [
    `xmlns:hp="${HOCKEY_PIC_XMP_NAMESPACE}"`,
    `hp:OriginalCaptureTimeMs="${time.timestampMs}"`,
    `hp:OriginalCaptureTimeSource="${escapeXmpValue(time.source === "preserved_original" ? time.preservedSource ?? "unknown" : time.source)}"`,
    ...(time.precisionMs !== null ? [`hp:OriginalCaptureTimePrecisionMs="${time.precisionMs}"`] : []),
    `hp:OriginalFileModifiedTimeMs="${time.originalFileModifiedTimeMs ?? originalFileModifiedTimeMs}"`,
  ].join(" ");
}
