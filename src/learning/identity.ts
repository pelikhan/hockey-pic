import { detectContainerKind } from "../lib/canonContainer";

type Bytes = Uint8Array<ArrayBuffer>;

/** Keep coding tables, frame headers and every scan. APPn/COM may also occur between progressive scans. */
function jpegPayload(bytes: Bytes): Bytes | undefined {
  if (bytes[0] !== 0xff || bytes[1] !== 0xd8) return;
  const skip: [number, number][] = [];
  let inScan = false;
  let sawScan = false;
  let offset = 2;
  while (offset < bytes.length) {
    const start = inScan ? bytes.indexOf(0xff, offset) : offset;
    if (start < 0 || bytes[start] !== 0xff) return;
    offset = start + 1;
    while (bytes[offset] === 0xff) offset++;
    const marker = bytes[offset++];
    if (inScan && (marker === 0x00 || (marker >= 0xd0 && marker <= 0xd7))) continue;
    if (marker === 0xd9) {
      if (!sawScan) return;
      // Compact the private buffer only once the complete stream has been parsed.
      let from = 0;
      let to = 0;
      for (const [begin, end] of skip) {
        bytes.copyWithin(to, from, begin);
        to += begin - from;
        from = end;
      }
      bytes.copyWithin(to, from);
      return bytes.subarray(0, to + bytes.length - from);
    }
    if (marker === 0x01) continue;
    if (offset + 2 > bytes.length) return;
    const length = (bytes[offset] << 8) | bytes[offset + 1];
    if (length < 2 || offset + length > bytes.length) return;
    offset += length;
    if ((marker >= 0xe0 && marker <= 0xef) || marker === 0xfe) skip.push([start, offset]);
    inScan = marker === 0xda || (inScan && marker === 0xdc);
    sawScan ||= inScan;
  }
}

/** CR2's raw IFD points at the sensor strip, not the embedded display JPEG. */
function cr2Payload(bytes: Bytes): Bytes | undefined {
  const view = new DataView(bytes.buffer);
  if (bytes.length < 16 || view.getUint32(8) !== 0x43520200) return;
  const le = bytes[0] === 0x49;
  const ifd = view.getUint32(12, le);
  if (ifd < 16 || ifd + 2 > bytes.length) return;
  const end = ifd + 2 + 12 * view.getUint16(ifd, le);
  if (end > bytes.length) return;
  let offset = 0;
  let length = 0;
  for (let pos = ifd + 2; pos < end; pos += 12) {
    const tag = view.getUint16(pos, le);
    if (tag !== 0x0111 && tag !== 0x0117) continue;
    // A multi-strip or ambiguous layout falls back to an exact file hash.
    if (view.getUint16(pos + 2, le) !== 4 || view.getUint32(pos + 4, le) !== 1) return;
    const value = view.getUint32(pos + 8, le);
    if (tag === 0x0111 && !offset) offset = value;
    else if (tag === 0x0117 && !length) length = value;
    else return;
  }
  if (offset >= 16 && length && offset + length <= bytes.length) {
    return bytes.subarray(offset, offset + length);
  }
}

/** Ignore CR3 container metadata only if a unique, bounded media-data box exists. */
function cr3Payload(bytes: Bytes): Bytes | undefined {
  const view = new DataView(bytes.buffer);
  let payload: Bytes | undefined;
  for (let pos = 0; pos < bytes.length;) {
    if (pos + 8 > bytes.length) return;
    let size = view.getUint32(pos);
    const header = size === 1 ? 16 : 8;
    if (pos + header > bytes.length) return;
    if (size === 1) size = Number(view.getBigUint64(pos + 8));
    else if (size === 0) size = bytes.length - pos;
    if (size < header || pos + size > bytes.length) return;
    if (view.getUint32(pos + 4) === 0x6d646174) { // mdat
      if (payload || size === header) return;
      payload = bytes.subarray(pos + header, pos + size);
    }
    pos += size;
  }
  return payload;
}

/** Durable content ID, deliberately separate from the fast, path-dependent resume fingerprint. */
export async function photoIdentity(file: Blob, name: string): Promise<string> {
  if (!file.size) throw new Error(`An empty photo has no identity: ${name}`);
  const bytes = new Uint8Array(await file.arrayBuffer());
  // Do not let a renamed extension change how the same bytes are hashed.
  const kind = detectContainerKind(bytes, "");
  const payload = kind === "jpeg" ? jpegPayload(bytes)
    : kind === "cr2" ? cr2Payload(bytes)
    : kind === "cr3" ? cr3Payload(bytes)
    : undefined;
  // Never guess from a preview, filename, timestamp or partial digest on unusual layouts.
  const digest = await crypto.subtle.digest("SHA-256", payload ?? bytes);
  const hex = Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
  return `photo-v1-${payload ? kind : "file"}-${hex}`;
}
