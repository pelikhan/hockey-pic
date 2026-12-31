import { describe, expect, it } from "vitest";
import { injectXmpIntoJpeg } from "../src/lib/exporter";
import { photoIdentity } from "../src/learning/identity";

const sos = [0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0];
const scan = new Uint8Array(16_384).fill(42);
const jpeg = new Uint8Array([
  0xff, 0xd8, 0xff, 0xdb, 0, 3, 1, ...sos, ...scan, 0xff, 0xd9,
]);

function cr2(metadata: number, sensor: number) {
  const header = new Uint8Array(48);
  header.set([0x49, 0x49, 42, 0, 0, 0, 0, 0, 67, 82, 2, 0, 16, 0, 0, 0]);
  const view = new DataView(header.buffer);
  view.setUint16(16, 2, true);
  for (const [pos, tag, value] of [[18, 0x111, 48 + jpeg.length], [30, 0x117, 4]]) {
    view.setUint16(pos, tag, true);
    view.setUint16(pos + 2, 4, true);
    view.setUint32(pos + 4, 1, true);
    view.setUint32(pos + 8, value, true);
  }
  header[46] = metadata;
  return new Blob([header, jpeg, new Uint8Array([0, sensor, 2, 3])]);
}

function cr3(metadata: number, sensor: number) {
  const box = (type: string, body: Uint8Array<ArrayBuffer>) => {
    const size = new Uint8Array(4);
    new DataView(size.buffer).setUint32(0, body.length + 8);
    return new Blob([size, type, body]);
  };
  return new Blob([
    box("ftyp", new TextEncoder().encode("crx ")),
    box("moov", new Uint8Array([metadata])),
    box("uuid", jpeg),
    box("mdat", new Uint8Array([0, sensor, 2, 3])),
  ]);
}

describe("durable photo identity", () => {
  it("survives a rename, move, timestamp change and Studio's actual XMP writes", async () => {
    const id = await photoIdentity(new File([jpeg], "IMG_0001.JPG", { lastModified: 5 }), "100EOS/IMG_0001.JPG");
    const rated = injectXmpIntoJpeg(jpeg, "<xmp:Rating>4</xmp:Rating>");
    expect(rated.length).toBeGreaterThan(jpeg.length);
    const moved = new File([new Uint8Array(rated)], "keeper.jpeg", { lastModified: 15 });
    expect(await photoIdentity(moved, moved.name)).toEqual(id);
  });

  it("distinguishes rollover frames with identical head, tail, size and time, and changed coding tables", async () => {
    const id = await photoIdentity(new Blob([jpeg]), "100EOS/IMG_0001.JPG");
    for (const index of [6, 8192]) {
      const changed = jpeg.slice();
      changed[index]++;
      expect(await photoIdentity(new Blob([changed]), "101EOS/IMG_0001.JPG")).not.toEqual(id);
    }
  });

  it("skips metadata between JPEG scans but keeps escaped data, restart markers and later scans", async () => {
    const image = (metadata: number[], value: number) => new Blob([new Uint8Array([
      0xff, 0xd8, ...sos, 1, 0xff, 0, 0xe1, 0xff, 0xd0, 3,
      ...metadata, ...sos, value, 0xff, 0xd9,
    ])]);
    const id = await photoIdentity(image([], 5), "a.jpg");
    expect(await photoIdentity(image([0xff, 0xfe, 0, 4, 0xff, 0xd9], 5), "b.jpg")).toEqual(id);
    expect(await photoIdentity(image([], 6), "a.jpg")).not.toEqual(id);
  });

  it.each([["CR2", cr2], ["CR3", cr3]] as const)(
    "uses %s sensor content, not a shared preview or mutable outer metadata",
    async (extension, raw) => {
      const id = await photoIdentity(raw(1, 2), `original.${extension}`);
      expect(await photoIdentity(raw(3, 2), "moved")).toEqual(id);
      expect(await photoIdentity(raw(1, 3), `original.${extension}`)).not.toEqual(id);
      expect(await photoIdentity(new Blob([jpeg]), "preview.jpg")).not.toEqual(id);
    },
  );

  it("falls back to exact bytes for ambiguous RAW boxes and rejects empty inputs", async () => {
    const ambiguous = (value: number) => new Blob([cr3(1, 2), new Uint8Array([0, 0, 0, 9]), "mdat", new Uint8Array([value])]);
    expect(await photoIdentity(ambiguous(3), "a.cr3")).not.toEqual(await photoIdentity(ambiguous(4), "a.cr3"));
    await expect(photoIdentity(new Blob(), "a.cr3")).rejects.toThrow(/empty/);
  });
});
