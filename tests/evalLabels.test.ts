import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { inspectPhotoContainer } from "../src/lib/canonContainer";
import {
  applyRatingToLabel,
  applyVerdictToLabel,
  createEvalLabel,
  EVAL_LABEL_SCHEMA,
  EVAL_TAG_META,
  EVAL_VERDICT_META,
  normalizePrimaryPlayerNumber,
  readEvalLabelFromBlob,
  readEvalLabelFromJpegBytes,
  resolveEvalShortcut,
  summarizeEvalLabels,
  toggleTagOnLabel,
  toOffBalanceLabelsMap,
  updateLabelMetadata,
  writeEvalLabelToFileHandle,
  writeEvalLabelToJpegBytes,
} from "../src/lib/evalLabels";
import { LabellingWorkspace } from "../src/components/LabellingWorkspace";

const FAKE_SOS_SCAN = new Uint8Array([
  0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00,
  0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44,
  0xff, 0xd9,
]);

function toBlob(bytes: Uint8Array): Blob {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new Blob([copy], { type: "image/jpeg" });
}

function concatBytes(...chunks: Uint8Array[]): Uint8Array {
  const total = chunks.reduce((sum, c) => sum + c.byteLength, 0);
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) {
    out.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

function buildMinimalJpegWithoutExif(): Uint8Array {
  // SOI + APP0 (JFIF) + SOF0 + SOS..EOI
  const soi = new Uint8Array([0xff, 0xd8]);
  const app0 = new Uint8Array([
    0xff, 0xe0, 0x00, 0x10,
    0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
  ]);
  const sof0 = new Uint8Array([
    0xff, 0xc0, 0x00, 0x0b, 0x08, 0x01, 0x00, 0x01, 0x80, 0x01, 0x01, 0x11, 0x00,
  ]);
  return concatBytes(soi, app0, sof0, FAKE_SOS_SCAN);
}

function buildExifJpeg(options: {
  littleEndian: boolean;
  includeExifIfd?: boolean;
  initialUserComment?: Uint8Array;
}): Uint8Array {
  const le = options.littleEndian;
  const includeExifIfd = options.includeExifIfd ?? true;
  const modelBytes = new TextEncoder().encode("Canon EOS 7D Mark II\0");
  const dateBytes = new TextEncoder().encode("2026:03:15 14:22:08\0");

  // Layout inside TIFF:
  // 0..7: TIFF header
  // 8..: IFD0 (Orientation, Model, [ExifIFDPointer])
  // then Model string, then optional ExifIFD (DateTimeOriginal, ISO, [UserComment]), then DateTime string & optional UserComment
  const ifd0Count = includeExifIfd ? 3 : 2;
  const ifd0Start = 8;
  const ifd0Size = 2 + ifd0Count * 12 + 4;
  const modelOffset = ifd0Start + ifd0Size;
  let cursor = modelOffset + ((modelBytes.length + 1) & ~1);

  const exifIfdStart = cursor;
  const exifCount = includeExifIfd ? (options.initialUserComment ? 3 : 2) : 0;
  const exifIfdSize = includeExifIfd ? 2 + exifCount * 12 + 4 : 0;
  cursor += exifIfdSize;

  const dateOffset = cursor;
  if (includeExifIfd) {
    cursor += (dateBytes.length + 1) & ~1;
  }

  const userCommentOffset = cursor;
  if (includeExifIfd && options.initialUserComment) {
    cursor += options.initialUserComment.length;
  }

  const tiff = new Uint8Array(cursor);
  const view = new DataView(tiff.buffer);
  tiff[0] = le ? 0x49 : 0x4d;
  tiff[1] = le ? 0x49 : 0x4d;
  view.setUint16(2, 42, le);
  view.setUint32(4, ifd0Start, le);

  // IFD0
  let p = ifd0Start;
  view.setUint16(p, ifd0Count, le);
  p += 2;
  // 0x0110 Model (ASCII)
  view.setUint16(p, 0x0110, le);
  view.setUint16(p + 2, 2, le);
  view.setUint32(p + 4, modelBytes.length, le);
  view.setUint32(p + 8, modelOffset, le);
  p += 12;
  // 0x0112 Orientation = 6 (SHORT)
  view.setUint16(p, 0x0112, le);
  view.setUint16(p + 2, 3, le);
  view.setUint32(p + 4, 1, le);
  view.setUint16(p + 8, 6, le);
  p += 12;
  if (includeExifIfd) {
    // 0x8769 ExifIFDPointer (LONG)
    view.setUint16(p, 0x8769, le);
    view.setUint16(p + 2, 4, le);
    view.setUint32(p + 4, 1, le);
    view.setUint32(p + 8, exifIfdStart, le);
    p += 12;
  }
  view.setUint32(p, 0, le);
  tiff.set(modelBytes, modelOffset);

  if (includeExifIfd) {
    let ep = exifIfdStart;
    view.setUint16(ep, exifCount, le);
    ep += 2;
    // 0x8827 ISO = 3200
    view.setUint16(ep, 0x8827, le);
    view.setUint16(ep + 2, 3, le);
    view.setUint32(ep + 4, 1, le);
    view.setUint16(ep + 8, 3200, le);
    ep += 12;
    // 0x9003 DateTimeOriginal
    view.setUint16(ep, 0x9003, le);
    view.setUint16(ep + 2, 2, le);
    view.setUint32(ep + 4, dateBytes.length, le);
    view.setUint32(ep + 8, dateOffset, le);
    ep += 12;
    if (options.initialUserComment) {
      // 0x9286 UserComment
      view.setUint16(ep, 0x9286, le);
      view.setUint16(ep + 2, 7, le);
      view.setUint32(ep + 4, options.initialUserComment.length, le);
      view.setUint32(ep + 8, userCommentOffset, le);
      ep += 12;
    }
    view.setUint32(ep, 0, le);
    tiff.set(dateBytes, dateOffset);
    if (options.initialUserComment) {
      tiff.set(options.initialUserComment, userCommentOffset);
    }
  }

  const exifPrefix = new Uint8Array([0x45, 0x78, 0x69, 0x66, 0x00, 0x00]);
  const app1Len = 2 + exifPrefix.length + tiff.length;
  const app1 = new Uint8Array(2 + app1Len);
  app1[0] = 0xff;
  app1[1] = 0xe1;
  app1[2] = (app1Len >> 8) & 0xff;
  app1[3] = app1Len & 0xff;
  app1.set(exifPrefix, 4);
  app1.set(tiff, 4 + exifPrefix.length);

  return concatBytes(new Uint8Array([0xff, 0xd8]), app1, FAKE_SOS_SCAN);
}

function extractSosTail(jpeg: Uint8Array): Uint8Array {
  for (let i = 2; i + 1 < jpeg.length; i += 1) {
    if (jpeg[i] === 0xff && jpeg[i + 1] === 0xda) {
      return jpeg.subarray(i);
    }
  }
  return new Uint8Array();
}

function createMockFileHandle(initialBytes: Uint8Array) {
  let backing = initialBytes.slice();
  let lastModified = 1_700_000_000_000;
  const writeCalls: Array<{ keepExistingData: boolean }> = [];

  const handle = {
    kind: "file" as const,
    name: "IMG_0001.JPG",
    async getFile() {
      return new File([backing], "IMG_0001.JPG", {
        type: "image/jpeg",
        lastModified,
      });
    },
    async createWritable(options?: { keepExistingData?: boolean }) {
      const keepExistingData = Boolean(options?.keepExistingData);
      writeCalls.push({ keepExistingData });
      let working = keepExistingData ? backing.slice() : new Uint8Array(0);
      return {
        async write(data: Uint8Array | { type: "write"; position: number; data: Uint8Array }) {
          if (data instanceof Uint8Array) {
            working = data.slice();
          } else {
            const end = data.position + data.data.byteLength;
            if (end > working.byteLength) {
              const grown = new Uint8Array(end);
              grown.set(working, 0);
              working = grown;
            }
            working.set(data.data, data.position);
          }
        },
        async close() {
          backing = working;
          lastModified += 1000;
        },
        async abort() {},
      };
    },
  } as unknown as FileSystemFileHandle;

  return {
    handle,
    getBytes: () => backing,
    writeCalls,
  };
}

describe("EXIF eval label binary read/write", () => {
  it("inserts EXIF UserComment into a JPEG without EXIF, preserves SOS bytes, and patches subsequent edits in place", () => {
    const raw = buildMinimalJpegWithoutExif();
    expect(readEvalLabelFromJpegBytes(raw)).toBeNull();

    const label1 = createEvalLabel("good", {
      rating: 5,
      tags: ["sharp_face", "peak_action"],
      jersey: "17",
      notes: "Crisp breakaway — eyes sharp!",
      updatedAt: "2026-04-01T12:00:00.000Z",
    });

    const first = writeEvalLabelToJpegBytes(raw, label1);
    expect(first.modified).toBe(true);
    expect(first.strategy).toBe("header_splice");
    expect(extractSosTail(first.bytes)).toEqual(FAKE_SOS_SCAN);
    expect(readEvalLabelFromJpegBytes(first.bytes)).toEqual(label1);

    // Second edit should patch in place with zero size growth
    const label2 = createEvalLabel("bad", {
      rating: 2,
      tags: ["blurry", "facing_away"],
      updatedAt: "2026-04-01T12:01:00.000Z",
    });
    const second = writeEvalLabelToJpegBytes(first.bytes, label2);
    expect(second.modified).toBe(true);
    expect(second.strategy).toBe("in_place_exif_patch");
    expect(second.bytes.byteLength).toBe(first.bytes.byteLength);
    expect(extractSosTail(second.bytes)).toEqual(FAKE_SOS_SCAN);
    expect(readEvalLabelFromJpegBytes(second.bytes)).toEqual(label2);

    // Clearing the label patches in place and returns null on read
    const cleared = writeEvalLabelToJpegBytes(second.bytes, null);
    expect(cleared.modified).toBe(true);
    expect(cleared.strategy).toBe("in_place_exif_patch");
    expect(cleared.bytes.byteLength).toBe(second.bytes.byteLength);
    expect(readEvalLabelFromJpegBytes(cleared.bytes)).toBeNull();
  });

  it("preserves all existing camera EXIF metadata on little-endian and big-endian JPEGs", async () => {
    for (const littleEndian of [true, false]) {
      const jpeg = buildExifJpeg({ littleEndian, includeExifIfd: true });
      const beforeContainer = await inspectPhotoContainer(
        toBlob(jpeg),
        "IMG_1001.JPG",
      );
      expect(beforeContainer.exif.cameraModel).toBe("Canon EOS 7D Mark II");
      expect(beforeContainer.exif.orientation).toBe(6);
      expect(beforeContainer.exif.iso).toBe(3200);
      expect(beforeContainer.exif.captureTimeMs).not.toBeNull();

      const label = createEvalLabel("good", {
        rating: 4,
        tags: ["goalie_save", "panoramic"],
        jersey: "G31",
        updatedAt: "2026-04-01T12:05:00.000Z",
      });
      const written = writeEvalLabelToJpegBytes(jpeg, label);
      expect(written.modified).toBe(true);
      expect(extractSosTail(written.bytes)).toEqual(FAKE_SOS_SCAN);
      expect(readEvalLabelFromJpegBytes(written.bytes)).toEqual(label);

      const afterContainer = await inspectPhotoContainer(
        toBlob(written.bytes),
        "IMG_1001.JPG",
      );
      expect(afterContainer.exif.cameraModel).toBe("Canon EOS 7D Mark II");
      expect(afterContainer.exif.orientation).toBe(6);
      expect(afterContainer.exif.iso).toBe(3200);
      expect(afterContainer.exif.captureTimeMs).toBe(beforeContainer.exif.captureTimeMs);
    }
  });

  it("handles IFD0-only EXIF segments (no existing ExifIFD) and Canon-style blank UserComment slots", async () => {
    // IFD0-only EXIF
    const ifd0Only = buildExifJpeg({ littleEndian: true, includeExifIfd: false });
    const label = createEvalLabel("maybe", {
      tags: ["off_balance"],
      updatedAt: "2026-04-01T12:10:00.000Z",
    });
    const res1 = writeEvalLabelToJpegBytes(ifd0Only, label);
    expect(res1.modified).toBe(true);
    expect(readEvalLabelFromJpegBytes(res1.bytes)).toEqual(label);
    const meta1 = await inspectPhotoContainer(toBlob(res1.bytes), "IMG_2001.JPG");
    expect(meta1.exif.cameraModel).toBe("Canon EOS 7D Mark II");
    expect(meta1.exif.orientation).toBe(6);

    // Blank 264-byte Canon UserComment should be overwritten in place
    const blankCanonComment = new Uint8Array(264);
    const canonJpeg = buildExifJpeg({
      littleEndian: true,
      includeExifIfd: true,
      initialUserComment: blankCanonComment,
    });
    const res2 = writeEvalLabelToJpegBytes(canonJpeg, label);
    expect(res2.modified).toBe(true);
    expect(res2.strategy).toBe("in_place_exif_patch");
    expect(res2.bytes.byteLength).toBe(canonJpeg.byteLength);
    expect(await readEvalLabelFromBlob(toBlob(res2.bytes))).toEqual(label);
  });

  it("writes via FileSystemFileHandle using keepExistingData for in-place updates", async () => {
    const mock = createMockFileHandle(buildExifJpeg({ littleEndian: true }));
    const label1 = createEvalLabel("good", {
      rating: 5,
      tags: ["sharp_face"],
      updatedAt: "2026-04-01T12:20:00.000Z",
    });

    const r1 = await writeEvalLabelToFileHandle(mock.handle, label1);
    expect(r1.modified).toBe(true);
    expect(r1.strategy).toBe("header_splice");
    expect(mock.writeCalls[0]?.keepExistingData).toBe(false);
    expect(readEvalLabelFromJpegBytes(mock.getBytes())).toEqual(label1);

    const label2 = createEvalLabel("bad", {
      rating: 1,
      tags: ["blurry"],
      updatedAt: "2026-04-01T12:21:00.000Z",
    });
    const r2 = await writeEvalLabelToFileHandle(mock.handle, label2);
    expect(r2.modified).toBe(true);
    expect(r2.strategy).toBe("in_place_exif_patch");
    expect(mock.writeCalls[1]?.keepExistingData).toBe(true);
    expect(readEvalLabelFromJpegBytes(mock.getBytes())).toEqual(label2);
  });

  it("preserves the original filesystem time through labelling and reimport", async () => {
    const mock = createMockFileHandle(buildMinimalJpegWithoutExif());
    const first = createEvalLabel("good", { rating: 5, updatedAt: "2026-04-01T12:20:00.000Z" });
    await writeEvalLabelToFileHandle(mock.handle, first);
    const afterFirst = await mock.handle.getFile();
    const inspection = await inspectPhotoContainer(afterFirst, afterFirst.name);
    expect(inspection.exif.captureTime).toMatchObject({
      timestampMs: 1_700_000_000_000,
      source: "preserved_original",
      preservedSource: "filesystem",
    });
    expect(afterFirst.lastModified).toBe(1_700_000_001_000);
    const second = createEvalLabel("bad", { rating: 1, updatedAt: "2026-04-01T12:21:00.000Z" });
    await writeEvalLabelToFileHandle(mock.handle, second);
    const reopened = await mock.handle.getFile();
    expect((await inspectPhotoContainer(reopened, reopened.name)).exif.captureTime)
      .toEqual(inspection.exif.captureTime);
    expect(extractSosTail(new Uint8Array(await reopened.arrayBuffer()))).toEqual(FAKE_SOS_SCAN);
  });
});

describe("Labelling shortcuts, label helpers, and summaries", () => {
  it("has conflict-free keyboard shortcuts across all verdicts, tags, and controls", () => {
    const seen = new Set<string>();
    for (const meta of Object.values(EVAL_VERDICT_META)) {
      const k = meta.shortcut.toLowerCase();
      expect(seen.has(k)).toBe(false);
      seen.add(k);
    }
    for (const tag of EVAL_TAG_META) {
      const k = tag.shortcut.toLowerCase();
      expect(seen.has(k)).toBe(false);
      seen.add(k);
      expect(resolveEvalShortcut(tag.shortcut)).toEqual({ type: "tag", tag: tag.id });
    }
    expect(resolveEvalShortcut("g")).toEqual({ type: "verdict", verdict: "good" });
    expect(resolveEvalShortcut("B")).toEqual({ type: "verdict", verdict: "bad" });
    expect(resolveEvalShortcut("m")).toEqual({ type: "verdict", verdict: "maybe" });
    expect(resolveEvalShortcut("x")).toEqual({ type: "clear" });
    expect(resolveEvalShortcut("0")).toEqual({ type: "clear" });
    expect(resolveEvalShortcut("5")).toEqual({ type: "rating", rating: 5 });
    expect(resolveEvalShortcut("ArrowRight")).toEqual({ type: "navigate", delta: 1 });
    expect(resolveEvalShortcut("n")).toEqual({ type: "jump", target: "next_unlabeled" });
    expect(resolveEvalShortcut("z")).toEqual({ type: "toggle_zoom" });
    expect(resolveEvalShortcut("k")).toEqual({ type: "toggle_pose_overlay" });
    expect(resolveEvalShortcut("a")).toEqual({ type: "toggle_auto_advance" });
    expect(resolveEvalShortcut("#")).toEqual({ type: "focus", field: "jersey" });
    expect(resolveEvalShortcut("/")).toEqual({ type: "focus", field: "notes" });
  });

  it("normalizes single primary player numbers and rejects multi-player or non-numeric entries", () => {
    expect(normalizePrimaryPlayerNumber("")).toBe("");
    expect(normalizePrimaryPlayerNumber("  ")).toBe("");
    expect(normalizePrimaryPlayerNumber("00")).toBe("00");
    expect(normalizePrimaryPlayerNumber("#00")).toBe("00");
    expect(normalizePrimaryPlayerNumber("0")).toBe("0");
    expect(normalizePrimaryPlayerNumber("#07")).toBe("7");
    expect(normalizePrimaryPlayerNumber(" 17 ")).toBe("17");
    expect(normalizePrimaryPlayerNumber("99")).toBe("99");

    expect(normalizePrimaryPlayerNumber("17, 23")).toBeNull();
    expect(normalizePrimaryPlayerNumber("17 23")).toBeNull();
    expect(normalizePrimaryPlayerNumber("G31")).toBeNull();
    expect(normalizePrimaryPlayerNumber("100")).toBeNull();
    expect(normalizePrimaryPlayerNumber("abc")).toBeNull();
  });

  it("persists primaryBox alongside primary player number across label updates and EXIF round-trips", () => {
    const base = updateLabelMetadata(null, {
      jersey: "17",
      primaryBox: [0.2156, 0.1422, 0.6189, 0.8911],
    });
    expect(base?.jersey).toBe("17");
    expect(base?.primaryBox).toEqual([0.2156, 0.1422, 0.6189, 0.8911]);

    const rated = applyRatingToLabel(
      applyVerdictToLabel(base, "good", "2026-04-01T00:00:00.000Z"),
      5,
      "2026-04-01T00:00:01.000Z",
    );
    expect(rated.primaryBox).toEqual([0.2156, 0.1422, 0.6189, 0.8911]);

    const jpeg = buildExifJpeg({ littleEndian: true, includeExifIfd: true });
    const written = writeEvalLabelToJpegBytes(jpeg, rated);
    expect(readEvalLabelFromJpegBytes(written.bytes)).toEqual(rated);
  });

  it("updates labels cleanly and aggregates summaries and off-balance maps", () => {
    const l1 = applyVerdictToLabel(null, "good", "2026-04-01T00:00:00.000Z");
    const l2 = applyRatingToLabel(l1, 5, "2026-04-01T00:00:01.000Z");
    const l3 = toggleTagOnLabel(l2, "off_balance", "2026-04-01T00:00:02.000Z");
    expect(l3.schema).toBe(EVAL_LABEL_SCHEMA);
    expect(l3.verdict).toBe("good");
    expect(l3.rating).toBe(5);
    expect(l3.tags).toEqual(["off_balance"]);

    const l4 = updateLabelMetadata(l3, { jersey: "14", notes: "Clean edge catch" });
    expect(l4?.jersey).toBe("14");
    expect(l4?.notes).toBe("Clean edge catch");

    const badUnsafe = toggleTagOnLabel(null, "unsafe");
    expect(badUnsafe.verdict).toBe("bad");

    const entries = [
      { relativePath: "game1/IMG_001.JPG", label: l4 },
      { relativePath: "game1/IMG_002.JPG", label: badUnsafe },
      { relativePath: "game1/IMG_003.JPG", label: createEvalLabel("good", { rating: 4, tags: ["sharp_face"] }) },
      { relativePath: "game1/IMG_004.JPG", label: null },
    ];

    const summary = summarizeEvalLabels(entries);
    expect(summary.total).toBe(4);
    expect(summary.labeled).toBe(3);
    expect(summary.unlabeled).toBe(1);
    expect(summary.verdicts).toEqual({ good: 2, bad: 1, maybe: 0 });
    expect(summary.tags.off_balance).toBe(1);
    expect(summary.tags.unsafe).toBe(1);

    expect(toOffBalanceLabelsMap(entries)).toEqual({
      "game1/IMG_001.JPG": "off_balance",
      "game1/IMG_002.JPG": "unsafe",
      "game1/IMG_003.JPG": "controlled",
    });
  });

  it("renders LabellingWorkspace without SSR errors", () => {
    const fakeDir = {
      kind: "directory",
      name: "eval-suite",
      entries: async function* () {},
    } as unknown as FileSystemDirectoryHandle;
    const html = renderToStaticMarkup(
      createElement(LabellingWorkspace, {
        dirHandle: fakeDir,
        onChangeFolder: () => {},
        onExit: () => {},
      }),
    );
    expect(html).toContain("Eval Labelling Mode");
    expect(html).toContain("eval-suite");
  });
});
