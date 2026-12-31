import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import {
  generateXmpPacket,
  injectXmpIntoJpeg,
  updateJpegMetadataInPlace,
} from "../src/lib/exporter";
import type { PhotoRecord } from "../src/types";

const REAL_CANON_JPEG = "/Volumes/EOS_DIGITAL/DCIM/100EOS7D/0Q2A8500.JPG";

function findSosOffset(bytes: Uint8Array): number {
  let off = 2;
  while (off + 4 < bytes.length && bytes[off] === 0xff) {
    const marker = bytes[off + 1];
    if (marker === 0xda) return off;
    const len = (bytes[off + 2] << 8) | bytes[off + 3];
    off += 2 + len;
  }
  return -1;
}

describe("Real Canon EOS 7D Mark II lossless XMP round-trip (read-only)", () => {
  it("replaces Canon built-in XMP cleanly while keeping Exif and SOS scan bytes identical", () => {
    if (process.env.HOCKEY_PIC_FAST_TESTS === "1" || !existsSync(REAL_CANON_JPEG)) {
      return;
    }
    const orig = new Uint8Array(readFileSync(REAL_CANON_JPEG));
    const origSos = findSosOffset(orig);
    expect(origSos).toBeGreaterThan(20_000);

    const sampleRecord: PhotoRecord = {
      id: "DCIM/100EOS7D/0Q2A8500",
      sessionId: "eos-game-1",
      stemKey: "DCIM/100EOS7D/0Q2A8500",
      fileName: "0Q2A8500.JPG",
      rawFileName: null,
      relativePath: "DCIM/100EOS7D/0Q2A8500.JPG",
      fingerprint: "real-canon-fp",
      fileSize: orig.length,
      lastModified: 1794723525000,
      stageStatus: "layer3_scored",
      burstId: "burst-1",
      burstIndex: 0,
      burstSize: 1,
      isBurstLeader: true,
      exif: {
        captureTimeMs: 1794723525000,
        exposureTimeSec: 0.001,
        shutterLabel: "1/1000",
        fNumber: 2.8,
        iso: 3200,
        focalLengthMm: 200,
        orientation: 1,
        cameraModel: "Canon EOS 7D Mark II",
        width: 5472,
        height: 3648,
      },
      layer1: null,
      layer2: null,
      layer3: null,
      matchedPlayers: [
        {
          team: "Sno-King Jr. Thunderbirds 14UAA",
          jerseyNumber: "14",
          playerName: "Maya Chen",
          confidence: 0.94,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
      manualJerseyNumber: null,
      manualPlayerName: null,
      operatorDecision: "pick",
      starRating: 5,
      sharpnessSubScore: 91,
      faceEyeSubScore: 93,
      movementSubScore: 88,
      framingSubScore: 92,
      editorialSubScore: 90,
      finalScore: 91.5,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      selectionReason: "player_quota_1",
    };

    const packet = generateXmpPacket(sampleRecord);
    const tagged = injectXmpIntoJpeg(orig, packet);
    const taggedSos = findSosOffset(tagged);
    expect(taggedSos).toBe(origSos);
    expect(tagged.length).toBe(orig.length);

    // Compressed entropy-coded JPEG scan payload MUST be 100% byte-for-byte identical (zero generation loss)
    expect(tagged.length - taggedSos).toBe(orig.length - origSos);
    expect(
      Buffer.compare(
        Buffer.from(orig.subarray(origSos)),
        Buffer.from(tagged.subarray(taggedSos)),
      ),
    ).toBe(0);

    // Exactly one Exif APP1 and one replaced Adobe XMP APP1
    let off = 2;
    let exifCount = 0;
    let xmpCount = 0;
    while (off + 4 < tagged.length && tagged[off] === 0xff) {
      const m = tagged[off + 1];
      if (m === 0xda) break;
      const len = (tagged[off + 2] << 8) | tagged[off + 3];
      if (m === 0xe1) {
        const hdr = Buffer.from(tagged.subarray(off + 4, off + 34)).toString("ascii");
        if (hdr.startsWith("Exif\0\0")) exifCount += 1;
        if (hdr.startsWith("http://ns.adobe.com/xap/1.0/\0")) xmpCount += 1;
      }
      off += 2 + len;
    }
    expect(exifCount).toBe(1);
    expect(xmpCount).toBe(1);
  });

  it("updates real Canon EOS 7D Mark II XMP in place via positioned writable stream without full-file read or rewrite", async () => {
    if (process.env.HOCKEY_PIC_FAST_TESTS === "1" || !existsSync(REAL_CANON_JPEG)) {
      return;
    }
    const orig = new Uint8Array(readFileSync(REAL_CANON_JPEG));
    let inMemoryDisk = orig.slice();
    let fullBufferReads = 0;
    const positionedWrites: Array<{ position: number; length: number }> = [];

    const mockHandle = {
      kind: "file" as const,
      name: "0Q2A8500.JPG",
      getFile: async () => {
        const f = new File([inMemoryDisk.slice()], "0Q2A8500.JPG");
        const origAb = f.arrayBuffer.bind(f);
        f.arrayBuffer = async () => {
          fullBufferReads += 1;
          return origAb();
        };
        return f;
      },
      createWritable: async (opts?: FileSystemCreateWritableOptions) => {
        expect(opts).toEqual({ keepExistingData: true });
        return {
          write: async (chunk: unknown) => {
            const cmd = chunk as {
              type: "write";
              position: number;
              data: Uint8Array;
            };
            expect(cmd.type).toBe("write");
            inMemoryDisk.set(cmd.data, cmd.position);
            positionedWrites.push({
              position: cmd.position,
              length: cmd.data.byteLength,
            });
          },
          seek: async () => {},
          truncate: async (size: number) => {
            inMemoryDisk = inMemoryDisk.slice(0, size);
          },
          close: async () => {},
          abort: async () => {},
        } as unknown as FileSystemWritableFileStream;
      },
    } as unknown as FileSystemFileHandle;

    const record: PhotoRecord = {
      id: "DCIM/100EOS7D/0Q2A8500",
      sessionId: "eos-game-1",
      stemKey: "DCIM/100EOS7D/0Q2A8500",
      fileName: "0Q2A8500.JPG",
      rawFileName: null,
      relativePath: "DCIM/100EOS7D/0Q2A8500.JPG",
      fingerprint: "real-canon-fp",
      fileSize: orig.length,
      lastModified: 1794723525000,
      stageStatus: "layer3_scored",
      burstId: "burst-1",
      burstIndex: 0,
      burstSize: 1,
      isBurstLeader: true,
      exif: {
        captureTimeMs: 1794723525000,
        exposureTimeSec: 0.001,
        shutterLabel: "1/1000",
        fNumber: 2.8,
        iso: 3200,
        focalLengthMm: 200,
        orientation: 1,
        cameraModel: "Canon EOS 7D Mark II",
        width: 5472,
        height: 3648,
      },
      layer1: null,
      layer2: null,
      layer3: null,
      matchedPlayers: [
        {
          team: "Sno-King Jr. Thunderbirds 14UAA",
          jerseyNumber: "14",
          playerName: "Maya Chen",
          confidence: 0.94,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
      manualJerseyNumber: null,
      manualPlayerName: null,
      operatorDecision: "pick",
      starRating: 5,
      sharpnessSubScore: 91,
      faceEyeSubScore: 93,
      movementSubScore: 88,
      framingSubScore: 92,
      editorialSubScore: 90,
      finalScore: 91.5,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      selectionReason: "player_quota_1",
    };

    const res = await updateJpegMetadataInPlace(
      mockHandle,
      generateXmpPacket(record, true),
    );
    expect(res.strategy).toBe("in_place_xmp_patch");
    expect(res.modified).toBe(true);
    expect(fullBufferReads).toBe(0);
    expect(res.bytesRead).toBeLessThanOrEqual(65_536);
    expect(positionedWrites).toHaveLength(1);
    expect(positionedWrites[0].length).toBeLessThan(4_096);
    expect(inMemoryDisk.byteLength).toBe(orig.byteLength);

    const sos = findSosOffset(inMemoryDisk);
    expect(sos).toBe(findSosOffset(orig));
    expect(
      Buffer.compare(
        Buffer.from(orig.subarray(sos)),
        Buffer.from(inMemoryDisk.subarray(sos)),
      ),
    ).toBe(0);
  });
});
