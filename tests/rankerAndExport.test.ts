import { isOwnDatabase } from "../src/lib/clearBrowserData";
import { DEFAULT_14UAA_ROSTER_CSV } from "./fixtures/syntheticRoster";
import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type BoundingBoxNormalized,
  type DiscoveredAsset,
  type ExifMetadata,
  type FramingType,
  type HockeyAction,
  type Keypoint2D,
  type PhotoRecord,
} from "../src/types";
import { assessPrimaryOcclusion } from "../src/lib/primaryOcclusion";
import {
  propagateCrossFrameHockeyIdentities,
  selectBurstIdentityAnchorCandidates,
} from "../src/pipeline/identityPropagation";
import {
  normalizeJerseyNumber,
  normalizeTeamName,
  parseRosterCsv,
  resolvePhotoPlayers,
  serializeRosterCsv,
  teamsFuzzyMatch,
} from "../src/lib/roster";
import { photosToSave, saveMetadataToOriginals } from "../src/lib/metadataSave";
import { resolveBlurSubject } from "../src/lib/backgroundBlur";
import {
  enhanceFramePixels,
  formatWhiteBalanceSummary,
  injectOrientedExifApp1,
  measureRinkWhiteBalance,
  rebalancePixels,
  shadowGuardEyeBox,
} from "../src/lib/enhancePicks";
import { normalizedRectToPixelRect } from "../src/lib/smartCrop";
import { inspectPhotoContainer } from "../src/lib/canonContainer";
import { reconstructBursts } from "../src/lib/burstReconstruction";
import { ComputeWorkerClient } from "../src/lib/computeWorkerClient";
import { computePeakMomentScore, computePhotoScores, scoreAndRankAllPhotos, scoreAndRankGames } from "../src/lib/portfolioRanker";
import { detectGameSessions } from "../src/pipeline/gameSessions";
import { selectLayer3VlmCandidates } from "../src/pipeline/recoveryPlanner";
import {
  extractLargestEmbeddedJpeg,
  formatFinderFileName,
  generateResultsCsv,
  generateXmpPacket,
  injectXmpIntoJpeg,
  exportPhotosToFinder,
  padXmpPacketToByteLength,
  stripFinderPrefix,
  updateJpegMetadataInPlace,
} from "../src/lib/exporter";
import {
  STUDIO_DB_NAME,
  clearSession,
  loadAnalysisPreview,
  loadDirectoryHandle,
  loadLatestSessionMeta,
  loadPhotoThumbnail,
  loadSessionPhotos,
  loadUserSettings,
  resolveRepoSlug,
  resolveRepoStoragePrefix,
  resolveStudioDbName,
  scopedStorageKey,
  loadPreference,
  migrateLegacyLocalStorage,
  restoreScoringWeights,
  saveAnalysisPreview,
  saveDirectoryHandle,
  saveFileIdentity,
  savePhotosBatch,
  savePhotoThumbnail,
  saveSessionMeta,
  saveUserSettings,
} from "../src/lib/storage";

/* ---------------- Test Helpers & Mock File System Access API ---------------- */

const DEFAULT_EXIF: ExifMetadata = {
  captureTimeMs: 1_735_600_000_000,
  exposureTimeSec: 1 / 1250,
  shutterLabel: "1/1250",
  fNumber: 2.8,
  iso: 3200,
  focalLengthMm: 135,
  orientation: 1,
  cameraModel: "Canon EOS R6m2",
  width: 6000,
  height: 4000,
};

function makePhotoRecord(overrides: Partial<PhotoRecord> & { id: string }): PhotoRecord {
  const numSuffix = overrides.id.replace(/\D+/g, "") || "0001";
  const fileName = overrides.fileName ?? `IMG_${numSuffix.padStart(4, "0")}.JPG`;
  return {
    id: overrides.id,
    sessionId: overrides.sessionId ?? "session-1",
    stemKey: overrides.stemKey ?? fileName.replace(/\.[^.]+$/, ""),
    fileName,
    rawFileName: overrides.rawFileName ?? null,
    relativePath: overrides.relativePath ?? fileName,
    fingerprint: overrides.fingerprint ?? `fp-${overrides.id}`,
    fileSize: overrides.fileSize ?? 4_200_000,
    lastModified: overrides.lastModified ?? 1_735_600_000_000,
    stageStatus: overrides.stageStatus ?? "layer3_scored",
    burstId: overrides.burstId ?? `burst-${overrides.id}`,
    burstIndex: overrides.burstIndex ?? 0,
    burstSize: overrides.burstSize ?? 1,
    isBurstLeader: overrides.isBurstLeader ?? true,
    exif: overrides.exif ?? { ...DEFAULT_EXIF },
    layer1:
      overrides.layer1 !== undefined
        ? overrides.layer1
        : {
            width: 6000,
            height: 4000,
            opticalMotionScore: 72,
            exposureScore: 84,
            technicalQuality: 80,
            dHashHex: "8f7e6d5c4b3a2910",
            dominantSwatchHex: "#1b2d59",
          },
    layer2:
      overrides.layer2 !== undefined
        ? overrides.layer2
        : {
            playerCount: 2,
            primarySubjectBox: { x1: 0.25, y1: 0.12, x2: 0.72, y2: 0.92 },
            jerseyCropBox: { x1: 0.3, y1: 0.28, x2: 0.68, y2: 0.64 },
            eyeFocusBox: { x1: 0.4, y1: 0.15, x2: 0.58, y2: 0.26 },
            primaryKeypoints: null,
            faceEyeScore: 82,
            eyesVisible: true,
            faceOrientation: "frontal",
            poseMovementScore: 79,
            framingType: "whole_body",
            framingScore: 85,
          },
    layer3:
      overrides.layer3 !== undefined
        ? overrides.layer3
        : {
            siglipActionScore: 80,
            siglipPortraitScore: 76,
            siglipFramingScore: 84,
            vlmAnalyzed: true,
            detectedPlayers: [],
            actions: ["skating"],
            caption: "North Stars skater carrying the puck through the neutral zone.",
            vlmCoolnessScore: 81,
            vlmFaceEyesVisible: true,
            needsJerseyReview: false,
            modelUsed: "Qwen2-VL-2B-Instruct",
          },
    matchedPlayers: overrides.matchedPlayers ?? [],
    teamJersey: overrides.teamJersey,
    manualJerseyNumber: overrides.manualJerseyNumber ?? null,
    manualPlayerName: overrides.manualPlayerName ?? null,
    operatorDecision: overrides.operatorDecision ?? "auto",
    operatorBlurry: overrides.operatorBlurry,
    operatorWrongTeam: overrides.operatorWrongTeam,
    disableAutoCrop: overrides.disableAutoCrop,
    autoCrop: overrides.autoCrop,
    starRating: overrides.starRating ?? 0,
    sharpnessSubScore: overrides.sharpnessSubScore ?? 0,
    faceEyeSubScore: overrides.faceEyeSubScore ?? 0,
    movementSubScore: overrides.movementSubScore ?? 0,
    framingSubScore: overrides.framingSubScore ?? 0,
    editorialSubScore: overrides.editorialSubScore ?? 0,
    finalScore: overrides.finalScore ?? 0,
    globalRank: overrides.globalRank ?? 0,
    selectedForGame: overrides.selectedForGame ?? false,
    selectionRank: overrides.selectionRank ?? null,
    selectionReason: overrides.selectionReason ?? "not_selected",
  };
}

function buildMarkerSegment(marker: number, payload: Uint8Array): Uint8Array {
  const len = 2 + payload.byteLength;
  const seg = new Uint8Array(2 + len);
  seg[0] = 0xff;
  seg[1] = marker;
  seg[2] = (len >> 8) & 0xff;
  seg[3] = len & 0xff;
  seg.set(payload, 4);
  return seg;
}

function buildSyntheticCanonJpeg(options?: {
  exifTag?: string;
  exifTiff?: Uint8Array;
  scanPayloadSize?: number;
  existingXmpXml?: string;
}): {
  jpegBytes: Uint8Array;
  exifSegment: Uint8Array;
  scanAndEoiBytes: Uint8Array;
} {
  const encoder = new TextEncoder();
  const exifText = options?.exifTag ?? "Canon EOS R6m2 | 1/1250s f/2.8 ISO3200";
  const exifBody = options?.exifTiff
    ? new Uint8Array([...encoder.encode("Exif\0\0"), ...options.exifTiff])
    : encoder.encode(`Exif\0\0II*\0${exifText}`);
  const exifSegment = buildMarkerSegment(0xe1, exifBody);
  const existingXmpSegment = options?.existingXmpXml
    ? buildMarkerSegment(
        0xe1,
        encoder.encode(`http://ns.adobe.com/xap/1.0/\0${options.existingXmpXml}`),
      )
    : new Uint8Array(0);

  const dqtSegment = buildMarkerSegment(
    0xdb,
    new Uint8Array([0x00, 16, 11, 12, 14, 12, 10, 16, 14, 13, 14, 18, 17, 16]),
  );
  const sof0Segment = buildMarkerSegment(
    0xc0,
    new Uint8Array([8, 0x0f, 0xa0, 0x17, 0x70, 3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]),
  );
  const dhtSegment = buildMarkerSegment(
    0xc4,
    new Uint8Array([0x00, 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
  );
  const sosHeader = buildMarkerSegment(
    0xda,
    new Uint8Array([3, 1, 0x00, 2, 0x11, 3, 0x11, 0x00, 0x3f, 0x00]),
  );

  const scanSize = options?.scanPayloadSize ?? 128;
  const entropyBytes = new Uint8Array(scanSize);
  for (let i = 0; i < scanSize; i += 1) {
    // Include stuffed 0xFF 0x00 and RST0 0xFF 0xD0 sequences to test realistic JPEG scan handling
    if (i === 20) {
      entropyBytes[i] = 0xff;
      if (i + 1 < scanSize) {
        entropyBytes[i + 1] = 0x00;
        i += 1;
      }
    } else if (i === 60) {
      entropyBytes[i] = 0xff;
      if (i + 1 < scanSize) {
        entropyBytes[i + 1] = 0xd0;
        i += 1;
      }
    } else {
      entropyBytes[i] = (i * 37 + 13) % 254;
    }
  }

  const scanAndEoiBytes = new Uint8Array(
    sosHeader.byteLength + entropyBytes.byteLength + 2,
  );
  scanAndEoiBytes.set(sosHeader, 0);
  scanAndEoiBytes.set(entropyBytes, sosHeader.byteLength);
  scanAndEoiBytes[scanAndEoiBytes.byteLength - 2] = 0xff;
  scanAndEoiBytes[scanAndEoiBytes.byteLength - 1] = 0xd9;

  const totalLen =
    2 +
    exifSegment.byteLength +
    existingXmpSegment.byteLength +
    dqtSegment.byteLength +
    sof0Segment.byteLength +
    dhtSegment.byteLength +
    scanAndEoiBytes.byteLength;

  const jpegBytes = new Uint8Array(totalLen);
  jpegBytes[0] = 0xff;
  jpegBytes[1] = 0xd8;
  let offset = 2;
  for (const part of [
    exifSegment,
    existingXmpSegment,
    dqtSegment,
    sof0Segment,
    dhtSegment,
    scanAndEoiBytes,
  ]) {
    jpegBytes.set(part, offset);
    offset += part.byteLength;
  }

  return { jpegBytes, exifSegment, scanAndEoiBytes };
}

class MockFileHandle {
  readonly kind = "file" as const;
  private bytes: Uint8Array;
  lastModified = 1_735_600_000_000;
  incrementMtimeOnWrite = false;
  readonly createWritableOptionsLog: Array<
    FileSystemCreateWritableOptions | undefined
  > = [];
  readonly writeCalls: Array<{
    position: number;
    byteLength: number;
    isPositioned: boolean;
  }> = [];
  fullFileArrayBufferReads = 0;
  move?: (newEntryName: string) => Promise<void>;

  constructor(
    public name: string,
    initialBytes: Uint8Array = new Uint8Array(0),
  ) {
    this.bytes = initialBytes.slice();
  }

  attachNativeMove(parentDir: MockDirectoryHandle): this {
    this.move = async (newEntryName: string) => {
      const oldName = this.name;
      if (oldName === newEntryName) {
        return;
      }
      parentDir.files.delete(oldName);
      this.name = newEntryName;
      parentDir.files.set(newEntryName, this);
      parentDir.moveLog.push({ from: oldName, to: newEntryName });
    };
    return this;
  }

  getRawBytes(): Uint8Array {
    return this.bytes.slice();
  }

  getText(): string {
    return new TextDecoder().decode(this.bytes);
  }

  async getFile(): Promise<File> {
    const snapshot = this.bytes.slice();
    const file = new File([snapshot], this.name, {
      lastModified: this.lastModified,
    });
    const origArrayBuffer = file.arrayBuffer.bind(file);
    file.arrayBuffer = async () => {
      this.fullFileArrayBufferReads += 1;
      return origArrayBuffer();
    };
    return file;
  }

  async createWritable(
    options?: FileSystemCreateWritableOptions,
  ): Promise<FileSystemWritableFileStream> {
    this.createWritableOptionsLog.push(options);
    let working = options?.keepExistingData
      ? this.bytes.slice()
      : new Uint8Array(0);
    let cursor = 0;
    let closed = false;

    const toBytes = async (payload: unknown): Promise<Uint8Array> => {
      if (typeof payload === "string") {
        return new TextEncoder().encode(payload);
      }
      if (payload instanceof Uint8Array) {
        return payload.slice();
      }
      if (payload instanceof ArrayBuffer) {
        return new Uint8Array(payload).slice();
      }
      if (ArrayBuffer.isView(payload)) {
        return new Uint8Array(
          payload.buffer,
          payload.byteOffset,
          payload.byteLength,
        ).slice();
      }
      if (payload instanceof Blob) {
        return new Uint8Array(await payload.arrayBuffer());
      }
      throw new Error("Unsupported write chunk");
    };

    const writeBytesAt = (pos: number, chunk: Uint8Array, isPositioned: boolean) => {
      const requiredLen = pos + chunk.byteLength;
      if (requiredLen > working.byteLength) {
        const grown = new Uint8Array(requiredLen);
        grown.set(working, 0);
        working = grown;
      }
      working.set(chunk, pos);
      cursor = requiredLen;
      this.writeCalls.push({
        position: pos,
        byteLength: chunk.byteLength,
        isPositioned,
      });
    };

    const stream = {
      write: async (data: unknown) => {
        if (closed) {
          throw new Error("Stream already closed");
        }
        if (
          typeof data === "object" &&
          data !== null &&
          !(data instanceof Blob) &&
          !(data instanceof ArrayBuffer) &&
          !ArrayBuffer.isView(data) &&
          "type" in data
        ) {
          const cmd = data as {
            type: "write" | "seek" | "truncate";
            position?: number;
            size?: number;
            data?: unknown;
          };
          if (cmd.type === "seek") {
            cursor = Math.max(0, cmd.position ?? 0);
            return;
          }
          if (cmd.type === "truncate") {
            const nextSize = Math.max(0, cmd.size ?? 0);
            if (nextSize <= working.byteLength) {
              working = working.slice(0, nextSize);
            } else {
              const grown = new Uint8Array(nextSize);
              grown.set(working, 0);
              working = grown;
            }
            if (cursor > nextSize) {
              cursor = nextSize;
            }
            return;
          }
          if (cmd.type === "write") {
            const targetPos = cmd.position ?? cursor;
            const chunk = await toBytes(cmd.data);
            writeBytesAt(targetPos, chunk, cmd.position !== undefined);
            return;
          }
        }

        const chunk = await toBytes(data);
        writeBytesAt(cursor, chunk, false);
      },
      seek: async (position: number) => {
        if (closed) {
          throw new Error("Stream already closed");
        }
        cursor = Math.max(0, position);
      },
      truncate: async (size: number) => {
        if (closed) {
          throw new Error("Stream already closed");
        }
        const nextSize = Math.max(0, size);
        if (nextSize <= working.byteLength) {
          working = working.slice(0, nextSize);
        } else {
          const grown = new Uint8Array(nextSize);
          grown.set(working, 0);
          working = grown;
        }
        if (cursor > nextSize) {
          cursor = nextSize;
        }
      },
      close: async () => {
        closed = true;
        this.bytes = working;
        if (this.incrementMtimeOnWrite) this.lastModified += 10_000;
      },
      abort: async () => {
        closed = true;
      },
    };
    return stream as unknown as FileSystemWritableFileStream;
  }
}

class MockDirectoryHandle {
  readonly kind = "directory" as const;
  readonly files = new Map<string, MockFileHandle>();
  readonly dirs = new Map<string, MockDirectoryHandle>();
  readonly removeLog: string[] = [];
  readonly moveLog: Array<{ from: string; to: string }> = [];

  constructor(public readonly name: string) {}

  async getDirectoryHandle(
    dirName: string,
    options?: { create?: boolean },
  ): Promise<FileSystemDirectoryHandle> {
    const existing = this.dirs.get(dirName);
    if (existing) {
      return existing as unknown as FileSystemDirectoryHandle;
    }
    if (options?.create) {
      const created = new MockDirectoryHandle(dirName);
      this.dirs.set(dirName, created);
      return created as unknown as FileSystemDirectoryHandle;
    }
    throw new Error(`Directory not found: ${dirName}`);
  }

  async getFileHandle(
    fileName: string,
    options?: { create?: boolean },
  ): Promise<FileSystemFileHandle> {
    const existing = this.files.get(fileName);
    if (existing) {
      return existing as unknown as FileSystemFileHandle;
    }
    if (options?.create) {
      const created = new MockFileHandle(fileName);
      this.files.set(fileName, created);
      return created as unknown as FileSystemFileHandle;
    }
    throw new DOMException(`File not found: ${fileName}`, "NotFoundError");
  }

  async removeEntry(entryName: string): Promise<void> {
    if (this.files.has(entryName)) {
      this.files.delete(entryName);
      this.removeLog.push(entryName);
      return;
    }
    if (this.dirs.has(entryName)) {
      this.dirs.delete(entryName);
      this.removeLog.push(entryName);
      return;
    }
    throw new Error(`Entry not found: ${entryName}`);
  }

  async *entries(): AsyncIterableIterator<
    [string, FileSystemFileHandle | FileSystemDirectoryHandle]
  > {
    for (const [k, v] of this.dirs.entries()) {
      yield [k, v as unknown as FileSystemDirectoryHandle];
    }
    for (const [k, v] of this.files.entries()) {
      yield [k, v as unknown as FileSystemFileHandle];
    }
  }

  async *values(): AsyncIterableIterator<
    FileSystemFileHandle | FileSystemDirectoryHandle
  > {
    for await (const [, handle] of this.entries()) {
      yield handle;
    }
  }

  asHandle(): FileSystemDirectoryHandle {
    return this as unknown as FileSystemDirectoryHandle;
  }
}

/* ---------------- Test Suites ---------------- */

describe("Enhanced picks", () => {
  const eyes = { x1: 0.5, y1: 0.25, x2: 0.7, y2: 0.5 };

  function cageFrame(face: number, iceRows = 80) {
    const data = new Uint8ClampedArray(200 * 120 * 4);
    for (let y = 0; y < 120; y++) {
      for (let x = 0; x < 200; x++) {
        let value = y < iceRows ? 220 : 30;
        if (x >= 100 && x < 140 && y >= 30 && y < 60) {
          value = x % 20 === 0 || y % 16 === 0 ? 10 : face;
          if (x === 120 && y === 45) value = 210;
        }
        data.set([value, value, value, 255], (y * 200 + x) * 4);
      }
    }
    return data;
  }

  it("lifts only shaded eyes darkened by the rink correction, preserving cage shadows and glints", () => {
    const original = cageFrame(60);
    const global = original.slice();
    const guarded = original.slice();
    enhanceFramePixels(global, 200, 120);
    enhanceFramePixels(guarded, 200, 120, null, eyes);
    const at = (x: number, y: number) => (y * 200 + x) * 4;
    const center = at(119, 45);
    expect(global[center]).toBeLessThan(original[center]);
    expect(guarded[center]).toBeGreaterThan(original[center]);
    expect(guarded[center]).toBeLessThanOrEqual(Math.round(global[center] * 1.25));
    expect(guarded[at(103, 45)]).toBeLessThan(guarded[center]);
    for (const i of [at(120, 44), at(120, 45), at(101, 31), at(20, 10), at(20, 110)]) {
      expect(guarded.slice(i, i + 4)).toEqual(global.slice(i, i + 4));
    }
  });

  it("leaves well-lit, already lifted, unresolved or partially cropped eyes alone", () => {
    for (const [source, box, crop] of [
      [cageFrame(130), eyes, null],
      [cageFrame(60, 25), eyes, null],
      [cageFrame(60), { ...eyes, x2: 0.54 }, null],
      [cageFrame(60), eyes, { x1: 0, y1: 0, x2: 0.6, y2: 1 }],
    ] as const) {
      const global = source.slice();
      enhanceFramePixels(global, 200, 120, crop);
      enhanceFramePixels(source, 200, 120, crop, box);
      expect(source.every((value, i) => value === global[i])).toBe(true);
    }
  });

  it("ignores unreliable pose estimates even when they have a head box", () => {
    const pose = makePhotoRecord({ id: "skater" }).layer2!;
    expect(shadowGuardEyeBox({ ...pose, eyesVisible: false })).toBeNull();
    expect(shadowGuardEyeBox({ ...pose, faceOrientation: "away" })).toBeNull();
    expect(shadowGuardEyeBox({ ...pose, fallbackReason: "silhouette" })).toBeNull();
  });

  it("neutralizes cool ice, expands contrast and protects white and black", () => {
    const data = new Uint8ClampedArray([
      ...Array(50).fill([160, 180, 200, 255]).flat(),
      ...Array(50).fill([54, 60, 66, 255]).flat(),
      0, 0, 0, 255, 255, 255, 255, 255,
    ]);
    rebalancePixels(data);
    const ice = data.slice(0, 3);
    expect(Math.max(...ice) - Math.min(...ice)).toBeLessThan(3);
    expect(data[1] - data[201]).toBeGreaterThan(120);
    expect([...data.slice(-8)]).toEqual([0, 0, 0, 255, 255, 255, 255, 255]);
  });

  it("leaves a flat saturated jersey alone and lifts dark midtones in a full-range image", () => {
    const jersey = new Uint8ClampedArray([200, 30, 10, 255, 201, 31, 11, 255]);
    const before = jersey.slice();
    rebalancePixels(jersey);
    expect(jersey).toEqual(before);
    const image = new Uint8ClampedArray([0, 0, 0, 255, 50, 50, 50, 255, 255, 255, 255, 255]);
    rebalancePixels(image);
    expect(image[4]).toBeGreaterThan(50);
    expect(image[4]).toEqual(image[6]);
  });

  it("softens detail behind an off-center portrait skater without blurring the face, jersey, gear or extended glove", () => {
    const width = 801, height = 503;
    const pixels = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < pixels.length; i += 4) {
      const gray = i % 8 ? 220 : 30;
      pixels.set([gray, gray, gray, 255], i);
    }
    const photo = makePhotoRecord({ id: "skater" });
    const pose = photo.layer2!;
    pose.playerCount = 1;
    pose.framingType = "portrait_closeup";
    pose.primarySubjectBox = { x1: 0.1, y1: 0.1, x2: 0.6, y2: 0.9 };
    pose.eyeFocusBox = { x1: 0.21, y1: 0.14, x2: 0.29, y2: 0.21 };
    pose.primaryKeypoints = [
      [0.25, 0.18], [], [], [], [], [0.2, 0.32], [0.3, 0.32], [0.16, 0.42], [0.42, 0.3],
      [0.15, 0.52], [0.59, 0.22], [0.22, 0.51], [0.28, 0.51], [0.18, 0.7], [0.32, 0.7],
      [0.12, 0.86], [0.35, 0.86],
    ].map(([x, y]) => ({ x: x ?? 0, y: y ?? 0, score: x ? 0.95 : 0 }));
    const subject = resolveBlurSubject(photo);
    const crop = { x1: 0.05, y1: 0.05, x2: 0.7, y2: 0.95 };
    const normal = pixels.slice();
    const metrics = enhanceFramePixels(normal, width, height, crop, pose.eyeFocusBox);
    expect(enhanceFramePixels(pixels, width, height, crop, pose.eyeFocusBox, subject)).toEqual({
      ...metrics, backgroundBlurApplied: true,
    });
    const pair = (data: Uint8ClampedArray, x: number, y: number) => {
      const i = 4 * (Math.round(y * height) * width + Math.round(x * width));
      return data.slice(i, i + 8);
    };
    for (const [x, y] of [[0.25, 0.18], [0.25, 0.42], [0.59, 0.22], [0.12, 0.86], [0.12, 0.9]]) {
      expect(pair(pixels, x, y)).toEqual(pair(normal, x, y));
    }
    for (const [x, y] of [[0.52, 0.72], [0.66, 0.5], [0.9, 0.5]]) {
      const background = pair(pixels, x, y);
      expect(Math.abs(background[0] - background[4])).toBeLessThan(15);
      expect(background[0]).toBeGreaterThan(80);
      expect(background[3]).toBe(255);
    }
  });

  it("only enables background blur on single-player portrait face closeups and protects other players", () => {
    const portrait = makePhotoRecord({ id: "portrait" });
    portrait.layer2!.playerCount = 1;
    portrait.layer2!.framingType = "portrait_closeup";
    portrait.layer2!.eyesVisible = true;
    portrait.layer2!.faceOrientation = "frontal";
    expect(resolveBlurSubject(portrait, "on")).toBeDefined();

    // Non-portrait, multi-player, and away-facing shots are skipped
    const wide = makePhotoRecord({ id: "wide" });
    wide.layer2!.playerCount = 1;
    wide.layer2!.framingType = "whole_body";
    expect(resolveBlurSubject(wide, "on")).toBeUndefined();

    const multi = makePhotoRecord({ id: "multi" });
    multi.layer2!.framingType = "portrait_closeup";
    multi.layer2!.playerCount = 2;
    expect(resolveBlurSubject(multi, "on")).toBeUndefined();

    const away = makePhotoRecord({ id: "away" });
    away.layer2!.playerCount = 1;
    away.layer2!.framingType = "portrait_closeup";
    away.layer2!.eyesVisible = false;
    away.layer2!.faceOrientation = "away";
    expect(resolveBlurSubject(away, "on")).toBeUndefined();

    // Blur works independently of color balancing and protects other detected boxes
    const pixels = new Uint8ClampedArray(100 * 100 * 4).fill(220);
    pixels.set([10, 10, 10], 5050 * 4); // primary player center
    pixels.set([10, 10, 10], (15 * 100 + 85) * 4); // secondary player box
    pixels.set([10, 10, 10], (5 * 100 + 5) * 4); // background corner
    portrait.layer2!.otherPlayerBoxes = [{ box: { x1: 0.78, y1: 0.08, x2: 0.94, y2: 0.25 }, score: 0.8 }];
    const subject = resolveBlurSubject(portrait, "on");
    const metrics = enhanceFramePixels(pixels, 100, 100, null, null, subject, false);
    expect(metrics.backgroundBlurApplied).toBe(true);
    expect(metrics.contrastStretched).toBe(false);
    expect(pixels[5050 * 4]).toBe(10);
    expect(pixels[(15 * 100 + 85) * 4]).toBe(10);
    expect(pixels[(5 * 100 + 5) * 4]).toBeGreaterThan(100);
    expect(pixels[(5 * 100 + 5) * 4]).toBeLessThan(200);

    portrait.layer2!.fallbackReason = "Pose model unavailable";
    expect(resolveBlurSubject(portrait)).toBeUndefined();
    portrait.layer2 = null;
    expect(resolveBlurSubject(portrait)).toBeUndefined();
  });

  it("auto blurs busy boards on portrait face closeups but ignores smooth ice, jersey detail and dark non-rink scenes", () => {
    const photo = makePhotoRecord({ id: "boards" });
    photo.layer2!.playerCount = 1;
    photo.layer2!.framingType = "portrait_closeup";
    const scene = (bright: number, busy: boolean) => {
      const pixels = new Uint8ClampedArray(160 * 100 * 4);
      for (let y = 0; y < 100; y++) {
        for (let x = 0; x < 160; x++) {
          const jersey = x >= 44 && x < 110 && y >= 20 && y < 80;
          const ad = busy && y > 30 && y < 60 && x % 12 < 6;
          const shade = jersey ? (x % 2 ? 255 : 10) : ad ? 20 : bright;
          pixels.set([shade, shade, shade, 255], (y * 160 + x) * 4);
        }
      }
      return pixels;
    };
    const auto = resolveBlurSubject(photo);
    const boards = scene(215, true);
    const disabled = boards.slice();
    expect(enhanceFramePixels(boards, 160, 100, null, null, auto).backgroundBlurApplied).toBe(true);
    const off = resolveBlurSubject(photo, "off");
    expect(enhanceFramePixels(disabled, 160, 100, null, null, off).backgroundBlurApplied).toBe(false);
    expect(boards[(40 * 160 + 5) * 4]).toBeGreaterThan(disabled[(40 * 160 + 5) * 4]);
    expect(enhanceFramePixels(scene(215, false), 160, 100, null, null, auto).backgroundBlurApplied).toBe(false);
    expect(enhanceFramePixels(scene(95, true), 160, 100, null, null, auto).backgroundBlurApplied).toBe(false);
  });

  it("exports the given photos in order, keeps existing files and stops between photos", async () => {
    const destination = new MockDirectoryHandle("Prints");
    const photo = makePhotoRecord({ id: "first", selectedForGame: true, selectionRank: 1 });
    const name = "R0001_IMG_0001.jpg";
    const existing = new MockFileHandle(name, new Uint8Array([10]));
    destination.files.set(name, existing);
    const source = new MockFileHandle(photo.fileName, buildSyntheticCanonJpeg({}).jpegBytes);
    const file = await source.getFile();
    const controller = new AbortController();
    const pixels = new Uint8ClampedArray([160, 180, 200, 255]);
    const decode = vi.fn(async () => ({ width: 1, height: 1, close() {} }));
    vi.stubGlobal("createImageBitmap", decode);
    vi.stubGlobal("OffscreenCanvas", class {
      getContext() {
        return { setTransform() {}, drawImage() {}, getImageData: () => ({ data: pixels }), putImageData() {} };
      }
      convertToBlob() { return new Blob([pixels]); }
    });
    try {
      const result = await new ComputeWorkerClient().enhancePicks({
        photos: [
          photo,
          makePhotoRecord({ id: "outside-best" }),
        ],
        assetMap: new Map([[photo.id, {
          id: photo.id, fileName: photo.fileName, stemKey: photo.stemKey, relativePath: photo.relativePath,
          fileSize: file.size, lastModified: file.lastModified,
          primaryHandle: source as unknown as FileSystemFileHandle,
        }]]),
        destination: destination.asHandle(),
        signal: controller.signal,
        onProgress: (progress, savedFile) => {
          expect(progress).toMatchObject({ completed: 1, total: 2, currentFile: photo.fileName });
          expect(savedFile).toBeNull();
          controller.abort();
        },
      });
      expect(result).toMatchObject({ saved: 1, stopped: true, failedFiles: [], error: null });
      expect(decode).toHaveBeenCalledTimes(1);
      const output = destination.files.get("R0001_IMG_0001-2.jpg")!.getRawBytes();
      expect(output[2] - output[0]).toBeLessThan(3);
      expect(existing.createWritableOptionsLog).toHaveLength(0);
      expect(source.createWritableOptionsLog).toHaveLength(0);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("reports a missing pick without substituting a preview or writing a file", async () => {
    const destination = new MockDirectoryHandle("Prints");
    const photo = makePhotoRecord({ id: "missing", selectedForGame: true });
    const result = await new ComputeWorkerClient().enhancePicks({
      photos: [photo], assetMap: new Map(), destination: destination.asHandle(),
      signal: new AbortController().signal, onProgress: vi.fn(),
    });
    expect(result).toMatchObject({ saved: 0, failedFiles: [photo.fileName] });
    expect(result.error).toMatch(/original not found/i);
    expect(destination.files.size).toBe(0);
  });

  it("exports picks into sortable game folders only when multiple games are represented", async () => {
    const firstStart = Date.parse("2026-01-17T08:30:00Z");
    const secondStart = Date.parse("2026-01-17T18:30:00Z");
    const photos = [
      makePhotoRecord({ id: "second", selectedForGame: true, selectionRank: 1, lastModified: secondStart }),
      makePhotoRecord({ id: "first", selectedForGame: true, selectionRank: 2, lastModified: firstStart + 60_000 }),
      makePhotoRecord({ id: "first-start", lastModified: firstStart }),
      makePhotoRecord({ id: "no-picks", lastModified: Date.parse("2026-01-18T18:30:00Z") }),
    ];
    const games = detectGameSessions(photos.map((photo) => ({ ...photo, sizeBytes: 100_000 })));
    const jpeg = new Uint8Array(buildSyntheticCanonJpeg({}).jpegBytes);
    const assetMap = new Map(photos.slice(0, 2).map(({ id, fileName, stemKey, relativePath }) => {
      const file = new File([jpeg], fileName);
      return [id, { id, fileName, stemKey, relativePath, primaryFile: file, fileSize: file.size, lastModified: file.lastModified }];
    }));
    const pixels = new Uint8ClampedArray([160, 180, 200, 255]);
    vi.stubGlobal("createImageBitmap", async () => ({ width: 1, height: 1, close() {} }));
    vi.stubGlobal("OffscreenCanvas", class {
      getContext() {
        return { setTransform() {}, drawImage() {}, getImageData: () => ({ data: pixels }), putImageData() {} };
      }
      convertToBlob() { return new Blob([pixels]); }
    });
    const client = new ComputeWorkerClient();
    const options = { games, assetMap, signal: new AbortController().signal, onProgress: vi.fn() };
    try {
      const destination = new MockDirectoryHandle("Prints");
      const result = await client.enhancePicks({ ...options, photos: photos.slice(0, 2), destination: destination.asHandle() });
      expect(result).toMatchObject({ saved: 2, failedFiles: [] });
      expect(destination.files.size).toBe(0);
      expect([...destination.dirs.keys()].sort()).toEqual(["2026-01-17_08-30-00", "2026-01-17_18-30-00"]);
      expect([...destination.dirs.get("2026-01-17_08-30-00")!.files.keys()]).toEqual(["R0002_IMG_0001.jpg"]);
      expect([...destination.dirs.get("2026-01-17_18-30-00")!.files.keys()]).toEqual(["R0001_IMG_0001.jpg"]);

      const single = new MockDirectoryHandle("Single");
      const singleResult = await client.enhancePicks({
        ...options, photos: photos.slice(1, 2), destination: single.asHandle(),
      });
      expect(singleResult).toMatchObject({ saved: 1, failedFiles: [] });
      expect(single.dirs.size).toBe(0);
      expect([...single.files.keys()]).toEqual(["R0002_IMG_0001.jpg"]);
    } finally {
      client.terminate();
      vi.unstubAllGlobals();
    }
  });

  it("measures full-frame rink white balance before auto-cropping and skips photos with disableAutoCrop", async () => {
    // Full frame has yellow-tinted ice + a dark navy jersey.
    const fullFrame = new Uint8ClampedArray([
      ...Array(80).fill([205, 195, 155, 255]).flat(), // warm/yellow rink ice
      ...Array(20).fill([30, 40, 75, 255]).flat(), // dark navy jersey
    ]);
    const wb = measureRinkWhiteBalance(fullFrame);
    expect(wb.gb).toBeGreaterThan(wb.gr); // blue boosted to neutralize warm ice

    // Applying full-frame WB to a tight dark-jersey crop still balances color properly.
    const darkCrop = new Uint8ClampedArray([
      ...Array(10).fill([205, 195, 155, 255]).flat(),
      ...Array(30).fill([30, 40, 75, 255]).flat(),
    ]);
    rebalancePixels(darkCrop, wb);
    // Warm tint (205 vs 155, delta 50) is strongly neutralized within clamped WB gains.
    expect(Math.abs(darkCrop[0]! - darkCrop[2]!)).toBeLessThan(20);

    // Preview helper `enhanceFramePixels` matches export pixel-for-pixel inside cropRect
    // while keeping full-frame dimensions and measuring rink WB on the full frame.
    const width = 20;
    const height = 10;
    const source = new Uint8ClampedArray(width * height * 4);
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = (y * width + x) * 4;
        const inSubject = x >= 6 && x < 14 && y >= 2 && y < 8;
        if (inSubject) {
          const shade = ((x - 6) * 14 + (y - 2) * 11) % 90;
          source[i] = 28 + shade;
          source[i + 1] = 36 + shade;
          source[i + 2] = 65 + shade;
        } else {
          // Warm/yellow rink ice around the player
          source[i] = 208;
          source[i + 1] = 196;
          source[i + 2] = 158;
        }
        source[i + 3] = 255;
      }
    }
    const cropRect = { x1: 0.25, y1: 0.2, x2: 0.75, y2: 0.8 };
    const { sx, sy, sw, sh } = normalizedRectToPixelRect(cropRect, width, height);

    const previewCropped = source.slice();
    const metrics = enhanceFramePixels(previewCropped, width, height, cropRect);
    expect(metrics.whiteBalance.gb).toBeGreaterThan(metrics.whiteBalance.gr);
    expect(metrics.contrastStretched).toBe(true);
    expect(formatWhiteBalanceSummary(metrics.whiteBalance)).toMatch(/^R -.*B \+/);
    expect(formatWhiteBalanceSummary({ gr: 1, gg: 1, gb: 1 })).toBe("Neutral");

    // Extract the exact same crop and run the export sequence: full-frame WB + cropped rebalancePixels.
    const exportWb = measureRinkWhiteBalance(source);
    const exportCrop = new Uint8ClampedArray(sw * sh * 4);
    for (let row = 0; row < sh; row++) {
      for (let col = 0; col < sw; col++) {
        const srcIdx = ((sy + row) * width + (sx + col)) * 4;
        const dstIdx = (row * sw + col) * 4;
        exportCrop[dstIdx] = source[srcIdx]!;
        exportCrop[dstIdx + 1] = source[srcIdx + 1]!;
        exportCrop[dstIdx + 2] = source[srcIdx + 2]!;
        exportCrop[dstIdx + 3] = source[srcIdx + 3]!;
      }
    }
    rebalancePixels(exportCrop, exportWb);

    const previewSlice = new Uint8ClampedArray(sw * sh * 4);
    for (let row = 0; row < sh; row++) {
      for (let col = 0; col < sw; col++) {
        const srcIdx = ((sy + row) * width + (sx + col)) * 4;
        const dstIdx = (row * sw + col) * 4;
        previewSlice[dstIdx] = previewCropped[srcIdx]!;
        previewSlice[dstIdx + 1] = previewCropped[srcIdx + 1]!;
        previewSlice[dstIdx + 2] = previewCropped[srcIdx + 2]!;
        previewSlice[dstIdx + 3] = previewCropped[srcIdx + 3]!;
      }
    }
    expect(previewSlice).toEqual(exportCrop);

    // Without a cropRect, `enhanceFramePixels` matches full-frame `rebalancePixels` byte-for-byte.
    const previewFull = source.slice();
    const exportFull = source.slice();
    enhanceFramePixels(previewFull, width, height, null);
    rebalancePixels(exportFull);
    expect(previewFull).toEqual(exportFull);

    // End-to-end enhancePicks: crops enabled photo and leaves disableAutoCrop photo full-frame.
    const destination = new MockDirectoryHandle("Cropped");
    const layer2 = {
      playerCount: 1,
      primarySubjectBox: { x1: 0.42, y1: 0.35, x2: 0.58, y2: 0.72 },
      jerseyCropBox: null,
      eyeFocusBox: { x1: 0.46, y1: 0.37, x2: 0.54, y2: 0.43 },
      primaryKeypoints: Array.from({ length: 17 }, (_, i) => {
        if (i === 0) return { x: 0.51, y: 0.40, score: 0.95 };
        if (i === 1) return { x: 0.49, y: 0.39, score: 0.92 };
        if (i === 2) return { x: 0.52, y: 0.39, score: 0.92 };
        if (i === 5) return { x: 0.45, y: 0.46, score: 0.92 };
        if (i === 6) return { x: 0.55, y: 0.46, score: 0.92 };
        if (i === 11) return { x: 0.47, y: 0.57, score: 0.92 };
        if (i === 12) return { x: 0.53, y: 0.57, score: 0.92 };
        if (i === 15) return { x: 0.46, y: 0.70, score: 0.90 };
        if (i === 16) return { x: 0.54, y: 0.70, score: 0.90 };
        return { x: 0, y: 0, score: 0 };
      }),
      faceEyeScore: 84,
      eyesVisible: true,
      faceOrientation: "three_quarter" as const,
      poseMovementScore: 76,
      framingType: "whole_body" as const,
      framingScore: 72,
      poseArchetype: "skating_stride" as const,
      playerSharpnessScore: 86,
    };
    const croppedPhoto = makePhotoRecord({
      id: "crop-on",
      fileName: "IMG_0010.JPG",
      selectedForGame: true,
      selectionRank: 1,
      exif: { ...DEFAULT_EXIF, width: 3000, height: 2000, iso: 800 },
      layer2,
    });
    const uncroppedPhoto = makePhotoRecord({
      id: "crop-off",
      fileName: "IMG_0011.JPG",
      selectedForGame: true,
      selectionRank: 2,
      exif: { ...DEFAULT_EXIF, width: 3000, height: 2000, iso: 800 },
      layer2,
      disableAutoCrop: true,
    });
    const srcA = new MockFileHandle(croppedPhoto.fileName, buildSyntheticCanonJpeg({}).jpegBytes);
    const srcB = new MockFileHandle(uncroppedPhoto.fileName, buildSyntheticCanonJpeg({}).jpegBytes);
    const fileA = await srcA.getFile();
    const fileB = await srcB.getFile();

    const exportedDims: Array<{ width: number; height: number }> = [];
    vi.stubGlobal("createImageBitmap", vi.fn(async () => ({ width: 3000, height: 2000, close() {} })));
    vi.stubGlobal("OffscreenCanvas", class {
      width: number;
      height: number;
      constructor(w: number, h: number) {
        this.width = w;
        this.height = h;
      }
      getContext() {
        return {
          setTransform() {},
          drawImage() {},
          getImageData: () => ({ data: new Uint8ClampedArray([180, 180, 180, 255]) }),
          putImageData() {},
        };
      }
      convertToBlob() {
        exportedDims.push({ width: this.width, height: this.height });
        return new Blob([new Uint8Array([1, 2, 3])]);
      }
    });
    try {
      const summary = await new ComputeWorkerClient().enhancePicks({
        photos: [croppedPhoto, uncroppedPhoto],
        assetMap: new Map([
          [croppedPhoto.id, {
            id: croppedPhoto.id, fileName: croppedPhoto.fileName, stemKey: croppedPhoto.stemKey,
            relativePath: croppedPhoto.relativePath, fileSize: fileA.size, lastModified: fileA.lastModified,
            primaryHandle: srcA as unknown as FileSystemFileHandle,
          }],
          [uncroppedPhoto.id, {
            id: uncroppedPhoto.id, fileName: uncroppedPhoto.fileName, stemKey: uncroppedPhoto.stemKey,
            relativePath: uncroppedPhoto.relativePath, fileSize: fileB.size, lastModified: fileB.lastModified,
            primaryHandle: srcB as unknown as FileSystemFileHandle,
          }],
        ]),
        destination: destination.asHandle(),
        cropMode: "original",
        signal: new AbortController().signal,
        onProgress: vi.fn(),
      });
      expect(summary).toMatchObject({ saved: 2, cropped: 1, failedFiles: [], error: null });
      expect(exportedDims).toHaveLength(2);
      expect(exportedDims[0]!.width).toBeLessThan(3000);
      expect(exportedDims[0]!.width).toBeGreaterThanOrEqual(1600);
      expect(exportedDims[1]).toEqual({ width: 3000, height: 2000 });
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("writes upright portrait EXIF orientation and dimensions when adaptive mode crops to 4:5", async () => {
    // Direct binary test: replace existing EXIF APP1 with upright 4:5 portrait EXIF (Orientation 1, 2160x2700)
    const baseJpeg = buildSyntheticCanonJpeg({}).jpegBytes;
    const patched = injectOrientedExifApp1(baseJpeg, 2160, 2700);
    const inspectedDirect = await inspectPhotoContainer(
      new Blob([patched as BlobPart], { type: "image/jpeg" }),
      "portrait.jpg",
    );
    expect(inspectedDirect.exif.orientation).toBe(1);
    expect(inspectedDirect.exif.width).toBe(2160);
    expect(inspectedDirect.exif.height).toBe(2700);

    // End-to-end adaptive enhancePicks export writes a portrait JPEG whose EXIF reflects it
    const destination = new MockDirectoryHandle("InstagramPortrait");
    const layer2 = {
      playerCount: 1,
      primarySubjectBox: { x1: 0.44, y1: 0.34, x2: 0.56, y2: 0.76 },
      jerseyCropBox: null,
      eyeFocusBox: { x1: 0.47, y1: 0.36, x2: 0.53, y2: 0.41 },
      primaryKeypoints: Array.from({ length: 17 }, (_, i) => {
        if (i === 0) return { x: 0.50, y: 0.39, score: 0.95 };
        if (i === 1) return { x: 0.49, y: 0.38, score: 0.92 };
        if (i === 2) return { x: 0.51, y: 0.38, score: 0.92 };
        if (i === 5) return { x: 0.46, y: 0.45, score: 0.92 };
        if (i === 6) return { x: 0.54, y: 0.45, score: 0.92 };
        if (i === 11) return { x: 0.47, y: 0.58, score: 0.92 };
        if (i === 12) return { x: 0.53, y: 0.58, score: 0.92 };
        if (i === 15) return { x: 0.47, y: 0.73, score: 0.90 };
        if (i === 16) return { x: 0.53, y: 0.73, score: 0.90 };
        return { x: 0, y: 0, score: 0 };
      }),
      faceEyeScore: 88,
      eyesVisible: true,
      faceOrientation: "frontal" as const,
      poseMovementScore: 76,
      framingType: "whole_body" as const,
      framingScore: 74,
      poseArchetype: "skating_stride" as const,
      playerSharpnessScore: 88,
    };
    const photo = makePhotoRecord({
      id: "ig-portrait",
      fileName: "IMG_0020.JPG",
      selectedForGame: true,
      selectionRank: 1,
      exif: { ...DEFAULT_EXIF, width: 3000, height: 2000, iso: 800 },
      layer2,
    });
    const sourceJpeg = buildSyntheticCanonJpeg({}).jpegBytes;
    const src = new MockFileHandle(photo.fileName, sourceJpeg);
    const file = await src.getFile();

    const exportedDims: Array<{ width: number; height: number }> = [];
    vi.stubGlobal("createImageBitmap", vi.fn(async () => ({ width: 3000, height: 2000, close() {} })));
    vi.stubGlobal("OffscreenCanvas", class {
      width: number;
      height: number;
      constructor(w: number, h: number) {
        this.width = w;
        this.height = h;
      }
      getContext() {
        return {
          setTransform() {},
          drawImage() {},
          getImageData: () => ({ data: new Uint8ClampedArray([180, 180, 180, 255]) }),
          putImageData() {},
        };
      }
      convertToBlob() {
        exportedDims.push({ width: this.width, height: this.height });
        return new Blob([sourceJpeg as BlobPart], { type: "image/jpeg" });
      }
    });
    try {
      const summary = await new ComputeWorkerClient().enhancePicks({
        photos: [photo],
        assetMap: new Map([
          [photo.id, {
            id: photo.id, fileName: photo.fileName, stemKey: photo.stemKey,
            relativePath: photo.relativePath, fileSize: file.size, lastModified: file.lastModified,
            primaryHandle: src as unknown as FileSystemFileHandle,
          }],
        ]),
        destination: destination.asHandle(),
        cropMode: "adaptive",
        signal: new AbortController().signal,
        onProgress: vi.fn(),
      });
      expect(summary).toMatchObject({ saved: 1, cropped: 1, failedFiles: [], error: null });
      expect(exportedDims).toHaveLength(1);
      const { width, height } = exportedDims[0]!;
      expect(width).toBeLessThan(height);
      expect(width / height).toBeCloseTo(0.8, 2);

      const savedBytes = destination.files.get("R0001_IMG_0020.jpg")!.getRawBytes();
      const inspected = await inspectPhotoContainer(
        new Blob([savedBytes as BlobPart], { type: "image/jpeg" }),
        "R0001_IMG_0020.jpg",
      );
      expect(inspected.exif.orientation).toBe(1);
      expect(inspected.exif.width).toBe(width);
      expect(inspected.exif.height).toBe(height);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

describe("Roster CSV, Normalization & Fuzzy Player Resolution", () => {
  it("round trips a synthetic roster and parses a tab-separated roster with no team column", () => {
    const players = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV);
    expect(players).toHaveLength(16);
    expect(players[0]).toEqual({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "1",
      playerName: "Chloe Lindqvist",
      position: "G",
    });
    expect(players[5]).toEqual({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "14",
      playerName: "Claire Tremblay",
      position: "F",
    });

    const serialized = serializeRosterCsv(players);
    expect(parseRosterCsv(serialized)).toEqual(players);

    // Sprocket Sports tab-separated roster paste without a team column defaults to Sno-King 14UAA Girls
    const sprocketPaste = "#\tName\tPos\n#14\tClaire Tremblay\tF\n31\tBrooke Halvorsen\tG\n";
    const sprocketParsed = parseRosterCsv(sprocketPaste);
    expect(sprocketParsed).toEqual([
      {
        team: "Sno-King Jr. Thunderbirds 14UAA Girls",
        jerseyNumber: "14",
        playerName: "Claire Tremblay",
        position: "F",
      },
      {
        team: "Sno-King Jr. Thunderbirds 14UAA Girls",
        jerseyNumber: "31",
        playerName: "Brooke Halvorsen",
        position: "G",
      },
    ]);
    expect(
      teamsFuzzyMatch("Sno-King Jr. Thunderbirds 14UAA Girls", "Sno-King Jr. Thunderbirds"),
    ).toBe(true);
    expect(
      teamsFuzzyMatch("Sno-King Jr. Thunderbirds 18C Szabo", "Sno-King Jr. Thunderbirds"),
    ).toBe(true);
    expect(
      teamsFuzzyMatch("Sno-King Jr. Thunderbirds 14UAA Girls", "Sno-King Jr. Thunderbirds 18C Szabo"),
    ).toBe(false);
    expect(
      teamsFuzzyMatch("North Stars 14UAA", "Sno-King Jr. Thunderbirds 14UAA Girls"),
    ).toBe(false);
  });

  it("normalizes team names and jersey numbers including 0, 00, #07 -> 7", () => {
    expect(normalizeTeamName("  Sno-King   Jr. Thunderbirds 14UAA \n")).toBe(
      "sno-king jr. thunderbirds 14uaa",
    );
    expect(normalizeJerseyNumber("07")).toBe("7");
    expect(normalizeJerseyNumber("#07")).toBe("7");
    expect(normalizeJerseyNumber(7)).toBe("7");
    expect(normalizeJerseyNumber("0")).toBe("0");
    expect(normalizeJerseyNumber("#0")).toBe("0");
    expect(normalizeJerseyNumber("00")).toBe("00");
    expect(normalizeJerseyNumber("#00")).toBe("00");
  });

  it("rejects malformed or duplicate roster CSV rows", () => {
    expect(() =>
      parseRosterCsv(
        "team,jersey_number,player_name\nSno-King Jr. Thunderbirds 14UAA,,Jane\n",
      ),
    ).toThrow(/empty required field/i);

    expect(() =>
      parseRosterCsv(
        "team,jersey_number,player_name\nSno-King Jr. Thunderbirds 14UAA,07,Ava\nSno-King Jr. Thunderbirds 14UAA,7,Duplicate Ava\n",
      ),
    ).toThrow(/Duplicate roster entry/i);
  });

  it("resolves fuzzy VLM team descriptions, ignores visitor jersey collisions, and applies manual overrides", () => {
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV);

    // Fuzzy aliases ("Sno-King", "Jr. Thunderbirds") and full VLM prompt description
    const matched = resolvePhotoPlayers(
      [
        {
          team: "Sno-King Jr. Thunderbirds 14UAA (Home/Dark): navy blue jerseys with kelly green and white trim",
          jerseyNumber: "07",
          confidence: 0.92,
          isPrimary: true,
        },
        {
          team: "Sno-King",
          jerseyNumber: "#14",
          confidence: 0.85,
          isPrimary: false,
        },
        {
          team: "Opponents: white jerseys with red shoulders",
          jerseyNumber: "14",
          confidence: 0.9,
          isPrimary: false,
        },
      ],
      roster,
      "Sno-King Jr. Thunderbirds 14UAA",
    );

    expect(matched).toHaveLength(3);
    expect(matched[0]).toMatchObject({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "7",
      playerName: "Ava Kowalski",
      isTargetTeam: true,
      isPrimary: true,
    });
    expect(matched[1]).toMatchObject({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "14",
      playerName: "Claire Tremblay",
      isTargetTeam: true,
      isPrimary: false,
    });
    expect(matched[2]).toMatchObject({
      team: "Opponents",
      jerseyNumber: "14",
      playerName: null,
      isTargetTeam: false,
      isPrimary: false,
    });

    // Manual operator override becomes primary target-team player
    const overridden = resolvePhotoPlayers(
      [
        {
          team: "Jr. Thunderbirds",
          jerseyNumber: "7",
          confidence: 0.91,
          isPrimary: true,
        },
      ],
      roster,
      "Sno-King Jr. Thunderbirds 14UAA",
      "31",
      null,
    );
    expect(overridden[0]).toMatchObject({
      team: "Sno-King Jr. Thunderbirds 14UAA",
      jerseyNumber: "31",
      playerName: "Brooke Halvorsen",
      position: "G",
      isTargetTeam: true,
      isPrimary: true,
      confidence: 1,
    });
    expect(overridden[1].isPrimary).toBe(false);
  });
});

describe("Layer 4 Portfolio Ranker (5,000-Photo Simulated Game)", () => {
  it("keeps shadow identical and constrains assisted scoring before portfolio selection", () => {
    const frames = ["a", "b", "pick", "reject", "blur"].map((id) => makePhotoRecord({ id }));
    frames[2].operatorDecision = "pick";
    frames[3].operatorDecision = "reject";
    frames[4].layer2!.playerSharpnessScore = 12;
    const rank = (photos: PhotoRecord[]) => scoreAndRankAllPhotos(
      photos, DEFAULT_SCORING_WEIGHTS, [], { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 2 }, "",
    );
    const baseline = rank(frames);
    const automatic = baseline.selectedPhotos.find((p) => p.operatorDecision === "auto")!.id;
    const personalize = (mode: "shadow" | "assisted") => rank(frames.map((p) => ({
      ...p, personalization: { mode, strength: 1, prediction: {
        modelId: "synthetic", confidence: 1, novelty: 0, contribution: p.id === automatic ? -100 : 100,
      } },
    })));
    const shadow = personalize("shadow");
    expect(shadow.photos.map(({ id, globalRank, finalScore, selectedForGame }) =>
      [id, globalRank, finalScore, selectedForGame])).toEqual(baseline.photos.map(
      ({ id, globalRank, finalScore, selectedForGame }) => [id, globalRank, finalScore, selectedForGame]));
    const assisted = personalize("assisted");
    expect(assisted.selectedPhotos.map((p) => p.id).sort()).toEqual([automatic === "a" ? "b" : "a", "pick"]);
    for (const photo of assisted.photos) {
      const before = baseline.photos.find((p) => p.id === photo.id)!;
      expect(photo.personalization?.baselineRank).toBe(before.globalRank);
      expect(photo.globalRank).toBe(shadow.photos.find((p) => p.id === photo.id)?.personalization?.personalizedRank);
      expect(Math.abs(photo.finalScore - before.finalScore)).toBeLessThanOrEqual(8.001);
      if (photo.operatorDecision !== "auto" || photo.id === "blur") expect(photo.finalScore).toBe(before.finalScore);
    }
  });

  it("uses player lighting for model priority and ranking, without vetoing an operator pick", () => {
    const shadow = makePhotoRecord({ id: "shadow", burstId: "same" });
    const lit = makePhotoRecord({ id: "lit", burstId: "same" });
    shadow.layer2!.playerExposureScore = 25;
    lit.layer2!.playerExposureScore = 95;
    const photos = [shadow, lit];
    const rank = () => scoreAndRankAllPhotos(
      photos, DEFAULT_SCORING_WEIGHTS, [], { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 }, "",
    );
    expect(selectLayer3VlmCandidates(photos, 1)).toEqual([lit]);
    const result = rank();
    expect(result.selectedPhotos.map(p => p.id)).toEqual(["lit"]);
    const [first, second] = result.photos;
    expect(first.id).toBe("lit");
    expect(first.finalScore).toBeGreaterThan(second.finalScore + 1);
    expect(first.sharpnessSubScore).toBe(second.sharpnessSubScore);
    shadow.layer3 = null;
    lit.layer3 = null;
    expect(rank().selectedPhotos.map(p => p.id)).toEqual(["lit"]);
    shadow.operatorDecision = "pick";
    expect(selectLayer3VlmCandidates(photos, 1)).toEqual([shadow]);
    expect(rank().selectedPhotos.map(p => p.id)).toEqual(["shadow"]);
  });

  it("selects the target from each game when ranking all games", () => {
    const clear = makePhotoRecord({ id: "g1-clear" });
    const obstructed = (id: string) => makePhotoRecord({
      id,
      layer1: { ...clear.layer1!, foregroundObstructionRatio: 0.33 },
    });
    const photos = [clear, obstructed("g1-blocked"), obstructed("g2-blocked"), makePhotoRecord({ id: "loose" })];
    const out = scoreAndRankGames(
      photos,
      [["g1-clear", "g1-blocked"], ["g2-blocked"]],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      "",
    );
    expect(out.selectedPhotos.map((p) => [p.id, p.selectionRank])).toEqual([
      ["g1-clear", 1], ["g2-blocked", 1], ["loose", 1],
    ]);
    expect(out.photos.find((p) => p.id === "g1-blocked")?.globalRank).toBe(2);
  });

  it("ranks clear frames ahead of obstructed ones without changing focus or overriding picks", () => {
    const clear = makePhotoRecord({ id: "clear" }); // Legacy metrics have no obstruction field.
    const obstructed = (id: string, ratio: number) => makePhotoRecord({
      id,
      layer1: { ...clear.layer1!, foregroundObstructionRatio: ratio },
    });
    const small = obstructed("small", 0.07);
    const partial = obstructed("partial", 0.2);
    const large = obstructed("large", 0.33);
    const rank = (photos: PhotoRecord[]) =>
      scoreAndRankAllPhotos(
        photos,
        DEFAULT_SCORING_WEIGHTS,
        [],
        { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
        "",
      );
    const out = rank([large, partial, clear]);
    expect(out.photos.map((p) => p.id)).toEqual(["clear", "partial", "large"]);
    expect(out.selectedPhotos.map((p) => p.id)).toEqual(["clear"]);
    const score = (p: PhotoRecord) =>
      computePhotoScores(p, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    expect(score(small)).toEqual(score(clear));
    expect(score(partial).finalScore).toBeLessThan(score(clear).finalScore);
    expect(score(partial).finalScore).toBeGreaterThan(score(large).finalScore);
    expect(score(clear).finalScore - score(large).finalScore).toBeGreaterThan(10);
    expect(score(large).sharpnessSubScore).toBe(score(clear).sharpnessSubScore);
    expect(score(large).isBlurry).toBe(false);
    expect(rank([large]).selectedPhotos[0]?.id).toBe("large");
    const picked = rank([clear, { ...large, operatorDecision: "pick" }]);
    expect(picked.selectedPhotos[0]).toMatchObject({ id: "large", selectionReason: "manual_pick" });
  });

  it("replaces a photo that the operator flagged as blurry", () => {
    const photos = [
      makePhotoRecord({ id: "p1", operatorDecision: "reject", operatorBlurry: true }),
      makePhotoRecord({ id: "p2" }),
    ];
    const { photos: ranked, selectedPhotos } = scoreAndRankAllPhotos(
      photos,
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      "Sno-King Jr. Thunderbirds 14UAA",
    );
    expect(selectedPhotos.map((p) => p.id)).toEqual(["p2"]);
    expect(ranked.find((p) => p.id === "p1")?.selectionReason).toBe("excluded_blurry");
  });

  it("rejects back-focused players whose pose-mask sharpness fails the gate", () => {
    const backFocused = makePhotoRecord({
      id: "back-focused",
      stageStatus: "layer2_scored",
      layer1: {
        width: 5472,
        height: 3648,
        opticalMotionScore: 60,
        exposureScore: 84,
        technicalQuality: 85,
        dHashHex: "aaaa111122223333",
        dominantSwatchHex: "#1b2d59",
      },
      layer2: {
        playerCount: 1,
        primarySubjectBox: { x1: 0.3, y1: 0.12, x2: 0.65, y2: 0.88 },
        jerseyCropBox: { x1: 0.32, y1: 0.12, x2: 0.63, y2: 0.56 },
        eyeFocusBox: { x1: 0.4, y1: 0.14, x2: 0.52, y2: 0.24 },
        primaryKeypoints: null,
        faceEyeScore: 82,
        eyesVisible: true,
        faceOrientation: "frontal",
        poseMovementScore: 78,
        framingType: "whole_body",
        framingScore: 86,
        subjectSharpnessScore: 24,
        subjectBackgroundBlurRatio: 0.48,
      },
    });
    const sharpPlayer = makePhotoRecord({
      id: "sharp-player",
      stageStatus: "layer2_scored",
      layer1: {
        width: 5472,
        height: 3648,
        opticalMotionScore: 60,
        exposureScore: 84,
        technicalQuality: 74,
        dHashHex: "bbbb111122223333",
        dominantSwatchHex: "#1b2d59",
      },
      layer2: {
        playerCount: 1,
        primarySubjectBox: { x1: 0.3, y1: 0.12, x2: 0.65, y2: 0.88 },
        jerseyCropBox: { x1: 0.32, y1: 0.12, x2: 0.63, y2: 0.56 },
        eyeFocusBox: { x1: 0.4, y1: 0.14, x2: 0.52, y2: 0.24 },
        primaryKeypoints: null,
        faceEyeScore: 82,
        eyesVisible: true,
        faceOrientation: "frontal",
        poseMovementScore: 78,
        framingType: "whole_body",
        framingScore: 86,
        subjectSharpnessScore: 86,
        subjectBackgroundBlurRatio: 1.65,
      },
    });

    const { photos: ranked, selectedPhotos } = scoreAndRankAllPhotos(
      [backFocused, sharpPlayer],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 2, minSharpnessGate: 44 },
      "Sno-King Jr. Thunderbirds 14UAA",
    );

    const rankedBack = ranked.find((p) => p.id === "back-focused")!;
    const rankedSharp = ranked.find((p) => p.id === "sharp-player")!;
    expect(rankedBack.selectionReason).toBe("excluded_blurry");
    expect(rankedBack.finalScore).toBeLessThanOrEqual(24.9);
    expect(rankedBack.sharpnessSubScore).toBeCloseTo(24, 1);
    expect(selectedPhotos.map((p) => p.id)).toEqual(["sharp-player"]);
    expect(rankedSharp.sharpnessSubScore).toBe(86);

    // Raising minSharpnessGate dynamically re-gates against Layer 2 subjectSharpnessScore
    const stricter = scoreAndRankAllPhotos(
      [sharpPlayer],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1, minSharpnessGate: 90 },
      "Sno-King Jr. Thunderbirds 14UAA",
    );
    expect(stricter.selectedPhotos).toHaveLength(0);
    expect(stricter.photos[0].selectionReason).toBe("excluded_blurry");
  });

  it("ranks all 5,000 photos deterministically, excludes blur, satisfies >=2 player quotas, and enforces burst diversity", () => {
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV);
    const photos: PhotoRecord[] = [];
    const actionsPool: HockeyAction[] = [
      "skating",
      "shooting",
      "stickhandling",
      "battle",
      "goalie_save",
      "portrait",
      "celebration",
    ];
    const framingsPool: FramingType[] = [
      "whole_body",
      "portrait_closeup",
      "three_quarter",
      "distant_wide",
    ];

    let idCounter = 1;
    const baseTimeMs = 1_735_600_000_000;

    // 1. Ensure all 16 rostered players have >= 2 non-blurry burst-distinct photos.
    // Player index 12 (#31 Brooke Halvorsen, backup goalie) gets ONLY 3 candidate frames across 2 bursts
    // with modest scores (~64) to prove Pass 1 & Pass 2 protect scarce players against high-scoring stars!
    // Also give #31 one whole_body in burst-A and both whole_body (higher raw) & portrait_closeup in burst-B
    // to verify framing complementarity!
    for (let pIdx = 0; pIdx < roster.length; pIdx += 1) {
      const player = roster[pIdx];
      if (player.jerseyNumber === "31") {
        // Frame 1: whole_body in burst-goalie-A
        photos.push(
          makePhotoRecord({
            id: `photo-${String(idCounter++).padStart(5, "0")}`,
            burstId: "burst-goalie-31-A",
            exif: { ...DEFAULT_EXIF, captureTimeMs: baseTimeMs + idCounter * 800 },
            layer1: {
              width: 6000,
              height: 4000,
              opticalMotionScore: 58,
              exposureScore: 70,
              technicalQuality: 64,
              dHashHex: "1111222233334444",
              dominantSwatchHex: "#1b2d59",
            },
            layer2: {
              playerCount: 1,
              primarySubjectBox: null,
              jerseyCropBox: null,
              eyeFocusBox: null,
              primaryKeypoints: null,
              faceEyeScore: 66,
              eyesVisible: true,
              faceOrientation: "frontal",
              poseMovementScore: 60,
              framingType: "whole_body",
              framingScore: 65,
            },
            layer3: {
              siglipActionScore: 60,
              siglipPortraitScore: 62,
              siglipFramingScore: 65,
              vlmAnalyzed: true,
              detectedPlayers: [
                {
                  team: "Sno-King Jr. Thunderbirds 14UAA",
                  jerseyNumber: "31",
                  confidence: 0.95,
                  isPrimary: true,
                },
              ],
              actions: ["goalie_save"],
              caption: "Backup goalie #31 stance in crease.",
              vlmCoolnessScore: 62,
              vlmFaceEyesVisible: true,
              needsJerseyReview: false,
              modelUsed: "Qwen2-VL-2B-Instruct",
            },
          }),
        );

        // Frame 2a: burst-goalie-B with whole_body (slightly higher base score)
        photos.push(
          makePhotoRecord({
            id: `photo-${String(idCounter++).padStart(5, "0")}`,
            burstId: "burst-goalie-31-B",
            exif: { ...DEFAULT_EXIF, captureTimeMs: baseTimeMs + idCounter * 800 },
            layer1: {
              width: 6000,
              height: 4000,
              opticalMotionScore: 57,
              exposureScore: 70,
              technicalQuality: 63,
              dHashHex: "2222333344445555",
              dominantSwatchHex: "#1b2d59",
            },
            layer2: {
              playerCount: 1,
              primarySubjectBox: null,
              jerseyCropBox: null,
              eyeFocusBox: null,
              primaryKeypoints: null,
              faceEyeScore: 64,
              eyesVisible: true,
              faceOrientation: "three_quarter",
              poseMovementScore: 59,
              framingType: "whole_body",
              framingScore: 64,
            },
            layer3: {
              siglipActionScore: 59,
              siglipPortraitScore: 60,
              siglipFramingScore: 64,
              vlmAnalyzed: true,
              detectedPlayers: [
                {
                  team: "Sno-King",
                  jerseyNumber: "31",
                  confidence: 0.94,
                  isPrimary: true,
                },
              ],
              actions: ["goalie_save"],
              caption: "Goalie #31 tracking play.",
              vlmCoolnessScore: 61,
              vlmFaceEyesVisible: true,
              needsJerseyReview: false,
              modelUsed: "Qwen2-VL-2B-Instruct",
            },
          }),
        );

        // Frame 2b: burst-goalie-C with portrait_closeup (complementary framing to whole_body!)
        const portraitGoalieId = `photo-${String(idCounter++).padStart(5, "0")}`;
        photos.push(
          makePhotoRecord({
            id: portraitGoalieId,
            burstId: "burst-goalie-31-C",
            exif: { ...DEFAULT_EXIF, captureTimeMs: baseTimeMs + idCounter * 800 },
            layer1: {
              width: 6000,
              height: 4000,
              opticalMotionScore: 45,
              exposureScore: 68,
              technicalQuality: 60,
              dHashHex: "3333444455556666",
              dominantSwatchHex: "#1b2d59",
            },
            layer2: {
              playerCount: 1,
              primarySubjectBox: null,
              jerseyCropBox: null,
              eyeFocusBox: null,
              primaryKeypoints: null,
              faceEyeScore: 63,
              eyesVisible: true,
              faceOrientation: "frontal",
              poseMovementScore: 45,
              framingType: "portrait_closeup",
              framingScore: 60,
            },
            layer3: {
              siglipActionScore: 45,
              siglipPortraitScore: 62,
              siglipFramingScore: 60,
              vlmAnalyzed: true,
              detectedPlayers: [
                {
                  team: "Sno-King Jr. Thunderbirds 14UAA",
                  jerseyNumber: "31",
                  confidence: 0.95,
                  isPrimary: true,
                },
              ],
              actions: ["portrait"],
              caption: "Close-up of #31 eyes visible through mask.",
              vlmCoolnessScore: 58,
              vlmFaceEyesVisible: true,
              needsJerseyReview: false,
              modelUsed: "Qwen2-VL-2B-Instruct",
            },
          }),
        );
        continue;
      }

      // Give #14 Claire Tremblay 45 high-scoring bursts, and other 14 players 12 bursts each (each burst has 3 frames)
      const burstCount = player.jerseyNumber === "14" ? 45 : 12;
      for (let b = 0; b < burstCount; b += 1) {
        const burstId = `burst-p${player.jerseyNumber}-${b}`;
        const framing = framingsPool[(pIdx + b) % framingsPool.length];
        const action = actionsPool[(pIdx + b) % actionsPool.length];

        for (let f = 0; f < 3; f += 1) {
          const baseQual =
            player.jerseyNumber === "14"
              ? 92 - (b % 8) - f * 2
              : 74 + ((pIdx + b) % 16) - f * 3;
          photos.push(
            makePhotoRecord({
              id: `photo-${String(idCounter++).padStart(5, "0")}`,
              burstId,
              burstIndex: f,
              burstSize: 3,
              isBurstLeader: f === 0,
              exif: {
                ...DEFAULT_EXIF,
                captureTimeMs: baseTimeMs + idCounter * 650,
              },
              layer1: {
                width: 6000,
                height: 4000,
                opticalMotionScore: 70 + ((b * 7) % 25),
                exposureScore: 82,
                technicalQuality: baseQual,
                dHashHex: "abcdef0123456789",
                dominantSwatchHex: "#1b2d59",
              },
              layer2: {
                playerCount: 2,
                primarySubjectBox: null,
                jerseyCropBox: null,
                eyeFocusBox: null,
                primaryKeypoints: null,
                playerSharpnessScore: baseQual,
                faceEyeScore: baseQual - 2,
                eyesVisible: true,
                faceOrientation: f === 0 ? "frontal" : "three_quarter",
                poseMovementScore: 72 + ((b * 5) % 22),
                framingType: framing,
                framingScore:
                  framing === "whole_body" || framing === "portrait_closeup"
                    ? 88
                    : 70,
              },
              layer3: {
                siglipActionScore: 76 + (b % 18),
                siglipPortraitScore: framing === "portrait_closeup" ? 90 : 72,
                siglipFramingScore: 82,
                vlmAnalyzed: true,
                detectedPlayers: [
                  {
                    team: "Sno-King Jr. Thunderbirds 14UAA",
                    jerseyNumber: player.jerseyNumber,
                    confidence: 0.9,
                    isPrimary: true,
                  },
                ],
                actions: [action],
                caption: `#${player.jerseyNumber} ${player.playerName} ${action}`,
                vlmCoolnessScore: baseQual - 1,
                vlmFaceEyesVisible: true,
                needsJerseyReview: false,
                modelUsed: "Qwen2-VL-2B-Instruct",
              },
            }),
          );
        }
      }
    }

    // 2. Add one manual PICK on a modest bench photo and one manual REJECT on an ultra-sharp shot
    const manualPickId = `photo-${String(idCounter++).padStart(5, "0")}`;
    photos.push(
      makePhotoRecord({
        id: manualPickId,
        burstId: "burst-manual-pick",
        operatorDecision: "pick",
        layer1: {
          width: 6000,
          height: 4000,
          opticalMotionScore: 30,
          exposureScore: 65,
          technicalQuality: 50,
          dHashHex: "fedcba9876543210",
          dominantSwatchHex: "#1b2d59",
        },
      }),
    );

    const manualRejectId = `photo-${String(idCounter++).padStart(5, "0")}`;
    photos.push(
      makePhotoRecord({
        id: manualRejectId,
        burstId: "burst-manual-reject",
        operatorDecision: "reject",
        layer1: {
          width: 6000,
          height: 4000,
          opticalMotionScore: 96,
          exposureScore: 95,
          technicalQuality: 98,
          dHashHex: "0011223344556677",
          dominantSwatchHex: "#1b2d59",
        },
      }),
    );

    // 3. Fill remaining frames up to exactly 5,000 with ~1,500 blurry frames and ~2,800 Layer-1/2 mid-tier frames
    while (photos.length < 5_000) {
      const idx = photos.length;
      const makeBlurry = idx % 2 === 0;
      const sharp = makeBlurry ? 5 + (idx % 20) : 45 + (idx % 35); // Blurry < 26 gate
      photos.push(
        makePhotoRecord({
          id: `photo-${String(idCounter++).padStart(5, "0")}`,
          burstId: `burst-fill-${Math.floor(idx / 4)}`,
          stageStatus: makeBlurry ? "rejected_blur" : "layer1_passed",
          exif: {
            ...DEFAULT_EXIF,
            captureTimeMs: baseTimeMs + idCounter * 500,
          },
          layer1: {
            width: 6000,
            height: 4000,
            opticalMotionScore: 40 + (idx % 30),
            exposureScore: 72,
            technicalQuality: sharp,
            dHashHex: "0123456789abcdef",
            dominantSwatchHex: "#cccccc",
          },
          layer2: null,
          layer3: null,
        }),
      );
    }

    expect(photos).toHaveLength(5_000);

    const output = scoreAndRankAllPhotos(
      photos,
      DEFAULT_SCORING_WEIGHTS,
      roster,
      DEFAULT_PORTFOLIO_CONFIG,
      "Sno-King Jr. Thunderbirds 14UAA",
    );

    // All 5,000 receive unique ranks 1..5000
    expect(output.photos).toHaveLength(5_000);
    expect(output.photos[0].globalRank).toBe(1);
    expect(output.photos[4_999].globalRank).toBe(5_000);
    for (let i = 0; i < output.photos.length; i += 1) {
      expect(output.photos[i].globalRank).toBe(i + 1);
      if (i > 0) {
        expect(output.photos[i - 1].finalScore).toBeGreaterThanOrEqual(
          output.photos[i].finalScore,
        );
      }
    }

    // Blurry photos are strictly <= 24.9 and rank below ALL crisp photos (>= 25.0)
    const blurryPhotos = output.photos.filter(
      (p) => p.stageStatus === "rejected_blur",
    );
    const crispPhotos = output.photos.filter(
      (p) => p.stageStatus !== "rejected_blur",
    );
    expect(blurryPhotos.length).toBeGreaterThan(1_000);
    const maxBlurryScore = Math.max(...blurryPhotos.map((p) => p.finalScore));
    const minCrispScore = Math.min(...crispPhotos.map((p) => p.finalScore));
    const minBlurryRank = Math.min(...blurryPhotos.map((p) => p.globalRank));
    const maxCrispRank = Math.max(...crispPhotos.map((p) => p.globalRank));

    expect(maxBlurryScore).toBeLessThanOrEqual(24.9);
    expect(minCrispScore).toBeGreaterThanOrEqual(25);
    expect(minBlurryRank).toBeGreaterThan(maxCrispRank);

    // Selected portfolio has exactly 200 photos ranked 1..200 with zero blurry frames
    expect(output.selectedPhotos).toHaveLength(200);
    for (let i = 0; i < output.selectedPhotos.length; i += 1) {
      const sel = output.selectedPhotos[i];
      expect(sel.selectedForGame).toBe(true);
      expect(sel.selectionRank).toBe(i + 1);
      expect(sel.selectionReason).not.toBe("excluded_blurry");
      expect(sel.selectionReason).not.toBe("excluded_manual");
      if (i > 0) {
        expect(output.selectedPhotos[i - 1].finalScore).toBeGreaterThanOrEqual(
          sel.finalScore,
        );
      }
    }

    // Manual pick & reject honored
    const manualPicked = output.photos.find((p) => p.id === manualPickId)!;
    expect(manualPicked.selectedForGame).toBe(true);
    expect(manualPicked.selectionReason).toBe("manual_pick");

    const manualRejected = output.photos.find((p) => p.id === manualRejectId)!;
    expect(manualRejected.selectedForGame).toBe(false);
    expect(manualRejected.selectionReason).toBe("excluded_manual");

    // All 16 rostered girls meet preferredMinPerPlayer >= 2
    expect(output.rosterCoverage).toHaveLength(16);
    expect(output.underrepresentedPlayers).toHaveLength(0);
    for (const cov of output.rosterCoverage) {
      expect(cov.selectedCount).toBeGreaterThanOrEqual(2);
      expect(cov.status).toBe("met");
    }

    // Verify scarce goalie #31 got both whole_body (Pass 1) and complementary portrait_closeup (Pass 2)!
    const goalie31Selected = output.selectedPhotos.filter((p) =>
      p.matchedPlayers.some((mp) => mp.isTargetTeam && mp.jerseyNumber === "31"),
    );
    expect(goalie31Selected.length).toBeGreaterThanOrEqual(2);
    const goalieFramings = new Set(
      goalie31Selected.map((p) => p.layer2?.framingType),
    );
    expect(goalieFramings.has("whole_body")).toBe(true);
    expect(goalieFramings.has("portrait_closeup")).toBe(true);

    // Verify burst deduplication across the 200 selections (since >200 distinct bursts exist, 1 per burst!)
    const selectedBursts = new Set(output.selectedPhotos.map((p) => p.burstId));
    expect(selectedBursts.size).toBe(200);

    // Diminishing returns prevent star #14 (who had 45 high-scoring bursts) from taking all 45 bursts
    const star14Selected = output.selectedPhotos.filter((p) =>
      p.matchedPlayers.some((mp) => mp.isTargetTeam && mp.jerseyNumber === "14"),
    );
    expect(star14Selected.length).toBeLessThan(30);
  });

  it("reserves portraits and whole-body photos of each player separately", () => {
    const team = "Sno-King Jr. Thunderbirds 14UAA";
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV).slice(0, 2); // #1, #4
    const base = makePhotoRecord({ id: "base" });
    const photo = (
      id: string,
      framingType: FramingType,
      faceEyeScore: number,
      numbers: string[],
    ) =>
      makePhotoRecord({
        id,
        layer2: { ...base.layer2!, framingType, faceEyeScore },
        matchedPlayers: numbers.map((jerseyNumber, i) => ({
          team,
          jerseyNumber,
          playerName: null,
          confidence: 0.95,
          isTargetTeam: true,
          isPrimary: i === 0,
        })),
      });
    const photos = [
      ...[1, 2, 3, 4].map((n) => photo(`body-${n}`, "whole_body", 99, ["1"])),
      photo("portrait", "portrait_closeup", 40, ["1"]),
      // A photo of #1 with #4 in the background is not a whole-body photo of #4.
      photo("shared", "whole_body", 30, ["1", "4"]),
      photo("knees-up", "three_quarter", 35, ["4"]),
    ];
    const rank = (minPortraitsPerPlayer: number, minBodyPerPlayer: number) =>
      scoreAndRankAllPhotos(
        photos,
        DEFAULT_SCORING_WEIGHTS,
        roster,
        { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 4, minPortraitsPerPlayer, minBodyPerPlayer },
        team,
      );

    const output = rank(1, 1);
    const selected = output.selectedPhotos.map((p) => p.id);
    expect(selected).toContain("portrait");
    expect(selected.filter((id) => id.startsWith("body"))).toHaveLength(1);
    expect(selected).toEqual(expect.arrayContaining(["knees-up", "shared"]));
    expect(output.rosterCoverage).toMatchObject([
      { status: "met", missingPortraits: 0, missingBody: 0 },
      { status: "partial", selectedCount: 2, missingPortraits: 1, missingBody: 1 },
    ]);

    expect(rank(0, 2).selectedPhotos.map((p) => p.id)).not.toContain("portrait");
  });

  it("brings pose diversity in Pass 2 (per-player complementarity) and Pass 3 (game-wide rare pose archetypes)", () => {
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV).slice(0, 1); // #1 Chloe Lindqvist
    const mkPosePhoto = (
      id: string,
      poseArchetype: NonNullable<PhotoRecord["layer2"]>["poseArchetype"],
      sharpness: number,
      movement: number,
      poseAesthetic: number,
      withPlayer = false,
    ): PhotoRecord =>
      makePhotoRecord({
        id,
        burstId: `burst-${id}`,
        layer1: {
          width: 6000,
          height: 4000,
          opticalMotionScore: movement,
          exposureScore: 80,
          technicalQuality: sharpness,
          dHashHex: "1122334455667788",
          dominantSwatchHex: "#1b2d59",
        },
        layer2: {
          playerCount: poseArchetype === "collision" ? 3 : 1,
          playerSharpnessScore: sharpness,
          primarySubjectBox: { x1: 0.3, y1: 0.15, x2: 0.7, y2: 0.88 },
          jerseyCropBox: null,
          eyeFocusBox: null,
          primaryKeypoints: null,
          faceEyeScore: 82,
          eyesVisible: true,
          faceOrientation: "frontal",
          poseMovementScore: movement,
          framingType: "whole_body",
          framingScore: 86,
          poseArchetype,
          poseAestheticScore: poseAesthetic,
        },
        layer3: withPlayer
          ? {
              siglipActionScore: movement,
              siglipPortraitScore: 80,
              siglipFramingScore: 84,
              vlmAnalyzed: true,
              detectedPlayers: [
                {
                  team: "Sno-King Jr. Thunderbirds 14UAA",
                  jerseyNumber: "1",
                  confidence: 0.96,
                  isPrimary: true,
                },
              ],
              actions: ["skating"],
              caption: `Player #1 ${poseArchetype}`,
              vlmCoolnessScore: 80,
              vlmFaceEyesVisible: true,
              needsJerseyReview: false,
              modelUsed: "Qwen2-VL-2B-Instruct",
            }
          : null,
      });

    // Pass 2 test: player #1 has a top gliding_upright frame, a slightly higher-scored duplicate
    // gliding_upright frame, and a slightly lower-scored collision frame — Pass 2 should pair
    // the collision with the first frame instead of two upright glides!
    const playerPhotos = [
      mkPosePhoto("p1-glide-1", "gliding_upright", 95, 50, 42, true),
      mkPosePhoto("p1-glide-2", "gliding_upright", 88, 50, 42, true),
      mkPosePhoto("p1-collision", "collision", 85, 50, 45, true),
    ];

    // Pass 3 pool: 12 near-identical high-scoring gliding_upright shots competing against
    // slightly lower-raw-score rare poses (flying, falling, goalie_save, celebration, collision)
    const poolPhotos: PhotoRecord[] = [...playerPhotos];
    for (let i = 0; i < 12; i += 1) {
      poolPhotos.push(
        mkPosePhoto(`glide-${i}`, "gliding_upright", 86, 65, 42, false),
      );
    }
    poolPhotos.push(
      mkPosePhoto("rare-flying", "flying", 81, 68, 92, false),
      mkPosePhoto("rare-falling", "falling", 81, 66, 82, false),
      mkPosePhoto("rare-goalie", "goalie_save", 81, 68, 90, false),
      mkPosePhoto("rare-celeb", "celebration", 81, 68, 91, false),
      mkPosePhoto("rare-collision", "collision", 81, 68, 88, false),
    );

    const output = scoreAndRankAllPhotos(
      poolPhotos,
      DEFAULT_SCORING_WEIGHTS,
      roster,
      {
        ...DEFAULT_PORTFOLIO_CONFIG,
        targetCount: 10,
        minPortraitsPerPlayer: 0,
        minBodyPerPlayer: 1,
        preferredMinPerPlayer: 2,
      },
      "Sno-King Jr. Thunderbirds 14UAA",
    );

    const selectedIds = new Set(output.selectedPhotos.map((p) => p.id));
    // Pass 2 paired player #1's collision photo instead of a second gliding_upright photo
    expect(selectedIds.has("p1-collision")).toBe(true);
    // Pass 3 surfaced all rare dramatic pose archetypes into the 10-photo gallery
    expect(selectedIds.has("rare-flying")).toBe(true);
    expect(selectedIds.has("rare-falling")).toBe(true);
    expect(selectedIds.has("rare-goalie")).toBe(true);
    expect(selectedIds.has("rare-celeb")).toBe(true);
    expect(selectedIds.has("rare-collision")).toBe(true);
  });

  it("uses only measured player focus for scoring and gating, including with old frame data", () => {
    const base = makePhotoRecord({ id: "focus" });
    const shot = (frame: number, player: number) => ({
      ...base,
      layer1: { ...base.layer1!, sharpnessScore: frame, isBlurry: frame < 44 },
      layer2: { ...base.layer2!, playerSharpnessScore: player, subjectSharpnessScore: 70 },
    });
    const score = (photo: PhotoRecord, playerSharpness = 100) =>
      computePhotoScores(
        photo,
        { playerSharpness, faceEyes: 0, movement: 0, framing: 0, editorial: 0 },
        DEFAULT_PORTFOLIO_CONFIG,
      );
    const crispPlayer = shot(5, 95);
    expect(score(crispPlayer)).toMatchObject({ finalScore: 95, isBlurry: false });
    expect(score(crispPlayer)).toEqual(score(shot(100, 95)));
    expect(score(shot(100, 28)).isBlurry).toBe(true);
    expect(score(crispPlayer, 0)).toEqual(
      computePhotoScores(crispPlayer, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG),
    );
  });

  it("uses pose-mask focus but neither credits nor rejects an unmeasured player", () => {
    const photo = makePhotoRecord({ id: "unmeasured" });
    const weights = { playerSharpness: 100, faceEyes: 0, movement: 0, framing: 0, editorial: 0 };
    expect(computePhotoScores(photo, weights, DEFAULT_PORTFOLIO_CONFIG)).toMatchObject({
      sharpnessSubScore: 0, isBlurry: false, finalScore: 25,
    });
    photo.layer2!.subjectSharpnessScore = 90;
    expect(computePhotoScores(photo, weights, DEFAULT_PORTFOLIO_CONFIG).finalScore).toBe(90);
  });

  it("ranks a main player sliced by the frame edge with a hidden head below a fully visible one", () => {
    const kp = (x: number, y: number, score = 0.9) => ({ x, y, score });
    const hidden = kp(0, 0, 0.05);
    const visibleKeypoints = [
      kp(0.5, 0.2), kp(0.49, 0.18), kp(0.51, 0.18), kp(0.47, 0.19), kp(0.53, 0.19),
      kp(0.43, 0.3), kp(0.57, 0.3), kp(0.4, 0.42), kp(0.6, 0.42), kp(0.38, 0.52), kp(0.62, 0.52),
      kp(0.45, 0.55), kp(0.55, 0.55), kp(0.44, 0.7), kp(0.56, 0.7), kp(0.44, 0.85), kp(0.56, 0.85),
    ];
    // Bent-over player cut by the left edge: head down, one arm, one hip, one knee.
    const cutKeypoints = [
      hidden, hidden, hidden, hidden, hidden,
      kp(0.02, 0.33), kp(0.24, 0.38), hidden, kp(0.19, 0.52), hidden, hidden,
      kp(0.08, 0.6), hidden, kp(0.11, 0.84), hidden, hidden, hidden,
    ];
    const mk = (id: string, box: BoundingBoxNormalized, primaryKeypoints: Keypoint2D[]) =>
      makePhotoRecord({
        id,
        layer2: {
          playerCount: 1,
          primarySubjectBox: box,
          jerseyCropBox: null,
          eyeFocusBox: null,
          primaryKeypoints,
          faceEyeScore: 60,
          eyesVisible: false,
          faceOrientation: "three_quarter",
          poseMovementScore: 70,
          framingType: "three_quarter",
          framingScore: 70,
          playerSharpnessScore: 85,
          headSharpnessScore: 80,
          subjectFocusRatio: 2,
          playerFocusQuality: "tack_sharp",
        },
      });

    const visible = mk("visible", { x1: 0.35, y1: 0.15, x2: 0.65, y2: 0.9 }, visibleKeypoints);
    const cut = mk("cut", { x1: 0, y1: 0.08, x2: 0.33, y2: 1 }, cutKeypoints);

    expect(assessPrimaryOcclusion(visible.layer2)).toEqual({ severity: 0, reasons: [] });
    const occlusion = assessPrimaryOcclusion(cut.layer2);
    expect(occlusion.reasons).toEqual(["edge_cut", "head_hidden"]);
    expect(occlusion.severity).toBeGreaterThan(0.7);

    const sVisible = computePhotoScores(visible, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    const sCut = computePhotoScores(cut, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    expect(sCut.framingSubScore).toBeLessThan(sVisible.framingSubScore - 20);
    expect(sCut.finalScore).toBeLessThan(sVisible.finalScore - 15);
  });

  it("prioritizes player detail over preview priority, demotes back-focus, and gates blurry players", () => {
    const mkFocusPhoto = (
      id: string,
      previewPriority: number,
      playerSharp: number,
      headSharp: number,
      focusRatio: number,
      focusQuality: NonNullable<PhotoRecord["layer2"]>["playerFocusQuality"],
      poseScore = 76,
    ): PhotoRecord =>
      makePhotoRecord({
        id,
        burstId: `burst-${id}`,
        layer1: {
          width: 6000,
          height: 4000,
          opticalMotionScore: 68,
          exposureScore: 80,
          technicalQuality: previewPriority,
          dHashHex: "1122334455667788",
          dominantSwatchHex: "#1b2d59",
        },
        layer2: {
          playerCount: 1,
          primarySubjectBox: { x1: 0.3, y1: 0.15, x2: 0.7, y2: 0.88 },
          jerseyCropBox: null,
          eyeFocusBox: { x1: 0.42, y1: 0.16, x2: 0.58, y2: 0.28 },
          primaryKeypoints: null,
          faceEyeScore: 80,
          eyesVisible: true,
          faceOrientation: "frontal",
          poseMovementScore: poseScore,
          framingType: "whole_body",
          framingScore: 84,
          playerSharpnessScore: playerSharp,
          headSharpnessScore: headSharp,
          subjectFocusRatio: focusRatio,
          playerFocusQuality: focusQuality,
        },
      });

    const tackSharp = mkFocusPhoto("tack-sharp", 72, 88, 86, 2.3, "tack_sharp", 74);
    const softPlayer = mkFocusPhoto("soft-player", 86, 48, 44, 0.95, "soft", 88);
    const backFocused = mkFocusPhoto("back-focused", 90, 49, 42, 0.62, "back_focused", 88);
    const blurryPlayer = mkFocusPhoto("blurry-player", 88, 28, 22, 0.45, "blurry", 92);

    const sTack = computePhotoScores(tackSharp, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    const sSoft = computePhotoScores(softPlayer, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    const sBack = computePhotoScores(backFocused, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    const sBlur = computePhotoScores(blurryPlayer, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);

    expect(sBlur.isBlurry).toBe(true);
    expect(sBlur.finalScore).toBeLessThanOrEqual(24.9);

    expect(sBack.sharpnessSubScore).toBeLessThan(DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate);
    expect(sBack.isBlurry).toBe(true);

    // Tack-sharp framed player decisively outranks a mildly soft player even with a slightly lower pose score
    expect(sTack.isBlurry).toBe(false);
    expect(sSoft.isBlurry).toBe(false);
    expect(sTack.sharpnessSubScore).toBeGreaterThan(sSoft.sharpnessSubScore + 30);
    expect(sTack.finalScore).toBeGreaterThan(sSoft.finalScore + 15);

    // Under the old bonuses the first shot's isolation, cage, and crisp boards
    // could beat the second shot even though its player detail was weaker.
    const isolated = mkFocusPhoto("isolated", 96, 74, 96, 4.94, "sharp");
    const detailed = mkFocusPhoto("detailed", 52, 83, 81, 1.05, "tack_sharp");
    const select = (photos: PhotoRecord[]) => scoreAndRankAllPhotos(
      photos, DEFAULT_SCORING_WEIGHTS, [], { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 }, "",
    ).selectedPhotos;
    expect(select([isolated, detailed]).map((p) => p.id)).toEqual(["detailed"]);
    expect(select([{ ...softPlayer, operatorDecision: "pick" }, detailed])).toMatchObject([
      { id: "soft-player", selectionReason: "manual_pick" },
    ]);
  });

  it("identifies underrepresentedPlayers when a rostered player has < preferredMinPerPlayer candidates", () => {
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV).slice(0, 3); // #1, #4, #7
    const photos = [
      makePhotoRecord({
        id: "p-1a",
        burstId: "b1",
        matchedPlayers: [
          {
            team: "Sno-King Jr. Thunderbirds 14UAA",
            jerseyNumber: "1",
            playerName: "Chloe Lindqvist",
            confidence: 0.95,
            isTargetTeam: true,
            isPrimary: true,
          },
        ],
      }),
      makePhotoRecord({
        id: "p-1b",
        burstId: "b2",
        matchedPlayers: [
          {
            team: "Sno-King Jr. Thunderbirds 14UAA",
            jerseyNumber: "1",
            playerName: "Chloe Lindqvist",
            confidence: 0.95,
            isTargetTeam: true,
            isPrimary: true,
          },
        ],
      }),
      // #4 has only 1 candidate (partial), #7 has 0 candidates (missing)
      makePhotoRecord({
        id: "p-4a",
        burstId: "b3",
        matchedPlayers: [
          {
            team: "Sno-King Jr. Thunderbirds 14UAA",
            jerseyNumber: "4",
            playerName: "Maya Chen",
            confidence: 0.92,
            isTargetTeam: true,
            isPrimary: true,
          },
        ],
      }),
    ];

    const out = scoreAndRankAllPhotos(
      photos,
      DEFAULT_SCORING_WEIGHTS,
      roster,
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 10, minPortraitsPerPlayer: 0 },
      "Sno-King Jr. Thunderbirds 14UAA",
    );

    expect(out.rosterCoverage.map((c) => c.status)).toEqual([
      "met",
      "partial",
      "missing",
    ]);
    expect(out.underrepresentedPlayers.map((p) => p.jerseyNumber)).toEqual([
      "4",
      "7",
    ]);
  });

  it("excludes sharp empty dasher-board/QR frames from automatic selection even with spare slots", () => {
    const roster = parseRosterCsv(
      "team,jersey_number,player_name,position\nSno-King Jr. Thunderbirds 18UC,19,Alex Mercer,F\n",
    );

    const qrBoardPhoto = makePhotoRecord({
      id: "empty-qr-board",
      burstId: "b-qr",
      layer1: {
        width: 5472,
        height: 3648,
        opticalMotionScore: 48,
        exposureScore: 96,
        technicalQuality: 89,
        dHashHex: "abcdef0123456789",
        dominantSwatchHex: "#224466",
      },
      layer2: {
        playerCount: 0,
        primarySubjectBox: null,
        jerseyCropBox: null,
        eyeFocusBox: null,
        primaryKeypoints: null,
        faceEyeScore: 0,
        eyesVisible: false,
        faceOrientation: "unknown",
        poseMovementScore: 0,
        framingType: "no_subject",
        framingScore: 0,
      },
    });

    const realPlayerPhoto = makePhotoRecord({
      id: "real-skater-19",
      burstId: "b-skater",
      layer1: {
        width: 5472,
        height: 3648,
        opticalMotionScore: 55,
        exposureScore: 94,
        technicalQuality: 63,
        dHashHex: "1122334455667788",
        dominantSwatchHex: "#162850",
      },
      layer2: {
        playerCount: 1,
        primarySubjectBox: { x1: 0.3, y1: 0.15, x2: 0.6, y2: 0.8 },
        jerseyCropBox: { x1: 0.35, y1: 0.25, x2: 0.55, y2: 0.5 },
        eyeFocusBox: { x1: 0.4, y1: 0.18, x2: 0.5, y2: 0.26 },
        primaryKeypoints: null,
        faceEyeScore: 76,
        eyesVisible: true,
        faceOrientation: "frontal",
        poseMovementScore: 72,
        framingType: "whole_body",
        framingScore: 84,
      },
      layer3: {
        siglipActionScore: 70,
        siglipPortraitScore: 68,
        siglipFramingScore: 75,
        vlmAnalyzed: true,
        detectedPlayers: [
          {
            team: "Seattle Jr. Thunderbirds",
            jerseyNumber: "19",
            confidence: 0.92,
            isPrimary: true,
          },
        ],
        actions: ["skating"],
        caption: "Skater #19 driving down wing.",
        vlmCoolnessScore: 74,
        vlmFaceEyesVisible: true,
        needsJerseyReview: false,
        modelUsed: "Qwen2-VL-2B-Instruct",
      },
    });

    const out = scoreAndRankAllPhotos(
      [
        qrBoardPhoto,
        realPlayerPhoto,
        { ...qrBoardPhoto, id: "favorite-empty", operatorDecision: "pick" },
      ],
      DEFAULT_SCORING_WEIGHTS,
      roster,
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 3 },
      "Sno-King Jr. Thunderbirds 18UC",
    );

    const rankedBoard = out.photos.find((p) => p.id === "empty-qr-board")!;
    const rankedSkater = out.photos.find((p) => p.id === "real-skater-19")!;
    expect(rankedBoard.finalScore).toBeLessThanOrEqual(24.5);
    expect(rankedSkater.finalScore).toBeGreaterThan(rankedBoard.finalScore);
    expect(rankedBoard.selectedForGame).toBe(false);
    expect(out.selectedPhotos.find((p) => p.id === "favorite-empty")?.selectionReason).toBe(
      "manual_pick",
    );
    expect(out.selectedPhotos.map((p) => p.id).sort()).toEqual(["favorite-empty", "real-skater-19"]);

    // Verify 18UC Boys team matching without cross-matching opponents
    expect(
      teamsFuzzyMatch("Sno-King Jr. Thunderbirds 18UC", "Sno-King 18UC"),
    ).toBe(true);
    expect(
      teamsFuzzyMatch("Sno-King Jr. Thunderbirds 18UC", "Seattle Jr. Thunderbirds"),
    ).toBe(true);
    expect(
      teamsFuzzyMatch("Sno-King Jr. Thunderbirds 18UC", "Seattle Jr. Kraken"),
    ).toBe(false);
  });

  it("ranks opponent jerseys low without a roster while preserving operator overrides", () => {
    const team = "Sno-King Jr. Thunderbirds 14UAA";
    const makeSkater = (id: string, over: Partial<PhotoRecord> = {}) =>
      makePhotoRecord({
        id,
        burstId: `b-${id}`,
        teamJersey: "white",
        layer1: {
          width: 4000,
          height: 2667,
          opticalMotionScore: 76,
          exposureScore: 86,
          technicalQuality: 85,
          dHashHex: "1122334455667788",
          dominantSwatchHex: "#162850",
        },
        layer2: {
          playerCount: 1,
          eyesVisible: true,
          faceOrientation: "frontal",
          framingType: "whole_body",
          faceEyeScore: 85,
          poseMovementScore: 82,
          framingScore: 84,
          playerSharpnessScore: 88,
          playerSharpnessChecked: true,
          playerFocusQuality: "sharp",
          jerseyColor: "white",
          primarySubjectBox: { x1: 0.3, y1: 0.2, x2: 0.65, y2: 0.8 },
          jerseyCropBox: { x1: 0.38, y1: 0.32, x2: 0.56, y2: 0.56 },
          eyeFocusBox: { x1: 0.43, y1: 0.24, x2: 0.51, y2: 0.3 },
          primaryKeypoints: null,
        },
        layer3: {
          vlmAnalyzed: true,
          detectedPlayers: [],
          actions: ["skating"],
          siglipActionScore: 80,
          siglipPortraitScore: 74,
          siglipFramingScore: 80,
          vlmCoolnessScore: 82,
          vlmFaceEyesVisible: true,
          caption: "Skater on ice",
          modelUsed: "test",
          needsJerseyReview: false,
        },
        ...over,
      });

    const teammate = makeSkater("teammate");
    const opponent = makeSkater("opponent", {
      layer2: { ...makeSkater("tmp").layer2!, jerseyColor: "color" },
    });
    const wrongTeamFlagged = makeSkater("wrong-team", {
      operatorDecision: "reject",
      operatorWrongTeam: true,
    });
    const overriddenOpponent = makeSkater("override", {
      operatorDecision: "pick",
      layer2: { ...makeSkater("tmp2").layer2!, jerseyColor: "color" },
    });

    const out = scoreAndRankAllPhotos(
      [teammate, opponent, wrongTeamFlagged, overriddenOpponent],
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 2 },
      team,
    );

    const byId = new Map(out.photos.map((p) => [p.id, p]));
    expect(byId.get("teammate")!.finalScore).toBeGreaterThan(70);
    expect(byId.get("opponent")!.finalScore).toBeGreaterThanOrEqual(25);
    expect(byId.get("opponent")!.finalScore).toBeLessThanOrEqual(45);
    expect(byId.get("wrong-team")!.finalScore).toBeLessThanOrEqual(45);
    expect(byId.get("wrong-team")!.selectionReason).toBe("excluded_wrong_team");
    expect(byId.get("wrong-team")!.selectedForGame).toBe(false);
    expect(byId.get("override")!.finalScore).toBeGreaterThan(70);
    expect(byId.get("override")!.selectedForGame).toBe(true);
    expect(out.selectedPhotos.map((p) => p.id)).toEqual(["override", "teammate"]);
  });

  it("ranks unnumbered great photos purely on photographic quality without penalty once minimum quotas are satisfied", () => {
    const team = "Sno-King Jr. Thunderbirds 14UAA";
    const roster = parseRosterCsv(
      `team,jersey_number,player_name,position\n${team},14,Claire Tremblay,F\n`,
    );

    // Two quota shots for #14 (score ~82), one extra numbered shot for #14 (score ~80),
    // and one unnumbered frontal action shot with NO matchedPlayers at all (score ~81.5 -> beats the 3rd #14 shot!).
    const baseTime = Date.UTC(2025, 10, 15, 18, 0, 0);
    const makeScored = (
      id: string,
      burstId: string,
      offsetSec: number,
      quality: number,
      jerseyNumber: string | null,
      includeTeam = true,
    ) =>
      makePhotoRecord({
        id,
        burstId,
        exif: { ...DEFAULT_EXIF, captureTimeMs: baseTime + offsetSec * 1_000 },
        layer1: {
          width: 6000,
          height: 4000,
          opticalMotionScore: quality,
          exposureScore: quality,
          technicalQuality: quality,
          dHashHex: "abcdef0123456789",
          dominantSwatchHex: "#1b2d59",
        },
        layer2: {
          playerCount: 1,
          primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.8, y2: 0.9 },
          jerseyCropBox: null,
          eyeFocusBox: null,
          primaryKeypoints: null,
          playerSharpnessScore: quality,
          faceEyeScore: quality,
          eyesVisible: true,
          faceOrientation: "frontal",
          poseMovementScore: quality,
          framingType: "whole_body",
          framingScore: quality,
        },
        layer3: {
          siglipActionScore: quality,
          siglipPortraitScore: quality,
          siglipFramingScore: quality,
          vlmAnalyzed: true,
          detectedPlayers: includeTeam
            ? [{ team, jerseyNumber, confidence: jerseyNumber ? 0.92 : 0.4, isPrimary: true }]
            : [],
          actions: ["skating"],
          caption: "Frontal hockey action shot.",
          vlmCoolnessScore: quality,
          vlmFaceEyesVisible: true,
          needsJerseyReview: jerseyNumber === null,
          modelUsed: "Qwen3-VL-2B-Instruct",
        },
      });

    const photos = [
      makeScored("p14-1", "b1", 10, 86, "14"),
      makeScored("p14-2", "b2", 20, 85, "14"),
      // Numbered #14 photo (slightly lower quality than unnumbered photo, same timeline bucket)
      makeScored("p14-3", "b3", 30, 82, "14"),
      // Unnumbered photo with NO matchedPlayers at all — slightly higher quality than p14-3
      makeScored("unnumbered-great", "b4", 31, 83, null, false),
    ];

    const out = scoreAndRankAllPhotos(
      photos,
      DEFAULT_SCORING_WEIGHTS,
      roster,
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 3, preferredMinPerPlayer: 2 },
      team,
    );

    const selectedIds = new Set(out.selectedPhotos.map((p) => p.id));
    expect(selectedIds.has("p14-1")).toBe(true);
    expect(selectedIds.has("p14-2")).toBe(true);
    expect(selectedIds.has("unnumbered-great")).toBe(true);
    expect(selectedIds.has("p14-3")).toBe(false);
  });

  it("selects turned/away burst anchors and propagates skater + retroactive goalie identities across frames", () => {
    const team = DEFAULT_PIPELINE_CONFIG.targetTeamName;
    const roster = [
      { team, jerseyNumber: "1", playerName: "Chloe Lindqvist", position: "G" },
      { team, jerseyNumber: "31", playerName: "Brooke Halvorsen", position: "G" },
      { team, jerseyNumber: "14", playerName: "Claire Tremblay", position: "F" },
    ];
    const t0 = Date.UTC(2025, 10, 15, 18, 0, 0);

    const frontalSkater = makePhotoRecord({
      id: "skater-frontal",
      burstId: "burst-skater",
      exif: { ...DEFAULT_EXIF, captureTimeMs: t0 },
      layer2: {
        playerCount: 1,
        primarySubjectBox: { x1: 0.25, y1: 0.12, x2: 0.72, y2: 0.88 },
        jerseyCropBox: null,
        eyeFocusBox: null,
        primaryKeypoints: null,
        faceEyeScore: 92,
        eyesVisible: true,
        faceOrientation: "frontal",
        poseMovementScore: 86,
        framingType: "whole_body",
        framingScore: 90,
      },
      layer3: {
        siglipActionScore: 88,
        siglipPortraitScore: 90,
        siglipFramingScore: 86,
        vlmAnalyzed: true,
        detectedPlayers: [{ team, jerseyNumber: null, confidence: 0.45, isPrimary: true }],
        actions: ["skating"],
        caption: "Skater drives forward with front crest visible.",
        vlmCoolnessScore: 91,
        vlmFaceEyesVisible: true,
        needsJerseyReview: true,
        modelUsed: "Qwen3-VL-2B-Instruct",
      },
    });

    const turnedSibling = makePhotoRecord({
      id: "skater-turned-anchor",
      burstId: "burst-skater",
      exif: { ...DEFAULT_EXIF, captureTimeMs: t0 + 300 },
      layer2: {
        playerCount: 1,
        primarySubjectBox: { x1: 0.25, y1: 0.12, x2: 0.72, y2: 0.88 },
        jerseyCropBox: null,
        eyeFocusBox: null,
        primaryKeypoints: null,
        faceEyeScore: 55,
        eyesVisible: false,
        faceOrientation: "three_quarter",
        poseMovementScore: 80,
        framingType: "whole_body",
        framingScore: 84,
      },
      layer3: null,
    });

    // Period 1 front-facing goalie (unresolved before period 3 reveals #31)
    const earlyGoalie = makePhotoRecord({
      id: "goalie-p1",
      burstId: "burst-g1",
      exif: { ...DEFAULT_EXIF, captureTimeMs: t0 + 60_000 },
      layer3: {
        siglipActionScore: 85,
        siglipPortraitScore: 82,
        siglipFramingScore: 84,
        vlmAnalyzed: true,
        detectedPlayers: [{ team, jerseyNumber: null, confidence: 0.5, isPrimary: true }],
        actions: ["goalie_save"],
        caption: "Goalie drops into butterfly pad save.",
        vlmCoolnessScore: 92,
        vlmFaceEyesVisible: true,
        needsJerseyReview: true,
        modelUsed: "Qwen3-VL-2B-Instruct",
      },
    });

    // Period 3 goalie frame where sleeve #31 is confirmed
    const lateGoalie = makePhotoRecord({
      id: "goalie-p3",
      burstId: "burst-g3",
      exif: { ...DEFAULT_EXIF, captureTimeMs: t0 + 35 * 60_000 },
      layer3: {
        siglipActionScore: 82,
        siglipPortraitScore: 80,
        siglipFramingScore: 80,
        vlmAnalyzed: true,
        detectedPlayers: [{ team, jerseyNumber: "31", confidence: 0.9, isPrimary: true }],
        actions: ["goalie_save"],
        caption: "Goalie #31 tracks puck in crease.",
        vlmCoolnessScore: 86,
        vlmFaceEyesVisible: true,
        needsJerseyReview: false,
        modelUsed: "Qwen3-VL-2B-Instruct",
      },
    });

    const photos = [frontalSkater, turnedSibling, earlyGoalie, lateGoalie];

    // 1. Anchor selector picks the sharp turned sibling from the unresolved frontal skater's burst
    const anchors = selectBurstIdentityAnchorCandidates(photos, team, roster);
    expect(anchors.map((a) => a.id)).toEqual(["skater-turned-anchor"]);

    // Simulate VLM reading #14 on the turned anchor sibling
    turnedSibling.layer3 = {
      siglipActionScore: null,
      siglipPortraitScore: null,
      siglipFramingScore: null,
      vlmAnalyzed: true,
      detectedPlayers: [{ team, jerseyNumber: "14", confidence: 0.91, isPrimary: true }],
      actions: ["skating"],
      caption: "Skater #14 turning up ice with sleeve number visible.",
      vlmCoolnessScore: 78,
      vlmFaceEyesVisible: false,
      needsJerseyReview: false,
      modelUsed: "Qwen3-VL-2B-Instruct",
    };

    // 2. Cross-frame propagation resolves both frontalSkater -> #14 AND earlyGoalie -> #31 retroactively
    const updated = propagateCrossFrameHockeyIdentities(
      photos,
      DEFAULT_PIPELINE_CONFIG,
      roster,
    );
    expect(updated.map((p) => p.id).sort()).toEqual(["goalie-p1", "skater-frontal"]);
    expect(frontalSkater.layer3?.detectedPlayers[0].jerseyNumber).toBe("14");
    expect(frontalSkater.layer3?.siglipActionScore).toBe(88);
    expect(frontalSkater.matchedPlayers[0].jerseyNumber).toBe("14");
    expect(earlyGoalie.layer3?.detectedPlayers[0].jerseyNumber).toBe("31");
    expect(earlyGoalie.matchedPlayers[0].jerseyNumber).toBe("31");
    const inferredOnly = scoreAndRankAllPhotos(
      [frontalSkater, earlyGoalie], DEFAULT_SCORING_WEIGHTS, roster, DEFAULT_PORTFOLIO_CONFIG, team,
    );
    expect(inferredOnly.selectedPhotos).toHaveLength(2);
    expect(inferredOnly.rosterCoverage.every((c) => c.status === "missing")).toBe(true);
  });

  it("keeps framing and optical motion separate from player focus", () => {
    const baseLayer1 = {
      width: 5472,
      height: 3648,
      opticalMotionScore: 46,
      exposureScore: 95,
      technicalQuality: 80,
      dHashHex: "abcdef0123456789",
      dominantSwatchHex: "#1b2d59",
    };
    const baseLayer2 = {
      playerCount: 2,
      primarySubjectBox: { x1: 0.3, y1: 0.14, x2: 0.66, y2: 0.86 },
      jerseyCropBox: { x1: 0.35, y1: 0.28, x2: 0.62, y2: 0.56 },
      eyeFocusBox: { x1: 0.42, y1: 0.18, x2: 0.54, y2: 0.26 },
      primaryKeypoints: null,
      faceEyeScore: 76,
      eyesVisible: true,
      faceOrientation: "frontal" as const,
      poseMovementScore: 42,
      framingType: "whole_body" as const,
      framingScore: 92,
    };

    const flat = makePhotoRecord({
      id: "flat-bg",
      layer1: baseLayer1,
      layer2: baseLayer2,
      layer3: null,
    });
    const isolatedFast = makePhotoRecord({
      id: "telephoto-pan",
      layer1: { ...baseLayer1, opticalMotionScore: 68 },
      layer2: { ...baseLayer2, framingScore: 96 },
      layer3: null,
    });

    const sFlat = computePhotoScores(flat, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    const sIso = computePhotoScores(isolatedFast, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);

    expect(sIso.sharpnessSubScore).toBe(sFlat.sharpnessSubScore);
    // Whole-body framingScore=92 should not saturate to 100, preserving headroom vs framingScore=96
    expect(sFlat.framingSubScore).toBeLessThan(100);
    expect(sIso.framingSubScore).toBeGreaterThan(sFlat.framingSubScore);
    // Optical motion (panning + ice spray) meaningfully lifts movementSubScore
    expect(sIso.movementSubScore).toBeGreaterThan(sFlat.movementSubScore + 8);
    expect(sIso.finalScore).toBeGreaterThan(sFlat.finalScore);
  });

  it("applies shot-type-aware weights, strongly penalizes blurry players, and aligns back_focused gating with sharpness", () => {
    const baseLayer1 = {
      width: 5472,
      height: 3648,
      opticalMotionScore: 42,
      exposureScore: 95,
      technicalQuality: 85,
      dHashHex: "abcdef0123456789",
      dominantSwatchHex: "#1b2d59",
    };
    const makeL2 = (overrides: Partial<NonNullable<PhotoRecord["layer2"]>>) => ({
      playerCount: 2,
      primarySubjectBox: { x1: 0.3, y1: 0.14, x2: 0.66, y2: 0.86 },
      jerseyCropBox: { x1: 0.35, y1: 0.28, x2: 0.62, y2: 0.56 },
      eyeFocusBox: { x1: 0.42, y1: 0.18, x2: 0.54, y2: 0.26 },
      primaryKeypoints: null,
      faceEyeScore: 70,
      eyesVisible: true,
      faceOrientation: "frontal" as const,
      poseMovementScore: 60,
      framingType: "whole_body" as const,
      framingScore: 85,
      playerSharpnessScore: 84,
      playerFocusQuality: "tack_sharp" as const,
      ...overrides,
    });

    // 1. Sharp vs blurry player separation
    const sharp = computePhotoScores(
      makePhotoRecord({ id: "sharp", layer1: baseLayer1, layer2: makeL2({ playerSharpnessScore: 86 }), layer3: null }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    const blurry = computePhotoScores(
      makePhotoRecord({ id: "blurry", layer1: baseLayer1, layer2: makeL2({ playerSharpnessScore: 34, playerFocusQuality: "blurry" }), layer3: null }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    expect(sharp.isBlurry).toBe(false);
    expect(blurry.isBlurry).toBe(true);
    expect(sharp.finalScore - blurry.finalScore).toBeGreaterThan(45);

    // 2. back_focused label only gates when playerSharpnessScore falls below the player blur gate
    const sharpBackFocused = computePhotoScores(
      makePhotoRecord({ id: "bf-sharp", layer1: baseLayer1, layer2: makeL2({ playerSharpnessScore: 64, playerFocusQuality: "back_focused" }), layer3: null }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    const softBackFocused = computePhotoScores(
      makePhotoRecord({ id: "bf-soft", layer1: baseLayer1, layer2: makeL2({ playerSharpnessScore: 44, playerFocusQuality: "back_focused" }), layer3: null }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    expect(sharpBackFocused.isBlurry).toBe(false);
    expect(softBackFocused.isBlurry).toBe(true);

    // 3. Shot-type-aware weight balance: portrait_closeup favors faceEyes over movement; whole_body favors movement
    const portraitFaceHeavy = computePhotoScores(
      makePhotoRecord({ id: "pf", layer1: baseLayer1, layer2: makeL2({ framingType: "portrait_closeup", faceEyeScore: 95, poseMovementScore: 30 }), layer3: null }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    const portraitMoveHeavy = computePhotoScores(
      makePhotoRecord({ id: "pm", layer1: baseLayer1, layer2: makeL2({ framingType: "portrait_closeup", faceEyeScore: 30, poseMovementScore: 95 }), layer3: null }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    expect(portraitFaceHeavy.finalScore).toBeGreaterThan(portraitMoveHeavy.finalScore + 8);

    const bodyFaceHeavy = computePhotoScores(
      makePhotoRecord({
        id: "bf",
        layer1: { ...baseLayer1, opticalMotionScore: 30 },
        layer2: makeL2({ framingType: "whole_body", eyesVisible: false, faceEyeScore: 90, poseMovementScore: 30 }),
        layer3: null,
      }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    const bodyMoveHeavy = computePhotoScores(
      makePhotoRecord({
        id: "bm",
        layer1: { ...baseLayer1, opticalMotionScore: 90 },
        layer2: makeL2({ framingType: "whole_body", eyesVisible: false, faceEyeScore: 30, poseMovementScore: 90 }),
        layer3: null,
      }),
      DEFAULT_SCORING_WEIGHTS,
      DEFAULT_PORTFOLIO_CONFIG,
    );
    expect(bodyMoveHeavy.finalScore).toBeGreaterThan(bodyFaceHeavy.finalScore + 5);
  });

  it("elevates SigLIP peak moments and promotes close within-burst decisive moments only when player sharpness holds", () => {
    const team = DEFAULT_PIPELINE_CONFIG.targetTeamName;
    const roster = [{ team, jerseyNumber: "14", playerName: "Maya R.", position: "F" }];

    expect(
      computePeakMomentScore({
        effortScore: 45,
        goalieSaveScore: 30,
        netActionScore: 40,
        reactionScore: 88,
      }),
    ).toBeCloseTo(88, 1);

    const makeBurstFrame = (
      id: string,
      opts: {
        playerSharp: number;
        framingScore: number;
        reactionScore: number;
        effortScore?: number;
      },
    ) =>
      makePhotoRecord({
        id,
        burstId: "burst_moment",
        stageStatus: "layer3_scored",
        layer1: {
          width: 5472,
          height: 3648,
          opticalMotionScore: 48,
          exposureScore: 95,
          technicalQuality: 85,
          dHashHex: "abcdef0123456789",
          dominantSwatchHex: "#1b2d59",
        },
        layer2: {
          playerCount: 2,
          primarySubjectBox: { x1: 0.3, y1: 0.14, x2: 0.66, y2: 0.86 },
          jerseyCropBox: { x1: 0.35, y1: 0.28, x2: 0.62, y2: 0.56 },
          eyeFocusBox: { x1: 0.42, y1: 0.18, x2: 0.54, y2: 0.26 },
          primaryKeypoints: null,
          faceEyeScore: 76,
          eyesVisible: true,
          faceOrientation: "frontal",
          poseMovementScore: 60,
          framingType: "whole_body",
          framingScore: opts.framingScore,
          playerSharpnessScore: opts.playerSharp,
          playerFocusQuality: "tack_sharp",
        },
        layer3: {
          siglipActionScore: 52,
          siglipPortraitScore: 65,
          siglipFramingScore: 70,
          siglipMoments: {
            effortScore: opts.effortScore ?? 55,
            goalieSaveScore: 30,
            netActionScore: 45,
            reactionScore: opts.reactionScore,
          },
          siglipPromptVersion: 2,
          siglipFallbackReason: null,
          vlmAnalyzed: true,
          detectedPlayers: [{ team, jerseyNumber: "14", confidence: 0.92, isPrimary: true }],
          actions: ["skating"],
          caption: "Skater #14 on ice.",
          vlmCoolnessScore: 72,
          vlmFaceEyesVisible: true,
          needsJerseyReview: false,
          modelUsed: "Qwen3-VL-2B-Instruct",
        },
      });

    // 1. Close contender with decisive moment (+14 peakMoment) and comparable player sharpness wins Pass 3 swap
    const calmLeader = makeBurstFrame("calm-leader", {
      playerSharp: 84,
      framingScore: 95,
      reactionScore: 40,
      effortScore: 52,
    });
    const momentContender = makeBurstFrame("moment-contender", {
      playerSharp: 81, // within -4 sharpness guard
      framingScore: 80,
      reactionScore: 84,
      effortScore: 65,
    });
    const pass3Config = {
      ...DEFAULT_PORTFOLIO_CONFIG,
      targetCount: 1,
      maxPerBurst: 1,
      preferredMinPerPlayer: 0,
      minPortraitsPerPlayer: 0,
      minBodyPerPlayer: 0,
    };
    const rankedSwap = scoreAndRankAllPhotos(
      [calmLeader, momentContender],
      DEFAULT_SCORING_WEIGHTS,
      roster,
      pass3Config,
      team,
    );
    expect(rankedSwap.selectedPhotos.map((p) => p.id)).toEqual(["moment-contender"]);

    // 2. Softer contender (> 4 player sharpness points worse) must NOT displace a sharper burst leader
    const softContender = makeBurstFrame("soft-contender", {
      playerSharp: 75, // 9 pts softer than calmLeader
      framingScore: 86,
      reactionScore: 88,
      effortScore: 70,
    });
    const rankedNoSwap = scoreAndRankAllPhotos(
      [calmLeader, softContender],
      DEFAULT_SCORING_WEIGHTS,
      roster,
      pass3Config,
      team,
    );
    expect(rankedNoSwap.selectedPhotos.map((p) => p.id)).toEqual(["calm-leader"]);
  });

  it("excludes burst_duplicate frames from auto-selection and caps Pass 3 burst relaxation at 2 per burst", () => {
    const team = DEFAULT_PIPELINE_CONFIG.targetTeamName;
    const burstPhotos = Array.from({ length: 10 }, (_, idx) =>
      makePhotoRecord({
        id: `burst-cap-${idx}`,
        burstId: "burst_big",
        stageStatus: idx < 2 ? "layer2_scored" : "burst_duplicate",
        operatorDecision: idx === 9 ? "pick" : "auto",
        finalScore: 90 - idx,
      }),
    );

    const ranked = scoreAndRankAllPhotos(
      burstPhotos,
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 200, maxPerBurst: 1 },
      team,
    );
    const selectedIds = ranked.selectedPhotos.map((p) => p.id);
    // Explicit manual pick (idx=9) is always honored, and auto-selection never pulls burst_duplicate frames
    expect(selectedIds).toContain("burst-cap-9");
    expect(selectedIds.filter((id) => id !== "burst-cap-9").length).toBeLessThanOrEqual(2);
    for (let idx = 2; idx <= 8; idx += 1) {
      expect(selectedIds).not.toContain(`burst-cap-${idx}`);
    }

    // Even if all 10 frames are non-duplicate, Pass 3 relaxation stops at max(maxPerBurst, 2) = 2
    const nonDupBurst = Array.from({ length: 10 }, (_, idx) =>
      makePhotoRecord({
        id: `nondup-${idx}`,
        burstId: "burst_nondup",
        stageStatus: "layer2_scored",
        finalScore: 90 - idx,
      }),
    );
    const rankedNonDup = scoreAndRankAllPhotos(
      nonDupBurst,
      DEFAULT_SCORING_WEIGHTS,
      [],
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 200, maxPerBurst: 1 },
      team,
    );
    expect(rankedNonDup.selectedPhotos).toHaveLength(2);
  });
});

describe("Lossless JPEG XMP Injection, CR3 Preview Extraction & Finder Naming", () => {
  it("losslessly injects XMP APP1 into Canon JPEG while preserving Exif APP1 and SOS scan bytes byte-for-byte, and replaces existing XMP idempotently", () => {
    const { jpegBytes, exifSegment, scanAndEoiBytes } =
      buildSyntheticCanonJpeg();

    const photo = makePhotoRecord({
      id: "p-14",
      fileName: "IMG_4821.JPG",
      finalScore: 96.2,
      sharpnessSubScore: 95,
      faceEyeSubScore: 98,
      movementSubScore: 92,
      framingSubScore: 96,
      editorialSubScore: 94,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      selectionReason: "player_quota_1",
      matchedPlayers: [
        {
          team: "North Stars 14UAA",
          jerseyNumber: "14",
          playerName: "Claire Tremblay",
          position: "F",
          confidence: 0.98,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
      layer3: {
        siglipActionScore: 90,
        siglipPortraitScore: 96,
        siglipFramingScore: 94,
        vlmAnalyzed: true,
        detectedPlayers: [],
        actions: ["portrait"],
        caption: 'Close-up portrait <eyes & focus> "sharp"',
        vlmCoolnessScore: 95,
        vlmFaceEyesVisible: true,
        needsJerseyReview: false,
        modelUsed: "Qwen2-VL-2B-Instruct",
      },
    });

    const xmp1 = generateXmpPacket(photo, true);
    expect(xmp1).toContain('xmp:Rating="5"');
    expect(xmp1).toContain('xmp:Label="Green"');
    expect(xmp1).toContain("<rdf:li>Claire Tremblay</rdf:li>");
    expect(xmp1).toContain("<rdf:li>#14</rdf:li>");
    expect(xmp1).toContain("<rdf:li>Rank-0001</rdf:li>");
    expect(xmp1).toContain("<rdf:li>Score-96</rdf:li>");
    expect(xmp1).toContain("<rdf:li>Selected-Top-200</rdf:li>");
    expect(xmp1).toContain("&lt;eyes &amp; focus&gt; &quot;sharp&quot;");

    const injected1 = injectXmpIntoJpeg(jpegBytes, xmp1);

    // Valid SOI and EOI
    expect(injected1[0]).toBe(0xff);
    expect(injected1[1]).toBe(0xd8);
    expect(injected1[injected1.byteLength - 2]).toBe(0xff);
    expect(injected1[injected1.byteLength - 1]).toBe(0xd9);

    // Original Canon Exif APP1 stays immediately at offset 2 byte-for-byte
    expect(injected1.slice(2, 2 + exifSegment.byteLength)).toEqual(exifSegment);

    // SOS + compressed scan bytes + EOI at tail are 100% byte-for-byte identical
    expect(
      injected1.slice(injected1.byteLength - scanAndEoiBytes.byteLength),
    ).toEqual(scanAndEoiBytes);

    // Re-injecting updated XMP replaces previous XMP APP1 idempotently without duplicating segments
    const updatedPhoto: PhotoRecord = {
      ...photo,
      selectionRank: 3,
      finalScore: 91,
      starRating: 4,
    };
    const xmp2 = generateXmpPacket(updatedPhoto, true);
    const injected2 = injectXmpIntoJpeg(injected1, xmp2);

    const decoded2 = new TextDecoder("latin1").decode(injected2);
    const xmpHeaderCount =
      decoded2.split("http://ns.adobe.com/xap/1.0/\0").length - 1;
    expect(xmpHeaderCount).toBe(1);
    expect(decoded2).toContain("Rank-0003");
    expect(decoded2).not.toContain("Rank-0001");

    // Exif and SOS scan bytes remain untouched after second injection
    expect(injected2.slice(2, 2 + exifSegment.byteLength)).toEqual(exifSegment);
    expect(
      injected2.slice(injected2.byteLength - scanAndEoiBytes.byteLength),
    ).toEqual(scanAndEoiBytes);

    // Non-JPEG input returns original bytes safely
    const notJpeg = new Uint8Array([0x89, 0x50, 0x4e, 0x47]);
    expect(injectXmpIntoJpeg(notJpeg, xmp2)).toBe(notJpeg);
  });

  it("extracts the largest embedded preview JPEG from a synthetic CR3 buffer", () => {
    const smallThumb = buildSyntheticCanonJpeg({ scanPayloadSize: 32 }).jpegBytes;
    const fullPreview = buildSyntheticCanonJpeg({
      exifTag: "Full-Res Canon CR3 Embedded Preview",
      scanPayloadSize: 512,
    }).jpegBytes;

    const fakeCr3Header = new TextEncoder().encode(
      "\0\0\0\x18ftypcrx \0\0\0\x01crx isom",
    );
    const cr3Bytes = new Uint8Array(
      fakeCr3Header.byteLength +
        16 +
        smallThumb.byteLength +
        24 +
        fullPreview.byteLength +
        16,
    );
    cr3Bytes.set(fakeCr3Header, 0);
    cr3Bytes.set(smallThumb, fakeCr3Header.byteLength + 16);
    cr3Bytes.set(
      fullPreview,
      fakeCr3Header.byteLength + 16 + smallThumb.byteLength + 24,
    );

    const extracted = extractLargestEmbeddedJpeg(cr3Bytes);
    expect(extracted).not.toBeNull();
    expect(extracted!).toEqual(fullPreview);
  });

  it("formats Finder-sortable names across modes and strips prefixes idempotently", () => {
    const selectedPhoto = makePhotoRecord({
      id: "p1",
      fileName: "IMG_4821.jpg",
      finalScore: 96.4,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      layer2: {
        playerCount: 1,
        primarySubjectBox: null,
        jerseyCropBox: null,
        eyeFocusBox: null,
        primaryKeypoints: null,
        faceEyeScore: 95,
        eyesVisible: true,
        faceOrientation: "frontal",
        poseMovementScore: 70,
        framingType: "portrait_closeup",
        framingScore: 95,
      },
      layer3: {
        siglipActionScore: 75,
        siglipPortraitScore: 96,
        siglipFramingScore: 92,
        vlmAnalyzed: true,
        detectedPlayers: [],
        actions: ["portrait"],
        caption: "",
        vlmCoolnessScore: 94,
        vlmFaceEyesVisible: true,
        needsJerseyReview: false,
        modelUsed: null,
      },
      matchedPlayers: [
        {
          team: "North Stars 14UAA",
          jerseyNumber: "14",
          playerName: "Claire Tremblay",
          confidence: 0.99,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
    });

    const unselectedPhoto = makePhotoRecord({
      id: "p2",
      fileName: "_MG_4900.jpg",
      finalScore: 71.2,
      globalRank: 412,
      selectedForGame: false,
      selectionRank: null,
      matchedPlayers: [],
    });

    const rankFirst = formatFinderFileName(selectedPhoto, ".jpg", "rank_first");
    const scoreFirst = formatFinderFileName(selectedPhoto, ".jpg", "score_first");
    const bracketSelected = formatFinderFileName(
      selectedPhoto,
      ".jpg",
      "bracket_prefix",
    );
    const bracketUnselected = formatFinderFileName(
      unselectedPhoto,
      ".jpg",
      "bracket_prefix",
    );

    expect(rankFirst).toBe(
      "R0001_S96_#14-Claire-Tremblay_portrait_IMG_4821.jpg",
    );
    expect(scoreFirst).toBe("S96_R0001_portrait_IMG_4821.jpg");
    expect(bracketSelected).toBe(
      "[R0001_S96_#14-Claire-Tremblay]_IMG_4821.jpg",
    );
    expect(bracketUnselected).toBe("[G0412_S71]__MG_4900.jpg");

    // Idempotent prefix stripping preserves internal underscores in IMG_4821.jpg and _MG_4900.jpg
    expect(stripFinderPrefix(rankFirst)).toBe("IMG_4821.jpg");
    expect(stripFinderPrefix(scoreFirst)).toBe("IMG_4821.jpg");
    expect(stripFinderPrefix(bracketSelected)).toBe("IMG_4821.jpg");
    expect(stripFinderPrefix(bracketUnselected)).toBe("_MG_4900.jpg");

    // Re-formatting an already-prefixed photo fileName yields identical output
    const alreadyPrefixedPhoto: PhotoRecord = {
      ...selectedPhoto,
      fileName: rankFirst,
    };
    expect(formatFinderFileName(alreadyPrefixedPhoto, ".jpg", "rank_first")).toBe(
      rankFirst,
    );

    // Finder alphabetical sort places Rank 1 -> Rank 10 -> Rank 200 in exact rank order
    const names = [200, 10, 2, 1, 99].map((r) =>
      formatFinderFileName(
        { ...selectedPhoto, selectionRank: r },
        ".jpg",
        "rank_first",
      ),
    );
    names.sort();
    expect(names.map((n) => n.slice(0, 5))).toEqual([
      "R0001",
      "R0002",
      "R0010",
      "R0099",
      "R0200",
    ]);
  });
});

describe("File System Access Write-Back (organized_folder & in_place_rename) & Storage", () => {
  it("exports organized_folder with 01_Top-200_Ranked, 02_By-Player, RAW copy, XMP sidecars, and CSV manifest", async () => {
    const outRoot = new MockDirectoryHandle("Game-Output");
    const canonJpeg = buildSyntheticCanonJpeg().jpegBytes;
    const fakeCr3Header = new TextEncoder().encode("\0\0\0\x18ftypcrx ");
    const fakeCr3 = new Uint8Array(fakeCr3Header.byteLength + canonJpeg.byteLength);
    fakeCr3.set(fakeCr3Header, 0);
    fakeCr3.set(canonJpeg, fakeCr3Header.byteLength);

    const photo1 = makePhotoRecord({
      id: "photo-1",
      fileName: "IMG_4821.JPG",
      rawFileName: "IMG_4821.CR3",
      finalScore: 95.6,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      selectionReason: "player_quota_1",
      matchedPlayers: [
        {
          team: "North Stars 14UAA",
          jerseyNumber: "14",
          playerName: "Claire Tremblay",
          confidence: 0.97,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
    });

    // RAW-only second photo (no separate .JPG file, extracts embedded JPEG from .CR3)
    const photo2 = makePhotoRecord({
      id: "photo-2",
      fileName: "IMG_4825.CR3",
      rawFileName: "IMG_4825.CR3",
      finalScore: 89.2,
      globalRank: 2,
      selectedForGame: true,
      selectionRank: 2,
      selectionReason: "player_quota_1",
      matchedPlayers: [
        {
          team: "North Stars 14UAA",
          jerseyNumber: "7",
          playerName: "Ava Kowalski",
          confidence: 0.93,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
    });

    const assetMap = new Map<string, DiscoveredAsset>([
      [
        "photo-1",
        {
          id: "photo-1",
          stemKey: "IMG_4821",
          fileName: "IMG_4821.JPG",
          relativePath: "IMG_4821.JPG",
          jpegFile: new File([canonJpeg.slice()], "IMG_4821.JPG"),
          rawFile: new File([fakeCr3.slice()], "IMG_4821.CR3"),
          rawFileName: "IMG_4821.CR3",
          fileSize: canonJpeg.byteLength,
          lastModified: 1_735_600_000_000,
        },
      ],
      [
        "photo-2",
        {
          id: "photo-2",
          stemKey: "IMG_4825",
          fileName: "IMG_4825.CR3",
          relativePath: "IMG_4825.CR3",
          primaryFile: new File([fakeCr3.slice()], "IMG_4825.CR3"),
          rawFile: new File([fakeCr3.slice()], "IMG_4825.CR3"),
          rawFileName: "IMG_4825.CR3",
          fileSize: fakeCr3.byteLength,
          lastModified: 1_735_600_000_000,
        },
      ],
    ]);

    const progressEvents: string[] = [];
    const summary = await exportPhotosToFinder({
      targetDirHandle: outRoot.asHandle(),
      photos: [photo1, photo2],
      assetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "organized_folder",
        includeRaw: true,
        writeXmpSidecars: true,
        writeCsvManifest: true,
        createByPlayerFolders: true,
      },
      onProgress: (done, total, file) => {
        progressEvents.push(`${done}/${total}:${file}`);
      },
    });

    expect(summary).toEqual({
      exportedPhotos: 2,
      copiedFiles: 4, // 2 JPEGs + 2 CR3s
      modifiedJpegs: 2,
      sidecarsWritten: 2,
      byPlayerFilesWritten: 2,
      manifestWritten: true,
      destinationName: "Game-Output",
    });
    expect(progressEvents).toHaveLength(2);

    const topDir = outRoot.dirs.get("01_Top-200_Ranked")!;
    expect(topDir).toBeDefined();
    const expectedJpeg1 =
      "R0001_S96_#14-Claire-Tremblay_skating_IMG_4821.jpg";
    expect(topDir.files.has(expectedJpeg1)).toBe(true);
    expect(
      topDir.files.has("R0001_S96_#14-Claire-Tremblay_skating_IMG_4821.CR3"),
    ).toBe(true);
    expect(
      topDir.files.has("R0001_S96_#14-Claire-Tremblay_skating_IMG_4821.xmp"),
    ).toBe(true);

    // Verify embedded XMP inside written JPEG
    const writtenJpegText = new TextDecoder("latin1").decode(
      topDir.files.get(expectedJpeg1)!.getRawBytes(),
    );
    expect(writtenJpegText).toContain("Claire Tremblay");
    expect(writtenJpegText).toContain("Selected-Top-200");

    // Verify 02_By-Player subfolders use score_first naming
    const byPlayerDir = outRoot.dirs.get("02_By-Player")!;
    const claireDir = byPlayerDir.dirs.get("#14_Claire-Tremblay")!;
    expect(claireDir.files.has("S96_R0001_skating_IMG_4821.jpg")).toBe(true);

    // Verify CSV manifest
    const manifestText = outRoot.files.get("ranked-manifest.csv")!.getText();
    expect(manifestText).toContain("Claire Tremblay");
    expect(manifestText).toContain("Ava Kowalski");
    expect(generateResultsCsv([photo1, photo2])).toBe(manifestText);
  });

  it("performs atomic safe in_place_rename inside subdirectories and is idempotent on re-run", async () => {
    const localCardCopy = new MockDirectoryHandle("Local-Game-Copy");
    const dcim = (await localCardCopy.getDirectoryHandle("DCIM", {
      create: true,
    })) as unknown as MockDirectoryHandle;
    const canonFolder = (await dcim.getDirectoryHandle("100CANON", {
      create: true,
    })) as unknown as MockDirectoryHandle;

    const origBytes = buildSyntheticCanonJpeg().jpegBytes;
    const origHandle = new MockFileHandle("IMG_4821.JPG", origBytes);
    canonFolder.files.set("IMG_4821.JPG", origHandle);

    const photo = makePhotoRecord({
      id: "p-rename",
      fileName: "IMG_4821.JPG",
      relativePath: "DCIM/100CANON/IMG_4821.JPG",
      finalScore: 96,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      selectionReason: "player_quota_1",
      matchedPlayers: [
        {
          team: "North Stars 14UAA",
          jerseyNumber: "14",
          playerName: "Claire Tremblay",
          confidence: 0.99,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
    });

    const assetMap = new Map<string, DiscoveredAsset>([
      [
        "p-rename",
        {
          id: "p-rename",
          stemKey: "IMG_4821",
          fileName: "IMG_4821.JPG",
          relativePath: "DCIM/100CANON/IMG_4821.JPG",
          jpegHandle: origHandle as unknown as FileSystemFileHandle,
          fileSize: origBytes.byteLength,
          lastModified: 1_735_600_000_000,
        },
      ],
    ]);

    const summary1 = await exportPhotosToFinder({
      targetDirHandle: localCardCopy.asHandle(),
      sourceDirHandle: localCardCopy.asHandle(),
      photos: [photo],
      assetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "in_place_rename",
        createByPlayerFolders: false,
        writeXmpSidecars: false,
        writeCsvManifest: false,
      },
    });

    const expectedRenamed = "[R0001_S96_#14-Claire-Tremblay]_IMG_4821.JPG";
    expect(summary1.exportedPhotos).toBe(1);
    expect(summary1.modifiedJpegs).toBe(1);
    expect(canonFolder.files.has(expectedRenamed)).toBe(true);
    expect(canonFolder.files.has("IMG_4821.JPG")).toBe(false);
    expect(canonFolder.removeLog).toEqual(["IMG_4821.JPG"]);

    // Re-running in_place_rename when file already has the exact target name must NOT delete the file!
    const renamedHandle = canonFolder.files.get(expectedRenamed)!;
    const rerunPhoto: PhotoRecord = {
      ...photo,
      fileName: expectedRenamed,
      relativePath: `DCIM/100CANON/${expectedRenamed}`,
    };
    const rerunAssetMap = new Map<string, DiscoveredAsset>([
      [
        "p-rename",
        {
          id: "p-rename",
          stemKey: "IMG_4821",
          fileName: expectedRenamed,
          relativePath: `DCIM/100CANON/${expectedRenamed}`,
          jpegHandle: renamedHandle as unknown as FileSystemFileHandle,
          fileSize: renamedHandle.getRawBytes().byteLength,
          lastModified: 1_735_600_000_000,
        },
      ],
    ]);

    canonFolder.removeLog.length = 0;
    await exportPhotosToFinder({
      targetDirHandle: localCardCopy.asHandle(),
      sourceDirHandle: localCardCopy.asHandle(),
      photos: [rerunPhoto],
      assetMap: rerunAssetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "in_place_rename",
        createByPlayerFolders: false,
        writeXmpSidecars: false,
        writeCsvManifest: false,
      },
    });

    expect(canonFolder.files.has(expectedRenamed)).toBe(true);
    expect(canonFolder.removeLog).toEqual([]);
  });

  it("patches Canon-style XMP metadata in place via createWritable({ keepExistingData: true }) without reading or rewriting image scan bytes", async () => {
    const cameraInitialXmp = padXmpPacketToByteLength(
      '<?xpacket begin="\uFEFF" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating>0</xmp:Rating></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>',
      2_529,
    )!;
    const cameraXmpString = new TextDecoder().decode(cameraInitialXmp);

    // Build a 512 KB JPEG with Canon's 2,529-byte writable XMP slot + 500 KB compressed scan payload
    const builtCanon = buildSyntheticCanonJpeg({
      existingXmpXml: cameraXmpString,
      scanPayloadSize: 500_000,
    });
    const fullCanonJpeg = builtCanon.jpegBytes;
    const scanStartOffset =
      fullCanonJpeg.byteLength - builtCanon.scanAndEoiBytes.byteLength;

    const handle = new MockFileHandle("0Q2A8500.JPG", fullCanonJpeg);
    const photo = makePhotoRecord({
      id: "canon-inplace-1",
      fileName: "0Q2A8500.JPG",
      finalScore: 95,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      starRating: 5,
      matchedPlayers: [
        {
          team: "Sno-King Jr. Thunderbirds 14UAA",
          jerseyNumber: "14",
          playerName: "Claire Tremblay",
          confidence: 0.98,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
    });

    const xmp1 = generateXmpPacket(photo, true);
    const res1 = await updateJpegMetadataInPlace(
      handle as unknown as FileSystemFileHandle,
      xmp1,
    );

    expect(res1.strategy).toBe("in_place_xmp_patch");
    expect(res1.modified).toBe(true);
    expect(res1.bytesWritten).toBe(2_529);
    // Only <= 64 KB header slice was read; full 500 KB file.arrayBuffer() was NEVER called!
    expect(res1.bytesRead).toBeLessThanOrEqual(65_536);
    expect(handle.fullFileArrayBufferReads).toBe(0);
    expect(handle.createWritableOptionsLog).toEqual([
      { keepExistingData: true },
    ]);
    expect(handle.writeCalls).toHaveLength(1);
    expect(handle.writeCalls[0].isPositioned).toBe(true);
    expect(handle.writeCalls[0].position).toBeGreaterThan(2);
    expect(handle.writeCalls[0].byteLength).toBe(2_529);

    // Total file size & compressed scan bytes are 100% unchanged
    const updatedBytes = handle.getRawBytes();
    expect(updatedBytes.byteLength).toBe(fullCanonJpeg.byteLength);
    expect(updatedBytes.subarray(scanStartOffset)).toEqual(
      fullCanonJpeg.subarray(scanStartOffset),
    );
    expect(new TextDecoder("latin1").decode(updatedBytes)).toContain(
      "Claire Tremblay",
    );

    // Re-running with identical XMP performs ZERO writes
    const resSame = await updateJpegMetadataInPlace(
      handle as unknown as FileSystemFileHandle,
      xmp1,
    );
    expect(resSame.strategy).toBe("unchanged");
    expect(resSame.modified).toBe(false);
    expect(resSame.bytesWritten).toBe(0);
    expect(handle.writeCalls).toHaveLength(1);

    // Updating starRating / rank patches ONLY the 2,529-byte XMP slot again
    const xmp2 = generateXmpPacket(
      { ...photo, starRating: 4, selectionRank: 3 },
      true,
    );
    const res2 = await updateJpegMetadataInPlace(
      handle as unknown as FileSystemFileHandle,
      xmp2,
    );
    expect(res2.strategy).toBe("in_place_xmp_patch");
    expect(res2.bytesWritten).toBe(2_529);
    expect(handle.fullFileArrayBufferReads).toBe(0);
    expect(handle.writeCalls).toHaveLength(2);
  });

  it("splices a 4 KB writable XMP header once when no XMP exists, then patches in place on subsequent updates", async () => {
    const noXmpBase = buildSyntheticCanonJpeg();
    const extraScan = new Uint8Array(200_000).fill(0x42);
    const prefix = noXmpBase.jpegBytes.subarray(
      0,
      noXmpBase.jpegBytes.byteLength - 2,
    );
    const bareJpeg = new Uint8Array(
      prefix.byteLength + extraScan.byteLength + 2,
    );
    bareJpeg.set(prefix, 0);
    bareJpeg.set(extraScan, prefix.byteLength);
    bareJpeg[bareJpeg.byteLength - 2] = 0xff;
    bareJpeg[bareJpeg.byteLength - 1] = 0xd9;

    const handle = new MockFileHandle("IMG_9001.JPG", bareJpeg);
    const photo = makePhotoRecord({ id: "bare-1", starRating: 3 });

    const firstUpdate = await updateJpegMetadataInPlace(
      handle as unknown as FileSystemFileHandle,
      generateXmpPacket(photo, true),
    );
    expect(firstUpdate.strategy).toBe("header_splice");
    expect(handle.fullFileArrayBufferReads).toBe(0);

    // Second update with new rating hits the fast 4,096-byte in-place patch!
    handle.writeCalls.length = 0;
    const secondUpdate = await updateJpegMetadataInPlace(
      handle as unknown as FileSystemFileHandle,
      generateXmpPacket({ ...photo, starRating: 5, selectionRank: 2 }, true),
    );
    expect(secondUpdate.strategy).toBe("in_place_xmp_patch");
    expect(secondUpdate.bytesWritten).toBe(4_096);
    expect(handle.fullFileArrayBufferReads).toBe(0);
    expect(handle.writeCalls).toEqual([
      {
        position: expect.any(Number),
        byteLength: 4_096,
        isPositioned: true,
      },
    ]);
  });

  it("uses native FileSystemFileHandle.move() and supports metadata-only updates without rewriting JPEG or CR3 bytes", async () => {
    const cardDir = new MockDirectoryHandle("EOS_LOCAL_WORK");
    const dcim = (await cardDir.getDirectoryHandle("DCIM", {
      create: true,
    })) as unknown as MockDirectoryHandle;
    const canonFolder = (await dcim.getDirectoryHandle("100EOS7D", {
      create: true,
    })) as unknown as MockDirectoryHandle;

    const cameraXmp = new TextDecoder().decode(
      padXmpPacketToByteLength(
        '<?xpacket begin="\uFEFF" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"/></x:xmpmeta><?xpacket end="w"?>',
        2_529,
      )!,
    );
    const canonJpeg = buildSyntheticCanonJpeg({
      existingXmpXml: cameraXmp,
      scanPayloadSize: 250_000,
    }).jpegBytes;

    const fakeCr3Bytes = new Uint8Array(400_000).fill(0x55);
    const jpgHandle = new MockFileHandle("IMG_5001.JPG", canonJpeg).attachNativeMove(
      canonFolder,
    );
    const cr3Handle = new MockFileHandle(
      "IMG_5001.CR3",
      fakeCr3Bytes,
    ).attachNativeMove(canonFolder);
    canonFolder.files.set("IMG_5001.JPG", jpgHandle);
    canonFolder.files.set("IMG_5001.CR3", cr3Handle);

    const photo = makePhotoRecord({
      id: "p-move-1",
      stemKey: "DCIM/100EOS7D/IMG_5001",
      fileName: "IMG_5001.JPG",
      rawFileName: "IMG_5001.CR3",
      relativePath: "DCIM/100EOS7D/IMG_5001.JPG",
      finalScore: 96,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      starRating: 4,
      matchedPlayers: [
        {
          team: "Sno-King Jr. Thunderbirds 14UAA",
          jerseyNumber: "14",
          playerName: "Claire Tremblay",
          confidence: 0.99,
          isTargetTeam: true,
          isPrimary: true,
        },
      ],
    });

    const assetMap = new Map<string, DiscoveredAsset>([
      [
        "p-move-1",
        {
          id: "p-move-1",
          stemKey: "DCIM/100EOS7D/IMG_5001",
          fileName: "IMG_5001.JPG",
          relativePath: "DCIM/100EOS7D/IMG_5001.JPG",
          jpegHandle: jpgHandle as unknown as FileSystemFileHandle,
          rawHandle: cr3Handle as unknown as FileSystemFileHandle,
          rawFileName: "IMG_5001.CR3",
          fileSize: canonJpeg.byteLength,
          lastModified: 1_735_600_000_000,
        },
      ],
    ]);

    // Step 1: Pure metadata-only in-place update (renameWithRankAndPlayer: false)
    const metaOnlySummary = await exportPhotosToFinder({
      targetDirHandle: cardDir.asHandle(),
      sourceDirHandle: cardDir.asHandle(),
      photos: [photo],
      assetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "in_place_rename",
        renameWithRankAndPlayer: false,
        includeRaw: true,
        createByPlayerFolders: false,
        writeXmpSidecars: false,
        writeCsvManifest: false,
      },
    });

    expect(metaOnlySummary.exportedPhotos).toBe(1);
    expect(metaOnlySummary.modifiedJpegs).toBe(1);
    expect(metaOnlySummary.copiedFiles).toBe(0);
    expect(canonFolder.files.has("IMG_5001.JPG")).toBe(true);
    expect(canonFolder.moveLog).toEqual([]);
    expect(canonFolder.removeLog).toEqual([]);
    expect(jpgHandle.writeCalls).toHaveLength(1);
    expect(jpgHandle.writeCalls[0].byteLength).toBe(2_529);
    expect(jpgHandle.fullFileArrayBufferReads).toBe(0);
    expect(cr3Handle.writeCalls).toHaveLength(0);
    expect(cr3Handle.fullFileArrayBufferReads).toBe(0);

    // Step 2: Update rating + rename in place via native FileSystemFileHandle.move()
    const renamedSummary = await exportPhotosToFinder({
      targetDirHandle: cardDir.asHandle(),
      sourceDirHandle: cardDir.asHandle(),
      photos: [{ ...photo, starRating: 5 }],
      assetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "in_place_rename",
        renameWithRankAndPlayer: true,
        includeRaw: true,
        createByPlayerFolders: false,
        writeXmpSidecars: false,
        writeCsvManifest: false,
      },
    });

    const expectedJpg = "[R0001_S96_#14-Claire-Tremblay]_IMG_5001.JPG";
    const expectedCr3 = "[R0001_S96_#14-Claire-Tremblay]_IMG_5001.CR3";
    expect(renamedSummary.exportedPhotos).toBe(1);
    expect(renamedSummary.modifiedJpegs).toBe(1);
    expect(renamedSummary.copiedFiles).toBe(0);
    expect(canonFolder.moveLog).toEqual([
      { from: "IMG_5001.JPG", to: expectedJpg },
      { from: "IMG_5001.CR3", to: expectedCr3 },
    ]);
    expect(canonFolder.removeLog).toEqual([]);
    expect(canonFolder.files.has(expectedJpg)).toBe(true);
    expect(canonFolder.files.has(expectedCr3)).toBe(true);
    expect(jpgHandle.writeCalls).toHaveLength(2);
    expect(jpgHandle.writeCalls[1].byteLength).toBe(2_529);
    expect(cr3Handle.writeCalls).toHaveLength(0);
    expect(cr3Handle.fullFileArrayBufferReads).toBe(0);
  });

  it("migrates the original single slider but drops the split frame weight even with player focus set to zero", () => {
    const restored = restoreScoringWeights({ sharpness: 78, faceEyes: 10 });
    expect(restored).toEqual({ ...DEFAULT_SCORING_WEIGHTS, playerSharpness: 78, faceEyes: 10 });
    expect(restoreScoringWeights(restored)).toEqual(restored);
    expect(restoreScoringWeights({ sharpness: 0 }).playerSharpness).toBe(0);
    expect(restoreScoringWeights({ sharpness: 80, playerSharpness: 0 })).toEqual({
      ...DEFAULT_SCORING_WEIGHTS, playerSharpness: 0,
    });
    expect(restoreScoringWeights({ sharpness: DEFAULT_SCORING_WEIGHTS.playerSharpness })).toEqual(DEFAULT_SCORING_WEIGHTS);
  });

  it("reopens old frame rejections for pose analysis without clearing player rejections", async () => {
    const frame = makePhotoRecord({ id: "frame", sessionId: "legacy", stageStatus: "rejected_blur", layer2: null, layer3: null });
    const player = makePhotoRecord({ id: "player", sessionId: "legacy", stageStatus: "rejected_blur" });
    const oldMetrics = { ...frame.layer1!, sharpnessScore: 9, globalSharpnessScore: 15, technicalQuality: 10, isBlurry: true };
    frame.layer1 = oldMetrics;
    const playerMetrics = { ...oldMetrics, isBlurry: false };
    player.layer1 = playerMetrics;
    await savePhotosBatch([frame, player]);
    const photos = await loadSessionPhotos("legacy");
    const restored = photos.find((p) => p.id === "frame")!;
    expect(restored.stageStatus).toBe("layer1_passed");
    expect(restored.layer1!.technicalQuality).toBeGreaterThan(70);
    expect(restored.layer1).not.toHaveProperty("sharpnessScore");
    expect(photos.find((p) => p.id === "player")?.stageStatus).toBe("rejected_blur");
    await clearSession("legacy");
  });

  it("restores old manual labels without leaving a stale match when the assignment is cleared", async () => {
    const team = "Sno-King Jr. Thunderbirds 14UAA";
    const photo = makePhotoRecord({
      id: "legacy-label", sessionId: "legacy-label", layer3: null,
      manualJerseyNumber: "14",
      matchedPlayers: [{
        team, jerseyNumber: "14", playerName: "Sample player",
        isPrimary: true, isTargetTeam: true, confidence: 1,
      }],
    });
    try {
      await savePhotosBatch([photo]);
      const [restored] = await loadSessionPhotos(photo.sessionId);
      expect(restored?.manualPlayerName).toBe("Sample player");
      const result = scoreAndRankAllPhotos(
        [{ ...restored!, manualJerseyNumber: null, manualPlayerName: null }],
        DEFAULT_SCORING_WEIGHTS, [], DEFAULT_PORTFOLIO_CONFIG, team,
      );
      expect(result.photos[0]?.matchedPlayers).toEqual([]);
    } finally {
      await clearSession(photo.sessionId);
    }
  });

  it("persists and clears session checkpoints, blobs, handles, and settings via storage helpers", async () => {
    await clearSession();

    await saveSessionMeta({
      id: "sess-a",
      name: "Game 1",
      sourceFolderName: "EOS_DIGITAL",
      totalPhotos: 2,
      selectedCount: 1,
      phase: "complete",
      createdAtMs: 1_000,
      updatedAtMs: 2_000,
    });
    await saveSessionMeta({
      id: "sess-b",
      name: "Game 2",
      sourceFolderName: "EOS_DIGITAL_2",
      totalPhotos: 1,
      selectedCount: 1,
      phase: "layer2_pose",
      createdAtMs: 3_000,
      updatedAtMs: 5_000,
    });

    const latest = await loadLatestSessionMeta();
    expect(latest?.id).toBe("sess-b");

    const p1 = makePhotoRecord({ id: "sa-1", sessionId: "sess-a" });
    const p2 = makePhotoRecord({ id: "sb-1", sessionId: "sess-b" });
    await savePhotosBatch([p1, p2]);

    await savePhotoThumbnail("sa-1", new Blob(["thumb-a"]));
    await saveAnalysisPreview("sa-1", new Blob(["preview-a"]));

    expect((await loadSessionPhotos("sess-a")).map((p) => p.id)).toEqual([
      "sa-1",
    ]);
    expect(await (await loadPhotoThumbnail("sa-1"))?.text()).toBe("thumb-a");
    expect(await (await loadAnalysisPreview("sa-1"))?.text()).toBe("preview-a");

    const mockDir = new MockDirectoryHandle("EOS_DIGITAL");
    await saveDirectoryHandle("source", mockDir.asHandle());
    expect((await loadDirectoryHandle("source"))?.name).toBe("EOS_DIGITAL");

    expect((await loadUserSettings()).backgroundBlur).toBe("off");
    await saveUserSettings({ pipelineConfig: { ...DEFAULT_PIPELINE_CONFIG, burstGapMs: 450 } });
    expect((await loadUserSettings()).pipelineConfig.burstGapMs).toBe(800);
    await saveUserSettings({ pipelineConfig: { ...DEFAULT_PIPELINE_CONFIG, burstGapMs: 600 } });
    expect((await loadUserSettings()).pipelineConfig.burstGapMs).toBe(600);
    await saveUserSettings({ pipelineConfig: DEFAULT_PIPELINE_CONFIG });
    await saveUserSettings({ backgroundBlur: "auto" });
    const updatedSettings = await saveUserSettings({
      scoringWeights: {
        playerSharpness: 30,
        faceEyes: 30,
        movement: 15,
        framing: 15,
        editorial: 10,
      },
    });
    expect(updatedSettings.scoringWeights.playerSharpness).toBe(30);
    expect((await loadUserSettings()).scoringWeights).toEqual(updatedSettings.scoringWeights);
    expect((await loadUserSettings()).backgroundBlur).toBe("auto");
    await saveUserSettings({ backgroundBlur: "off" });

    await clearSession("sess-a");
    expect(await loadSessionPhotos("sess-a")).toEqual([]);
    expect(await loadPhotoThumbnail("sa-1")).toBeNull();
    expect(await loadAnalysisPreview("sa-1")).toBeNull();
    expect((await loadSessionPhotos("sess-b")).map((p) => p.id)).toEqual([
      "sb-1",
    ]);
  });

  it("scopes IndexedDB database names with repo prefix for GitHub Pages origin isolation", () => {
    expect(STUDIO_DB_NAME).toBe("hockey-pic:studio-v1");
    expect(resolveRepoSlug("/")).toBe("hockey-pic");
    expect(resolveRepoSlug("/index.html")).toBe("hockey-pic");
    expect(resolveRepoSlug("/hockey-pic/")).toBe("hockey-pic");
    expect(resolveRepoSlug("/hockey-pic/index.html")).toBe("hockey-pic");
    expect(resolveRepoSlug("/Hockey-Pic-14UAA/gallery")).toBe(
      "hockey-pic-14uaa",
    );

    expect(resolveRepoStoragePrefix("/hockey-pic/")).toBe("hockey-pic:");
    expect(resolveRepoStoragePrefix("/other-repo/")).toBe("other-repo:");
    expect(resolveStudioDbName("/hockey-pic/")).toBe("hockey-pic:studio-v1");
    expect(resolveStudioDbName("/other-repo/")).toBe("other-repo:studio-v1");
    expect(scopedStorageKey("source", "/hockey-pic/")).toBe("hockey-pic:source");
    expect(scopedStorageKey("hockey-pic:source", "/hockey-pic/")).toBe("hockey-pic:source");
  });

  it("moves legacy localStorage preferences into IndexedDB and removes this deployment's keys", async () => {
    const backing = new Map<string, string>([
      ["hockey-pic:review-auto-advance", "off"],
      ["hockey-pic:stage-speeds", JSON.stringify({ pose: 3 })],
      ["hockey-pic:onedrive-upload-vault", "x"],
      ["other-repo:theme", "dark"],
    ]);
    const prevDesc = Object.getOwnPropertyDescriptor(globalThis, "localStorage");
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      writable: true,
      value: {
        get length() { return backing.size; },
        key: (i: number) => [...backing.keys()][i] ?? null,
        getItem: (k: string) => backing.get(k) ?? null,
        removeItem: (k: string) => { backing.delete(k); },
      },
    });
    try {
      await migrateLegacyLocalStorage();
      expect(await loadPreference("review-auto-advance")).toBe(false);
      expect(await loadPreference("stage-speeds")).toEqual({ pose: 3 });
      expect([...backing.keys()]).toEqual(["other-repo:theme"]);
    } finally {
      if (prevDesc) Object.defineProperty(globalThis, "localStorage", prevDesc);
      else Reflect.deleteProperty(globalThis, "localStorage");
    }
  });

  it("clears only this deployment's IndexedDB databases", () => {
    const loc = { hostname: "pelikhan.github.io", pathname: "/hockey-pic/" };
    expect(isOwnDatabase("hockey-pic:studio-v1", loc)).toBe(true);
    expect(isOwnDatabase("pelikhan__hockey-pic:idb:learning-v1", loc)).toBe(true);
    expect(isOwnDatabase("pelikhan__hockey-pic:idb:models-v1", loc)).toBe(true);
    expect(isOwnDatabase("cracktro:studio-v1", loc)).toBe(false);
    expect(isOwnDatabase("pelikhan__cracktro:idb:models-v1", loc)).toBe(false);
  });
});

describe("Update EXIF", () => {
  it("updates file details without replacing newer analysis with the gallery snapshot", async () => {
    const snapshot = makePhotoRecord({ id: "mid-run", sessionId: "saving", layer3: null });
    const checkpoint = makePhotoRecord({ id: snapshot.id, sessionId: snapshot.sessionId });
    await savePhotosBatch([checkpoint]);
    await saveFileIdentity(snapshot, {
      photoId: snapshot.id,
      fileSize: 5_000_000,
      lastModified: snapshot.lastModified + 60_000,
    });
    const [saved] = await loadSessionPhotos(snapshot.sessionId);
    expect(saved).toMatchObject({
      layer3: checkpoint.layer3,
      fileSize: 5_000_000,
      cameraLastModified: snapshot.lastModified,
      lastModified: snapshot.lastModified + 60_000,
    });
  });

  const FILE_TIME = 1_735_600_000_000;
  const CAMERA_XMP = `<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating>0</xmp:Rating></rdf:Description></rdf:RDF></x:xmpmeta>${" ".repeat(4096)}<?xpacket end="w"?>`;
  const LIGHTROOM_XMP = CAMERA_XMP.replace(
    "</xmp:Rating>",
    '</xmp:Rating><crs:Exposure2012 xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/">+0.35</crs:Exposure2012>',
  );

  const makeFile = (id: string, existingXmpXml = CAMERA_XMP, exifTiff?: Uint8Array) => {
    const jpeg = buildSyntheticCanonJpeg({ existingXmpXml, exifTiff });
    const handle = new MockFileHandle(`${id}.JPG`, jpeg.jpegBytes);
    const photo = makePhotoRecord({
      id,
      fileName: `${id}.JPG`,
      fileSize: jpeg.jpegBytes.byteLength,
      selectedForGame: true,
      selectionRank: 1,
      finalScore: 90,
    });
    const asset = {
      id,
      relativePath: `DCIM/${id}.JPG`,
      fileSize: photo.fileSize,
      lastModified: FILE_TIME,
      jpegHandle: handle as unknown as FileSystemFileHandle,
    } as DiscoveredAsset;
    return { id, handle, photo, asset, scan: jpeg.scanAndEoiBytes, exifSegment: jpeg.exifSegment };
  };
  type TestFile = ReturnType<typeof makeFile>;
  const save = (files: TestFile[], options: { signal?: AbortSignal; onFile?: (id: string) => void } = {}) =>
    saveMetadataToOriginals({
      photos: files.map((f) => f.photo),
      assetMap: new Map(files.map((f) => [f.id, f.asset])),
      signal: options.signal,
      onProgress: (_progress, savedFile) => savedFile && options.onFile?.(savedFile.photoId),
    });
  const failToWrite = (file: TestFile) => {
    file.handle.createWritable = async () => {
      throw new Error("card is locked");
    };
    return file;
  };

  it("writes the rating into the original and keeps its name and image data", async () => {
    const file = makeFile("a");
    expect(await save([file])).toMatchObject({ saved: 1, failedFiles: [] });
    expect(file.handle.name).toBe("a.JPG");
    expect(file.handle.getText()).toContain('xmp:Rating="5"');
    expect(file.handle.getRawBytes().slice(-file.scan.byteLength)).toEqual(file.scan);

    expect(await save([file])).toMatchObject({ saved: 0, unchanged: 1 });
  });

  it("preserves a filesystem-only time on reimport and repeated saves", async () => {
    const file = makeFile("filesystem");
    file.handle.incrementMtimeOnWrite = true;
    const before = await inspectPhotoContainer(await file.handle.getFile(), file.handle.name);
    expect(before.exif.captureTimeMs).toBeNull();
    let updatedFile: { fileSize: number; lastModified: number } | null = null;
    expect(await saveMetadataToOriginals({
      photos: [file.photo],
      assetMap: new Map([[file.id, file.asset]]),
      onProgress: (_, saved) => { if (saved) updatedFile = saved; },
    })).toMatchObject({ saved: 1 });
    expect(updatedFile).toMatchObject({ lastModified: FILE_TIME + 10_000 });
    const reopened = await inspectPhotoContainer(await file.handle.getFile(), file.handle.name);
    expect(reopened.exif.captureTime).toMatchObject({
      timestampMs: FILE_TIME,
      source: "preserved_original",
      preservedSource: "filesystem",
      originalFileModifiedTimeMs: FILE_TIME,
      precisionMs: null,
    });
    expect(file.handle.getRawBytes().slice(-file.scan.byteLength)).toEqual(file.scan);
    file.asset.fileSize = file.handle.getRawBytes().length;
    file.asset.lastModified = FILE_TIME + 10_000;
    file.photo.cameraLastModified = FILE_TIME;
    expect(await save([file])).toMatchObject({ unchanged: 1 });
    expect((await file.handle.getFile()).lastModified).toBe(FILE_TIME + 10_000);
    expect(file.handle.getText().match(/hp:OriginalCaptureTimeMs=/g)).toHaveLength(1);
  });

  it("retains camera XMP dates in attribute and element form when resizing the packet", async () => {
    const cameraXmp = `<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreateDate="2026-12-31T18:42:12.08+05:30"><xmp:MetadataDate>2027-01-01T10:00:00Z</xmp:MetadataDate></rdf:Description></rdf:RDF></x:xmpmeta>`;
    const file = makeFile("dates", cameraXmp);
    const before = await inspectPhotoContainer(await file.handle.getFile(), file.handle.name);
    expect(before.exif.captureTime).toMatchObject({
      timestampMs: Date.UTC(2026, 11, 31, 13, 12, 12, 80),
      source: "xmp_original",
      precisionMs: 10,
    });
    expect(await save([file])).toMatchObject({ saved: 1 });
    expect(file.handle.getText()).toContain('xmp:CreateDate="2026-12-31T18:42:12.08+05:30"');
    expect(file.handle.getText()).toContain('xmp:MetadataDate="2027-01-01T10:00:00Z"');
    const after = await inspectPhotoContainer(await file.handle.getFile(), file.handle.name);
    expect(after.exif.captureTime).toEqual(before.exif.captureTime);
    expect(file.handle.getRawBytes().slice(-file.scan.byteLength)).toEqual(file.scan);
    file.asset.fileSize = file.handle.getRawBytes().byteLength;
    expect(await save([file])).toMatchObject({ unchanged: 1 });
  });

  it("preserves camera EXIF fractions, offsets and burst order after repeated writes and copying", async () => {
      const cameraTiff = (fraction: string) => {
        const entries: Array<[number, string]> = [
          [0x9003, "2026:12:31 18:42:12"], [0x9291, fraction], [0x9011, "+05:30"],
        ];
        const encoded = entries.map(([, value]) => new TextEncoder().encode(`${value}\0`));
        const dataStart = 8 + 2 + entries.length * 12 + 4;
        const bytes = new Uint8Array(dataStart + encoded.reduce((sum, value) => sum + value.length, 0));
        const view = new DataView(bytes.buffer);
        bytes.set([0x49, 0x49]);
        view.setUint16(2, 42, true);
        view.setUint32(4, 8, true);
        view.setUint16(8, entries.length, true);
        let dataOffset = dataStart;
        entries.forEach(([tag], index) => {
          const pos = 10 + index * 12, value = encoded[index]!;
          view.setUint16(pos, tag, true);
          view.setUint16(pos + 2, 2, true);
          view.setUint32(pos + 4, value.length, true);
          if (value.length <= 4) bytes.set(value, pos + 8);
          else {
            view.setUint32(pos + 8, dataOffset, true);
            bytes.set(value, dataOffset);
            dataOffset += value.length;
          }
        });
        return bytes;
      };
      const files = ["08", "18", "28"].map((fraction, index) =>
        makeFile(`IMG_000${index + 1}`, CAMERA_XMP, cameraTiff(fraction)));
      const initial = await Promise.all(files.map(async (file) => ({
        ...file.photo,
        exif: (await inspectPhotoContainer(await file.handle.getFile(), file.handle.name)).exif,
      })));
      const beforeGroups = reconstructBursts(initial).map((group) => group.map((photo) => photo.id));
      for (const file of files) {
        file.handle.incrementMtimeOnWrite = true;
        expect(await save([file])).toMatchObject({ saved: 1 });
        file.asset.fileSize = file.handle.getRawBytes().length;
        file.asset.lastModified = FILE_TIME + 10_000;
        file.photo.cameraLastModified = FILE_TIME;
        file.photo.selectedForGame = false;
        file.photo.operatorDecision = "reject";
        expect(await save([file])).toMatchObject({ saved: 1 });
        expect(file.handle.getRawBytes().subarray(2, 2 + file.exifSegment.length)).toEqual(file.exifSegment);
        expect(file.handle.getRawBytes().slice(-file.scan.byteLength)).toEqual(file.scan);
      }
      const reimported = await Promise.all(files.map(async (file) => {
        const copy = new File([new Uint8Array(file.handle.getRawBytes())], file.handle.name, { lastModified: FILE_TIME + 86_400_000 });
        return { ...file.photo, lastModified: copy.lastModified, exif: (await inspectPhotoContainer(copy, copy.name)).exif };
      }));
      expect(reimported.map((photo) => photo.exif.captureTime))
        .toEqual(initial.map((photo) => photo.exif.captureTime));
      expect(reconstructBursts(reimported).map((group) => group.map((photo) => photo.id))).toEqual(beforeGroups);
  });

  it("does not overwrite third-party edits added to a Hockey Pic XMP packet", async () => {
    const file = makeFile("thirdparty", CAMERA_XMP.replace(
      "<x:xmpmeta ", '<x:xmpmeta x:xmptk="Hockey Pic Studio 2.0" ',
    ).replace("</rdf:Description>", '<crs:Exposure2012>+0.35</crs:Exposure2012></rdf:Description>'));
    const before = file.handle.getRawBytes();
    expect(await save([file])).toMatchObject({ skippedOtherEdits: 1, saved: 0 });
    expect(file.handle.getRawBytes()).toEqual(before);
  });

  it("does not replace XMP with a conflicting namespace or structured capture date", async () => {
    const conflicting = makeFile("namespace", CAMERA_XMP.replace(
      'xmlns:xmp="http://ns.adobe.com/xap/1.0/"', 'xmlns:xmp="https://example.com/other/"',
    ));
    const structured = makeFile("structured", CAMERA_XMP.replace(
      "<xmp:Rating>0</xmp:Rating>",
      '<xmp:CreateDate rdf:parseType="Resource"><rdf:value>2026-12-31</rdf:value></xmp:CreateDate>',
    ));
    const before = [conflicting, structured].map((file) => file.handle.getRawBytes());
    await expect(inspectPhotoContainer(await structured.handle.getFile(), structured.handle.name)).resolves.toBeDefined();
    const result = await save([conflicting, structured]);
    expect(result).toMatchObject({ saved: 0, skippedOtherEdits: 1, failedFiles: ["structured.JPG"] });
    expect([conflicting, structured].map((file) => file.handle.getRawBytes())).toEqual(before);
  });

  it("skips photos without a JPEG and photos edited in another app", async () => {
    const raw = makeFile("raw");
    raw.asset.jpegHandle = undefined;
    const edited = makeFile("edited", LIGHTROOM_XMP);
    const before = edited.handle.getRawBytes();
    expect(await save([raw, edited])).toMatchObject({
      saved: 0,
      skippedNoJpeg: 1,
      skippedOtherEdits: 1,
      failedFiles: [],
    });
    expect(edited.handle.getRawBytes()).toEqual(before);
  });

  it("continues after one failure and gives up after three in a row", async () => {
    const one = await save([failToWrite(makeFile("a")), makeFile("b")]);
    expect(one).toMatchObject({ saved: 1, failedFiles: ["a.JPG"], error: null });

    const last = makeFile("d");
    const three = await save([...["a", "b", "c"].map((id) => failToWrite(makeFile(id))), last]);
    expect(three.failedFiles).toHaveLength(3);
    expect(three.error).toContain("card is locked");
    expect(last.handle.createWritableOptionsLog).toHaveLength(0);
  });

  it("does not write to a different file with the same path", async () => {
    const file = makeFile("a");
    file.asset.fileSize += 1;
    expect(await save([file])).toMatchObject({ saved: 0, failedFiles: ["a.JPG"] });
    expect(file.handle.createWritableOptionsLog).toHaveLength(0);
  });

  it("stops between files and reports the finished ones", async () => {
    const controller = new AbortController();
    const saved: string[] = [];
    const summary = await save([makeFile("a"), makeFile("b")], {
      signal: controller.signal,
      onFile: (id) => {
        saved.push(id);
        controller.abort();
      },
    });
    expect(summary).toMatchObject({ saved: 1, stopped: true });
    expect(saved).toEqual(["a"]);
  });

  it("updates a photo that was saved earlier and is no longer selected", async () => {
    const file = makeFile("a");
    await save([file]);
    const flagged: PhotoRecord = {
      ...file.photo,
      cameraLastModified: FILE_TIME,
      selectedForGame: false,
      selectionRank: null,
      operatorDecision: "reject",
    };
    const neverSaved = { ...flagged, id: "b", cameraLastModified: undefined };
    expect(photosToSave([flagged, neverSaved])).toEqual([flagged]);
    await save([{ ...file, photo: flagged }]);
    expect(file.handle.getText()).toContain('xmp:Rating="1"');
    expect(file.handle.getText()).not.toContain("Selected-Top-200");
  });
});
