import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type DiscoveredAsset,
  type ExifMetadata,
  type FramingType,
  type HockeyAction,
  type PhotoRecord,
} from "../src/types";
import {
  propagateCrossFrameHockeyIdentities,
  selectBurstIdentityAnchorCandidates,
} from "../src/pipeline/identityPropagation";
import {
  DEFAULT_14UAA_ROSTER_CSV,
  normalizeJerseyNumber,
  normalizeTeamName,
  parseRosterCsv,
  resolvePhotoPlayers,
  serializeRosterCsv,
  teamsFuzzyMatch,
} from "../src/lib/roster";
import { computePhotoScores, scoreAndRankAllPhotos } from "../src/lib/portfolioRanker";
import {
  extractLargestEmbeddedJpeg,
  formatFinderFileName,
  generateResultsCsv,
  generateXmpPacket,
  injectXmpIntoJpeg,
  exportPhotosToFinder,
  stripFinderPrefix,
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
  readScopedLocalStorage,
  removeScopedLocalStorage,
  resolveRepoSlug,
  resolveRepoStoragePrefix,
  resolveStudioDbName,
  saveAnalysisPreview,
  saveDirectoryHandle,
  savePhotosBatch,
  savePhotoThumbnail,
  saveSessionMeta,
  saveUserSettings,
  scopedStorageKey,
  writeScopedLocalStorage,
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
            sharpnessScore: 78,
            globalSharpnessScore: 64,
            backgroundBlurRatio: 1.4,
            opticalMotionScore: 72,
            exposureScore: 84,
            technicalQuality: 80,
            dHashHex: "8f7e6d5c4b3a2910",
            dominantSwatchHex: "#1b2d59",
            isBlurry: false,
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
    manualJerseyNumber: overrides.manualJerseyNumber ?? null,
    manualPlayerName: overrides.manualPlayerName ?? null,
    operatorDecision: overrides.operatorDecision ?? "auto",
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
  scanPayloadSize?: number;
}): {
  jpegBytes: Uint8Array;
  exifSegment: Uint8Array;
  scanAndEoiBytes: Uint8Array;
} {
  const encoder = new TextEncoder();
  const exifText = options?.exifTag ?? "Canon EOS R6m2 | 1/1250s f/2.8 ISO3200";
  const exifBody = encoder.encode(`Exif\0\0II*\0${exifText}`);
  const exifSegment = buildMarkerSegment(0xe1, exifBody);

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

  constructor(
    public readonly name: string,
    initialBytes: Uint8Array = new Uint8Array(0),
  ) {
    this.bytes = initialBytes.slice();
  }

  getRawBytes(): Uint8Array {
    return this.bytes.slice();
  }

  getText(): string {
    return new TextDecoder().decode(this.bytes);
  }

  async getFile(): Promise<File> {
    return new File([this.bytes.slice()], this.name, {
      lastModified: 1_735_600_000_000,
    });
  }

  async createWritable(): Promise<FileSystemWritableFileStream> {
    const chunks: Uint8Array[] = [];
    let closed = false;
    const commit = (next: Uint8Array) => {
      this.bytes = next;
    };

    const stream = {
      write: async (data: unknown) => {
        if (closed) {
          throw new Error("Stream already closed");
        }
        if (typeof data === "string") {
          chunks.push(new TextEncoder().encode(data));
        } else if (data instanceof Uint8Array) {
          chunks.push(data.slice());
        } else if (data instanceof ArrayBuffer) {
          chunks.push(new Uint8Array(data).slice());
        } else if (ArrayBuffer.isView(data)) {
          chunks.push(
            new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice(),
          );
        } else if (data instanceof Blob) {
          chunks.push(new Uint8Array(await data.arrayBuffer()));
        } else {
          throw new Error("Unsupported write chunk");
        }
      },
      close: async () => {
        closed = true;
        const total = chunks.reduce((acc, c) => acc + c.byteLength, 0);
        const merged = new Uint8Array(total);
        let pos = 0;
        for (const c of chunks) {
          merged.set(c, pos);
          pos += c.byteLength;
        }
        commit(merged);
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
    throw new Error(`File not found: ${fileName}`);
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

describe("Roster CSV, Normalization & Fuzzy Player Resolution", () => {
  it("parses both DEFAULT_14UAA_ROSTER_CSV and Sno-King roster.example.csv cleanly", () => {
    const exampleCsv = readFileSync(
      resolve(process.cwd(), "roster.example.csv"),
      "utf-8",
    );
    const examplePlayers = parseRosterCsv(exampleCsv);
    expect(examplePlayers).toHaveLength(16);
    expect(examplePlayers[0].team).toContain("Sno-King");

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

    // Sprocket Sports tab-separated roster paste without a team column defaults to Sno-King 14UAA
    const sprocketPaste = "#\tName\tPos\n#14\tClaire Tremblay\tF\n31\tBrooke Halvorsen\tG\n";
    const sprocketParsed = parseRosterCsv(sprocketPaste);
    expect(sprocketParsed).toEqual([
      {
        team: "Sno-King Jr. Thunderbirds 14UAA",
        jerseyNumber: "14",
        playerName: "Claire Tremblay",
        position: "F",
      },
      {
        team: "Sno-King Jr. Thunderbirds 14UAA",
        jerseyNumber: "31",
        playerName: "Brooke Halvorsen",
        position: "G",
      },
    ]);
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
              sharpnessScore: 62,
              globalSharpnessScore: 55,
              backgroundBlurRatio: 1.2,
              opticalMotionScore: 58,
              exposureScore: 70,
              technicalQuality: 64,
              dHashHex: "1111222233334444",
              dominantSwatchHex: "#1b2d59",
              isBlurry: false,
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
              sharpnessScore: 61,
              globalSharpnessScore: 54,
              backgroundBlurRatio: 1.2,
              opticalMotionScore: 57,
              exposureScore: 70,
              technicalQuality: 63,
              dHashHex: "2222333344445555",
              dominantSwatchHex: "#1b2d59",
              isBlurry: false,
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
              sharpnessScore: 58,
              globalSharpnessScore: 50,
              backgroundBlurRatio: 1.5,
              opticalMotionScore: 45,
              exposureScore: 68,
              technicalQuality: 60,
              dHashHex: "3333444455556666",
              dominantSwatchHex: "#1b2d59",
              isBlurry: false,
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
                sharpnessScore: baseQual,
                globalSharpnessScore: baseQual - 8,
                backgroundBlurRatio: 1.35,
                opticalMotionScore: 70 + ((b * 7) % 25),
                exposureScore: 82,
                technicalQuality: baseQual,
                dHashHex: "abcdef0123456789",
                dominantSwatchHex: "#1b2d59",
                isBlurry: false,
              },
              layer2: {
                playerCount: 2,
                primarySubjectBox: null,
                jerseyCropBox: null,
                eyeFocusBox: null,
                primaryKeypoints: null,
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
          sharpnessScore: 48,
          globalSharpnessScore: 45,
          backgroundBlurRatio: 1.0,
          opticalMotionScore: 30,
          exposureScore: 65,
          technicalQuality: 50,
          dHashHex: "fedcba9876543210",
          dominantSwatchHex: "#1b2d59",
          isBlurry: false,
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
          sharpnessScore: 99,
          globalSharpnessScore: 95,
          backgroundBlurRatio: 1.6,
          opticalMotionScore: 96,
          exposureScore: 95,
          technicalQuality: 98,
          dHashHex: "0011223344556677",
          dominantSwatchHex: "#1b2d59",
          isBlurry: false,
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
            sharpnessScore: sharp,
            globalSharpnessScore: sharp,
            backgroundBlurRatio: 1.0,
            opticalMotionScore: 40 + (idx % 30),
            exposureScore: 72,
            technicalQuality: sharp,
            dHashHex: "0123456789abcdef",
            dominantSwatchHex: "#cccccc",
            isBlurry: makeBlurry,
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
      (p) => p.stageStatus === "rejected_blur" || (p.layer1?.isBlurry ?? false),
    );
    const crispPhotos = output.photos.filter(
      (p) => p.stageStatus !== "rejected_blur" && !(p.layer1?.isBlurry ?? true),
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
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 10 },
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

  it("suppresses sharp empty dasher-board/QR frames (layer2 playerCount=0 / no_subject) strictly below real player frames", () => {
    const roster = parseRosterCsv(
      "team,jersey_number,player_name,position\nSno-King Jr. Thunderbirds 18UC,19,Alex Mercer,F\n",
    );

    const qrBoardPhoto = makePhotoRecord({
      id: "empty-qr-board",
      burstId: "b-qr",
      layer1: {
        width: 5472,
        height: 3648,
        sharpnessScore: 90.9,
        globalSharpnessScore: 88.2,
        backgroundBlurRatio: 1.8,
        opticalMotionScore: 48,
        exposureScore: 96,
        technicalQuality: 89,
        dHashHex: "abcdef0123456789",
        dominantSwatchHex: "#224466",
        isBlurry: false,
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
        sharpnessScore: 52,
        globalSharpnessScore: 44,
        backgroundBlurRatio: 3.1,
        opticalMotionScore: 55,
        exposureScore: 94,
        technicalQuality: 63,
        dHashHex: "1122334455667788",
        dominantSwatchHex: "#162850",
        isBlurry: false,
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
      [qrBoardPhoto, realPlayerPhoto],
      DEFAULT_SCORING_WEIGHTS,
      roster,
      { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 1 },
      "Sno-King Jr. Thunderbirds 18UC",
    );

    const rankedBoard = out.photos.find((p) => p.id === "empty-qr-board")!;
    const rankedSkater = out.photos.find((p) => p.id === "real-skater-19")!;
    expect(rankedBoard.finalScore).toBeLessThanOrEqual(24.5);
    expect(rankedSkater.finalScore).toBeGreaterThan(rankedBoard.finalScore);
    expect(out.selectedPhotos.map((p) => p.id)).toEqual(["real-skater-19"]);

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
          sharpnessScore: quality,
          globalSharpnessScore: quality,
          backgroundBlurRatio: 1.5,
          opticalMotionScore: quality,
          exposureScore: quality,
          technicalQuality: quality,
          dHashHex: "abcdef0123456789",
          dominantSwatchHex: "#1b2d59",
          isBlurry: false,
        },
        layer2: {
          playerCount: 1,
          primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.8, y2: 0.9 },
          jerseyCropBox: null,
          eyeFocusBox: null,
          primaryKeypoints: null,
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
  });

  it("rewards shallow-DOF telephoto isolation, avoids framing ceiling saturation, and reflects calibrated optical motion", () => {
    const baseLayer1 = {
      width: 5472,
      height: 3648,
      sharpnessScore: 78,
      globalSharpnessScore: 54,
      backgroundBlurRatio: 2.8,
      opticalMotionScore: 46,
      exposureScore: 95,
      technicalQuality: 80,
      dHashHex: "abcdef0123456789",
      dominantSwatchHex: "#1b2d59",
      isBlurry: false,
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
      layer1: { ...baseLayer1, backgroundBlurRatio: 4.5, opticalMotionScore: 68 },
      layer2: { ...baseLayer2, framingScore: 96 },
      layer3: null,
    });

    const sFlat = computePhotoScores(flat, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);
    const sIso = computePhotoScores(isolatedFast, DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG);

    // Background blur ratio > 2.75 continues differentiating telephoto isolation (up to +7)
    expect(sIso.sharpnessSubScore).toBeGreaterThan(sFlat.sharpnessSubScore + 2);
    // Whole-body framingScore=92 should not saturate to 100, preserving headroom vs framingScore=96
    expect(sFlat.framingSubScore).toBeLessThan(100);
    expect(sIso.framingSubScore).toBeGreaterThan(sFlat.framingSubScore);
    // Optical motion (panning + ice spray) meaningfully lifts movementSubScore
    expect(sIso.movementSubScore).toBeGreaterThan(sFlat.movementSubScore + 8);
    expect(sIso.finalScore).toBeGreaterThan(sFlat.finalScore);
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

    const updatedSettings = await saveUserSettings({
      scoringWeights: {
        sharpness: 30,
        faceEyes: 30,
        movement: 15,
        framing: 15,
        editorial: 10,
      },
    });
    expect(updatedSettings.scoringWeights.sharpness).toBe(30);
    expect((await loadUserSettings()).scoringWeights.faceEyes).toBe(30);

    await clearSession("sess-a");
    expect(await loadSessionPhotos("sess-a")).toEqual([]);
    expect(await loadPhotoThumbnail("sa-1")).toBeNull();
    expect(await loadAnalysisPreview("sa-1")).toBeNull();
    expect((await loadSessionPhotos("sess-b")).map((p) => p.id)).toEqual([
      "sb-1",
    ]);
  });

  it("scopes IndexedDB database names and localStorage keys with repo prefix for GitHub Pages origin isolation", () => {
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

    expect(scopedStorageKey("ui-filter", "/hockey-pic/")).toBe(
      "hockey-pic:ui-filter",
    );
    // Idempotent when already prefixed
    expect(scopedStorageKey("hockey-pic:ui-filter", "/hockey-pic/")).toBe(
      "hockey-pic:ui-filter",
    );
    expect(scopedStorageKey("ui-filter", "/other-repo/")).toBe(
      "other-repo:ui-filter",
    );

    const backingMap = new Map<string, string>();
    const prevDesc = Object.getOwnPropertyDescriptor(
      globalThis,
      "localStorage",
    );
    Object.defineProperty(globalThis, "localStorage", {
      configurable: true,
      writable: true,
      value: {
        getItem: (k: string) => backingMap.get(k) ?? null,
        setItem: (k: string, v: string) => {
          backingMap.set(k, v);
        },
        removeItem: (k: string) => {
          backingMap.delete(k);
        },
      },
    });
    try {
      writeScopedLocalStorage("theme", "dark", "/hockey-pic/");
      writeScopedLocalStorage("theme", "light", "/another-pages-app/");
      expect(backingMap.get("hockey-pic:theme")).toBe("dark");
      expect(backingMap.get("another-pages-app:theme")).toBe("light");
      expect(readScopedLocalStorage("theme", "/hockey-pic/")).toBe("dark");
      removeScopedLocalStorage("theme", "/hockey-pic/");
      expect(readScopedLocalStorage("theme", "/hockey-pic/")).toBeNull();
      expect(readScopedLocalStorage("theme", "/another-pages-app/")).toBe(
        "light",
      );
    } finally {
      if (prevDesc) {
        Object.defineProperty(globalThis, "localStorage", prevDesc);
      } else {
        Reflect.deleteProperty(globalThis, "localStorage");
      }
    }
  });
});
