import { describe, expect, it } from "vitest";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type InferenceWorkerRequest,
  type MetricsWorkerRequest,
  type PhotoRecord,
} from "../src/types";
import { exportPhotosToFinder } from "../src/lib/exporter";
import { DEFAULT_14UAA_ROSTER_CSV, parseRosterCsv } from "../src/lib/roster";
import {
  createPauseController,
  discoverAssetsFromFiles,
  runLayeredPipeline,
} from "../src/pipeline/pipelineController";
import type { WorkerLike } from "../src/pipeline/workerClient";

function buildMinimalJpeg(seed: number): Uint8Array<ArrayBuffer> {
  // Minimal valid JPEG SOI + APP0 + DQT/SOF/SOS stub + EOI (> 8 KB so real-card filter keeps it)
  const payload = new Uint8Array(new ArrayBuffer(10_240));
  payload[0] = 0xff;
  payload[1] = 0xd8;
  payload[2] = 0xff;
  payload[3] = 0xda;
  payload[4] = 0x00;
  payload[5] = 0x08;
  for (let i = 10; i < payload.length - 2; i += 1) {
    payload[i] = (seed * 31 + i) & 0xfe; // Avoid spurious 0xFF markers inside entropy scan
  }
  payload[payload.length - 2] = 0xff;
  payload[payload.length - 1] = 0xd9;
  return payload;
}

class InMemoryWritable {
  private readonly chunks: Uint8Array[] = [];
  constructor(private readonly onClose: (bytes: Uint8Array<ArrayBuffer>) => void) {}
  async write(data: BufferSource | Blob | string): Promise<void> {
    if (typeof data === "string") {
      this.chunks.push(new TextEncoder().encode(data));
    } else if (data instanceof Blob) {
      this.chunks.push(new Uint8Array(await data.arrayBuffer()));
    } else if (ArrayBuffer.isView(data)) {
      this.chunks.push(
        new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      );
    } else {
      this.chunks.push(new Uint8Array(data));
    }
  }
  async close(): Promise<void> {
    const total = this.chunks.reduce((sum, c) => sum + c.length, 0);
    const merged = new Uint8Array(new ArrayBuffer(total));
    let offset = 0;
    for (const chunk of this.chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    this.onClose(merged);
  }
}

class MockDirectoryHandle {
  readonly kind = "directory" as const;
  readonly files = new Map<string, Uint8Array<ArrayBuffer>>();
  readonly dirs = new Map<string, MockDirectoryHandle>();

  constructor(readonly name: string) {}

  async getDirectoryHandle(
    name: string,
    opts?: { create?: boolean },
  ): Promise<MockDirectoryHandle> {
    const existing = this.dirs.get(name);
    if (existing) return existing;
    if (!opts?.create) throw new DOMException("Not found", "NotFoundError");
    const created = new MockDirectoryHandle(name);
    this.dirs.set(name, created);
    return created;
  }

  async getFileHandle(
    name: string,
    opts?: { create?: boolean },
  ): Promise<{
    kind: "file";
    name: string;
    createWritable: () => Promise<InMemoryWritable>;
    getFile: () => Promise<File>;
  }> {
    if (!this.files.has(name) && !opts?.create) {
      throw new DOMException("Not found", "NotFoundError");
    }
    return {
      kind: "file",
      name,
      createWritable: async () =>
        new InMemoryWritable((bytes) => {
          this.files.set(name, bytes);
        }),
      getFile: async () =>
        new File([this.files.get(name) ?? new Uint8Array()], name),
    };
  }
}

function createFakeMetricsWorker(): WorkerLike {
  const worker: WorkerLike = {
    onmessage: null,
    onerror: null,
    terminate: () => {},
    postMessage: (raw) => {
      const req = raw as MetricsWorkerRequest;
      const idx = Number(req.fileName.replace(/\D+/g, "")) || 1;
      const isBlurry = idx % 7 === 0;
      const sharpnessScore = isBlurry ? 14 : 68 + (idx % 28);
      const blob = new Blob([buildMinimalJpeg(idx)], { type: "image/jpeg" });
      queueMicrotask(() => {
        worker.onmessage?.({
          data: {
            type: "analyze_result",
            requestId: req.requestId,
            ok: true,
            fingerprint: `fp_${idx}`,
            exif: {
              captureTimeMs: req.lastModified,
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
            layer1: {
              width: 768,
              height: 512,
              sharpnessScore,
              globalSharpnessScore: sharpnessScore - 4,
              backgroundBlurRatio: 1.45,
              opticalMotionScore: 62 + (idx % 30),
              exposureScore: 84,
              technicalQuality: sharpnessScore,
              dHashHex: idx.toString(16).padStart(16, "0"),
              dominantSwatchHex: "#1c3d72",
              isBlurry,
            },
            thumbnailBlob: blob,
            analysisBlob: blob,
          },
        });
      });
    },
  };
  return worker;
}

function createFakeInferenceWorker(rosterJerseys: string[]): WorkerLike {
  const worker: WorkerLike = {
    onmessage: null,
    onerror: null,
    terminate: () => {},
    postMessage: (raw) => {
      const req = raw as InferenceWorkerRequest;
      queueMicrotask(() => {
        if (req.type === "unload_models") {
          worker.onmessage?.({
            data: { type: "unload_result", requestId: req.requestId, ok: true },
          });
          return;
        }
        if (req.type === "run_layer2_pose") {
          const idx = Number(req.photoId.replace(/\D+/g, "")) || 1;
          worker.onmessage?.({
            data: {
              type: "layer2_pose_result",
              requestId: req.requestId,
              ok: true,
              photoId: req.photoId,
              analysis: {
                playerCount: 1,
                primarySubjectBox: { x1: 0.2, y1: 0.12, x2: 0.72, y2: 0.9 },
                jerseyCropBox: { x1: 0.28, y1: 0.2, x2: 0.65, y2: 0.58 },
                eyeFocusBox: { x1: 0.4, y1: 0.16, x2: 0.54, y2: 0.26 },
                primaryKeypoints: null,
                faceEyeScore: 76 + (idx % 20),
                eyesVisible: true,
                faceOrientation: idx % 3 === 0 ? "three_quarter" : "frontal",
                poseMovementScore: 72 + (idx % 25),
                framingType: idx % 4 === 0 ? "portrait_closeup" : "whole_body",
                framingScore: 86,
              },
            },
          });
          return;
        }
        if (req.type === "run_layer3_siglip") {
          worker.onmessage?.({
            data: {
              type: "layer3_siglip_result",
              requestId: req.requestId,
              ok: true,
              photoId: req.photoId,
              siglipActionScore: 84,
              siglipPortraitScore: 79,
              siglipFramingScore: 88,
            },
          });
          return;
        }
        if (req.type === "run_layer3_vlm") {
          const idx = Number(req.photoId.replace(/\D+/g, "")) || 1;
          const jersey = rosterJerseys[(idx - 1) % rosterJerseys.length];
          worker.onmessage?.({
            data: {
              type: "layer3_vlm_result",
              requestId: req.requestId,
              ok: true,
              photoId: req.photoId,
              semantic: {
                vlmAnalyzed: true,
                detectedPlayers: [
                  {
                    team: "Sno-King Jr. Thunderbirds 14UAA",
                    jerseyNumber: jersey,
                    confidence: 0.92,
                    isPrimary: true,
                  },
                ],
                actions: [idx % 2 === 0 ? "shooting" : "skating"],
                caption: `Skater #${jersey} driving to the net with eyes on puck`,
                vlmCoolnessScore: 85 + (idx % 12),
                vlmFaceEyesVisible: true,
                needsJerseyReview: false,
                modelUsed: "mock-qwen2-vl",
              },
            },
          });
        }
      });
    },
  };
  return worker;
}

describe("Full 5-layer hockey photo pipeline integration", () => {
  it("runs discovery -> Layer 1 -> Layer 2 -> Layer 3 -> Layer 4 quotas -> lossless Finder write-back", async () => {
    const roster = parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV);
    const rosterJerseys = roster.map((p) => p.jerseyNumber);
    const baseTime = Date.UTC(2026, 2, 14, 18, 0, 0);

    // 48 Canon EOS 7D Mark II photos across 16 rostered players (~3 shots per player)
    const files: File[] = [];
    for (let i = 1; i <= 48; i += 1) {
      const name = `0Q2A${String(i).padStart(4, "0")}.JPG`;
      const f = new File([buildMinimalJpeg(i)], name, {
        type: "image/jpeg",
        lastModified: baseTime + i * 2_000,
      });
      Object.defineProperty(f, "webkitRelativePath", {
        value: `DCIM/100EOS7D/${name}`,
      });
      files.push(f);
    }

    const discovered = await discoverAssetsFromFiles(files, "integration-session");
    expect(discovered.initialPhotos).toHaveLength(48);
    expect(discovered.games).toHaveLength(1);

    const abortController = new AbortController();
    const { controller: pauseController } = createPauseController();
    const memoryBlobs = {
      thumbnails: new Map<string, Blob>(),
      previews: new Map<string, Blob>(),
    };
    const phasesSeen = new Set<string>();
    const snapshots: PhotoRecord[][] = [];

    const ranked = await runLayeredPipeline({
      sessionId: "integration-session",
      sourceName: "EOS_DIGITAL",
      photos: discovered.initialPhotos,
      assetMap: discovered.assetMap,
      roster,
      pipelineConfig: {
        ...DEFAULT_PIPELINE_CONFIG,
        maxVlmCandidates: 48,
      },
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: {
        ...DEFAULT_PORTFOLIO_CONFIG,
        targetCount: 32,
      },
      signal: abortController.signal,
      pauseController,
      onProgress: (p) => phasesSeen.add(p.phase),
      onRankedSnapshot: (snap) => snapshots.push(snap.photos),
      hooks: {
        createMetricsWorker: createFakeMetricsWorker,
        createInferenceWorker: () => createFakeInferenceWorker(rosterJerseys),
        persistToIndexedDb: false,
        memoryBlobs,
      },
    });

    expect(phasesSeen.has("layer1_metrics")).toBe(true);
    expect(phasesSeen.has("layer2_pose")).toBe(true);
    expect(phasesSeen.has("layer3_siglip")).toBe(true);
    expect(phasesSeen.has("complete")).toBe(true);
    expect(snapshots.length).toBeGreaterThanOrEqual(3);

    // Blurry photos (multiples of 7) must NEVER be selected
    expect(ranked.selectedPhotos.every((p) => !p.layer1?.isBlurry)).toBe(true);
    expect(ranked.selectedPhotos).toHaveLength(32);

    // Every single one of the 16 rostered 14UAA players gets >= 1 photo (most get >= 2)
    expect(ranked.rosterCoverage.every((c) => c.selectedCount >= 1)).toBe(true);
    const metCount = ranked.rosterCoverage.filter((c) => c.selectedCount >= 2).length;
    expect(metCount).toBeGreaterThanOrEqual(12);

    // Layer 5: Write Finder-sortable files + embedded XMP + By-Player folders + CSV manifest
    const outDir = new MockDirectoryHandle("Game1_Selected_200");
    const exportSummary = await exportPhotosToFinder({
      targetDirHandle: outDir as unknown as FileSystemDirectoryHandle,
      photos: ranked.photos,
      assetMap: discovered.assetMap,
      options: {
        ...DEFAULT_EXPORT_OPTIONS,
        writeMode: "organized_folder",
        exportScope: "selected_only",
        embedXmpInJpeg: true,
        createByPlayerFolders: true,
        writeXmpSidecars: true,
        writeCsvManifest: true,
      },
    });

    expect(exportSummary.exportedPhotos).toBe(32);
    expect(exportSummary.modifiedJpegs).toBe(32);
    expect(exportSummary.manifestWritten).toBe(true);
    expect(outDir.files.has("ranked-manifest.csv")).toBe(true);

    const rankedDir = outDir.dirs.get("01_Top-200_Ranked");
    expect(rankedDir).toBeDefined();
    const jpgNames = [...(rankedDir?.files.keys() ?? [])].filter((k) =>
      k.endsWith(".jpg"),
    );
    expect(jpgNames).toHaveLength(32);
    expect(jpgNames[0]).toMatch(/^R0001_S\d+_#/);

    // Verify embedded Adobe XMP header is present inside the written JPEG bytes
    const firstBytes = rankedDir!.files.get(jpgNames[0])!;
    const ascii = Buffer.from(firstBytes.subarray(0, 4096)).toString("latin1");
    expect(ascii).toContain("http://ns.adobe.com/xap/1.0/");
    expect(ascii).toContain("Rank-0001");
    expect(ascii).toContain("Selected-Top-200");
    expect(ascii).toContain('xmp:Rating="5"');
  });
});
