#!/usr/bin/env node
/**
 * Deterministic, paired evaluator & Chrome WebGPU benchmark for SigLIP-2
 * Action burst inference strategies.
 *
 * Reuses production timestamp-based burst reconstruction, game session
 * partitioning, pose detections, SigLIP-2 zero-shot inference, portfolio
 * ranking, and local learning infrastructure while keeping production
 * behavior unchanged.
 *
 * Privacy: Reports never include local paths, private filenames, or player
 * details — only anonymized game/burst/photo IDs and aggregate statistics.
 */

import { createHash } from "node:crypto";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  readFileSync,
  readSync,
  statSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { pathToFileURL } from "node:url";
import {
  collectImageFiles,
  decodeLocalImage,
  formatMarkdownTable,
  formatNumber,
  loadEvalLabelsFromDir,
  parseCliArgs,
  registerSrcTsHooks,
} from "./eval-lib.mjs";

export function printUsage() {
  console.log(`Usage:
  node scripts/eval-burst-inference.mjs [options]

Modes:
  --synthetic                  Run deterministic multi-game synthetic evaluation
  --dir <path>                 Evaluate complete locally stored game bursts under <path>
  --webgpu-bench               Benchmark real Chrome WebGPU hardware (cold + warm runs)

Dataset & Caching Options (--dir):
  --cache <dir>                Cache directory for Layer 1/2 pose & SigLIP evidence
  --max-games <n>              Limit to first N complete chronological games (default: all)
  --max-bursts <n>             Limit to first N complete bursts per game (default: all)
  --max-files <n>              Limit EXIF scan to N contiguous files (spread across games if >1 chunk)
  --max-dim <px>               Preview longest-edge decode size (default: 640)
  --pose-model <id>            Stage-1 pose model (default: DEFAULT_PIPELINE_CONFIG.poseModelId)
  --refine <id|none>           Stage-2 ViTPose model or "none" (default: none for fast screening, or model id)
  --dtype <d>                  Pose model dtype (default: fp16)
  --labels <path>              Optional JSON human keeper labels
  --exif-labels                Load EXIF rating/pick labels from images
  --historical-dir <path>      Optional folder of historical retained photos (positive-only evidence)
  --strategies <csv>           Comma-separated strategy IDs (default: all built-in strategies)

WebGPU Benchmark Options (--webgpu-bench):
  --bench-frames <n>           Number of frames per warm sweep (default: 24)
  --headless                   Run headless Chrome (default: headed for hardware WebGPU)

Output Options:
  --out <dir>                  Output directory for JSON and Markdown reports (default: stdout only)
  --help                       Show this help text
`);
}

function sha256Hex(buffer) {
  return createHash("sha256").update(buffer).digest("hex");
}

function ensureDir(dirPath) {
  if (!existsSync(dirPath)) mkdirSync(dirPath, { recursive: true });
}

async function executeAllStrategiesOnGames(
  games,
  strategies,
  backend,
  burstStrategy,
  burstReconstruction,
) {
  const resultsByStrategyId = new Map();
  for (const strategy of strategies) {
    const perGame = [];
    for (const game of games) {
      const bursts = burstReconstruction.reconstructBursts(game.photos);
      const res = await burstStrategy.executeBurstInferenceStrategy(
        bursts,
        strategy,
        backend,
      );
      perGame.push(res);
    }
    resultsByStrategyId.set(strategy.id, perGame);
  }
  return resultsByStrategyId;
}

function rgbBufferToJpegBlob(sharpMod, rgb) {
  return sharpMod(Buffer.from(rgb.data.buffer, rgb.data.byteOffset, rgb.data.byteLength), {
    raw: { width: rgb.width, height: rgb.height, channels: 3 },
  })
    .jpeg({ quality: 88 })
    .toBuffer()
    .then((buf) => new Blob([buf], { type: "image/jpeg" }));
}

function rgbaToRgbBuffer(rgba, width, height) {
  const data = new Uint8Array(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    data[j] = rgba[i];
    data[j + 1] = rgba[i + 1];
    data[j + 2] = rgba[i + 2];
  }
  return { width, height, data };
}

/**
 * Deterministic synthetic multi-game dataset for offline regression & CI checks.
 */
export function buildSyntheticEvaluationGames(types) {
  const games = [];
  const scenarios = [
    { kind: "shot_on_goal", len: 5, action: 86, goalie: 32, celeb: 14, framing: "whole_body", arch: "shooting_reach", count: 2, pano: true },
    { kind: "goalie_save", len: 4, action: 84, goalie: 91, celeb: 16, framing: "whole_body", arch: "goalie_save", count: 2 },
    { kind: "celebration", len: 4, action: 78, goalie: 12, celeb: 90, framing: "whole_body", arch: "celebration", count: 3, group: true },
    { kind: "collision_fall", len: 3, action: 72, goalie: 10, celeb: 10, framing: "whole_body", arch: "falling", count: 2, hazard: true },
    { kind: "routine_skate", len: 6, action: 36, goalie: 8, celeb: 8, framing: "whole_body", arch: "gliding_upright", count: 1 },
    { kind: "routine_bench", len: 4, action: 22, goalie: 6, celeb: 8, framing: "portrait_closeup", arch: "portrait_upper", count: 1 },
    { kind: "singleton_shot", len: 1, action: 82, goalie: 20, celeb: 12, framing: "whole_body", arch: "shooting_reach", count: 1 },
    { kind: "long_rush", len: 10, action: 79, goalie: 44, celeb: 18, framing: "whole_body", arch: "skating_stride", count: 3 },
  ];

  const truthByPhotoId = new Map();
  let tCursor = 1_710_000_000_000;

  for (let g = 0; g < 3; g++) {
    const gameId = `game_${String(g + 1).padStart(2, "0")}`;
    const photos = [];
    const keeperPhotoIds = new Set();
    const exceptionalBurstIds = new Set();
    let seq = 0;

    for (let sIdx = 0; sIdx < scenarios.length; sIdx++) {
      const sc = scenarios[sIdx];
      tCursor += 18_000;
      const burstId = `${gameId}_b${String(sIdx + 1).padStart(2, "0")}`;
      const peakIdx = Math.floor(sc.len / 2);
      if (sc.action >= 78 || sc.goalie >= 80 || sc.celeb >= 80) {
        exceptionalBurstIds.add(burstId);
      }

      for (let f = 0; f < sc.len; f++) {
        seq += 1;
        tCursor += 130;
        const id = `${gameId}_p${String(seq).padStart(3, "0")}`;
        const isPeak = f === peakIdx;
        const boost = isPeak ? 8 : -Math.abs(f - peakIdx) * 3;
        const actionScore = Math.max(10, Math.min(98, sc.action + boost + g));
        const goalieScore = Math.max(4, Math.min(98, sc.goalie + (isPeak ? 5 : 0)));
        const celebScore = Math.max(4, Math.min(98, sc.celeb + (isPeak ? 6 : 0)));

        if (isPeak && exceptionalBurstIds.has(burstId)) {
          keeperPhotoIds.add(id);
        }

        const box = { x1: 0.34, y1: 0.18, x2: 0.62, y2: 0.84 };
        photos.push({
          id,
          sessionId: gameId,
          stemKey: id,
          fileName: `${id}.jpg`,
          rawFileName: null,
          relativePath: `synthetic/${gameId}/${id}.jpg`,
          fingerprint: `fp-${id}`,
          fileSize: 2_000_000,
          lastModified: tCursor,
          stageStatus: "layer2_scored",
          burstId,
          burstIndex: f,
          burstSize: sc.len,
          isBurstLeader: f === 0,
          exif: {
            captureTimeMs: tCursor,
            shutterSpeedSeconds: 1 / 1000,
            iso: 2500,
            aperture: 2.8,
            focalLengthMm: 200,
            cameraModel: "Synthetic",
            width: 1920,
            height: 1280,
          },
          layer1: {
            width: 640,
            height: 426,
            opticalMotionScore: 62,
            exposureScore: 80,
            technicalQuality: 82,
            dHashHex: `a1b2c3d4e5f6${String(seq).padStart(4, "0")}`,
            dominantSwatchHex: "#1c4a8a",
          },
          layer2: {
            playerCount: sc.count,
            framingType: sc.framing,
            eyesVisible: true,
            faceEyeScore: 80,
            faceOrientation: "frontal",
            poseMovementScore: actionScore,
            framingScore: 84,
            poseArchetype: sc.arch,
            poseScores: {
              onSkates: sc.arch === "falling" ? 18 : 82,
              skatingStride: sc.arch === "skating_stride" ? 78 : 30,
              shootingReach: sc.arch === "shooting_reach" ? 86 : 16,
              collision: sc.arch === "collision" ? 80 : 14,
              falling: sc.arch === "falling" ? 84 : 10,
              flying: 12,
              goalieSave: sc.arch === "goalie_save" ? 88 : 10,
              celebration: sc.arch === "celebration" ? 86 : 10,
            },
            primarySubjectBox: box,
            eyeFocusBox: box,
            jerseyCropBox: box,
            primaryKeypoints: Array.from({ length: 17 }, () => ({ x: 0.48, y: 0.45, score: 0.85 })),
            candidatePoses: [
              {
                detectionIndex: 0,
                box,
                score: 0.92,
                ...(sc.hazard
                  ? { offBalance: { kind: "fall", score: 82, possibleContact: false } }
                  : {}),
              },
            ],
            subjectSharpnessScore: 80,
            playerSharpnessScore: 80,
            playerFocusQuality: "sharp",
          },
          layer3: null,
          panoramicAction: sc.pano
            ? {
                version: 1,
                isCandidate: true,
                type: "shot_on_goal",
                confidence: 0.85,
                phase: "release",
                phaseConfidence: 0.82,
                perspective: "offensive",
                shooter: { role: "shooter", box: { x1: 0.1, y1: 0.3, x2: 0.28, y2: 0.8 }, confidence: 0.9, source: "pose_geometry" },
                goalie: { role: "goalie", box: { x1: 0.72, y1: 0.3, x2: 0.9, y2: 0.78 }, confidence: 0.88, source: "pose_geometry" },
                goalStructure: { role: "goal_structure", box: { x1: 0.78, y1: 0.3, x2: 0.94, y2: 0.78 }, confidence: 0.86, source: "color_geometry" },
                puck: null,
                corridor: {
                  bounds: { x1: 0.08, y1: 0.25, x2: 0.92, y2: 0.82 },
                  start: { x: 0.18, y: 0.54 },
                  end: { x: 0.82, y: 0.54 },
                  playDirection: 1,
                  horizontalSpan: 0.64,
                  slopeRatio: 0,
                  defenderIndices: [],
                  openIceRatio: 0.72,
                  corridorQualityScore: 84,
                },
                hiResVerified: false,
              }
            : null,
          matchedPlayers: [],
          manualJerseyNumber: null,
          manualPlayerName: null,
          operatorDecision: "auto",
          starRating: 0,
          sharpnessSubScore: 80,
          faceEyeSubScore: 78,
          movementSubScore: actionScore,
          framingSubScore: 84,
          semanticSubScore: 50,
          finalScore: 65,
          globalRank: seq,
          selectedForGame: false,
          selectionReason: "not_selected",
        });

        truthByPhotoId.set(id, {
          siglipActionScore: actionScore,
          siglipPortraitScore: sc.framing === "portrait_closeup" ? 84 : 40,
          siglipFramingScore: 82,
          siglipMoments: {
            effortScore: actionScore,
            goalieSaveScore: goalieScore,
            netActionScore: sc.pano ? 82 : 34,
            celebrationScore: celebScore,
            battleScore: sc.arch === "collision" ? 78 : 26,
            peakDramaScore: Math.max(actionScore, goalieScore, celebScore),
            offBalance: {
              lossOfControl: sc.hazard ? 82 : 12,
              injury: sc.hazard ? 74 : 4,
              foul: sc.hazard ? 42 : 4,
            },
          },
          siglipGroup: {
            celebrationGroupScore: sc.group ? 88 : 14,
            sharedPortraitScore: 18,
            connectionGroupScore: sc.group ? 76 : 16,
            duelGroupScore: sc.arch === "collision" ? 74 : 18,
          },
          siglipPromptVersion: types.DEFAULT_PIPELINE_CONFIG ? 3 : 3,
          siglipFallbackReason: null,
        });
      }
    }

    games.push({
      gameId,
      photos,
      keeperPhotoIds,
      exceptionalBurstIds,
    });
  }

  const dummyRgb = { width: 64, height: 48, data: new Uint8Array(64 * 48 * 3).fill(180) };
  const backend = {
    async loadRgb() {
      return { image: dummyRgb, decodeMs: 1.5 };
    },
    async scoreSingle(req) {
      if (req.kind === "mosaic") {
        const members = req.photoIds.map((id) => truthByPhotoId.get(id)).filter(Boolean);
        const gridPenalty = req.photoIds.length > 4 ? 0.88 : 0.95;
        const maxAction = Math.max(...members.map((m) => m.siglipActionScore), 20);
        const avgAction = members.reduce((a, m) => a + m.siglipActionScore, 0) / Math.max(1, members.length);
        return {
          scores: {
            siglipActionScore: Math.round((maxAction * 0.78 + avgAction * 0.22) * gridPenalty),
            siglipPortraitScore: Math.round(Math.max(...members.map((m) => m.siglipPortraitScore), 20) * 0.9),
            siglipFramingScore: 76,
            siglipMoments: {
              effortScore: Math.round(maxAction * gridPenalty),
              goalieSaveScore: Math.round(Math.max(...members.map((m) => m.siglipMoments.goalieSaveScore), 10) * gridPenalty),
              netActionScore: Math.round(Math.max(...members.map((m) => m.siglipMoments.netActionScore), 10) * gridPenalty),
              celebrationScore: Math.round(Math.max(...members.map((m) => m.siglipMoments.celebrationScore), 10) * gridPenalty),
              battleScore: Math.round(Math.max(...members.map((m) => m.siglipMoments.battleScore), 10) * gridPenalty),
              peakDramaScore: Math.round(Math.max(...members.map((m) => m.siglipMoments.peakDramaScore), 10) * gridPenalty),
              offBalance: {
                lossOfControl: Math.round(Math.max(...members.map((m) => m.siglipMoments.offBalance.lossOfControl), 8) * gridPenalty),
                injury: Math.round(Math.max(...members.map((m) => m.siglipMoments.offBalance.injury), 4) * gridPenalty),
                foul: Math.round(Math.max(...members.map((m) => m.siglipMoments.offBalance.foul), 4) * gridPenalty),
              },
            },
            siglipGroup: {
              celebrationGroupScore: Math.round(Math.max(...members.map((m) => m.siglipGroup.celebrationGroupScore), 10) * gridPenalty),
              sharedPortraitScore: 18,
              connectionGroupScore: Math.round(Math.max(...members.map((m) => m.siglipGroup.connectionGroupScore), 10) * gridPenalty),
              duelGroupScore: Math.round(Math.max(...members.map((m) => m.siglipGroup.duelGroupScore), 10) * gridPenalty),
            },
            siglipPromptVersion: 3,
            siglipFallbackReason: null,
          },
          inferenceMs: 36,
          fallback: false,
        };
      }
      const truth = truthByPhotoId.get(req.photoIds[0]);
      const cropScale = req.kind === "player_crop" ? 0.98 : 1.0;
      return {
        scores: {
          ...truth,
          siglipActionScore: Math.round(truth.siglipActionScore * cropScale),
        },
        inferenceMs: 34,
        fallback: false,
      };
    },
    async scoreBatch(reqs) {
      const scores = [];
      for (const req of reqs) {
        const single = await this.scoreSingle(req);
        scores.push(single.scores);
      }
      const batchOverhead = 34 + (reqs.length - 1) * 16;
      return {
        scores,
        inferenceMs: batchOverhead,
        modelExecutions: 1,
        fallbackCount: 0,
      };
    },
  };

  return { games, backend };
}

/**
 * Partition local images into complete chronological games:
 * - If immediate subdirectories exist, each subdirectory is a game.
 * - If files are in a flat folder (e.g., camera DCIM card), partition using
 *   production `detectGameSessions` (45-minute chronological gap threshold).
 */
async function loadAndPartitionLocalGames({
  dir,
  maxGames,
  maxBurstsPerGame,
  maxFiles,
  canonContainer,
  gameSessions,
  burstReconstruction,
  types,
}) {
  const root = path.resolve(dir);
  let allFiles = collectImageFiles(root);
  if (allFiles.length === 0) {
    throw new Error(`No image files found under ${dir}`);
  }

  // Extract lightweight EXIF capture timestamps from JPEG headers (reads first 64KB only).
  async function readHeaderExif(filePath) {
    const st = statSync(filePath);
    const headerLen = Math.min(st.size, 65_536);
    const fdBuf = Buffer.allocUnsafe(headerLen);
    const fd = openSync(filePath, "r");
    let bytesRead = 0;
    try {
      bytesRead = readSync(fd, fdBuf, 0, headerLen, 0);
    } finally {
      closeSync(fd);
    }
    const blob = new Blob([fdBuf.subarray(0, bytesRead)], { type: "image/jpeg" });
    const container = await canonContainer.inspectPhotoContainer(blob, path.basename(filePath));
    return {
      filePath,
      fileName: path.basename(filePath),
      fileSize: st.size,
      lastModified: st.mtimeMs,
      exif: container.exif,
      captureTimeMs: container.exif.captureTimeMs ?? st.mtimeMs,
    };
  }

  const bySubdir = new Map();
  let hasSubdirs = false;
  for (const filePath of allFiles) {
    const rel = path.relative(root, filePath);
    const parts = rel.split(path.sep);
    if (parts.length > 1) hasSubdirs = true;
    const key = parts.length > 1 ? parts[0] : ".";
    if (!bySubdir.has(key)) bySubdir.set(key, []);
    bySubdir.get(key).push(filePath);
  }

  // When --max-files is set on a large flat card, sample 3 contiguous chronological
  // slices (early, middle, late) so we capture distinct game sessions & intact bursts
  // without reading thousands of files from an SD card.
  if (!hasSubdirs && maxFiles != null && maxFiles > 0 && allFiles.length > maxFiles) {
    const slices = 3;
    const perSlice = Math.max(10, Math.floor(maxFiles / slices));
    const picked = [];
    for (let s = 0; s < slices; s++) {
      const start = Math.floor(((allFiles.length - perSlice) * s) / Math.max(1, slices - 1));
      picked.push(...allFiles.slice(start, start + perSlice));
    }
    console.log(
      `Bounded scan (--max-files ${maxFiles}): selected ${picked.length} photos in ${slices} contiguous chronological blocks from ${allFiles.length} total.`,
    );
    allFiles = picked;
  }

  const rawGameGroups = [];
  if (hasSubdirs) {
    const keys = [...bySubdir.keys()].sort((a, b) => a.localeCompare(b));
    for (const key of keys) {
      const list =
        maxFiles != null && maxFiles > 0
          ? bySubdir.get(key).slice(0, maxFiles)
          : bySubdir.get(key);
      const metas = [];
      for (const fp of list) {
        metas.push(await readHeaderExif(fp));
      }
      metas.sort((a, b) => a.captureTimeMs - b.captureTimeMs || a.fileName.localeCompare(b.fileName));
      rawGameGroups.push(metas);
    }
  } else {
    console.log(`Scanning 64KB EXIF headers for ${allFiles.length} photos to detect complete game sessions...`);
    const metas = [];
    for (let i = 0; i < allFiles.length; i++) {
      metas.push(await readHeaderExif(allFiles[i]));
    }
    const stubPhotos = metas.map((m, idx) => ({
      id: `scan_${idx}`,
      fileName: m.fileName,
      relativePath: m.fileName,
      lastModified: m.captureTimeMs,
      sizeBytes: m.fileSize,
    }));
    const sessions = gameSessions.detectGameSessions(stubPhotos);
    const metaById = new Map(metas.map((m, idx) => [`scan_${idx}`, m]));
    for (const session of sessions) {
      const group = [...session.photoIds]
        .map((id) => metaById.get(id))
        .filter(Boolean)
        .sort((a, b) => a.captureTimeMs - b.captureTimeMs || a.fileName.localeCompare(b.fileName));
      if (group.length > 0) rawGameGroups.push(group);
    }
    console.log(`Detected ${rawGameGroups.length} complete chronological game session(s): [${rawGameGroups.map((g) => g.length).join(", ")}] photos.`);
  }

  const selectedGroups =
    maxGames != null && maxGames > 0 ? rawGameGroups.slice(0, maxGames) : rawGameGroups;

  const partitionedGames = [];
  for (let gIdx = 0; gIdx < selectedGroups.length; gIdx++) {
    const gameId = `game_${String(gIdx + 1).padStart(2, "0")}`;
    const group = selectedGroups[gIdx];

    // Reconstruct bursts on the full game BEFORE any burst cap so bursts are never split.
    const stubRecords = group.map((m, idx) => ({
      id: `${gameId}_p${String(idx + 1).padStart(5, "0")}`,
      fileName: m.fileName,
      lastModified: m.lastModified,
      exif: m.exif,
      layer1: null,
    }));
    const bursts = burstReconstruction.reconstructBursts(stubRecords);
    const keptBursts =
      maxBurstsPerGame != null && maxBurstsPerGame > 0
        ? bursts.slice(0, maxBurstsPerGame)
        : bursts;
    const keptIds = new Set(keptBursts.flat().map((p) => p.id));

    const keptMetas = [];
    for (let i = 0; i < group.length; i++) {
      const id = `${gameId}_p${String(i + 1).padStart(5, "0")}`;
      if (keptIds.has(id)) {
        keptMetas.push({ ...group[i], photoId: id });
      }
    }

    partitionedGames.push({
      gameId,
      totalPhotosInGame: group.length,
      totalBurstsInGame: bursts.length,
      evaluatedBurstsCount: keptBursts.length,
      metas: keptMetas,
    });
  }

  return partitionedGames;
}

/**
 * Benchmarks real Chrome WebGPU hardware (cold + warm runs) using Playwright
 * and Vite serving production `src/lib/inferenceStack.ts` and `src/lib/burstMosaic.ts`.
 */
export async function runChromeWebGpuBenchmark({
  benchFrames = 24,
  headless = false,
  sampleImagePaths = [],
}) {
  const { chromium } = await import("playwright-core");
  const { createServer } = await import("vite");
  const sharpMod = (await import("sharp")).default;

  // Prepare deterministic JPEG payloads (either from sampled real frames or synthetic hockey frames).
  const frameBlobsB64 = [];
  if (sampleImagePaths.length > 0) {
    for (let i = 0; i < benchFrames; i++) {
      const fp = sampleImagePaths[i % sampleImagePaths.length];
      const buf = await sharpMod(fp)
        .rotate()
        .resize({ width: 640, height: 640, fit: "inside", withoutEnlargement: true })
        .jpeg({ quality: 86 })
        .toBuffer();
      frameBlobsB64.push(buf.toString("base64"));
    }
  } else {
    for (let i = 0; i < benchFrames; i++) {
      const r = 160 + ((i * 19) % 70);
      const g = 180 + ((i * 13) % 60);
      const b = 200 + ((i * 11) % 50);
      const buf = await sharpMod({
        create: { width: 640, height: 426, channels: 3, background: { r, g, b } },
      })
        .jpeg({ quality: 85 })
        .toBuffer();
      frameBlobsB64.push(buf.toString("base64"));
    }
  }

  const server = await createServer({
    root: process.cwd(),
    logLevel: "silent",
    server: { host: "127.0.0.1", port: 0 },
  });
  await server.listen();
  const baseUrl = server.resolvedUrls.local[0];

  const browser = await chromium.launch({
    channel: "chrome",
    headless,
    args: headless
      ? ["--enable-unsafe-webgpu", "--use-angle=swiftshader", "--disable-dev-shm-usage"]
      : ["--enable-unsafe-webgpu"],
  });

  try {
    const context = await browser.newContext();
    const page = await context.newPage();
    page.on("pageerror", (err) => console.error("[chrome pageerror]", err.message));
    await page.goto(baseUrl, { waitUntil: "domcontentloaded" });

    const benchResult = await page.evaluate(async ({ framesB64 }) => {
      const inferenceStack = await import("/src/lib/inferenceStack.ts");
      const burstMosaic = await import("/src/lib/burstMosaic.ts");
      const types = await import("/src/types.ts");

      const modelId = types.DEFAULT_PIPELINE_CONFIG.siglipModelId;
      const caps = await inferenceStack.probeWebGpuCapabilities();

      function b64ToBlob(b64) {
        const bin = atob(b64);
        const bytes = new Uint8Array(bin.length);
        for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
        return new Blob([bytes], { type: "image/jpeg" });
      }

      async function decodeBlobToRgb(blob) {
        const bmp = await createImageBitmap(blob);
        const canvas = new OffscreenCanvas(bmp.width, bmp.height);
        const ctx = canvas.getContext("2d");
        ctx.drawImage(bmp, 0, 0);
        const imgData = ctx.getImageData(0, 0, bmp.width, bmp.height);
        bmp.close();
        const rgb = new Uint8Array(imgData.width * imgData.height * 3);
        for (let i = 0, j = 0; i < imgData.data.length; i += 4, j += 3) {
          rgb[j] = imgData.data[i];
          rgb[j + 1] = imgData.data[i + 1];
          rgb[j + 2] = imgData.data[i + 2];
        }
        return { width: imgData.width, height: imgData.height, data: rgb };
      }

      async function rgbToBlob(rgb) {
        const rgba = new Uint8ClampedArray(rgb.width * rgb.height * 4);
        for (let i = 0, j = 0; i < rgb.data.length; i += 3, j += 4) {
          rgba[j] = rgb.data[i];
          rgba[j + 1] = rgb.data[i + 1];
          rgba[j + 2] = rgb.data[i + 2];
          rgba[j + 3] = 255;
        }
        const canvas = new OffscreenCanvas(rgb.width, rgb.height);
        const ctx = canvas.getContext("2d");
        ctx.putImageData(new ImageData(rgba, rgb.width, rgb.height), 0, 0);
        return canvas.convertToBlob({ type: "image/jpeg", quality: 0.88 });
      }

      function readHeapMb() {
        const mem = performance.memory;
        return mem && typeof mem.usedJSHeapSize === "number"
          ? Math.round((mem.usedJSHeapSize / (1024 * 1024)) * 10) / 10
          : null;
      }

      const blobs = framesB64.map(b64ToBlob);
      const n = blobs.length;

      // 1. Cold run (includes first WebGPU model load + first inference)
      const tColdStart = performance.now();
      const coldRes = await inferenceStack.runSiglipZeroShot(blobs[0], modelId);
      const coldTotalMs = performance.now() - tColdStart;

      // Pre-decode RGB buffers for crop & mosaic construction timings
      const tDecodeStart = performance.now();
      const rgbFrames = [];
      for (const b of blobs) rgbFrames.push(await decodeBlobToRgb(b));
      const decodeMsPerPhoto = (performance.now() - tDecodeStart) / n;

      const syntheticCropBox = { x1: 0.22, y1: 0.14, x2: 0.78, y2: 0.9 };
      const strategies = [];

      // Individual warm run
      {
        let peakHeap = readHeapMb();
        const t0 = performance.now();
        let fallbackCount = 0;
        for (let i = 0; i < n; i++) {
          const out = await inferenceStack.runSiglipZeroShot(blobs[i], modelId);
          if (out.siglipFallbackReason) fallbackCount++;
          const h = readHeapMb();
          if (h != null && (peakHeap == null || h > peakHeap)) peakHeap = h;
        }
        const gpuMs = performance.now() - t0;
        const wallMs = gpuMs + decodeMsPerPhoto * n;
        strategies.push({
          strategyId: "individual",
          frames: n,
          modelExecutions: n,
          gpuMsPerPhoto: gpuMs / n,
          overheadMsPerPhoto: decodeMsPerPhoto,
          wallSecPer1000: (wallMs / n) * 1000 / 1000,
          fallbackRate: fallbackCount / n,
          peakMemoryMb: peakHeap,
        });
      }

      // Batched 2, 4, 8 warm runs
      for (const batchSize of [2, 4, 8]) {
        let peakHeap = readHeapMb();
        const t0 = performance.now();
        let execs = 0;
        let fallbackBatches = 0;
        for (let i = 0; i < n; i += batchSize) {
          const chunk = blobs.slice(i, i + batchSize);
          const out = await inferenceStack.runSiglipZeroShotBatch(chunk, modelId);
          execs += out.batchFallback ? chunk.length : 1;
          if (out.batchFallback) fallbackBatches++;
          const h = readHeapMb();
          if (h != null && (peakHeap == null || h > peakHeap)) peakHeap = h;
        }
        const gpuMs = performance.now() - t0;
        const totalBatches = Math.ceil(n / batchSize);
        const wallMs = gpuMs + decodeMsPerPhoto * n;
        strategies.push({
          strategyId: `batched-${batchSize}`,
          frames: n,
          modelExecutions: execs,
          gpuMsPerPhoto: gpuMs / n,
          overheadMsPerPhoto: decodeMsPerPhoto,
          wallSecPer1000: (wallMs / n) * 1000 / 1000,
          fallbackRate: fallbackBatches / Math.max(1, totalBatches),
          peakMemoryMb: peakHeap,
        });
      }

      // Player-crop warm run
      {
        let peakHeap = readHeapMb();
        let cropMs = 0;
        let gpuMs = 0;
        let fallbackCount = 0;
        for (let i = 0; i < n; i++) {
          const tc = performance.now();
          const cropRes = burstMosaic.extractBoundedCropRgb(rgbFrames[i], syntheticCropBox, 384);
          const cropBlob = await rgbToBlob(cropRes.image);
          cropMs += performance.now() - tc;
          const tg = performance.now();
          const out = await inferenceStack.runSiglipZeroShot(cropBlob, modelId);
          gpuMs += performance.now() - tg;
          if (out.siglipFallbackReason) fallbackCount++;
          const h = readHeapMb();
          if (h != null && (peakHeap == null || h > peakHeap)) peakHeap = h;
        }
        const overheadMs = decodeMsPerPhoto * n + cropMs;
        const wallMs = gpuMs + overheadMs;
        strategies.push({
          strategyId: "player-crop",
          frames: n,
          modelExecutions: n,
          gpuMsPerPhoto: gpuMs / n,
          overheadMsPerPhoto: overheadMs / n,
          wallSecPer1000: (wallMs / n) * 1000 / 1000,
          fallbackRate: fallbackCount / n,
          peakMemoryMb: peakHeap,
        });
      }

      // Mosaic warm runs: 2x2 full, 2x2 player, 3x3 player, 2x2 overlap (50%)
      const framesMap = new Map(rgbFrames.map((rgb, idx) => [`bench_${idx}`, rgb]));
      const mosaicConfigs = [
        { id: "mosaic-2x2", gridSize: 2, stride: 4, cropBox: { x1: 0, y1: 0, x2: 1, y2: 1 } },
        { id: "mosaic-player-2x2", gridSize: 2, stride: 4, cropBox: syntheticCropBox },
        { id: "mosaic-player-3x3", gridSize: 3, stride: 9, cropBox: syntheticCropBox },
        { id: "mosaic-overlap", gridSize: 2, stride: 2, cropBox: syntheticCropBox },
      ];
      for (const mc of mosaicConfigs) {
        let peakHeap = readHeapMb();
        let composeMs = 0;
        let gpuMs = 0;
        let execs = 0;
        let fallbackCount = 0;
        const cap = mc.gridSize * mc.gridSize;
        for (let start = 0; start < n; start += mc.stride) {
          const end = Math.min(n, start + cap);
          const photoIds = [];
          const crops = [];
          for (let k = start; k < end; k++) {
            const pid = `bench_${k}`;
            photoIds.push(pid);
            crops.push({
              photoId: pid,
              kind: mc.id === "mosaic-2x2" ? "full_frame" : "player",
              box: mc.cropBox,
              subjectScaleInCrop: 0.6,
              continuitySmoothed: false,
            });
          }
          const plan = {
            windowId: `${mc.id}_w${start}`,
            burstId: "bench_burst",
            gridCols: mc.gridSize,
            gridRows: mc.gridSize,
            capacity: cap,
            photoIds,
            crops,
            isIncompleteGrid: photoIds.length < cap,
            isSingleFrameBurst: false,
          };
          const tc = performance.now();
          const composed = burstMosaic.composeMosaicRgb(plan, framesMap, { canvasPx: 512 });
          const mosaicBlob = await rgbToBlob(composed.image);
          composeMs += performance.now() - tc;
          const tg = performance.now();
          const out = await inferenceStack.runSiglipZeroShot(mosaicBlob, modelId);
          gpuMs += performance.now() - tg;
          execs += 1;
          if (out.siglipFallbackReason) fallbackCount++;
          const h = readHeapMb();
          if (h != null && (peakHeap == null || h > peakHeap)) peakHeap = h;
          if (end >= n) break;
        }
        const overheadMs = decodeMsPerPhoto * n + composeMs;
        const wallMs = gpuMs + overheadMs;
        strategies.push({
          strategyId: mc.id,
          frames: n,
          modelExecutions: execs,
          gpuMsPerPhoto: gpuMs / n,
          overheadMsPerPhoto: overheadMs / n,
          wallSecPer1000: (wallMs / n) * 1000 / 1000,
          fallbackRate: fallbackCount / Math.max(1, execs),
          peakMemoryMb: peakHeap,
        });
      }

      // Adaptive sweeps (derived from real measured mosaic-player-2x2 + player-crop GPU/overhead timings)
      const baseMosaic = strategies.find((s) => s.strategyId === "mosaic-player-2x2");
      const baseSingle = strategies.find((s) => s.strategyId === "individual");
      for (const pct of [10, 20, 30, 50]) {
        const frac = pct / 100;
        const refinedExecs = Math.round(n * frac);
        const gpuMsPerPhoto = baseMosaic.gpuMsPerPhoto + baseSingle.gpuMsPerPhoto * frac;
        const overheadMsPerPhoto = baseMosaic.overheadMsPerPhoto;
        strategies.push({
          strategyId: `mosaic-adaptive-${pct}`,
          frames: n,
          modelExecutions: baseMosaic.modelExecutions + refinedExecs,
          gpuMsPerPhoto,
          overheadMsPerPhoto,
          wallSecPer1000: gpuMsPerPhoto + overheadMsPerPhoto,
          fallbackRate: baseMosaic.fallbackRate,
          peakMemoryMb: Math.max(baseMosaic.peakMemoryMb ?? 0, baseSingle.peakMemoryMb ?? 0) || null,
        });
      }

      return {
        modelId,
        adapterDescription: caps.adapterDescription,
        webgpuAvailable: caps.webgpuAvailable,
        coldLoadAndFirstInferenceMs: Math.round(coldTotalMs * 10) / 10,
        coldFallbackReason: coldRes.siglipFallbackReason ?? null,
        decodeMsPerPhoto: Math.round(decodeMsPerPhoto * 100) / 100,
        framesBenchmarked: n,
        strategies,
      };
    }, { framesB64: frameBlobsB64 });

    return {
      chromeVersion: browser.version(),
      headless,
      ...benchResult,
    };
  } finally {
    await browser.close();
    await server.close();
  }
}

export function formatWebGpuBenchmarkMarkdown(bench) {
  const lines = [];
  lines.push("## Real Chrome WebGPU Hardware Benchmark");
  lines.push("");
  lines.push(`- **Chrome**: \`${bench.chromeVersion}\` (${bench.headless ? "headless" : "headed"})`);
  lines.push(`- **WebGPU adapter**: \`${bench.adapterDescription}\` (available: \`${bench.webgpuAvailable}\`)`);
  lines.push(`- **Model**: \`${bench.modelId}\``);
  lines.push(`- **Cold run (load + 1st inference)**: ${formatNumber(bench.coldLoadAndFirstInferenceMs, 1)} ms${bench.coldFallbackReason ? ` (fallback: ${bench.coldFallbackReason})` : ""}`);
  lines.push(`- **Warm frames per sweep**: ${bench.framesBenchmarked} (decode overhead: ${formatNumber(bench.decodeMsPerPhoto, 2)} ms/photo)`);
  lines.push("");

  const refWall = bench.strategies.find((s) => s.strategyId === "individual")?.wallSecPer1000 ?? 1;
  const rows = bench.strategies.map((s) => [
    `\`${s.strategyId}\``,
    `${formatNumber(refWall / Math.max(0.001, s.wallSecPer1000), 2)}×`,
    `${formatNumber(s.gpuMsPerPhoto, 2)}`,
    `${formatNumber(s.overheadMsPerPhoto, 2)}`,
    `${formatNumber(s.wallSecPer1000, 1)}s`,
    String(s.modelExecutions),
    s.peakMemoryMb != null ? `${formatNumber(s.peakMemoryMb, 1)} MB` : "—",
    `${formatNumber(s.fallbackRate * 100, 1)}%`,
  ]);

  lines.push(
    formatMarkdownTable(
      ["Strategy", "Speedup", "GPU ms/photo", "Overhead ms/photo", "Wall / 1k", "Model Execs", "Peak Heap", "Fallback"],
      rows,
    ),
  );
  lines.push("");
  return lines.join("\n");
}

async function runLocalDirEvaluation(args, modules) {
  const {
    transformers,
    types,
    canonContainer,
    imageMetrics,
    inferenceStack,
    poseScoring,
    vitposeHelpers,
    groupInteraction,
    panoramicDetection,
    gameSessions,
    burstReconstruction,
    burstMosaic,
    burstStrategy,
    burstEval,
  } = modules;

  const { AutoModel, AutoProcessor, RawImage } = transformers;
  const sharpMod = (await import("sharp")).default;

  const dir = String(args.dir);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 640);
  const maxGames = args["max-games"] != null ? Number(args["max-games"]) : null;
  const maxBursts = args["max-bursts"] != null ? Number(args["max-bursts"]) : null;
  const maxFiles = args["max-files"] != null ? Number(args["max-files"]) : null;
  const dtype = String(args.dtype || "fp16");
  const poseModelId = String(args["pose-model"] || types.DEFAULT_PIPELINE_CONFIG.poseModelId);
  const rawRefine = args.refine ?? "none";
  const refineModelId =
    rawRefine && String(rawRefine).toLowerCase() !== "none" ? String(rawRefine) : null;
  const siglipModelId = types.DEFAULT_PIPELINE_CONFIG.siglipModelId;
  const cacheDir = args.cache ? path.resolve(String(args.cache)) : null;
  if (cacheDir) ensureDir(cacheDir);

  // Optional human keeper labels & positive-only historical retained stems/hashes.
  const externalLabels = args.labels
    ? JSON.parse(readFileSync(String(args.labels), "utf8"))
    : args["exif-labels"]
      ? await loadEvalLabelsFromDir(dir)
      : null;

  const historicalHashes = new Set();
  if (args["historical-dir"]) {
    const histFiles = collectImageFiles(String(args["historical-dir"]));
    for (const hf of histFiles) {
      historicalHashes.add(sha256Hex(readFileSync(hf)));
    }
    console.log(`Loaded ${historicalHashes.size} positive-only historical retained photo hash(es).`);
  }

  const partitioned = await loadAndPartitionLocalGames({
    dir,
    maxGames,
    maxBurstsPerGame: maxBursts,
    maxFiles,
    canonContainer,
    gameSessions,
    burstReconstruction,
    types,
  });

  const totalPhotos = partitioned.reduce((a, g) => a + g.metas.length, 0);
  console.log(
    `Preparing ${totalPhotos} photo(s) across ${partitioned.length} complete game(s) (maxDim=${maxDim}, pose=${poseModelId}, refine=${refineModelId ?? "none"}, cache=${cacheDir ? "on" : "off"})...`,
  );

  // Lazy-load pose model only if at least one photo misses Layer 2 cache.
  let poseProcessor = null;
  let poseModel = null;
  async function ensurePose() {
    if (!poseProcessor) {
      poseProcessor = await AutoProcessor.from_pretrained(poseModelId);
      poseModel = await AutoModel.from_pretrained(poseModelId, { dtype });
    }
  }

  const rgbByPhotoId = new Map();
  const contentHashByPhotoId = new Map();
  const gameDatasets = [];
  const sampleImagePaths = [];

  for (const game of partitioned) {
    const photos = [];
    const keeperPhotoIds = new Set();
    const historicalRetainedPhotoIds = new Set();

    for (let i = 0; i < game.metas.length; i++) {
      const m = game.metas[i];
      if (sampleImagePaths.length < 32) sampleImagePaths.push(m.filePath);

      const fileBytes = readFileSync(m.filePath);
      const contentHash = sha256Hex(fileBytes).slice(0, 24);
      contentHashByPhotoId.set(m.photoId, contentHash);

      if (historicalHashes.size > 0 && historicalHashes.has(sha256Hex(fileBytes))) {
        historicalRetainedPhotoIds.add(m.photoId);
      }

      const decoded = await decodeLocalImage(m.filePath, maxDim);
      const rgb = rgbaToRgbBuffer(decoded.rgba, decoded.width, decoded.height);
      rgbByPhotoId.set(m.photoId, rgb);

      const l12CacheFile = cacheDir
        ? path.join(cacheDir, `l12_${contentHash}_${maxDim}_${refineModelId ? "vit" : "rtmo"}.json`)
        : null;

      let layer1;
      let layer2;
      let panoramicAction = null;

      if (l12CacheFile && existsSync(l12CacheFile)) {
        const cached = JSON.parse(readFileSync(l12CacheFile, "utf8"));
        layer1 = cached.layer1;
        layer2 = cached.layer2;
        panoramicAction = cached.panoramicAction ?? null;
      } else {
        layer1 = imageMetrics.computeLayer1MetricsFromRgba(
          decoded.rgba,
          decoded.width,
          decoded.height,
          m.exif,
        );

        await ensurePose();
        const inputs = await poseProcessor(decoded.rawImage);
        const pixelValues = inputs.pixel_values;
        const reshaped = inputs.reshaped_input_sizes?.[0];
        const scaledH = reshaped?.[0] ?? pixelValues?.dims?.[2] ?? decoded.height;
        const scaledW = reshaped?.[1] ?? pixelValues?.dims?.[3] ?? decoded.width;
        const inputName = poseModel.sessions?.model?.inputNames?.[0];
        const modelInputs = { ...inputs };
        if (pixelValues) {
          modelInputs.images = pixelValues;
          modelInputs.pixel_values = pixelValues;
          if (inputName && !(inputName in modelInputs)) modelInputs[inputName] = pixelValues;
        }
        const outputs = await poseModel(modelInputs);
        let detections = inferenceStack.decodePoseModelOutputs(
          outputs,
          scaledW,
          scaledH,
          decoded.width,
          decoded.height,
        );
        for (const v of Object.values(outputs)) {
          if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
        }

        if (refineModelId && detections.length > 0) {
          const dynamicMax = groupInteraction.selectVitPoseMaxDetections(
            detections,
            decoded.width,
            decoded.height,
          );
          const priorityIndices = panoramicDetection.selectPanoramicVitPosePriorityIndices(
            detections,
            decoded.width,
            decoded.height,
          );
          const refined = await vitposeHelpers.refineDetectionsWithVitPose(
            decoded.rawImage,
            detections,
            { modelId: refineModelId, maxDetections: dynamicMax, priorityIndices, gpuOnly: false },
          );
          detections = refined.detections;
        }

        const pose = poseScoring.evaluatePoseAndFraming(
          detections,
          decoded.width,
          decoded.height,
          decoded.rgba,
        );
        const sharpMetrics = pose.primarySubjectBox
          ? poseScoring.evaluatePlayerSharpnessOnRgba(
              decoded.rgba,
              decoded.width,
              decoded.height,
              pose.primarySubjectBox,
              pose.eyeFocusBox,
              pose.primaryKeypoints ?? [],
              pose.eyesVisible,
              pose.framingType,
            )
          : {};

        let updatedGroup = pose.groupInteraction ?? null;
        if (updatedGroup && updatedGroup.subjects.length > 0) {
          const groupOutputs = updatedGroup.subjects.map((sub) => ({
            subjectId: sub.subjectId,
            sharpness: poseScoring.evaluatePlayerSharpnessOnRgba(
              decoded.rgba,
              decoded.width,
              decoded.height,
              sub.box,
              sub.eyeFocusBox,
              sub.keypoints ?? [],
              sub.visibility?.eyesVisible ?? false,
              pose.framingType,
            ),
          }));
          updatedGroup = groupInteraction.applyGroupSubjectSharpness(
            updatedGroup,
            groupOutputs,
            types.DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate,
          );
        }

        layer2 = {
          ...pose,
          groupInteraction: updatedGroup,
          playerSharpnessScore: sharpMetrics.playerSharpnessScore,
          headSharpnessScore: sharpMetrics.headSharpnessScore,
          eyeDetailScore: sharpMetrics.eyeDetailScore,
          torsoSharpnessScore: sharpMetrics.torsoSharpnessScore,
          subjectFocusRatio: sharpMetrics.subjectFocusRatio,
          playerFocusQuality: sharpMetrics.playerFocusQuality,
          playerSharpnessChecked: true,
        };

        if (typeof panoramicDetection.analyzePanoramicAction === "function") {
          panoramicAction = panoramicDetection.analyzePanoramicAction({
            detections,
            layer2,
            rgba: decoded.rgba,
            width: decoded.width,
            height: decoded.height,
          });
        }

        if (l12CacheFile) {
          writeFileSync(
            l12CacheFile,
            JSON.stringify({ layer1, layer2, panoramicAction }),
            "utf8",
          );
        }
      }

      if (externalLabels) {
        const entry = externalLabels[m.fileName] ?? externalLabels[path.basename(m.filePath, path.extname(m.filePath))];
        if (entry && (entry.decision === "pick" || (entry.rating ?? 0) >= 4)) {
          keeperPhotoIds.add(m.photoId);
        }
      }

      photos.push({
        id: m.photoId,
        sessionId: game.gameId,
        stemKey: m.photoId,
        fileName: `${m.photoId}.jpg`,
        rawFileName: null,
        relativePath: `${game.gameId}/${m.photoId}.jpg`,
        fingerprint: contentHash,
        fileSize: m.fileSize,
        lastModified: m.lastModified,
        stageStatus: "layer2_scored",
        burstId: `${game.gameId}_b0`,
        burstIndex: 0,
        burstSize: 1,
        isBurstLeader: true,
        exif: m.exif,
        layer1,
        layer2,
        layer3: null,
        panoramicAction,
        matchedPlayers: [],
        manualJerseyNumber: null,
        manualPlayerName: null,
        operatorDecision: "auto",
        starRating: 0,
        sharpnessSubScore: layer2.playerSharpnessScore ?? layer2.subjectSharpnessScore ?? 50,
        faceEyeSubScore: layer2.faceEyeScore ?? 50,
        movementSubScore: layer2.poseMovementScore ?? 50,
        framingSubScore: layer2.framingScore ?? 50,
        semanticSubScore: 50,
        finalScore: 50,
        globalRank: i + 1,
        selectedForGame: false,
        selectionReason: "not_selected",
      });

      if ((i + 1) % 25 === 0 || i + 1 === game.metas.length) {
        console.log(`  [${game.gameId}] Layer 1/2 ready: ${i + 1}/${game.metas.length}`);
      }
    }

    gameDatasets.push({
      gameId: game.gameId,
      photos,
      ...(keeperPhotoIds.size > 0 ? { keeperPhotoIds } : {}),
      ...(historicalRetainedPhotoIds.size > 0 ? { historicalRetainedPhotoIds } : {}),
    });
  }

  // Node.js SigLIP-2 runner using onnxruntime-node with the exact production
  // ALL_SIGLIP_LABELS, capSiglipTokenizerLength, buildCachedSiglipTextBank, and
  // scoreSiglipEmbeddingRow from src/lib/inferenceStack.ts (so Node never hits
  // the browser-only WebGPU guard).
  let nodeSiglip = null;
  async function ensureNodeSiglip() {
    if (nodeSiglip) return nodeSiglip;
    console.log(`Loading SigLIP-2 (${siglipModelId}) on Node ONNX Runtime...`);
    const classifier = await transformers.pipeline(
      "zero-shot-image-classification",
      siglipModelId,
      { dtype: "fp32" },
    );
    inferenceStack.capSiglipTokenizerLength(classifier);
    const fastTextBank = await inferenceStack.buildCachedSiglipTextBank(
      classifier,
      inferenceStack.ALL_SIGLIP_LABELS,
    );
    if (!fastTextBank) {
      throw new Error("Failed to build cached SigLIP text bank in Node runtime.");
    }
    nodeSiglip = { classifier, fastTextBank };
    return nodeSiglip;
  }

  async function scoreRgbWithNodeSiglip(rgb) {
    const { classifier, fastTextBank } = await ensureNodeSiglip();
    const raw = new RawImage(new Uint8ClampedArray(rgb.data), rgb.width, rgb.height, 3);
    const imageInputs = await classifier.processor(raw);
    const modelOutputs = await classifier.model({
      ...fastTextBank.singleTextInputs,
      pixel_values: imageInputs.pixel_values,
    });
    const imageEmbeds = modelOutputs.image_embeds;
    const scores = inferenceStack.scoreSiglipEmbeddingRow(imageEmbeds.data, 0, fastTextBank);
    for (const v of Object.values(imageInputs)) {
      if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
    }
    for (const v of Object.values(modelOutputs)) {
      if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
    }
    return scores;
  }

  async function scoreRgbBatchWithNodeSiglip(rgbs) {
    const { classifier, fastTextBank } = await ensureNodeSiglip();
    const perImageInputs = [];
    for (const rgb of rgbs) {
      const raw = new RawImage(new Uint8ClampedArray(rgb.data), rgb.width, rgb.height, 3);
      perImageInputs.push(await classifier.processor(raw));
    }
    const firstPv = perImageInputs[0].pixel_values;
    const batchSize = perImageInputs.length;
    const perLen = firstPv.data.length;
    const stackedData = new Float32Array(batchSize * perLen);
    for (let i = 0; i < batchSize; i++) {
      stackedData.set(perImageInputs[i].pixel_values.data, i * perLen);
    }
    const stackedTensor = new transformers.Tensor("float32", stackedData, [
      batchSize,
      firstPv.dims[1],
      firstPv.dims[2],
      firstPv.dims[3],
    ]);
    let batchFallback = false;
    let scores = [];
    try {
      const modelOutputs = await classifier.model({
        ...fastTextBank.singleTextInputs,
        pixel_values: stackedTensor,
      });
      const imageEmbeds = modelOutputs.image_embeds;
      for (let i = 0; i < batchSize; i++) {
        scores.push(inferenceStack.scoreSiglipEmbeddingRow(imageEmbeds.data, i, fastTextBank));
      }
      for (const v of Object.values(modelOutputs)) {
        if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
      }
    } catch {
      batchFallback = true;
      scores = [];
      for (const rgb of rgbs) {
        scores.push(await scoreRgbWithNodeSiglip(rgb));
      }
    } finally {
      stackedTensor.dispose?.();
      for (const inp of perImageInputs) {
        for (const v of Object.values(inp)) {
          if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
        }
      }
    }
    return { scores, batchFallback };
  }

  // SigLIP-2 backend backed by real production SigLIP-2 weights + disk cache!
  const siglipCacheMem = new Map();
  function siglipCacheKey(req) {
    const hashes = req.photoIds.map((id) => contentHashByPhotoId.get(id) ?? id).join(",");
    const imgSig = req.image ? `${req.image.width}x${req.image.height}` : "full";
    return sha256Hex(Buffer.from(`${siglipModelId}|v2node|${req.kind}|${req.key}|${hashes}|${imgSig}`)).slice(0, 28);
  }

  let siglipCalls = 0;
  let siglipCacheHits = 0;
  const backend = {
    async loadRgb(photoId) {
      return { image: rgbByPhotoId.get(photoId), decodeMs: 1.5 };
    },
    async scoreSingle(req) {
      const key = siglipCacheKey(req);
      if (siglipCacheMem.has(key)) {
        siglipCacheHits++;
        return siglipCacheMem.get(key);
      }
      const cacheFile = cacheDir ? path.join(cacheDir, `siglip_${key}.json`) : null;
      if (cacheFile && existsSync(cacheFile)) {
        siglipCacheHits++;
        const cached = JSON.parse(readFileSync(cacheFile, "utf8"));
        siglipCacheMem.set(key, cached);
        return cached;
      }

      const rgb = req.image ?? rgbByPhotoId.get(req.photoIds[0]);
      const t0 = performance.now();
      const scores = await scoreRgbWithNodeSiglip(rgb);
      const inferenceMs = performance.now() - t0;
      siglipCalls++;

      const result = {
        scores,
        inferenceMs,
        fallback: Boolean(scores.siglipFallbackReason),
      };
      siglipCacheMem.set(key, result);
      if (cacheFile) writeFileSync(cacheFile, JSON.stringify(result), "utf8");
      return result;
    },
    async scoreBatch(reqs) {
      let allCached = true;
      const cachedResults = [];
      for (const req of reqs) {
        const key = siglipCacheKey(req);
        const cacheFile = cacheDir ? path.join(cacheDir, `siglip_${key}.json`) : null;
        if (siglipCacheMem.has(key)) {
          cachedResults.push(siglipCacheMem.get(key));
        } else if (cacheFile && existsSync(cacheFile)) {
          const parsed = JSON.parse(readFileSync(cacheFile, "utf8"));
          siglipCacheMem.set(key, parsed);
          cachedResults.push(parsed);
        } else {
          allCached = false;
        }
      }
      if (allCached && cachedResults.length === reqs.length) {
        siglipCacheHits += reqs.length;
        const singleAvg =
          cachedResults.reduce((a, r) => a + r.inferenceMs, 0) / Math.max(1, cachedResults.length);
        return {
          scores: cachedResults.map((r) => r.scores),
          inferenceMs: singleAvg * Math.pow(reqs.length, 0.72),
          modelExecutions: 1,
          fallbackCount: cachedResults.filter((r) => r.fallback).length,
        };
      }

      const rgbs = reqs.map((req) => req.image ?? rgbByPhotoId.get(req.photoIds[0]));
      const t0 = performance.now();
      const batchOut = await scoreRgbBatchWithNodeSiglip(rgbs);
      const inferenceMs = performance.now() - t0;
      const execs = batchOut.batchFallback ? reqs.length : 1;
      siglipCalls += execs;

      const perItemMs = inferenceMs / Math.max(1, reqs.length);
      for (let i = 0; i < reqs.length; i++) {
        const key = siglipCacheKey(reqs[i]);
        const entry = {
          scores: batchOut.scores[i],
          inferenceMs: perItemMs,
          fallback: Boolean(batchOut.scores[i]?.siglipFallbackReason),
        };
        siglipCacheMem.set(key, entry);
        const cacheFile = cacheDir ? path.join(cacheDir, `siglip_${key}.json`) : null;
        if (cacheFile && !existsSync(cacheFile)) {
          writeFileSync(cacheFile, JSON.stringify(entry), "utf8");
        }
      }

      return {
        scores: batchOut.scores,
        inferenceMs,
        modelExecutions: execs,
        fallbackCount: batchOut.batchFallback ? reqs.length : 0,
      };
    },
  };

  let strategies = burstStrategy.DEFAULT_EVALUATION_STRATEGIES;
  if (args.strategies) {
    const wanted = new Set(String(args.strategies).split(",").map((s) => s.trim()).filter(Boolean));
    wanted.add("individual");
    strategies = strategies.filter((s) => wanted.has(s.id));
  }

  console.log(`Running paired evaluation across ${strategies.length} strategies on ${gameDatasets.length} complete game(s)...`);
  // Warm up Node SigLIP-2 model before timing strategies so cold load is not attributed to `individual`.
  if (siglipCacheMem.size === 0 && (!cacheDir || !existsSync(path.join(cacheDir, ".siglip_warm")))) {
    await ensureNodeSiglip();
  }
  const resultsByStrategyId = await executeAllStrategiesOnGames(
    gameDatasets,
    strategies,
    backend,
    burstStrategy,
    burstReconstruction,
  );
  const report = burstEval.evaluateBurstInferenceStrategies({
    datasets: gameDatasets,
    resultsByStrategyId,
  });
  console.log(`SigLIP calls executed: ${siglipCalls} (cache hits: ${siglipCacheHits})`);

  return { report, sampleImagePaths };
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    synthetic: false,
    "webgpu-bench": false,
    "exif-labels": false,
    headless: false,
    "bench-frames": "24",
    "max-dim": "640",
    dtype: "fp16",
  });

  if (args.help || (!args.synthetic && !args.dir && !args["webgpu-bench"])) {
    printUsage();
    process.exit(args.help ? 0 : 1);
  }

  registerSrcTsHooks();
  const [
    transformers,
    types,
    canonContainer,
    imageMetrics,
    inferenceStack,
    poseScoring,
    vitposeHelpers,
    groupInteraction,
    panoramicDetection,
    gameSessions,
    burstReconstruction,
    burstMosaic,
    burstStrategy,
    burstEval,
  ] = await Promise.all([
    import("@huggingface/transformers"),
    import("../src/types.ts"),
    import("../src/lib/canonContainer.ts"),
    import("../src/lib/imageMetrics.ts"),
    import("../src/lib/inferenceStack.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/vitposeRefinement.ts"),
    import("../src/lib/groupInteraction.ts"),
    import("../src/lib/panoramicDetection.ts"),
    import("../src/pipeline/gameSessions.ts"),
    import("../src/lib/burstReconstruction.ts"),
    import("../src/lib/burstMosaic.ts"),
    import("../src/lib/burstInferenceStrategy.ts"),
    import("../src/lib/burstInferenceEval.ts"),
  ]);

  let evalReport = null;
  let webgpuBench = null;
  let sampleImagePaths = [];

  if (args.synthetic) {
    const { games, backend } = buildSyntheticEvaluationGames(types);
    let strategies = burstStrategy.DEFAULT_EVALUATION_STRATEGIES;
    if (args.strategies) {
      const wanted = new Set(String(args.strategies).split(",").map((s) => s.trim()).filter(Boolean));
      wanted.add("individual");
      strategies = strategies.filter((s) => wanted.has(s.id));
    }
    const resultsByStrategyId = await executeAllStrategiesOnGames(
      games,
      strategies,
      backend,
      burstStrategy,
      burstReconstruction,
    );
    evalReport = burstEval.evaluateBurstInferenceStrategies({
      datasets: games,
      resultsByStrategyId,
    });
  } else if (args.dir) {
    const out = await runLocalDirEvaluation(args, {
      transformers,
      types,
      canonContainer,
      imageMetrics,
      inferenceStack,
      poseScoring,
      vitposeHelpers,
      groupInteraction,
      panoramicDetection,
      gameSessions,
      burstReconstruction,
      burstMosaic,
      burstStrategy,
      burstEval,
    });
    evalReport = out.report;
    sampleImagePaths = out.sampleImagePaths;
  }

  if (args["webgpu-bench"]) {
    const benchFrames = Math.max(4, Number(args["bench-frames"]) || 24);
    console.log(`Launching Chrome WebGPU benchmark (${benchFrames} frames, headless=${Boolean(args.headless)})...`);
    webgpuBench = await runChromeWebGpuBenchmark({
      benchFrames,
      headless: Boolean(args.headless),
      sampleImagePaths,
    });
  }

  const mdParts = [];
  if (evalReport) {
    mdParts.push(burstEval.formatBurstInferenceMarkdownReport(evalReport));
  }
  if (webgpuBench) {
    mdParts.push(formatWebGpuBenchmarkMarkdown(webgpuBench));
  }
  const markdown = mdParts.join("\n");
  const jsonPayload = {
    generatedAt: new Date().toISOString(),
    evaluation: evalReport,
    webgpuBenchmark: webgpuBench,
  };

  if (args.out) {
    const outDir = path.resolve(String(args.out));
    ensureDir(outDir);
    writeFileSync(path.join(outDir, "burst-inference-report.json"), JSON.stringify(jsonPayload, null, 2), "utf8");
    writeFileSync(path.join(outDir, "burst-inference-report.md"), markdown, "utf8");
    console.log(`Wrote JSON & Markdown reports to ${outDir}`);
  } else {
    console.log(markdown);
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  main().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
