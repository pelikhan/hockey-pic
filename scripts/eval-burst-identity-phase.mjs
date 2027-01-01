#!/usr/bin/env node
/**
 * Offline evaluation of the experimental Burst Player Identification phase.
 *
 * Runs production code on local photos: EXIF capture times, whole-game burst
 * reconstruction, Stage-1 pose (RTMO), player sharpness, pose-guided jersey crops,
 * the local image-to-text jersey reader and `runBurstIdentity`. Every model runs on
 * a GPU execution provider; there is no CPU fallback.
 *
 * Reports aggregates only (no file paths or player names). Without EXIF jersey labels
 * from Labelling Mode, the report describes coverage and self-consistency, not accuracy.
 */

import { createHash } from "node:crypto";
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, readSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  collectImageFiles,
  decodeLocalImage,
  formatMarkdownTable,
  loadEvalLabelsFromDir,
  parseCliArgs,
  registerSrcTsHooks,
} from "./eval-lib.mjs";

const GPU_DEVICES = new Set(["webgpu", "coreml", "cuda", "dml"]);

function printUsage() {
  console.log(`Usage:
  node scripts/eval-burst-identity-phase.mjs --dir /path/to/photos [options]

Options:
  --dir <path>          Photos; games split by top-level subfolder and 45-minute gaps (required)
  --device <d>          GPU execution provider: webgpu (default), coreml, cuda or dml
  --max-photos <n>      Photos per game, in capture order (default: all)
  --max-dim <px>        Preview size used for pose, like Studio (default: 768)
  --model <id>          Jersey reader model (default: DEFAULT_BURST_IDENTITY_MODEL_ID)
  --max-reads <n>       Photos decoded for reads per run (default: phase limit)
  --cache <dir>         Cache pose results by file content (outside the repository)
  --json <path>         Write the aggregate report as JSON
  --help                Show this help`);
}

function sha(bytes) {
  return createHash("sha256").update(bytes).digest("hex").slice(0, 24);
}

function readHeader(filePath) {
  const size = Math.min(statSync(filePath).size, 131_072);
  const buf = Buffer.allocUnsafe(size);
  const fd = openSync(filePath, "r");
  try {
    readSync(fd, buf, 0, size, 0);
  } finally {
    closeSync(fd);
  }
  return new Blob([buf], { type: "image/jpeg" });
}

function groupByGame(root, files) {
  const games = new Map();
  for (const filePath of files) {
    const parts = path.relative(root, filePath).split(path.sep);
    const key = parts.length > 1 ? parts[0] : ".";
    if (!games.has(key)) games.set(key, []);
    games.get(key).push(filePath);
  }
  return [...games.entries()].sort(([a], [b]) => a.localeCompare(b)).map(([, list]) => list);
}

function pct(n, d) {
  return d > 0 ? Math.round((n / d) * 1000) / 10 : null;
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), { device: "webgpu", "max-dim": "768" });
  if (args.help || !args.dir) {
    printUsage();
    process.exit(args.help ? 0 : 1);
  }
  const device = String(args.device);
  if (!GPU_DEVICES.has(device)) {
    console.error(`--device must be a GPU execution provider (${[...GPU_DEVICES].join(", ")}); CPU is not allowed.`);
    process.exit(1);
  }

  registerSrcTsHooks();
  const [transformers, types, canonContainer, burstReconstruction, inferenceStack, poseScoring, burstIdentity, jerseyReader, gameSessions] =
    await Promise.all([
      import("@huggingface/transformers"),
      import("../src/types.ts"),
      import("../src/lib/canonContainer.ts"),
      import("../src/lib/burstReconstruction.ts"),
      import("../src/lib/inferenceStack.ts"),
      import("../src/lib/poseScoring.ts"),
      import("../src/lib/burstIdentity.ts"),
      import("../src/lib/jerseyReader.ts"),
      import("../src/pipeline/gameSessions.ts"),
    ]);
  const { AutoModel, AutoProcessor, RawImage, pipeline } = transformers;

  const root = path.resolve(String(args.dir));
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const maxPhotos = args["max-photos"] ? Math.max(1, Number(args["max-photos"])) : null;
  const modelId = String(args.model || burstIdentity.DEFAULT_BURST_IDENTITY_MODEL_ID);
  const cacheDir = args.cache ? path.resolve(String(args.cache)) : null;
  if (cacheDir) mkdirSync(cacheDir, { recursive: true });
  const poseModelId = types.DEFAULT_PIPELINE_CONFIG.poseModelId;

  const files = collectImageFiles(root).filter((f) => /\.jpe?g$/i.test(f));
  if (files.length === 0) throw new Error("No JPEG photos found.");
  const labels = await loadEvalLabelsFromDir(root, files);
  const jerseyLabels = new Map(
    [...labels.labelsByRelPath.entries()].filter(([, label]) => label.jersey).map(([rel, label]) => [rel, String(label.jersey)]),
  );

  console.log(`Loading pose (${poseModelId}) and jersey reader (${modelId}) on ${device}...`);
  const loadStarted = performance.now();
  const poseProcessor = await AutoProcessor.from_pretrained(poseModelId);
  const poseModel = await AutoModel.from_pretrained(poseModelId, { device, dtype: "fp32" });
  const recognizer = await pipeline("image-to-text", modelId, {
    device,
    dtype: { encoder_model: "fp32", decoder_model_merged: "fp32" },
  });
  const decode = jerseyReader.createCropDecoder(recognizer);
  const loadMs = performance.now() - loadStarted;

  const photos = [];
  const fileById = new Map();
  let poseMs = 0;
  let posed = 0;
  let gameIndex = 0;
  const gameMetas = [];
  for (const folderFiles of groupByGame(root, files)) {
    const metas = [];
    for (const filePath of folderFiles) {
      const container = await canonContainer.inspectPhotoContainer(readHeader(filePath), path.basename(filePath));
      metas.push({ filePath, exif: container.exif, captureTimeMs: container.exif.captureTimeMs ?? statSync(filePath).mtimeMs });
    }
    // Production game split: 45-minute capture gaps within a folder.
    const sessions = gameSessions.detectGameSessions(metas.map((m, i) => ({
      id: String(i), fileName: path.basename(m.filePath), relativePath: m.filePath,
      lastModified: m.captureTimeMs, sizeBytes: statSync(m.filePath).size,
    })));
    for (const session of sessions) gameMetas.push([...session.photoIds].map((i) => metas[Number(i)]));
  }
  for (const metas of gameMetas) {
    gameIndex += 1;
    const gameId = `game_${String(gameIndex).padStart(2, "0")}`;
    metas.sort((a, b) => a.captureTimeMs - b.captureTimeMs || a.filePath.localeCompare(b.filePath));
    for (const [index, meta] of metas.slice(0, maxPhotos ?? metas.length).entries()) {
      const id = `${gameId}_p${String(index + 1).padStart(5, "0")}`;
      const bytes = readFileSync(meta.filePath);
      const cacheFile = cacheDir ? path.join(cacheDir, `pose_${sha(bytes)}_${maxDim}.json`) : null;
      let layer2;
      if (cacheFile && existsSync(cacheFile)) {
        layer2 = JSON.parse(readFileSync(cacheFile, "utf8"));
      } else {
        const started = performance.now();
        const decoded = await decodeLocalImage(meta.filePath, maxDim);
        const inputs = await poseProcessor(decoded.rawImage);
        const pixelValues = inputs.pixel_values;
        const reshaped = inputs.reshaped_input_sizes?.[0];
        const scaledH = reshaped?.[0] ?? pixelValues?.dims?.[2] ?? decoded.height;
        const scaledW = reshaped?.[1] ?? pixelValues?.dims?.[3] ?? decoded.width;
        const inputName = poseModel.sessions?.model?.inputNames?.[0];
        const modelInputs = { ...inputs, images: pixelValues, pixel_values: pixelValues };
        if (inputName && !(inputName in modelInputs)) modelInputs[inputName] = pixelValues;
        const outputs = await poseModel(modelInputs);
        const detections = inferenceStack.decodePoseModelOutputs(outputs, scaledW, scaledH, decoded.width, decoded.height);
        for (const value of Object.values(outputs)) value?.dispose?.();
        layer2 = { ...poseScoring.evaluatePoseAndFraming(detections, decoded.width, decoded.height, decoded.rgba), playerSharpnessChecked: true };
        poseMs += performance.now() - started;
        posed += 1;
        if (cacheFile) writeFileSync(cacheFile, JSON.stringify(layer2));
      }
      const stat = statSync(meta.filePath);
      const photo = {
        id,
        sessionId: "eval",
        fileName: path.basename(meta.filePath),
        relativePath: path.relative(root, meta.filePath),
        lastModified: stat.mtimeMs,
        burstId: id,
        burstIndex: 0,
        burstSize: 1,
        exif: { ...meta.exif, captureTimeMs: meta.captureTimeMs },
        learningGameId: gameId,
        layer1: null,
        layer2,
        matchedPlayers: [],
        manualJerseyNumber: null,
        operatorDecision: "auto",
      };
      photos.push(photo);
      fileById.set(id, meta.filePath);
    }
  }

  const bursts = [];
  for (const game of new Set(photos.map((p) => p.learningGameId))) {
    const gamePhotos = photos.filter((p) => p.learningGameId === game);
    bursts.push(...burstReconstruction.reconstructBursts(gamePhotos, {
      burstGapMs: types.DEFAULT_PIPELINE_CONFIG.burstGapMs,
      mode: types.DEFAULT_PIPELINE_CONFIG.burstDetectionMode,
    }));
  }
  console.log(`Prepared ${photos.length} photos in ${gameIndex} game(s) and ${bursts.length} burst(s); ${posed} new poses.`);

  let cropMs = 0;
  let crops = 0;
  let readPhotoMs = 0;
  let readPhotos = 0;
  const rawReads = [];
  const recognize = async (photo, targets) => {
    const started = performance.now();
    const filePath = fileById.get(photo.id);
    // Same decode as pose (no EXIF rotation), at full resolution.
    const image = await RawImage.read(filePath);
    const rgba = new Uint8ClampedArray(image.clone().rgba().data);
    const timedDecode = async (crop) => {
      const t = performance.now();
      const out = await decode(crop);
      cropMs += performance.now() - t;
      crops += 1;
      return out;
    };
    const results = await jerseyReader.readJerseyTargets(rgba, image.width, image.height, targets, timedDecode);
    for (const result of results) for (const read of result.reads) rawReads.push({ photoId: photo.id, key: result.observationKey, read });
    if (process.env.BPI_DEBUG_READS) {
      for (const result of results) for (const read of result.reads) console.log(`  ${photo.id} ${read.kind} ${JSON.stringify(read.text)} ${read.confidence.toFixed(2)}`);
    }
    readPhotoMs += performance.now() - started;
    readPhotos += 1;
    return results;
  };

  const runOnce = async (input) => burstIdentity.runBurstIdentity({
    bursts: input,
    gameKeyOf: (p) => p.learningGameId,
    modelId,
    recognize,
    signal: new AbortController().signal,
    ...(args["max-reads"] ? { limits: { maxPhotosPerRun: Number(args["max-reads"]) } } : {}),
  });

  const cold = await runOnce(bursts);
  const warmInput = bursts.map((burst) => burst.map((p) => ({ ...p, burstIdentity: cold.shadows.get(p.id) })));
  const warmStarted = performance.now();
  const warm = await runOnce(warmInput);
  const warmMs = performance.now() - warmStarted;
  const sameWarm = JSON.stringify([...warm.shadows.entries()].map(([id, s]) => [id, s.observations]))
    === JSON.stringify([...cold.shadows.entries()].map(([id, s]) => [id, s.observations]));

  // Self-consistency: tracklets with two or more confident reads that agree.
  const observations = [...cold.shadows.values()].flatMap((s) => s.observations);
  const byTracklet = new Map();
  for (const o of observations) byTracklet.set(o.trackletKey, o);
  const states = {};
  for (const o of byTracklet.values()) states[o.state] = (states[o.state] ?? 0) + 1;
  const confident = rawReads.filter(({ read }) => burstIdentity.classifyRead(read)?.kind === "number");

  // Labelled primaries: compare suggestions and confident primary reads against EXIF jersey labels.
  let labelled = 0;
  let correct = 0;
  let wrong = 0;
  let abstained = 0;
  let readCorrect = 0;
  let readWrong = 0;
  const primaryReadByPhoto = new Map();
  for (const { photoId, key, read } of confident) {
    const o = cold.shadows.get(photoId)?.observations.find((obs) => obs.key === key);
    if (o?.isPrimary) primaryReadByPhoto.set(photoId, burstIdentity.classifyRead(read).jerseyNumber);
  }
  for (const photo of photos) {
    const truth = jerseyLabels.get(photo.relativePath.split(path.sep).join("/"));
    if (!truth) continue;
    labelled += 1;
    const primary = cold.shadows.get(photo.id)?.observations.find((o) => o.isPrimary);
    if (!primary?.suggestedNumber) abstained += 1;
    else if (primary.suggestedNumber === truth) correct += 1;
    else wrong += 1;
    const read = primaryReadByPhoto.get(photo.id);
    if (read) {
      if (read === truth) readCorrect += 1;
      else readWrong += 1;
    }
  }

  const report = {
    photos: photos.length,
    games: gameIndex,
    bursts: bursts.length,
    multiFrameBursts: bursts.filter((b) => b.length > 1).length,
    device,
    poseModelId,
    poseRefinement: "none (ViTPose cannot use WebGPU from Node)",
    modelId,
    timing: {
      modelLoadMs: Math.round(loadMs),
      posePerPhotoMs: posed > 0 ? Math.round(poseMs / posed) : null,
      coldPhaseMs: cold.summary.elapsedMs,
      warmPhaseMs: Math.round(warmMs),
      readPerPhotoMs: readPhotos > 0 ? Math.round(readPhotoMs / readPhotos) : null,
      recognizerPerCropMs: crops > 0 ? Math.round(cropMs / crops) : null,
    },
    summary: cold.summary,
    rosterSizeByGame: [...cold.roster.values()].map((entries) => entries.length),
    trackletStates: states,
    reads: {
      crops: rawReads.length,
      confident: confident.length,
      withDigits: rawReads.filter(({ read }) => /\d/.test(read.text)).length,
    },
    warmRerun: { photosRead: warm.summary.photosRead, cachedPhotos: warm.summary.cachedPhotos, identical: sameWarm },
    labels: {
      jerseyLabelledPhotos: labelled,
      primarySuggestion: { correct, wrong, abstained, precision: pct(correct, correct + wrong), coverage: pct(correct + wrong, labelled) },
      primaryConfidentRead: { correct: readCorrect, wrong: readWrong, precision: pct(readCorrect, readCorrect + readWrong) },
    },
  };

  console.log("\n## Burst Player Identification (shadow)\n");
  console.log(formatMarkdownTable(["Metric", "Value"], [
    ["Photos / games / bursts (multi-frame)", `${report.photos} / ${report.games} / ${report.bursts} (${report.multiFrameBursts})`],
    ["Tracked players", String(cold.summary.tracklets)],
    ["Tracklet states", Object.entries(states).map(([k, v]) => `${k} ${v}`).join(", ")],
    ["Photos read / crops / confident crops", `${cold.summary.photosRead} / ${rawReads.length} / ${confident.length}`],
    ["Learned numbers per game", report.rosterSizeByGame.join(", ") || "none"],
    ["Suggested tracklets", `${cold.summary.suggested} of ${cold.summary.tracklets}`],
    ["Conflicts", String(cold.summary.conflicts)],
    ["Cold / warm phase", `${report.timing.coldPhaseMs} ms / ${report.timing.warmPhaseMs} ms (warm decoded ${warm.summary.photosRead} photos, identical=${sameWarm})`],
    ["Per read photo / per crop", `${report.timing.readPerPhotoMs} ms / ${report.timing.recognizerPerCropMs} ms`],
    ["Jersey-labelled photos", String(labelled)],
    ["Primary suggestion precision / coverage", labelled ? `${report.labels.primarySuggestion.precision ?? "n/a"}% / ${report.labels.primarySuggestion.coverage ?? "n/a"}%` : "no labels"],
  ]));
  if (args.json) writeFileSync(path.resolve(String(args.json)), JSON.stringify(report, null, 2));
  await recognizer.dispose();
  await poseModel.dispose();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
