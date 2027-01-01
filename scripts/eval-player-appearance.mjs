#!/usr/bin/env node
/**
 * Offline Player Appearance Feature Evaluator (`src/lib/playerAppearance.ts`).
 *
 * Evaluates whether adding SigLIP-2 player-crop appearance features (hair length,
 * hair color, stick color, compact 64-d visual Re-ID embedding) improves player
 * differentiation and pose-identity quality on real hockey bursts.
 *
 * Privacy: prints and writes aggregate metrics only — never logs local paths,
 * filenames, or player names.
 */

import { readFileSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  collectImageFiles,
  decodeLocalImage,
  formatMarkdownTable,
  formatNumber,
  mean,
  median,
  parseCliArgs,
  registerSrcTsHooks,
} from "./eval-lib.mjs";

function printUsage() {
  console.log(`Usage:
  node scripts/eval-player-appearance.mjs --dir /path/to/photos [options]

Options:
  --dir <path>             Root directory of local hockey photos (required)
  --limit <n>              Photo sample budget (default: 64)
  --max-dim <px>           Preview longest-edge size (default: 768)
  --pose-model <id>        Stage-1 pose model (default: DEFAULT_PIPELINE_CONFIG.poseModelId)
  --device <d>             ONNX Runtime device: webgpu, coreml, or cpu (default: webgpu)
  --dtype <d>              Model dtype (default: fp16)
  --burst-gap-ms <ms>      Max capture gap within a burst (default: 2000)
  --json <path>            Write aggregate-only JSON report
  --help                   Show this help text
`);
}

function cosineSim(a, b) {
  if (!a || !b || a.length !== b.length || a.length === 0) return null;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 1e-8 ? dot / denom : null;
}

function computeRocAuc(positives, negatives) {
  if (positives.length === 0 || negatives.length === 0) return null;
  let wins = 0;
  let ties = 0;
  for (const p of positives) {
    for (const n of negatives) {
      if (p > n) wins++;
      else if (p === n) ties++;
    }
  }
  return (wins + 0.5 * ties) / (positives.length * negatives.length);
}

/**
 * Samples contiguous multi-frame bursts round-robin across game folders using file mtime
 * / sequence order so each burst contains 3-5 consecutive frames of the same play.
 */
function sampleContiguousBursts(allFiles, rootDir, limit, burstGapMs) {
  const root = path.resolve(rootDir);
  const byFolder = new Map();
  for (const f of allFiles) {
    const rel = path.relative(root, f);
    const folder = path.dirname(rel);
    if (!byFolder.has(folder)) byFolder.set(folder, []);
    byFolder.get(folder).push(f);
  }

  const folderBursts = new Map();
  for (const [folder, files] of [...byFolder.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const withTime = files.map((filePath) => ({
      filePath,
      mtimeMs: statSync(filePath).mtimeMs,
    }));
    const bursts = [];
    let current = [];
    for (const item of withTime) {
      if (
        current.length > 0 &&
        Math.abs(item.mtimeMs - current[current.length - 1].mtimeMs) > burstGapMs
      ) {
        if (current.length >= 3) bursts.push(current.slice(0, 4));
        current = [item];
      } else {
        current.push(item);
      }
    }
    if (current.length >= 3) bursts.push(current.slice(0, 4));
    if (bursts.length > 0) {
      folderBursts.set(folder, bursts);
    }
  }

  const folders = [...folderBursts.keys()];
  const selected = [];
  const cursors = new Map(folders.map((f) => [f, 0]));
  let burstIdx = 0;

  while (selected.length < limit && folders.length > 0) {
    let progressed = false;
    for (const folder of folders) {
      if (selected.length >= limit) break;
      const list = folderBursts.get(folder);
      const cur = cursors.get(folder) ?? 0;
      if (cur >= list.length) continue;
      // Pick evenly spaced bursts across the folder
      const stride = Math.max(1, Math.floor(list.length / 4));
      const idx = (cur * stride) % list.length;
      const burst = list[idx];
      cursors.set(folder, cur + 1);
      if (selected.length + burst.length > limit && selected.length >= 12) continue;
      burstIdx++;
      for (let fIdx = 0; fIdx < burst.length && selected.length < limit; fIdx++) {
        selected.push({
          filePath: burst[fIdx].filePath,
          burstKey: `burst_${String(burstIdx).padStart(3, "0")}`,
          folderKey: folder,
          burstFrameIndex: fIdx,
        });
      }
      progressed = true;
    }
    if (!progressed) break;
  }

  return selected;
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    limit: "120",
    "max-dim": "768",
    device: "webgpu",
    dtype: "fp16",
    "burst-gap-ms": "2000",
  });

  if (args.help || !args.dir) {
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
    playerAppearance,
    poseIdentity,
  ] = await Promise.all([
    import("@huggingface/transformers"),
    import("../src/types.ts"),
    import("../src/lib/canonContainer.ts"),
    import("../src/lib/imageMetrics.ts"),
    import("../src/lib/inferenceStack.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/playerAppearance.ts"),
    import("../src/lib/poseIdentity.ts"),
  ]);

  const { AutoModel, AutoProcessor, pipeline, RawImage } = transformers;
  const limit = Math.max(12, Number(args.limit) || 120);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const device = String(args.device || "webgpu");
  const dtype = String(args.dtype || "fp16");
  const burstGapMs = Math.max(300, Number(args["burst-gap-ms"]) || 2000);
  const poseModelId = String(args["pose-model"] || types.DEFAULT_PIPELINE_CONFIG.poseModelId);
  const siglipModelId = types.DEFAULT_PIPELINE_CONFIG.siglipModelId;

  const allFiles = collectImageFiles(String(args.dir));
  const sampled = sampleContiguousBursts(allFiles, String(args.dir), limit, burstGapMs);
  if (sampled.length === 0) {
    console.error("No multi-frame bursts found under the specified directory.");
    process.exit(1);
  }

  const distinctBursts = new Set(sampled.map((s) => s.burstKey)).size;
  console.log(
    `Evaluating ${sampled.length} real hockey photos across ${distinctBursts} bursts (device=${device}, dtype=${dtype}, pose=${poseModelId}, siglip=${siglipModelId})...`,
  );

  const tPoseLoad = performance.now();
  const poseProcessor = await AutoProcessor.from_pretrained(poseModelId);
  const poseModel = await AutoModel.from_pretrained(poseModelId, { device, dtype });
  console.log(`[stage] pose loaded in ${Math.round(performance.now() - tPoseLoad)} ms`);

  const tSigLoad = performance.now();
  const siglipClassifier = await pipeline("zero-shot-image-classification", siglipModelId, {
    device,
    dtype,
  });
  inferenceStack.capSiglipTokenizerLength(siglipClassifier);
  console.log(`[stage] siglip loaded in ${Math.round(performance.now() - tSigLoad)} ms`);

  // Build cached text bank directly for all appearance labels on WebGPU (tolerant of fp16 logit rounding)
  const tBank = performance.now();
  const appearanceLabels = [...playerAppearance.ALL_SIGLIP_APPEARANCE_LABELS];
  const appearanceTexts = appearanceLabels.map((l) => `This is a photo of ${l}`);
  const allTextInputs = siglipClassifier.tokenizer(appearanceTexts, {
    padding: "max_length",
    truncation: true,
  });
  const stubTextInputs = siglipClassifier.tokenizer([appearanceTexts[0]], {
    padding: "max_length",
    truncation: true,
  });
  const calibPixels = new Uint8ClampedArray(224 * 224 * 3);
  for (let y = 0; y < 224; y++) {
    for (let x = 0; x < 224; x++) {
      const idx = (y * 224 + x) * 3;
      calibPixels[idx] = (x * 3 + y) & 255;
      calibPixels[idx + 1] = (x + y * 5) & 255;
      calibPixels[idx + 2] = (255 - x) & 255;
    }
  }
  const calibImgInputs = await siglipClassifier.processor(new RawImage(calibPixels, 224, 224, 3));
  const calibOut = await siglipClassifier.model({
    ...allTextInputs,
    pixel_values: calibImgInputs.pixel_values,
  });
  const textEmbeds = new Float32Array(calibOut.text_embeds.data);
  const embedDim = calibOut.text_embeds.dims[1];
  const calibImgEmb = calibOut.image_embeds.data;
  const calibLogits = calibOut.logits_per_image.data;
  const dots = new Float64Array(appearanceLabels.length);
  let sumX = 0;
  let sumY = 0;
  for (let j = 0; j < appearanceLabels.length; j++) {
    let dot = 0;
    const off = j * embedDim;
    for (let k = 0; k < embedDim; k++) dot += calibImgEmb[k] * textEmbeds[off + k];
    dots[j] = dot;
    sumX += dot;
    sumY += calibLogits[j];
  }
  const meanX = sumX / appearanceLabels.length;
  const meanY = sumY / appearanceLabels.length;
  let varX = 0;
  let covXY = 0;
  for (let j = 0; j < appearanceLabels.length; j++) {
    const dx = dots[j] - meanX;
    varX += dx * dx;
    covXY += dx * (calibLogits[j] - meanY);
  }
  const logitScale = covXY / varX;
  const logitBias = meanY - logitScale * meanX;
  for (const v of [...Object.values(allTextInputs), ...Object.values(calibImgInputs), ...Object.values(calibOut)]) {
    if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
  }

  function cropNormalized(image, box, padding = 0.14) {
    const w = image.width;
    const h = image.height;
    const c = image.channels;
    const bw = Math.max(0.02, box.x2 - box.x1);
    const bh = Math.max(0.02, box.y2 - box.y1);
    const x0 = Math.max(0, Math.min(w - 1, Math.floor(Math.max(0, box.x1 - bw * padding) * w)));
    const y0 = Math.max(0, Math.min(h - 1, Math.floor(Math.max(0, box.y1 - bh * padding) * h)));
    const x1 = Math.max(x0 + 1, Math.min(w, Math.ceil(Math.min(1, box.x2 + bw * padding) * w)));
    const y1 = Math.max(y0 + 1, Math.min(h, Math.ceil(Math.min(1, box.y2 + bh * padding) * h)));
    const cw = x1 - x0;
    const ch = y1 - y0;
    if (cw < 8 || ch < 8) return null;
    const out = new Uint8ClampedArray(cw * ch * c);
    for (let row = 0; row < ch; row++) {
      const srcStart = ((y0 + row) * w + x0) * c;
      out.set(image.data.subarray(srcStart, srcStart + cw * c), row * cw * c);
    }
    return new RawImage(out, cw, ch, c);
  }

  async function scoreImageWithTextBank(rawImg) {
    const imgInputs = await siglipClassifier.processor(rawImg);
    const out = await siglipClassifier.model({
      ...stubTextInputs,
      pixel_values: imgInputs.pixel_values,
    });
    const imageEmbeds = out?.image_embeds;
    if (!imageEmbeds?.data) {
      throw new Error("SigLIP vision forward pass did not return image_embeds.");
    }
    const rawVec = new Float32Array(imageEmbeds.data);
    const scores = new Map();
    for (let li = 0; li < appearanceLabels.length; li++) {
      const off = li * embedDim;
      let dot = 0;
      for (let k = 0; k < embedDim; k++) dot += rawVec[k] * textEmbeds[off + k];
      const logit = dot * logitScale + logitBias;
      scores.set(appearanceLabels[li], 1 / (1 + Math.exp(-logit)));
    }
    for (const v of [...Object.values(imgInputs), ...Object.values(out)]) {
      if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
    }
    return { scores, imageEmbedding: rawVec };
  }

  // Warm up GPU shaders
  console.log(`[stage] text bank built in ${Math.round(performance.now() - tBank)} ms (${appearanceLabels.length} labels)`);
  const warmImg = new RawImage(new Uint8ClampedArray(256 * 256 * 3).fill(140), 256, 256, 3);
  await scoreImageWithTextBank(warmImg);
  console.log(`[stage] GPU warmup done, starting loop...`);

  const records = [];
  const rawScoreSamples = [];
  const baseSiglipTimes = [];
  const fullSiglipTimes = [];
  let siglipFallbacks = 0;

  for (let i = 0; i < sampled.length; i++) {
    const entry = sampled[i];
    const fileBytes = readFileSync(entry.filePath);
    const fileBlob = new Blob([fileBytes], { type: "image/jpeg" });
    const decoded = await decodeLocalImage(entry.filePath, maxDim);
    const id = `eval_app_${String(i + 1).padStart(4, "0")}`;
    const container = await canonContainer.inspectPhotoContainer(
      fileBlob,
      path.basename(entry.filePath),
    );
    const exif = {
      ...container.exif,
      captureTimeMs: container.exif.captureTimeMs ?? decoded.mtimeMs,
    };

    const layer1 = imageMetrics.computeLayer1MetricsFromRgba(
      decoded.rgba,
      decoded.width,
      decoded.height,
      exif,
    );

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
    const detections = inferenceStack.decodePoseModelOutputs(
      outputs,
      scaledW,
      scaledH,
      decoded.width,
      decoded.height,
    );
    for (const v of Object.values(outputs)) {
      if (v && typeof v === "object" && typeof v.dispose === "function") v.dispose();
    }

    let layer2 = poseScoring.evaluatePoseAndFraming(
      detections,
      decoded.width,
      decoded.height,
      decoded.rgba,
    );
    if (layer2.primarySubjectBox) {
      const sharpEval = poseScoring.evaluatePlayerSharpnessOnRgba(
        decoded.rgba,
        decoded.width,
        decoded.height,
        layer2.primarySubjectBox,
        layer2.eyeFocusBox,
        layer2.primaryKeypoints,
        layer2.eyesVisible,
        layer2.framingType,
      );
      layer2 = {
        ...layer2,
        ...sharpEval,
        playerSharpnessChecked: true,
      };
    }

    // Baseline SigLIP timing: full frame only
    const tBase = performance.now();
    await scoreImageWithTextBank(decoded.rawImage);
    const baseMs = performance.now() - tBase;
    baseSiglipTimes.push(baseMs);

    // Treatment SigLIP timing: full frame + player crop appearance
    let appearance = null;
    const tCrop = performance.now();
    if (layer2.primarySubjectBox) {
      const crop = cropNormalized(decoded.rawImage, layer2.primarySubjectBox, 0.14);
      if (crop) {
        const cropRes = await scoreImageWithTextBank(crop);
        appearance = playerAppearance.scorePlayerAppearanceFromSiglip(
          cropRes.scores,
          cropRes.imageEmbedding,
          siglipModelId,
        );
        rawScoreSamples.push(cropRes.scores);
      }
    }
    const cropMs = performance.now() - tCrop;
    fullSiglipTimes.push(baseMs + cropMs);

    const photo = {
      id,
      sessionId: "eval-appearance",
      stemKey: id,
      fileName: `${id}.JPG`,
      rawFileName: null,
      relativePath: `${id}.JPG`,
      fingerprint: id,
      fileSize: fileBytes.length,
      lastModified: exif.captureTimeMs,
      stageStatus: "layer3_scored",
      burstId: entry.burstKey,
      burstIndex: entry.burstFrameIndex,
      burstSize: 1,
      isBurstLeader: entry.burstFrameIndex === 0,
      exif,
      layer1,
      layer2,
      layer3: {
        actions: [],
        caption: "",
        coolnessScore: 70,
        vlmFaceEyesVisible: Boolean(layer2.eyesVisible),
        detectedPlayers: [],
        modelId: "eval-none",
        vlmAnalyzed: false,
        siglipActionScore: 70,
        siglipPortraitScore: 60,
        siglipFramingScore: 75,
        siglipMoments: null,
        siglipGroup: null,
        playerAppearance: appearance,
        siglipPromptVersion: 6,
        siglipFallbackReason: null,
      },
      scores: null,
      selection: null,
      matchedPlayers: [],
      operatorDecision: "none",
    };

    records.push({
      burstKey: entry.burstKey,
      folderKey: entry.folderKey,
      photo,
      appearance,
    });
    if ((i + 1) % 10 === 0 || i + 1 === sampled.length) {
      console.log(`[progress] ${i + 1}/${sampled.length} photos (avg siglip base=${formatNumber(mean(baseSiglipTimes), 1)}ms, +crop=${formatNumber(mean(fullSiglipTimes), 1)}ms)`);
    }
  }

  await poseModel.dispose?.();
  await siglipClassifier.dispose?.();

  // 1. Attribute distribution & abstention health
  const posedRecords = records.filter((r) => r.photo.layer2?.primarySubjectBox);
  const hairLenCounts = new Map();
  const hairColCounts = new Map();
  const stickColCounts = new Map();
  let withAppearance = 0;
  let withEmbedding = 0;
  const hairLenConfs = [];
  const hairColConfs = [];
  const stickColConfs = [];

  for (const r of posedRecords) {
    const app = r.appearance;
    if (!app) continue;
    withAppearance++;
    if (app.visualEmbedding && app.visualEmbedding.length > 0) withEmbedding++;
    hairLenCounts.set(app.hairLength, (hairLenCounts.get(app.hairLength) ?? 0) + 1);
    hairColCounts.set(app.hairColor, (hairColCounts.get(app.hairColor) ?? 0) + 1);
    stickColCounts.set(app.stickColor, (stickColCounts.get(app.stickColor) ?? 0) + 1);
    if (app.hairLength !== "unknown") hairLenConfs.push(app.hairLengthConfidence);
    if (app.hairColor !== "unknown") hairColConfs.push(app.hairColorConfidence);
    if (app.stickColor !== "unknown") stickColConfs.push(app.stickColorConfidence);
  }

  // 2. Intra-burst (same player) vs cross-burst (likely different player) consistency & separation
  const sameBurstCos = [];
  const diffBurstCos = [];
  const sameBurstDistDelta = [];
  const diffBurstDistDelta = [];
  let samePairs = 0;
  let sameVetoed = 0;
  let diffPairs = 0;
  let diffVetoed = 0;
  let hairLenBothKnown = 0;
  let hairLenAgree = 0;
  let hairColBothKnown = 0;
  let hairColAgree = 0;
  let stickColBothKnown = 0;
  let stickColAgree = 0;
  let diffHairLenBothKnown = 0;
  let diffHairLenAgree = 0;
  let diffHairColBothKnown = 0;
  let diffHairColAgree = 0;
  let diffStickColBothKnown = 0;
  let diffStickColAgree = 0;

  for (let i = 0; i < posedRecords.length; i++) {
    for (let j = i + 1; j < posedRecords.length; j++) {
      const a = posedRecords[i];
      const b = posedRecords[j];
      if (!a.appearance || !b.appearance) continue;

      const sameBurst = a.burstKey === b.burstKey;
      const cos = cosineSim(a.appearance.visualEmbedding, b.appearance.visualEmbedding);
      const compat = playerAppearance.appearanceConsistencyCompatible(a.appearance, b.appearance);

      const protoA = playerAppearance.learnPlayerAppearancePrototype([a.appearance]);
      const matchB = protoA
        ? playerAppearance.evaluatePlayerAppearanceMatch(b.appearance, protoA)
        : null;

      if (sameBurst) {
        samePairs++;
        if (!compat) sameVetoed++;
        if (cos != null) sameBurstCos.push(cos);
        if (matchB) sameBurstDistDelta.push(matchB.distanceAdjustment);

        if (a.appearance.hairLength !== "unknown" && b.appearance.hairLength !== "unknown") {
          hairLenBothKnown++;
          if (a.appearance.hairLength === b.appearance.hairLength) hairLenAgree++;
        }
        if (a.appearance.hairColor !== "unknown" && b.appearance.hairColor !== "unknown") {
          hairColBothKnown++;
          if (a.appearance.hairColor === b.appearance.hairColor) hairColAgree++;
        }
        if (a.appearance.stickColor !== "unknown" && b.appearance.stickColor !== "unknown") {
          stickColBothKnown++;
          if (a.appearance.stickColor === b.appearance.stickColor) stickColAgree++;
        }
      } else {
        diffPairs++;
        if (!compat) diffVetoed++;
        if (cos != null) diffBurstCos.push(cos);
        if (matchB) diffBurstDistDelta.push(matchB.distanceAdjustment);

        if (a.appearance.hairLength !== "unknown" && b.appearance.hairLength !== "unknown") {
          diffHairLenBothKnown++;
          if (a.appearance.hairLength === b.appearance.hairLength) diffHairLenAgree++;
        }
        if (a.appearance.hairColor !== "unknown" && b.appearance.hairColor !== "unknown") {
          diffHairColBothKnown++;
          if (a.appearance.hairColor === b.appearance.hairColor) diffHairColAgree++;
        }
        if (a.appearance.stickColor !== "unknown" && b.appearance.stickColor !== "unknown") {
          diffStickColBothKnown++;
          if (a.appearance.stickColor === b.appearance.stickColor) diffStickColAgree++;
        }
      }
    }
  }

  const embedAuc = computeRocAuc(sameBurstCos, diffBurstCos);
  const distAuc = computeRocAuc(
    sameBurstDistDelta.map((d) => -d),
    diffBurstDistDelta.map((d) => -d),
  );

  // 3. End-to-End poseIdentity A/B Replay on Real Multi-Frame Bursts
  // Group posed photos by burst; keep bursts with >= 3 posed frames.
  // Each burst is treated as a distinct player identity (#11, #12, ...).
  // Seed first 2 frames of each burst as known, hold out remaining frame(s) as unlabeled.
  const byBurst = new Map();
  for (const r of posedRecords) {
    if (!byBurst.has(r.burstKey)) byBurst.set(r.burstKey, []);
    byBurst.get(r.burstKey).push(r.photo);
  }
  const eligibleBursts = [...byBurst.entries()].filter(([, list]) => list.length >= 3);

  const teamName = "Eval Team";
  const evalRoster = eligibleBursts.map(([,], idx) => ({
    team: teamName,
    jerseyNumber: String(10 + idx),
    playerName: `P${idx + 1}`,
    position: "F",
  }));

  function runPoseIdentityEval(includeAppearance) {
    const evalPhotos = [];
    const truth = new Map(); // photoId -> expected jerseyNumber

    eligibleBursts.forEach(([, list], idx) => {
      const jersey = String(10 + idx);
      list.forEach((origPhoto, frameIdx) => {
        const isSeed = frameIdx < 2;
        if (!isSeed) truth.set(origPhoto.id, jersey);
        evalPhotos.push({
          ...origPhoto,
          matchedPlayers: isSeed
            ? [
                {
                  team: teamName,
                  jerseyNumber: jersey,
                  playerName: `P${idx + 1}`,
                  position: "F",
                  confidence: 0.92,
                  isPrimary: true,
                  isTargetTeam: true,
                  source: "vlm",
                },
              ]
            : [],
          layer3: {
            ...origPhoto.layer3,
            playerAppearance: includeAppearance ? origPhoto.layer3.playerAppearance : null,
            vlmAnalyzed: isSeed,
            detectedPlayers: isSeed
              ? [
                  {
                    team: teamName,
                    jerseyNumber: jersey,
                    playerName: `P${idx + 1}`,
                    confidence: 0.92,
                    isPrimary: true,
                    source: "vlm",
                  },
                ]
              : [],
          },
        });
      });
    });

    const corpus = poseIdentity.learnPlayerPoseCorpus(evalPhotos, teamName, evalRoster);
    const inferred = poseIdentity.inferPlayersFromPoseCorpus(
      evalPhotos,
      corpus,
      teamName,
      evalRoster,
    );

    let totalHeldOut = truth.size;
    let predicted = 0;
    let correct = 0;
    let wrong = 0;
    const margins = [];

    for (const p of inferred.photos) {
      const expected = truth.get(p.id);
      if (!expected) continue;
      const inf = p.poseInference;
      if (inf?.jerseyNumber) {
        predicted++;
        if (inf.jerseyNumber === expected) correct++;
        else wrong++;
        margins.push(inf.margin);
      }
    }

    const recall = totalHeldOut > 0 ? correct / totalHeldOut : 0;
    const precision = predicted > 0 ? correct / predicted : 1;
    const f1 = recall + precision > 0 ? (2 * recall * precision) / (recall + precision) : 0;
    return {
      totalHeldOut,
      predicted,
      correct,
      wrong,
      recall,
      precision,
      f1,
      meanMargin: mean(margins),
      prototypesLearned: corpus.prototypes.length,
    };
  }

  const abBaseline = runPoseIdentityEval(false);
  const abTreatment = runPoseIdentityEval(true);

  const report = {
    sample: {
      totalPhotos: records.length,
      posedPhotos: posedRecords.length,
      distinctBursts,
      eligibleAbBursts: eligibleBursts.length,
      siglipFallbacks,
    },
    latency: {
      baselineSiglipAvgMs: mean(baseSiglipTimes),
      treatmentSiglipAvgMs: mean(fullSiglipTimes),
      overheadAvgMs: (mean(fullSiglipTimes) ?? 0) - (mean(baseSiglipTimes) ?? 0),
    },
    distributions: {
      withAppearance,
      withEmbedding,
      hairLength: Object.fromEntries(hairLenCounts),
      hairColor: Object.fromEntries(hairColCounts),
      stickColor: Object.fromEntries(stickColCounts),
      meanConfidences: {
        hairLength: mean(hairLenConfs),
        hairColor: mean(hairColConfs),
        stickColor: mean(stickColConfs),
      },
    },
    consistency: {
      samePairs,
      sameVetoRate: samePairs > 0 ? sameVetoed / samePairs : 0,
      diffPairs,
      diffVetoRate: diffPairs > 0 ? diffVetoed / diffPairs : 0,
      sameBurstCosMean: mean(sameBurstCos),
      sameBurstCosMedian: median(sameBurstCos),
      diffBurstCosMean: mean(diffBurstCos),
      diffBurstCosMedian: median(diffBurstCos),
      embeddingRocAuc: embedAuc,
      matchDistanceRocAuc: distAuc,
      sameBurstDistDeltaMean: mean(sameBurstDistDelta),
      diffBurstDistDeltaMean: mean(diffBurstDistDelta),
      attributeAgreement: {
        sameHairLength: hairLenBothKnown > 0 ? hairLenAgree / hairLenBothKnown : null,
        sameHairLengthN: hairLenBothKnown,
        diffHairLength: diffHairLenBothKnown > 0 ? diffHairLenAgree / diffHairLenBothKnown : null,
        sameHairColor: hairColBothKnown > 0 ? hairColAgree / hairColBothKnown : null,
        sameHairColorN: hairColBothKnown,
        diffHairColor: diffHairColBothKnown > 0 ? diffHairColAgree / diffHairColBothKnown : null,
        sameStickColor: stickColBothKnown > 0 ? stickColAgree / stickColBothKnown : null,
        sameStickColorN: stickColBothKnown,
        diffStickColor: diffStickColBothKnown > 0 ? diffStickColAgree / diffStickColBothKnown : null,
      },
    },
    abPoseIdentity: {
      baseline: abBaseline,
      treatment: abTreatment,
      recallLiftPp: (abTreatment.recall - abBaseline.recall) * 100,
      precisionLiftPp: (abTreatment.precision - abBaseline.precision) * 100,
      f1LiftPp: (abTreatment.f1 - abBaseline.f1) * 100,
    },
  };

  console.log("\n# Player Appearance Feature Evaluation (Real Hockey Bursts)\n");
  console.log(
    formatMarkdownTable(
      ["Metric", "Value"],
      [
        ["Photos evaluated (posed / total)", `${posedRecords.length} / ${records.length}`],
        ["Bursts (eligible >=3 frames / total)", `${eligibleBursts.length} / ${distinctBursts}`],
        ["SigLIP-2 fallbacks", `${siglipFallbacks} / ${records.length}`],
        ["SigLIP-2 baseline latency (full frame)", `${formatNumber(report.latency.baselineSiglipAvgMs, 1)} ms/photo`],
        ["SigLIP-2 + appearance latency (+player crop)", `${formatNumber(report.latency.treatmentSiglipAvgMs, 1)} ms/photo (+${formatNumber(report.latency.overheadAvgMs, 1)} ms)`],
        ["Appearance extracted / 64-d embedding", `${withAppearance} / ${withEmbedding} of ${posedRecords.length}`],
      ],
    ),
  );

  console.log("\n## Attribute Distributions (Posed Photos)\n");
  console.log(`- **Hair length**: ${JSON.stringify(report.distributions.hairLength)} (mean conf: ${formatNumber(report.distributions.meanConfidences.hairLength, 3)})`);
  console.log(`- **Hair color**: ${JSON.stringify(report.distributions.hairColor)} (mean conf: ${formatNumber(report.distributions.meanConfidences.hairColor, 3)})`);
  console.log(`- **Stick color**: ${JSON.stringify(report.distributions.stickColor)} (mean conf: ${formatNumber(report.distributions.meanConfidences.stickColor, 3)})`);

  // Diagnostic: raw SigLIP-2 max probability per group across posed crops
  if (rawScoreSamples.length > 0) {
    const L = playerAppearance.SIGLIP_APPEARANCE_LABELS;
    const groupMax = (keys) =>
      rawScoreSamples
        .map((m) => Math.max(...keys.map((k) => m.get(L[k]) ?? 0)))
        .sort((a, b) => a - b);
    const q = (arr, p) => arr[Math.min(arr.length - 1, Math.floor(arr.length * p))];
    const hl = groupMax(["hairLong1", "hairLong2", "hairShort", "hairHidden"]);
    const hc = groupMax(["hairBlonde", "hairBrown", "hairBlack", "hairRed"]);
    const sc = groupMax(["stickBlack", "stickWhite", "stickYellow", "stickOrange", "stickGreen", "stickBlue", "stickRed", "stickSilver"]);
    console.log("\n## Raw SigLIP-2 Group Max Probability Quantiles\n");
    console.log(`- **Hair length max prob**: p50=${q(hl, 0.5).toExponential(2)}, p75=${q(hl, 0.75).toExponential(2)}, p90=${q(hl, 0.9).toExponential(2)}, max=${q(hl, 1).toExponential(2)}`);
    console.log(`- **Hair color max prob**:  p50=${q(hc, 0.5).toExponential(2)}, p75=${q(hc, 0.75).toExponential(2)}, p90=${q(hc, 0.9).toExponential(2)}, max=${q(hc, 1).toExponential(2)}`);
    console.log(`- **Stick color max prob**: p50=${q(sc, 0.5).toExponential(2)}, p75=${q(sc, 0.75).toExponential(2)}, p90=${q(sc, 0.9).toExponential(2)}, max=${q(sc, 1).toExponential(2)}`);
  }

  console.log("\n## Same-Player (Intra-Burst) vs Different-Player (Cross-Burst) Signal Quality\n");
  console.log(
    formatMarkdownTable(
      ["Signal", "Same Burst (Same Player)", "Different Burst (Other)", "Separation"],
      [
        [
          "64-d Visual Embedding Cosine",
          `mean ${formatNumber(report.consistency.sameBurstCosMean, 3)} / med ${formatNumber(report.consistency.sameBurstCosMedian, 3)}`,
          `mean ${formatNumber(report.consistency.diffBurstCosMean, 3)} / med ${formatNumber(report.consistency.diffBurstCosMedian, 3)}`,
          `ROC-AUC = ${formatNumber(report.consistency.embeddingRocAuc, 3)}`,
        ],
        [
          "Appearance Distance Delta",
          `mean ${formatNumber(report.consistency.sameBurstDistDeltaMean, 3)}`,
          `mean ${formatNumber(report.consistency.diffBurstDistDeltaMean, 3)}`,
          `ROC-AUC = ${formatNumber(report.consistency.matchDistanceRocAuc, 3)}`,
        ],
        [
          "Cross-Frame Veto Rate",
          `${formatNumber(report.consistency.sameVetoRate * 100, 1)}% (${sameVetoed}/${samePairs})`,
          `${formatNumber(report.consistency.diffVetoRate * 100, 1)}% (${diffVetoed}/${diffPairs})`,
          "Lower same-burst is better",
        ],
        [
          "Hair Length Agreement (known pairs)",
          `${formatNumber((report.consistency.attributeAgreement.sameHairLength ?? 0) * 100, 1)}% (n=${hairLenBothKnown})`,
          `${formatNumber((report.consistency.attributeAgreement.diffHairLength ?? 0) * 100, 1)}%`,
          "—",
        ],
        [
          "Hair Color Agreement (known pairs)",
          `${formatNumber((report.consistency.attributeAgreement.sameHairColor ?? 0) * 100, 1)}% (n=${hairColBothKnown})`,
          `${formatNumber((report.consistency.attributeAgreement.diffHairColor ?? 0) * 100, 1)}%`,
          "—",
        ],
        [
          "Stick Color Agreement (known pairs)",
          `${formatNumber((report.consistency.attributeAgreement.sameStickColor ?? 0) * 100, 1)}% (n=${stickColBothKnown})`,
          `${formatNumber((report.consistency.attributeAgreement.diffStickColor ?? 0) * 100, 1)}%`,
          "—",
        ],
      ],
    ),
  );

  console.log("\n## End-to-End poseIdentity A/B Replay (Real Bursts, Hold-Out Frames)\n");
  console.log(`Prototypes learned: baseline=${abBaseline.prototypesLearned}, treatment=${abTreatment.prototypesLearned} (from ${eligibleBursts.length} eligible bursts)\n`);
  console.log(
    formatMarkdownTable(
      ["Variant", "Held-Out", "Predicted", "Correct", "Wrong (FP)", "Recall", "Precision", "F1", "Mean Margin"],
      [
        [
          "Baseline (Pose only)",
          String(abBaseline.totalHeldOut),
          String(abBaseline.predicted),
          String(abBaseline.correct),
          String(abBaseline.wrong),
          `${formatNumber(abBaseline.recall * 100, 1)}%`,
          `${formatNumber(abBaseline.precision * 100, 1)}%`,
          `${formatNumber(abBaseline.f1 * 100, 1)}%`,
          formatNumber(abBaseline.meanMargin, 3),
        ],
        [
          "Treatment (Pose + Appearance)",
          String(abTreatment.totalHeldOut),
          String(abTreatment.predicted),
          String(abTreatment.correct),
          String(abTreatment.wrong),
          `${formatNumber(abTreatment.recall * 100, 1)}%`,
          `${formatNumber(abTreatment.precision * 100, 1)}%`,
          `${formatNumber(abTreatment.f1 * 100, 1)}%`,
          formatNumber(abTreatment.meanMargin, 3),
        ],
        [
          "Delta (Treatment - Baseline)",
          "—",
          String(abTreatment.predicted - abBaseline.predicted),
          String(abTreatment.correct - abBaseline.correct),
          String(abTreatment.wrong - abBaseline.wrong),
          `${abTreatment.recall >= abBaseline.recall ? "+" : ""}${formatNumber(report.abPoseIdentity.recallLiftPp, 1)} pp`,
          `${abTreatment.precision >= abBaseline.precision ? "+" : ""}${formatNumber(report.abPoseIdentity.precisionLiftPp, 1)} pp`,
          `${abTreatment.f1 >= abBaseline.f1 ? "+" : ""}${formatNumber(report.abPoseIdentity.f1LiftPp, 1)} pp`,
          "—",
        ],
      ],
    ),
  );

  if (args.json) {
    writeFileSync(String(args.json), JSON.stringify(report, null, 2));
    console.log(`\nWrote aggregate JSON report to ${args.json}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
