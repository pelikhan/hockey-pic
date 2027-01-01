#!/usr/bin/env node
/**
 * Offline Partial-Information Player Identification Evaluator
 * (`specs/partial-player-identity.md`).
 *
 * Evaluates the partial-identity, multi-ROI jersey scan, AllDifferent exclusion,
 * pan-compensated burst tracklet, and occlusion-aware anchor pipeline across:
 *   1. Built-in deterministic synthetic stress benchmark (`--synthetic`)
 *   2. Real local golden photo suite (`--dir /path/to/pics`, e.g. `/Users/peli/pics`)
 *      with burst-preserving sampling, live Layer 1 + Layer 2 pose/keypoint extraction,
 *      multi-ROI upright rectification telemetry, real multi-player tracklet linking,
 *      occlusion-aware anchor lift, real-geometry partial-identity A/B replay, and
 *      optional live OpenAI-compatible VLM inference (`--vlm-url`).
 *
 * Privacy: prints and writes aggregate metrics only — never logs local paths,
 * filenames, or player names to stdout or `--json` output.
 */

import { closeSync, openSync, readFileSync, readSync, statSync, writeFileSync } from "node:fs";
import path from "node:path";
import {
  collectImageFiles,
  decodeLocalImage,
  formatMarkdownTable,
  formatNumber,
  mean,
  median,
  parseCliArgs,
  quantile,
  registerSrcTsHooks,
  stratifiedSample,
} from "./eval-lib.mjs";

function printUsage() {
  console.log(`Usage:
  node scripts/eval-partial-identity.mjs --synthetic [options]
  node scripts/eval-partial-identity.mjs --dir /path/to/photos [options]

Options:
  --synthetic              Run deterministic synthetic benchmark suites
  --dir <path>             Root directory of local hockey photos
  --roster <path>          Local roster CSV (required with --dir)
  --limit <n>              Photo sample budget for --dir mode (default: 160)
  --sampling <mode>        "bursts" (contiguous real bursts, default) or "stratified"
  --max-dim <px>           Preview longest-edge size (default: 768)
  --pose-model <id>        Stage-1 pose model (default: DEFAULT_PIPELINE_CONFIG.poseModelId)
  --refine <id|none>       Stage-2 ViTPose model or "none" (default: none)
  --dtype <d>              Pose model dtype (default: fp16)
  --vlm-url <url>          Optional OpenAI-compatible /v1/chat/completions endpoint for live VLM eval
  --vlm-model <id>         Model identifier for --vlm-url (default: qwen3-vl)
  --vlm-limit <n>          Max frames sent to --vlm-url (default: 24)
  --seed <n>               Deterministic PRNG seed (default: 20260415)
  --json <path>            Write aggregate-only JSON report (omits paths & player names)
  --help                   Show this help text
`);
}

function createRng(seed) {
  let state = (seed >>> 0) || 1;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function pick(rng, arr) {
  return arr[Math.floor(rng() * arr.length)];
}

function shuffle(rng, arr) {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/**
 * Computes mean Sobel gradient magnitude on a rectified RGBA crop (0..255 scale)
 * to verify real keypoint-guided ROIs capture crisp jersey contrast rather than blank ice.
 */
function measurePatchEdgeContrast(rgba, width, height) {
  if (width < 3 || height < 3) return 0;
  const lum = new Float32Array(width * height);
  for (let i = 0; i < width * height; i++) {
    const off = i * 4;
    lum[i] = 0.299 * rgba[off] + 0.587 * rgba[off + 1] + 0.114 * rgba[off + 2];
  }
  let sum = 0;
  let count = 0;
  for (let y = 1; y < height - 1; y++) {
    for (let x = 1; x < width - 1; x++) {
      const gx =
        -lum[(y - 1) * width + (x - 1)] +
        lum[(y - 1) * width + (x + 1)] -
        2 * lum[y * width + (x - 1)] +
        2 * lum[y * width + (x + 1)] -
        lum[(y + 1) * width + (x - 1)] +
        lum[(y + 1) * width + (x + 1)];
      const gy =
        -lum[(y - 1) * width + (x - 1)] -
        2 * lum[(y - 1) * width + x] -
        lum[(y - 1) * width + (x + 1)] +
        lum[(y + 1) * width + (x - 1)] +
        2 * lum[(y + 1) * width + x] +
        lum[(y + 1) * width + (x + 1)];
      sum += Math.hypot(gx, gy) / 4;
      count++;
    }
  }
  return count > 0 ? sum / count : 0;
}

/**
 * Baseline legacy propagation emulator (pre-partial-identity PR):
 *   - No partialObservations, no AllDifferent exclusion, no multi-player burst tracklets.
 *   - Keeps only direct full VLM reads + unanimous single-target-number burst propagation
 *     (primary skater only) + single-goalie burst backfill.
 */
function runLegacyBaselinePropagation(photos, targetTeamName, roster, rosterHelpers) {
  const targetRoster = rosterHelpers.getTargetTeamRoster(roster, targetTeamName);
  const targetNumbers = new Set(
    targetRoster.map((p) => rosterHelpers.normalizeJerseyNumber(p.jerseyNumber)),
  );
  const targetGoalies = targetRoster
    .filter((p) => (p.position ?? "").toUpperCase().startsWith("G"))
    .map((p) => rosterHelpers.normalizeJerseyNumber(p.jerseyNumber));

  const byBurst = new Map();
  for (const photo of photos) {
    const key = photo.burstId ?? photo.id;
    if (!byBurst.has(key)) byBurst.set(key, []);
    byBurst.get(key).push(photo);
  }

  return photos.map((photo) => {
    const l3 = photo.layer3;
    if (!l3?.vlmAnalyzed) return photo;

    const detected = (l3.detectedPlayers ?? []).map((p) => ({ ...p }));
    const primary = detected.find((p) => p.isPrimary) ?? detected[0] ?? null;

    // Already resolved directly
    if (primary?.jerseyNumber) {
      return { ...photo, layer3: { ...l3, detectedPlayers: detected } };
    }

    // Legacy unanimous burst propagation (primary skater only, requires every resolved
    // sibling in the burst to agree on a single jersey number)
    const burst = byBurst.get(photo.burstId ?? photo.id) ?? [];
    const burstNums = new Set();
    for (const sib of burst) {
      if (sib.id === photo.id) continue;
      const sibPrimary =
        sib.layer3?.detectedPlayers?.find((p) => p.isPrimary) ??
        sib.layer3?.detectedPlayers?.[0];
      if (sibPrimary?.jerseyNumber) {
        const norm = rosterHelpers.normalizeJerseyNumber(sibPrimary.jerseyNumber);
        if (targetNumbers.has(norm)) burstNums.add(norm);
      }
    }

    if (burstNums.size === 1) {
      const [onlyNum] = [...burstNums];
      if (primary) {
        primary.jerseyNumber = onlyNum;
        primary.source = "burst_propagation";
      } else {
        detected.push({
          team: targetTeamName,
          jerseyNumber: onlyNum,
          confidence: 0.72,
          isPrimary: true,
          source: "burst_propagation",
        });
      }
      return { ...photo, layer3: { ...l3, detectedPlayers: detected } };
    }

    // Legacy single-goalie backfill
    const isGoalie =
      l3.actions?.includes("goalie_save") || photo.layer2?.poseArchetype === "goalie_save";
    if (isGoalie && targetGoalies.length === 1) {
      if (primary) {
        primary.jerseyNumber = targetGoalies[0];
        primary.source = "goalie_backfill";
      } else {
        detected.push({
          team: targetTeamName,
          jerseyNumber: targetGoalies[0],
          confidence: 0.7,
          isPrimary: true,
          source: "goalie_backfill",
        });
      }
    }

    return { ...photo, layer3: { ...l3, detectedPlayers: detected } };
  });
}

function buildSyntheticFullSurnameRoster(team) {
  return [
    { team, jerseyNumber: "4", playerName: "Avery Callaghan", position: "D" },
    { team, jerseyNumber: "7", playerName: "Jordan Novak", position: "F" },
    { team, jerseyNumber: "11", playerName: "Taylor Van Der Berg", position: "F" },
    { team, jerseyNumber: "13", playerName: "Morgan Rossi", position: "D" },
    { team, jerseyNumber: "16", playerName: "Casey Miller", position: "F" },
    { team, jerseyNumber: "17", playerName: "Riley Kowalski", position: "F" },
    { team, jerseyNumber: "19", playerName: "Sydney Chen", position: "F" },
    { team, jerseyNumber: "23", playerName: "Quinn Bouchard", position: "G" },
    { team, jerseyNumber: "27", playerName: "Peyton Lindqvist", position: "D" },
    { team, jerseyNumber: "31", playerName: "Skyler Tremblay", position: "G" },
    { team, jerseyNumber: "34", playerName: "Harper MacDonald", position: "F" },
    { team, jerseyNumber: "42", playerName: "Emerson Morales", position: "D" },
    { team, jerseyNumber: "55", playerName: "Reese Okafor", position: "D" },
    { team, jerseyNumber: "71", playerName: "Dakota Patel", position: "F" },
    { team, jerseyNumber: "86", playerName: "Rowan Johansson", position: "F" },
    { team, jerseyNumber: "87", playerName: "Finley Desjardins", position: "F" },
    { team, jerseyNumber: "88", playerName: "Kendall Bergstrom", position: "D" },
    { team, jerseyNumber: "91", playerName: "Cameron Gallagher", position: "F" },
  ];
}

function makeStubPhoto({
  id,
  burstId,
  burstIndex,
  timestampMs,
  primaryBox,
  otherBoxes = [],
  faceOrientation = "three_quarter",
  poseArchetype = "skating_stride",
  detectedPlayers = [],
  partialObservations = [],
  jerseyColor = "color",
  playerSharpnessScore = 82,
  actionType = "skating",
}) {
  const mkBoxKps = (b) => {
    const cx = (b.x1 + b.x2) / 2;
    const h = b.y2 - b.y1;
    const w = b.x2 - b.x1;
    const kps = Array.from({ length: 17 }, () => ({ x: cx, y: b.y1 + h * 0.5, score: 0.85 }));
    kps[0] = { x: cx, y: b.y1 + h * 0.14, score: 0.9 };
    kps[5] = { x: cx - w * 0.25, y: b.y1 + h * 0.26, score: 0.9 };
    kps[6] = { x: cx + w * 0.25, y: b.y1 + h * 0.26, score: 0.9 };
    kps[11] = { x: cx - w * 0.2, y: b.y1 + h * 0.56, score: 0.88 };
    kps[12] = { x: cx + w * 0.2, y: b.y1 + h * 0.56, score: 0.88 };
    return kps;
  };

  return {
    id,
    fileName: `${id}.jpg`,
    fileSize: 2_000_000,
    lastModified: timestampMs,
    burstId,
    burstIndex,
    burstCount: 1,
    isBurstBest: burstIndex === 0,
    exif: { captureTimeMs: timestampMs },
    layer1: {
      width: 768,
      height: 512,
      opticalMotionScore: 70,
      exposureScore: 78,
      technicalQuality: 80,
      dHashHex: "0000000000000000",
      dominantSwatchHex: "#203050",
    },
    layer2: {
      playerCount: 1 + otherBoxes.length,
      primarySubjectBox: primaryBox,
      jerseyCropBox: primaryBox,
      eyeFocusBox: null,
      primaryKeypoints: mkBoxKps(primaryBox),
      otherPlayerBoxes: otherBoxes.map((box) => ({
        box,
        score: 0.88,
        jerseyColor,
        isReferee: false,
      })),
      faceEyeScore: faceOrientation === "away" ? 15 : 75,
      eyesVisible: faceOrientation !== "away",
      faceOrientation,
      poseMovementScore: 76,
      framingType: "whole_body",
      framingScore: 84,
      jerseyColor,
      poseArchetype,
      poseAestheticScore: 78,
      playerSharpnessScore,
      playerSharpnessChecked: true,
    },
    layer3: {
      siglipActionScore: 75,
      siglipPortraitScore: 60,
      siglipFramingScore: 80,
      vlmAnalyzed: true,
      detectedPlayers,
      partialObservations,
      actions: poseArchetype === "goalie_save" ? ["goalie_save"] : [actionType],
      caption: poseArchetype === "goalie_save" ? "goalie in crease" : "skater in motion",
      vlmCoolnessScore: 75,
      vlmFaceEyesVisible: faceOrientation !== "away",
      needsJerseyReview: false,
      modelUsed: "eval-stub",
    },
    matchedPlayers: [],
    finalScore: 78,
    operatorDecision: null,
  };
}

function makeSyntheticDigitSlots(targetNum, rng, mode) {
  // 11-class slot: 0..9 digits + index 10 = blank/empty
  const buildDist = (peakIdx, peakProb) => {
    const out = new Array(11).fill((1 - peakProb) / 10);
    if (peakIdx >= 0 && peakIdx < 11) out[peakIdx] = peakProb;
    return out;
  };
  const d0 = Number(targetNum[0]);
  const d1 = targetNum.length === 2 ? Number(targetNum[1]) : 10;
  if (mode === "clean") {
    return [buildDist(d0, 0.91 + rng() * 0.06), buildDist(d1, 0.9 + rng() * 0.07)];
  }
  if (mode === "left_occluded") {
    return [buildDist(d0, 0.2 + rng() * 0.12), buildDist(d1, 0.91 + rng() * 0.05)];
  }
  if (mode === "right_occluded") {
    return [buildDist(d0, 0.91 + rng() * 0.05), buildDist(d1, 0.2 + rng() * 0.12)];
  }
  // out-of-roster hallucination e.g. "99"
  return [buildDist(9, 0.93), buildDist(9, 0.93)];
}

function makeSyntheticCtcFrames(text, alphabet, rng, occludedMask = "") {
  const blankIdx = 0;
  const frames = [];
  const pushFrame = (charIdx, peakProb) => {
    const row = new Array(alphabet.length).fill((1 - peakProb) / (alphabet.length - 1));
    row[charIdx] = peakProb;
    frames.push(row.map((p) => Math.log(Math.max(1e-6, p))));
  };
  pushFrame(blankIdx, 0.92);
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    const idx = alphabet.indexOf(ch);
    const isOccluded = occludedMask[i] === "_";
    if (isOccluded) {
      // Uniform high-entropy uncertainty across non-blank characters
      const row = new Array(alphabet.length).fill(1 / alphabet.length);
      row[blankIdx] = 0.25;
      const rem = 0.75 / (alphabet.length - 1);
      for (let k = 1; k < alphabet.length; k++) row[k] = rem + (rng() - 0.5) * 0.01;
      frames.push(row.map((p) => Math.log(Math.max(1e-6, p))));
    } else if (idx > 0) {
      pushFrame(idx, 0.9 + rng() * 0.07);
      pushFrame(idx, 0.86 + rng() * 0.08);
    }
    pushFrame(blankIdx, 0.9);
  }
  return frames;
}

function makePartialPattern(fullNum, rng, sideHint = null) {
  if (fullNum.length === 1) {
    return {
      partialDigits: fullNum,
      occludedSide: "none",
      digitCountHint: 1,
    };
  }
  const side = sideHint ?? (rng() < 0.5 ? "right" : "left");
  if (side === "right") {
    return {
      partialDigits: `${fullNum[0]}_`,
      occludedSide: "right",
      digitCountHint: 2,
    };
  }
  return {
    partialDigits: `_${fullNum[1]}`,
    occludedSide: "left",
    digitCountHint: 2,
  };
}

function makeOccludedNameplate(surname, rng) {
  if (!surname || surname.length < 4) return null;
  const start = Math.max(1, Math.floor(surname.length * 0.3));
  const gapLen = Math.min(3, Math.max(1, Math.floor(surname.length * 0.35)));
  const chars = [...surname];
  for (let i = start; i < Math.min(surname.length - 1, start + gapLen); i++) {
    chars[i] = "_";
  }
  // Occasionally inject 1 OCR confusion on an unoccluded letter
  if (rng() < 0.3) {
    for (let i = 0; i < chars.length; i++) {
      if (chars[i] === "O") { chars[i] = "0"; break; }
      if (chars[i] === "I") { chars[i] = "1"; break; }
      if (chars[i] === "S") { chars[i] = "5"; break; }
    }
  }
  return chars.join("");
}

/**
 * Runs all 6 deterministic synthetic suites covering every partial-identity subsystem.
 */
function runSyntheticBenchmark(mods, rosterCsvPlayers, seed) {
  const rng = createRng(seed);
  const targetTeam = "Synthetic 14UAA";
  const fullRoster = buildSyntheticFullSurnameRoster(targetTeam);
  const realRoster = rosterCsvPlayers.length > 0 ? rosterCsvPlayers : fullRoster;

  const t0 = performance.now();

  // --- Suite 1: Partial-digit narrowing ---
  let s1Total = 0;
  let s1HitTop1 = 0;
  let s1InCandidates = 0;
  let s1UniquePrecisionOk = 0;
  let s1UniqueCount = 0;
  for (const player of realRoster) {
    const num = mods.roster.normalizeJerseyNumber(player.jerseyNumber);
    const isGoalie = mods.partialIdentity.isRosterGoalie(player);
    const sides = num.length === 2 ? ["left", "right"] : ["none"];
    for (const side of sides) {
      const pat = makePartialPattern(num, rng, side === "none" ? null : side);
      const res = mods.partialIdentity.scorePartialDigitCandidates(
        {
          partialDigits: pat.partialDigits,
          occludedSide: pat.occludedSide,
          digitCountHint: pat.digitCountHint,
          isGoalie,
          confidence: 0.85,
        },
        realRoster,
      );
      s1Total++;
      if (res.hardMatches.has(num)) s1InCandidates++;
      if (res.hardMatches.size === 1) {
        s1UniqueCount++;
        if (res.hardMatches.has(num)) s1UniquePrecisionOk++;
      }
      const ranked = [...res.logScores.entries()].sort((a, b) => b[1] - a[1]);
      if (ranked[0]?.[0] === num) s1HitTop1++;
    }
  }

  // --- Suite 2: Ponytail-gapped & OCR-noisy nameplates + privacy guard ---
  let s2Total = 0;
  let s2Top1 = 0;
  let s2PrivacyGuarded = 0;
  let s2PrivacyChecked = 0;
  for (const player of fullRoster) {
    const np = mods.roster.resolveRosterNameplate(player);
    if (!np || np.isInitialOnly) continue;
    const masked = makeOccludedNameplate(np.text, rng);
    if (!masked) continue;
    s2Total++;
    const res = mods.partialIdentity.scoreNameplateCandidates(
      {
        nameplateText: masked,
        nameplateEstimatedLength: np.text.length,
        isGoalie: mods.partialIdentity.isRosterGoalie(player),
        confidence: 0.82,
      },
      fullRoster,
    );
    const ranked = [...res.logScores.entries()].sort((a, b) => b[1] - a[1]);
    if (ranked[0]?.[0] === mods.roster.normalizeJerseyNumber(player.jerseyNumber)) {
      s2Top1++;
    }
  }
  // Exercise abbreviated surnames even when no custom roster was supplied.
  const initialsRoster = rosterCsvPlayers.length ? rosterCsvPlayers : fullRoster.map((player) => ({
    ...player,
    playerName: player.playerName.replace(/ (\S)\S*$/, " $1"),
  }));
  for (const player of initialsRoster) {
    const np = mods.roster.resolveRosterNameplate(player);
    if (np?.isInitialOnly) {
      s2PrivacyChecked++;
      const res = mods.partialIdentity.scoreNameplateCandidates(
        {
          nameplateText: "CALLAGHAN",
          nameplateEstimatedLength: 9,
          confidence: 0.9,
        },
        initialsRoster,
      );
      if (res.hardMatches.size === 0) s2PrivacyGuarded++;
    }
  }

  // --- Suite 3: Closed-roster STR decoders (CTC & 2-slot) ---
  const digitAlphabet = ["<blank>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
  const realRosterNums = realRoster.map((p) => mods.roster.normalizeJerseyNumber(p.jerseyNumber));
  let s3CtcCleanOk = 0;
  let s3CtcCleanN = 0;
  let s3SlotCleanOk = 0;
  let s3SlotCleanN = 0;
  let s3SlotPartialOk = 0;
  let s3SlotPartialN = 0;
  let s3OutOfRosterRejected = 0;
  const s3OutOfRosterN = 10;

  for (const num of realRosterNums) {
    s3CtcCleanN++;
    const frames = makeSyntheticCtcFrames(num, digitAlphabet, rng);
    const ctcRes = mods.jerseyRoi.scoreRosterCtcLogits(frames, digitAlphabet, realRosterNums, {
      blankIndex: 0,
      isLogits: true,
    });
    if (ctcRes[0]?.text === num) s3CtcCleanOk++;

    s3SlotCleanN++;
    const cleanSlots = makeSyntheticDigitSlots(num, rng, "clean");
    const slotRes = mods.jerseyRoi.scoreRosterDigitSlots(cleanSlots, realRosterNums);
    if (slotRes.candidates[0]?.jerseyNumber === num && !slotRes.partialCue) s3SlotCleanOk++;

    if (num.length === 2) {
      for (const mode of ["left_occluded", "right_occluded"]) {
        s3SlotPartialN++;
        const occSlots = makeSyntheticDigitSlots(num, rng, mode);
        const occRes = mods.jerseyRoi.scoreRosterDigitSlots(occSlots, realRosterNums);
        const expectedPat = mode === "left_occluded" ? `_${num[1]}` : `${num[0]}_`;
        if (occRes.partialCue?.partialDigits === expectedPat) s3SlotPartialOk++;
      }
    }
  }
  for (let i = 0; i < s3OutOfRosterN; i++) {
    const oorSlots = makeSyntheticDigitSlots("99", rng, "oor");
    const oorRes = mods.jerseyRoi.scoreRosterDigitSlots(oorSlots, realRosterNums);
    // "99" is not in 14UAA roster — raw logProb of every roster candidate should be strongly negative (< -3.5)
    // and normalized posterior stays uncertain (< 0.55) rather than overconfidently hallucinating a single roster number
    const topCand = oorRes.candidates[0];
    if (!topCand || (topCand.logProb < -3.5 && topCand.probability < 0.55)) {
      s3OutOfRosterRejected++;
    }
  }

  // --- Suite 4: Same-frame multi-player AllDifferent exclusion ---
  const skaters = fullRoster.filter((p) => !mods.partialIdentity.isRosterGoalie(p));
  let s4Trials = 120;
  let s4ResolvedCorrect = 0;
  let s4ResolvedWrong = 0;
  let s4ResolvableTotal = 0;
  for (let trial = 0; trial < s4Trials; trial++) {
    // Pick a cluster sharing a leading digit (e.g., #86, #87, #88 or #13, #16, #17, #19)
    const cluster = trial % 2 === 0 ? ["86", "87", "88"] : ["13", "16", "17", "19"];
    const ordered = shuffle(rng, cluster);
    const nInFrame = Math.min(ordered.length, 3);
    const active = ordered.slice(0, nInFrame);
    const prefix = active[0][0];

    // Give N-1 players exact reads, and 1 player only the ambiguous prefix (e.g. "8_")
    // For the 3-player 8x cluster, 2 exact reads + 1 "8_" uniquely determines the 3rd via AllDifferent!
    const slots = active.map((num, idx) => {
      if (idx < active.length - 1) {
        return mods.partialIdentity.buildSlotFromObservations(`p${idx}`, [], fullRoster, num);
      }
      return mods.partialIdentity.buildSlotFromObservations(
        `p${idx}`,
        [
          {
            playerIndex: idx,
            isPrimary: false,
            isGoalie: false,
            partialDigits: `${prefix}_`,
            occludedSide: "right",
            digitCountHint: 2,
            confidence: 0.85,
          },
        ],
        fullRoster,
      );
    });

    const solved = mods.partialIdentity.solveAllDifferentAssignment(slots, fullRoster);
    const targetIdx = active.length - 1;
    const trueNum = active[targetIdx];
    const targetSol = solved.find((s) => s.slotId === `p${targetIdx}`);
    // On the 3-element 8x cluster, 2 exact reads make the 3rd uniquely deducible
    if (cluster.length === nInFrame) {
      s4ResolvableTotal++;
      if (targetSol?.resolved && targetSol.bestJerseyNumber === trueNum) s4ResolvedCorrect++;
      else if (targetSol?.resolved && targetSol.bestJerseyNumber !== trueNum) s4ResolvedWrong++;
    } else if (targetSol?.resolved && targetSol.bestJerseyNumber !== trueNum) {
      // On the 4-element 1x cluster with 3 players, 2 numbers remain — must NOT guess!
      s4ResolvedWrong++;
    }
  }

  // --- Suite 5: Multi-player pan-compensated burst A/B across occlusion levels ---
  const occlusionRates = [0.0, 0.25, 0.5, 0.75];
  const burstCurve = [];
  const config = {
    ...mods.types.DEFAULT_PIPELINE_CONFIG,
    targetTeamName: targetTeam,
  };

  for (const occRate of occlusionRates) {
    let baseCorrect = 0;
    let baseWrong = 0;
    let newCorrect = 0;
    let newWrong = 0;
    let totalTargetSlots = 0;
    let totalPrimarySlots = 0;
    let basePrimaryCorrect = 0;
    let newPrimaryCorrect = 0;

    const numBursts = 45;
    for (let b = 0; b < numBursts; b++) {
      const burstPlayers = shuffle(rng, skaters).slice(0, 3);
      const frameCount = 3 + (b % 2); // 3 or 4 frames per burst
      const baseTs = 1_750_000_000_000 + b * 15_000;
      const panDxPerFrame = (rng() - 0.5) * 0.08; // Real hockey panning across ice
      const panDyPerFrame = (rng() - 0.5) * 0.02;

      const startPositions = [
        { x: 0.42, y: 0.52, w: 0.14, h: 0.36 },
        { x: 0.22, y: 0.5, w: 0.13, h: 0.34 },
        { x: 0.68, y: 0.54, w: 0.13, h: 0.34 },
      ];

      const burstPhotos = [];
      const groundTruth = new Map(); // `${photoId}:${slotIdx}` -> trueNum

      for (let f = 0; f < frameCount; f++) {
        const photoId = `syn_b${b}_f${f}`;
        const boxes = startPositions.map((p, idx) => {
          const cx = Math.max(0.08, Math.min(0.92, p.x + panDxPerFrame * f + (idx - 1) * 0.008 * f));
          const cy = Math.max(0.18, Math.min(0.82, p.y + panDyPerFrame * f));
          return {
            x1: Math.max(0, cx - p.w / 2),
            y1: Math.max(0, cy - p.h / 2),
            x2: Math.min(1, cx + p.w / 2),
            y2: Math.min(1, cy + p.h / 2),
          };
        });

        const detectedPlayers = [];
        const partialObservations = [];

        for (let idx = 0; idx < burstPlayers.length; idx++) {
          const truePlayer = burstPlayers[idx];
          const trueNum = mods.roster.normalizeJerseyNumber(truePlayer.jerseyNumber);
          groundTruth.set(`${photoId}:${idx}`, trueNum);
          totalTargetSlots++;
          if (idx === 0) totalPrimarySlots++;

          const roll = rng();
          if (roll >= occRate) {
            // Clean full read
            detectedPlayers.push({
              team: targetTeam,
              jerseyNumber: trueNum,
              confidence: 0.9,
              isPrimary: idx === 0,
              jerseyColor: "color",
            });
          } else {
            // Occluded frame: no full read, emit partial digit and/or gapped nameplate
            detectedPlayers.push({
              team: targetTeam,
              jerseyNumber: null,
              confidence: 0.55,
              isPrimary: idx === 0,
              jerseyColor: "color",
            });
            const cueRoll = rng();
            if (cueRoll < 0.72) {
              // Alternate left vs right side across frames to simulate realistic dynamic occlusion
              const side = (f + idx) % 2 === 0 ? "right" : "left";
              const pat = makePartialPattern(trueNum, rng, side);
              const np = mods.roster.resolveRosterNameplate(truePlayer);
              const gappedNp = cueRoll < 0.3 && np && !np.isInitialOnly ? makeOccludedNameplate(np.text, rng) : null;
              partialObservations.push({
                playerIndex: idx,
                isPrimary: idx === 0,
                isGoalie: false,
                team: targetTeam,
                jerseyColor: "color",
                partialDigits: pat.partialDigits,
                occludedSide: pat.occludedSide,
                digitCountHint: pat.digitCountHint,
                nameplateText: gappedNp,
                nameplateEstimatedLength: gappedNp && np ? np.text.length : null,
                box: boxes[idx],
                confidence: 0.82,
              });
            }
          }
        }

        burstPhotos.push(
          makeStubPhoto({
            id: photoId,
            burstId: `burst_${b}`,
            burstIndex: f,
            timestampMs: baseTs + f * 180,
            primaryBox: boxes[0],
            otherBoxes: boxes.slice(1),
            detectedPlayers,
            partialObservations,
          }),
        );
      }

      const baselineOut = runLegacyBaselinePropagation(
        structuredClone(burstPhotos),
        targetTeam,
        fullRoster,
        mods.roster,
      );
      const newOut = structuredClone(burstPhotos);
      mods.identityPropagation.propagateCrossFrameHockeyIdentities(
        newOut,
        config,
        fullRoster,
      );

      for (let f = 0; f < frameCount; f++) {
        const bPhoto = baselineOut[f];
        const nPhoto = newOut[f];
        for (let idx = 0; idx < burstPlayers.length; idx++) {
          const expected = groundTruth.get(`${bPhoto.id}:${idx}`);
          const bPred = bPhoto.layer3?.detectedPlayers?.[idx]?.jerseyNumber ?? null;
          const nPred = nPhoto.layer3?.detectedPlayers?.[idx]?.jerseyNumber ?? null;

          if (bPred) {
            if (bPred === expected) {
              baseCorrect++;
              if (idx === 0) basePrimaryCorrect++;
            } else {
              baseWrong++;
            }
          }
          if (nPred) {
            if (nPred === expected) {
              newCorrect++;
              if (idx === 0) newPrimaryCorrect++;
            } else {
              newWrong++;
            }
          }
        }
      }
    }

    burstCurve.push({
      occlusionPct: Math.round(occRate * 100),
      totalSlots: totalTargetSlots,
      baselineRecall: baseCorrect / Math.max(1, totalTargetSlots),
      baselinePrecision: baseCorrect / Math.max(1, baseCorrect + baseWrong),
      baselinePrimaryRecall: basePrimaryCorrect / Math.max(1, totalPrimarySlots),
      newRecall: newCorrect / Math.max(1, totalTargetSlots),
      newPrecision: newCorrect / Math.max(1, newCorrect + newWrong),
      newPrimaryRecall: newPrimaryCorrect / Math.max(1, totalPrimarySlots),
      newFalsePositives: newWrong,
      recallLiftPp: ((newCorrect - baseCorrect) / Math.max(1, totalTargetSlots)) * 100,
    });
  }

  // --- Suite 6: VLM Prompt & Parser round-trip ---
  const promptText = mods.vlmPrompt.buildHockeyVlmPrompt(config, fullRoster, true, false, "color");
  const sampleJson = JSON.stringify({
    actions: ["breakaway"],
    caption: "skater driving wide",
    coolnessScore: 84,
    faceEyesVisible: true,
    players: [
      {
        team: targetTeam,
        jerseyNumber: null,
        partialDigits: "8_",
        occludedSide: "right",
        digitCountHint: 2,
        location: "back",
        nameplateText: "DES__RDINS",
        nameplateEstimatedLength: 10,
        captainLetter: "A",
        isPrimary: true,
        confidence: 0.86,
      },
      {
        team: targetTeam,
        jerseyNumber: "86",
        isPrimary: false,
        confidence: 0.92,
      },
    ],
  });
  const parsed = mods.vlmPrompt.parseVlmJsonResponse(sampleJson, "eval-vlm", targetTeam);
  const promptAndParserOk =
    promptText.includes("partialDigits") &&
    promptText.includes("nameplate") &&
    (parsed.partialObservations?.length ?? 0) >= 1 &&
    parsed.partialObservations?.[0]?.partialDigits === "8_" &&
    parsed.partialObservations?.[0]?.nameplateText === "DES__RDINS" &&
    parsed.partialObservations?.[0]?.captainLetter === "A";

  // --- Suite 7: Split 2-partial-digit combo (e.g. back "6" + sleeve "1" -> #16, never #1) ---
  let s7OcrTotal = 0;
  let s7OcrResolvedCorrect = 0;
  let s7OcrFalsePositives = 0;
  let s7VlmComboTotal = 0;
  let s7VlmComboCorrect = 0;
  let s7VlmComboFalsePositives = 0;
  const realTargetTeam = realRoster[0]?.team ?? targetTeam;
  const realRosterNumSet = new Set(
    realRoster.map((p) => mods.roster.normalizeJerseyNumber(p.jerseyNumber)),
  );
  for (const player of realRoster) {
    const num = mods.roster.normalizeJerseyNumber(player.jerseyNumber);
    if (num.length !== 2 || num[0] === num[1]) continue;
    const d1 = num[0];
    const d2 = num[1];
    const reverseExists = realRosterNumSet.has(`${d2}${d1}`);

    // OCR path: back shows second digit (e.g. "6"), sleeve shows first digit (e.g. "1")
    const ocrRes = mods.jerseyOcr.interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: d2, roiConfidence: 0.88 },
        { kind: "right_sleeve", text: d1, roiConfidence: 0.8 },
      ],
      roster: realRoster,
      targetTeamName: realTargetTeam,
      gameJersey: null,
      modelId: "synthetic-ocr",
    });
    if (!reverseExists) {
      s7OcrTotal++;
      if (ocrRes.resolved && ocrRes.semantic.detectedPlayers[0]?.jerseyNumber === num) {
        s7OcrResolvedCorrect++;
      } else if (ocrRes.resolved) {
        s7OcrFalsePositives++;
      }
    } else if (ocrRes.resolved) {
      s7OcrFalsePositives++;
    }

    // VLM combo path: "d1_ + _d2"
    s7VlmComboTotal++;
    const comboRes = mods.partialIdentity.scorePartialDigitCandidates(
      {
        partialDigits: `${d1}_ + _${d2}`,
        isGoalie: mods.partialIdentity.isRosterGoalie(player),
        confidence: 0.85,
      },
      realRoster,
    );
    if (comboRes.hardMatches.size === 1 && comboRes.hardMatches.has(num)) {
      s7VlmComboCorrect++;
    } else if (comboRes.hardMatches.size === 1) {
      s7VlmComboFalsePositives++;
    }
  }

  const elapsedMs = performance.now() - t0;

  return {
    elapsedMs,
    rosterSize: realRoster.length,
    suite1PartialDigits: {
      total: s1Total,
      candidateRecall: s1InCandidates / Math.max(1, s1Total),
      top1Accuracy: s1HitTop1 / Math.max(1, s1Total),
      uniqueDeductionRate: s1UniqueCount / Math.max(1, s1Total),
      uniquePrecision: s1UniquePrecisionOk / Math.max(1, s1UniqueCount),
    },
    suite2Nameplate: {
      total: s2Total,
      top1Accuracy: s2Top1 / Math.max(1, s2Total),
      privacyChecked: s2PrivacyChecked,
      privacyGuardedRate: s2PrivacyChecked > 0 ? s2PrivacyGuarded / s2PrivacyChecked : 1,
    },
    suite3StrDecoders: {
      ctcCleanAccuracy: s3CtcCleanOk / Math.max(1, s3CtcCleanN),
      slotCleanAccuracy: s3SlotCleanOk / Math.max(1, s3SlotCleanN),
      slotPartialPatternAccuracy: s3SlotPartialOk / Math.max(1, s3SlotPartialN),
      outOfRosterRejectRate: s3OutOfRosterRejected / s3OutOfRosterN,
    },
    suite4AllDifferent: {
      trials: s4Trials,
      deducibleTrials: s4ResolvableTotal,
      deducibleAccuracy: s4ResolvedCorrect / Math.max(1, s4ResolvableTotal),
      falsePositives: s4ResolvedWrong,
    },
    suite5BurstCurve: burstCurve,
    suite6PromptParser: {
      passed: promptAndParserOk,
    },
    suite7SplitPartialCombo: {
      ocrTotal: s7OcrTotal,
      ocrAccuracy: s7OcrResolvedCorrect / Math.max(1, s7OcrTotal),
      ocrFalsePositives: s7OcrFalsePositives,
      vlmComboTotal: s7VlmComboTotal,
      vlmComboAccuracy: s7VlmComboCorrect / Math.max(1, s7VlmComboTotal),
      vlmComboFalsePositives: s7VlmComboFalsePositives,
    },
  };
}

/**
 * Selects real contiguous multi-frame bursts (plus balanced singletons) across all game folders
 * so real pan-compensated tracklets and burst anchor selection are evaluated on authentic sequences.
 */
async function selectBurstPreservingSample(allFiles, rootDir, limit, inspectPhotoContainer, reconstructBursts, resolveCaptureTime) {
  const byGame = new Map();
  for (const f of allFiles) {
    const rel = path.relative(rootDir, f);
    const gameKey = rel.includes(path.sep) ? rel.split(path.sep)[0] : ".";
    if (!byGame.has(gameKey)) byGame.set(gameKey, []);
    byGame.get(gameKey).push(f);
  }

  // Extract EXIF timestamps across all photos (fast JPEG APP1 scan)
  const gameBursts = [];
  let totalMultiFrameBursts = 0;
  let totalBursts = 0;
  let maxBurstSize = 1;

function readHeaderSlice(filePath, maxBytes = 131072) {
  const fd = openSync(filePath, "r");
  try {
    const buf = Buffer.allocUnsafe(maxBytes);
    const bytesRead = readSync(fd, buf, 0, maxBytes, 0);
    return buf.subarray(0, bytesRead);
  } finally {
    closeSync(fd);
  }
}

  for (const [, files] of [...byGame.entries()].sort((a, b) => a[0].localeCompare(b[0]))) {
    const entries = [];
    for (const filePath of files) {
      const head = readHeaderSlice(filePath);
      const info = await inspectPhotoContainer(
        new Blob([head], { type: "image/jpeg" }),
        path.basename(filePath),
      );
      const entry = {
        id: filePath,
        relativePath: path.relative(rootDir, filePath),
        fileName: path.basename(filePath),
        filePath,
        exif: info.exif,
        lastModified: statSync(filePath).mtimeMs,
      };
      entries.push({ ...entry, ts: resolveCaptureTime(entry).timestampMs ?? 0 });
    }
    const bursts = reconstructBursts(entries);

    totalBursts += bursts.length;
    for (const b of bursts) {
      if (b.length >= 2) totalMultiFrameBursts++;
      if (b.length > maxBurstSize) maxBurstSize = b.length;
    }

    const multi = bursts.filter((b) => b.length >= 2);
    const single = bursts.filter((b) => b.length === 1);
    gameBursts.push({ multi, single });
  }

  // Round-robin multi-frame bursts across games first (up to ~80% of budget),
  // then fill remaining budget with evenly spaced singletons across games.
  const selected = [];
  const multiBudget = Math.floor(limit * 0.85);
  const multiCursors = gameBursts.map(() => 0);

  let added = true;
  while (added && selected.length < multiBudget) {
    added = false;
    for (let g = 0; g < gameBursts.length; g++) {
      const list = gameBursts[g].multi;
      if (multiCursors[g] < list.length) {
        const burst = list[multiCursors[g]++];
        if (selected.length + burst.length <= limit) {
          selected.push(...burst);
          added = true;
        }
      }
    }
  }

  const singleCursors = gameBursts.map(() => 0);
  added = true;
  while (added && selected.length < limit) {
    added = false;
    for (let g = 0; g < gameBursts.length; g++) {
      const list = gameBursts[g].single;
      if (singleCursors[g] < list.length && selected.length < limit) {
        selected.push(...list[singleCursors[g]++]);
        added = true;
      }
    }
  }

  return {
    selected,
    suiteStats: {
      folderCount: byGame.size,
      totalPhotos: allFiles.length,
      totalBursts,
      totalMultiFrameBursts,
      maxBurstSize,
    },
  };
}

/**
 * Evaluates the live pipeline on real local hockey photos (`--dir /Users/peli/pics`).
 */
async function runRealPhotoEval(mods, args, roster, seed) {
  const { AutoModel, AutoProcessor, RawImage } = mods.transformers;
  const dir = String(args.dir);
  const limit = Math.max(1, Number(args.limit) || 160);
  const maxDim = Math.max(256, Number(args["max-dim"]) || 768);
  const dtype = String(args.dtype || "fp16");
  const samplingMode = String(args.sampling || "bursts");
  const poseModelId = String(args["pose-model"] || mods.types.DEFAULT_PIPELINE_CONFIG.poseModelId);
  const rawRefine = args.refine ?? "none";
  const refineModelId =
    rawRefine && String(rawRefine).toLowerCase() !== "none" ? String(rawRefine) : null;

  const allFiles = collectImageFiles(dir);
  if (allFiles.length === 0) {
    throw new Error("No image files found under the specified --dir.");
  }

  let sampledEntries;
  let suiteStats;
  if (samplingMode === "bursts") {
    const res = await selectBurstPreservingSample(
      allFiles,
      dir,
      limit,
      mods.canonContainer.inspectPhotoContainer,
      mods.burstReconstruction.reconstructBursts,
      mods.captureTime.resolveCaptureTime,
    );
    sampledEntries = res.selected;
    suiteStats = res.suiteStats;
  } else {
    const picked = stratifiedSample(allFiles, limit, dir);
    sampledEntries = [];
    for (const filePath of picked) {
      const buf = readFileSync(filePath);
      const info = await mods.canonContainer.inspectPhotoContainer(
        new Blob([buf], { type: "image/jpeg" }),
        path.basename(filePath),
      );
      sampledEntries.push({
        filePath, exif: info.exif,
        ts: mods.captureTime.resolveCaptureTime({ exif: info.exif, lastModified: statSync(filePath).mtimeMs }).timestampMs ?? 0,
      });
    }
    suiteStats = {
      folderCount: new Set(allFiles.map((f) => path.relative(dir, f).split(path.sep)[0])).size,
      totalPhotos: allFiles.length,
      totalBursts: null,
      totalMultiFrameBursts: null,
      maxBurstSize: null,
    };
  }

  console.log(
    `Evaluating ${sampledEntries.length} real photos (mode=${samplingMode}, from ${allFiles.length} total across ${suiteStats.folderCount} folders, pose=${poseModelId}, refine=${refineModelId ?? "none"})...`,
  );

  const poseProcessor = await AutoProcessor.from_pretrained(poseModelId);
  const poseModel = await AutoModel.from_pretrained(poseModelId, { dtype });

  if (refineModelId) {
    const warmImg = new RawImage(new Uint8ClampedArray(64 * 64 * 3), 64, 64, 3);
    await mods.vitposeHelpers.refineDetectionsWithVitPose(
      warmImg,
      [
        {
          box: { x1: 0.2, y1: 0.1, x2: 0.8, y2: 0.9 },
          score: 0.9,
          keypoints: Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, score: 0.5 })),
        },
      ],
      { modelId: refineModelId, maxDetections: 1, gpuOnly: false },
    );
  }

  const targetTeamName =
    roster[0]?.team ?? mods.types.DEFAULT_PIPELINE_CONFIG.targetTeamName;

  // ROI & warp telemetry accumulators
  const roiCounts = {
    back_number: 0,
    nameplate: 0,
    left_sleeve: 0,
    right_sleeve: 0,
    helmet: 0,
  };
  const roiEdgeContrast = {
    back_number: [],
    nameplate: [],
    left_sleeve: [],
    right_sleeve: [],
    helmet: [],
  };
  const roiTiltDegs = [];
  let framesWithPrimaryKeypoints = 0;
  let framesWithAnyRoi = 0;
  let framesWithTiltedTorso = 0;
  let totalRoiExtractMs = 0;
  let totalWarpMs = 0;
  let totalWarpedRois = 0;
  let totalLayer1Ms = 0;
  let totalLayer2Ms = 0;

  const photos = [];
  for (let i = 0; i < sampledEntries.length; i++) {
    const entry = sampledEntries[i];
    const decoded = await decodeLocalImage(entry.filePath, maxDim);

    const t1 = performance.now();
    const layer1 = mods.imageMetrics.computeLayer1MetricsFromRgba(
      decoded.rgba,
      decoded.width,
      decoded.height,
      entry.exif,
    );
    totalLayer1Ms += performance.now() - t1;

    const t2 = performance.now();
    const rawImg = decoded.rawImage;
    const inputs = await poseProcessor(rawImg);
    const pv = inputs.pixel_values;
    const reshaped = inputs.reshaped_input_sizes?.[0];
    const scaledH = reshaped?.[0] ?? pv?.dims?.[2] ?? decoded.height;
    const scaledW = reshaped?.[1] ?? pv?.dims?.[3] ?? decoded.width;
    const inputName = poseModel.sessions?.model?.inputNames?.[0];
    const modelInputs = { ...inputs };
    if (pv) {
      modelInputs.images = pv;
      modelInputs.pixel_values = pv;
      if (inputName && !(inputName in modelInputs)) modelInputs[inputName] = pv;
    }
    const outputs = await poseModel(modelInputs);
    let detections = mods.inferenceStack.decodePoseModelOutputs(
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
      const refined = await mods.vitposeHelpers.refineDetectionsWithVitPose(
        rawImg,
        detections,
        { modelId: refineModelId, maxDetections: 3, gpuOnly: false },
      );
      detections = refined.detections;
    }

    let layer2 = mods.poseScoring.evaluatePoseAndFraming(
      detections,
      decoded.width,
      decoded.height,
      decoded.rgba,
    );
    if (layer2.primarySubjectBox) {
      const sharp = mods.poseScoring.evaluatePlayerSharpnessOnRgba(
        decoded.rgba,
        decoded.width,
        decoded.height,
        layer2.primarySubjectBox,
        layer2.eyeFocusBox,
        layer2.primaryKeypoints ?? [],
        layer2.eyesVisible,
        layer2.framingType,
      );
      layer2 = { ...layer2, ...sharp, playerSharpnessChecked: true };
    }
    totalLayer2Ms += performance.now() - t2;

    // Extract multi-ROIs and benchmark upright bilinear rectification on real pixels!
    if (layer2.primaryKeypoints && layer2.primarySubjectBox) {
      framesWithPrimaryKeypoints++;
      const tRoi = performance.now();
      const rois = mods.jerseyRoi.extractJerseyScanRois(
        layer2.primaryKeypoints,
        layer2.primarySubjectBox,
        decoded.width / Math.max(1, decoded.height),
      );
      totalRoiExtractMs += performance.now() - tRoi;

      if (rois.length > 0) framesWithAnyRoi++;
      let tilted = false;
      for (const roi of rois) {
        if (roiCounts[roi.kind] !== undefined) roiCounts[roi.kind]++;
        const deg = Math.abs((roi.angleRad * 180) / Math.PI);
        roiTiltDegs.push(deg);
        if (roi.kind === "back_number" && deg > 10) tilted = true;

        const outW = roi.kind === "nameplate" ? 192 : 128;
        const outH = roi.kind === "nameplate" ? 64 : 128;
        const tW = performance.now();
        const patch = mods.jerseyRoi.warpRectifiedCropRgba(
          decoded.rgba,
          decoded.width,
          decoded.height,
          roi,
          outW,
          outH,
        );
        totalWarpMs += performance.now() - tW;
        totalWarpedRois++;

        const contrast = measurePatchEdgeContrast(patch, outW, outH);
        if (roiEdgeContrast[roi.kind]) roiEdgeContrast[roi.kind].push(contrast);
      }
      if (tilted) framesWithTiltedTorso++;
    }

    const baseScore =
      (layer2.playerSharpnessScore ?? layer1.technicalQuality) * 0.45 +
      layer2.framingScore * 0.25 +
      (layer2.poseAestheticScore ?? layer2.poseMovementScore) * 0.3;

    photos.push({
      id: `real_${i}`,
      fileName: `photo_${i}.jpg`, // sanitized — never store real filenames
      relativePath: `folder_${entry.gameIdx ?? 0}/photo_${i}.jpg`,
      fileSize: 0,
      lastModified: entry.ts || i * 5000,
      burstId: null,
      burstIndex: 0,
      burstSize: 1,
      isBurstBest: true,
      exif: entry.exif,
      layer1,
      layer2,
      layer3: null,
      matchedPlayers: [],
      finalScore: Math.round(baseScore * 10) / 10,
      operatorDecision: null,
      // Keep non-exported private pointer solely for optional --vlm-url run
      _filePath: args["vlm-url"] ? entry.filePath : undefined,
    });
  }

  // Run production burst grouping
  const groupedPhotos = mods.sdScanner.assignBursts(photos, 2500, 36);

  // Group into burst buckets
  const burstMap = new Map();
  for (const p of groupedPhotos) {
    const key = p.burstId ?? p.id;
    if (!burstMap.has(key)) burstMap.set(key, []);
    burstMap.get(key).push(p);
  }
  const multiFrameBursts = [...burstMap.values()].filter((b) => b.length >= 2);

  // --- Real-photo Occlusion & Anchor Selection Lift ---
  const occlusions = groupedPhotos.map((p) => mods.partialIdentity.computePrimaryBoxOcclusion(p));
  const occludedFrames = occlusions.filter((o) => o >= 0.15).length;
  const heavyOccludedFrames = occlusions.filter((o) => o >= 0.35).length;

  // Compare new occlusion-aware anchor selector vs naive (pre-occlusion) anchor selector
  let burstsWithAnchorUpgrade = 0;
  let anchorOcclusionBefore = [];
  let anchorOcclusionAfter = [];
  for (const burst of multiFrameBursts) {
    // Mark burst-best frame as VLM-analyzed with an unresolved target skater (matching production
    // Stage 3B before anchor backfill) and all sibling frames as unanalyzed candidates.
    const bestId = (burst.find((p) => p.isBurstBest) ?? burst[0]).id;
    const evalBurst = burst.map((p) => {
      const isBest = p.id === bestId;
      return {
        ...p,
        layer3: isBest
          ? {
              siglipActionScore: 70,
              siglipPortraitScore: 60,
              siglipFramingScore: 75,
              vlmAnalyzed: true,
              detectedPlayers: [
                {
                  team: targetTeamName,
                  jerseyNumber: null,
                  confidence: 0.7,
                  isPrimary: true,
                  jerseyColor: p.layer2?.jerseyColor ?? "color",
                },
              ],
              partialObservations: [],
              actions: p.layer2?.poseArchetype === "goalie_save" ? ["goalie_save"] : ["breakaway"],
              caption: p.layer2?.poseArchetype === "goalie_save" ? "goalie save" : "skating",
              vlmCoolnessScore: 70,
              vlmFaceEyesVisible: true,
              needsJerseyReview: false,
              modelUsed: "eval-anchor",
            }
          : null,
      };
    });
    const siblingsOnly = evalBurst.filter((p) => p.id !== bestId);
    // Naive selector: highest orientation+sharpness among sibling frames, ignoring occlusion
    const naiveTop = [...siblingsOnly].sort((a, b) => {
      const score = (p) => {
        const ori =
          p.layer2?.faceOrientation === "away"
            ? 24
            : p.layer2?.faceOrientation === "profile"
              ? 18
              : p.layer2?.faceOrientation === "three_quarter"
                ? 10
                : 4;
        return ori + (p.layer2?.playerSharpnessScore ?? 50) * 0.25 + p.finalScore * 0.15;
      };
      return score(b) - score(a);
    })[0];

    const newAnchors = mods.identityPropagation.selectBurstIdentityAnchorCandidates(
      evalBurst,
      targetTeamName,
      roster,
      1,
    );
    const newTop = newAnchors[0];
    if (naiveTop && newTop) {
      const occBefore = mods.partialIdentity.computePrimaryBoxOcclusion(naiveTop);
      const occAfter = mods.partialIdentity.computePrimaryBoxOcclusion(newTop);
      anchorOcclusionBefore.push(occBefore);
      anchorOcclusionAfter.push(occAfter);
      if (newTop.id !== naiveTop.id && occAfter + 0.05 < occBefore) {
        burstsWithAnchorUpgrade++;
      }
    }
  }

  // --- Real Pan-Compensated Multi-Player Burst Tracklets ---
  let multiPlayerBursts = 0;
  let totalTracklets = 0;
  let linkedMultiFrameTracklets = 0;
  let totalDetectionsInMultiBursts = 0;
  let linkedDetectionsInMultiBursts = 0;
  const trackletLengths = [];
  const framePanMagnitudes = [];

  for (const burst of multiFrameBursts) {
    const maxPlayersInBurst = Math.max(
      ...burst.map((p) => 1 + (p.layer2?.otherPlayerBoxes?.length ?? 0)),
    );
    if (maxPlayersInBurst >= 2) multiPlayerBursts++;

    // Measure actual primary-box pan displacement between consecutive real frames
    for (let k = 1; k < burst.length; k++) {
      const b0 = burst[k - 1].layer2?.primarySubjectBox;
      const b1 = burst[k].layer2?.primarySubjectBox;
      if (b0 && b1) {
        const cx0 = (b0.x1 + b0.x2) / 2;
        const cy0 = (b0.y1 + b0.y2) / 2;
        const cx1 = (b1.x1 + b1.x2) / 2;
        const cy1 = (b1.y1 + b1.y2) / 2;
        framePanMagnitudes.push(Math.hypot(cx1 - cx0, cy1 - cy0));
      }
    }

    const tracklets = mods.partialIdentity.buildBurstTracklets(burst, null);
    totalTracklets += tracklets.length;
    for (const tr of tracklets) {
      trackletLengths.push(tr.detections.length);
      totalDetectionsInMultiBursts += tr.detections.length;
      if (tr.detections.length >= 2) {
        linkedMultiFrameTracklets++;
        linkedDetectionsInMultiBursts += tr.detections.length;
      }
    }
  }

  // --- Real-Geometry Partial-Identity A/B Replay on ACTUAL /Users/peli/pics bursts & boxes ---
  // Uses the real burst groupings, real multi-player boxes, real camera pans, real measured
  // occlusions, real sharpness/orientations, and real 14UAA roster!
  const rng = createRng(seed + 99);
  const skaters = roster.filter((p) => !mods.partialIdentity.isRosterGoalie(p));
  const goalies = roster.filter((p) => mods.partialIdentity.isRosterGoalie(p));
  const replayPhotos = [];
  const groundTruthMap = new Map(); // `${photoId}:${slotIdx}` -> { num, isPrimary }

  for (const burst of [...burstMap.values()]) {
    // Tracklets give consistent identities to real physical players across the real burst
    const tracklets = mods.partialIdentity.buildBurstTracklets(burst, null);
    const assignedRosterForTracklet = new Map();
    const availableSkaters = shuffle(rng, skaters);
    let skaterCursor = 0;

    for (const tr of tracklets) {
      const firstPhoto = burst.find((p) => p.id === tr.detections[0]?.photoId);
      const isGoalie =
        tr.detections[0]?.isPrimary &&
        firstPhoto?.layer2?.poseArchetype === "goalie_save" &&
        goalies.length > 0;
      const chosen = isGoalie
        ? goalies[0]
        : availableSkaters[skaterCursor++ % availableSkaters.length];
      assignedRosterForTracklet.set(tr.trackletId, {
        num: mods.roster.normalizeJerseyNumber(chosen.jerseyNumber),
        isGoalie,
      });
    }

    // Build photo-indexed detection assignments from tracklets
    const perPhotoSlots = new Map();
    for (const p of burst) perPhotoSlots.set(p.id, []);
    for (const tr of tracklets) {
      const truth = assignedRosterForTracklet.get(tr.trackletId);
      for (const fr of tr.detections) {
        perPhotoSlots.get(fr.photoId)?.push({
          ...fr,
          trueNum: truth.num,
          isGoalie: truth.isGoalie,
        });
      }
    }

    for (const photo of burst) {
      const slots = (perPhotoSlots.get(photo.id) ?? []).sort(
        (a, b) =>
          Number(b.isPrimary) - Number(a.isPrimary) ||
          (a.otherBoxIndex ?? -1) - (b.otherBoxIndex ?? -1),
      );
      const occ = mods.partialIdentity.computePrimaryBoxOcclusion(photo);
      const sharp = photo.layer2?.playerSharpnessScore ?? 65;
      const ori = photo.layer2?.faceOrientation ?? "unknown";
      const detectedPlayers = [];
      const partialObservations = [];

      // Probability of a clean full jersey read is driven by real photo geometry!
      const baseCleanProb =
        ori === "away" ? 0.62 : ori === "profile" ? 0.45 : ori === "three_quarter" ? 0.36 : 0.25;

      for (let idx = 0; idx < slots.length; idx++) {
        const slot = slots[idx];
        const slotOcc = idx === 0 ? occ : Math.min(0.6, occ * 0.7 + 0.15);
        const cleanProb = Math.max(
          0.08,
          Math.min(0.85, baseCleanProb * (sharp >= 55 ? 1 : 0.6) * (1 - slotOcc * 0.9)),
        );
        groundTruthMap.set(`${photo.id}:${idx}`, {
          num: slot.trueNum,
          isPrimary: slot.isPrimary,
        });

        const roll = rng();
        if (roll < cleanProb) {
          detectedPlayers.push({
            team: targetTeamName,
            jerseyNumber: slot.trueNum,
            confidence: 0.9,
            isPrimary: slot.isPrimary,
            jerseyColor: photo.layer2?.jerseyColor ?? "color",
          });
        } else {
          detectedPlayers.push({
            team: targetTeamName,
            jerseyNumber: null,
            confidence: 0.55,
            isPrimary: slot.isPrimary,
            jerseyColor: photo.layer2?.jerseyColor ?? "color",
          });
          // On occluded or angled real frames, emit partial digit cues proportional to readability
          const partialProb = sharp >= 44 ? 0.58 : 0.25;
          if (rng() < partialProb) {
            const side = (photo.burstIndex + idx) % 2 === 0 ? "right" : "left";
            const pat = makePartialPattern(slot.trueNum, rng, side);
            partialObservations.push({
              playerIndex: idx,
              isPrimary: slot.isPrimary,
              isGoalie: slot.isGoalie,
              team: targetTeamName,
              jerseyColor: photo.layer2?.jerseyColor ?? "color",
              partialDigits: pat.partialDigits,
              occludedSide: pat.occludedSide,
              digitCountHint: pat.digitCountHint,
              box: slot.box,
              confidence: 0.82,
            });
          }
        }
      }

      replayPhotos.push({
        ...photo,
        _filePath: undefined,
        layer3: {
          siglipActionScore: 72,
          siglipPortraitScore: 62,
          siglipFramingScore: 78,
          vlmAnalyzed: true,
          detectedPlayers,
          partialObservations,
          actions: photo.layer2?.poseArchetype === "goalie_save" ? ["goalie_save"] : ["breakaway"],
          caption: photo.layer2?.poseArchetype === "goalie_save" ? "goalie save" : "skater",
          vlmCoolnessScore: 72,
          vlmFaceEyesVisible: ori !== "away",
          needsJerseyReview: false,
          modelUsed: "eval-replay",
        },
      });
    }
  }

  const pipelineConfig = {
    ...mods.types.DEFAULT_PIPELINE_CONFIG,
    targetTeamName,
  };

  const baselineReplay = runLegacyBaselinePropagation(
    structuredClone(replayPhotos),
    targetTeamName,
    roster,
    mods.roster,
  );
  const newReplay = structuredClone(replayPhotos);
  const tProp = performance.now();
  mods.identityPropagation.propagateCrossFrameHockeyIdentities(
    newReplay,
    pipelineConfig,
    roster,
  );
  const propagationMs = performance.now() - tProp;

  let replayTotalSlots = 0;
  let replayPrimarySlots = 0;
  let replaySecondarySlots = 0;
  let baseCorrectAll = 0;
  let baseWrongAll = 0;
  let baseCorrectPrimary = 0;
  let baseCorrectSecondary = 0;
  let newCorrectAll = 0;
  let newWrongAll = 0;
  let newCorrectPrimary = 0;
  let newCorrectSecondary = 0;
  const sourceCounts = {
    direct: 0,
    partial_deduction: 0,
    burst_propagation: 0,
    goalie_backfill: 0,
  };
  const fpBySource = {
    direct: 0,
    partial_deduction: 0,
    burst_propagation: 0,
    goalie_backfill: 0,
  };

  for (let i = 0; i < replayPhotos.length; i++) {
    const bPhoto = baselineReplay[i];
    const nPhoto = newReplay[i];
    const nPlayers = nPhoto.layer3?.detectedPlayers ?? [];
    const bPlayers = bPhoto.layer3?.detectedPlayers ?? [];

    for (let idx = 0; idx < nPlayers.length; idx++) {
      const truth = groundTruthMap.get(`${nPhoto.id}:${idx}`);
      if (!truth) continue;
      replayTotalSlots++;
      if (truth.isPrimary) replayPrimarySlots++;
      else replaySecondarySlots++;

      const bNum = bPlayers[idx]?.jerseyNumber ?? null;
      const nNum = nPlayers[idx]?.jerseyNumber ?? null;
      const nSrc = nPlayers[idx]?.source ?? "direct";

      if (bNum) {
        if (bNum === truth.num) {
          baseCorrectAll++;
          if (truth.isPrimary) baseCorrectPrimary++;
          else baseCorrectSecondary++;
        } else {
          baseWrongAll++;
        }
      }
      if (nNum) {
        sourceCounts[nSrc] = (sourceCounts[nSrc] ?? 0) + 1;
        if (nNum === truth.num) {
          newCorrectAll++;
          if (truth.isPrimary) newCorrectPrimary++;
          else newCorrectSecondary++;
        } else {
          newWrongAll++;
          fpBySource[nSrc] = (fpBySource[nSrc] ?? 0) + 1;
        }
      }
    }
  }

  // Optional live VLM endpoint evaluation
  let liveVlmReport = null;
  if (args["vlm-url"]) {
    liveVlmReport = await runLiveVlmEval(
      groupedPhotos,
      String(args["vlm-url"]),
      String(args["vlm-model"] || "qwen3-vl"),
      Math.max(1, Number(args["vlm-limit"]) || 24),
      mods,
      roster,
      targetTeamName,
    );
  }

  return {
    suiteStats,
    sampleCount: groupedPhotos.length,
    samplingMode,
    latency: {
      layer1AvgMs: totalLayer1Ms / Math.max(1, groupedPhotos.length),
      layer2AvgMs: totalLayer2Ms / Math.max(1, groupedPhotos.length),
      roiExtractAvgMs: totalRoiExtractMs / Math.max(1, framesWithPrimaryKeypoints),
      warpAvgMsPerRoi: totalWarpMs / Math.max(1, totalWarpedRois),
      propagationTotalMs: propagationMs,
    },
    roiTelemetry: {
      framesWithPrimaryKeypoints,
      framesWithAnyRoi,
      roiCoverageRate: framesWithAnyRoi / Math.max(1, framesWithPrimaryKeypoints),
      framesWithTiltedTorso,
      tiltedTorsoRate: framesWithTiltedTorso / Math.max(1, framesWithPrimaryKeypoints),
      medianTiltDeg: median(roiTiltDegs),
      p90TiltDeg: quantile(roiTiltDegs, 0.9),
      byKind: Object.keys(roiCounts).map((kind) => ({
        kind,
        count: roiCounts[kind],
        yieldRate: roiCounts[kind] / Math.max(1, framesWithPrimaryKeypoints),
        medianEdgeContrast: median(roiEdgeContrast[kind]),
      })),
    },
    occlusionAndAnchors: {
      meanOcclusion: mean(occlusions),
      p50Occlusion: median(occlusions),
      p90Occlusion: quantile(occlusions, 0.9),
      occludedFrames15: occludedFrames,
      heavyOccludedFrames35: heavyOccludedFrames,
      multiFrameBurstsEvaluated: multiFrameBursts.length,
      burstsWithAnchorUpgrade,
      meanAnchorOccBefore: mean(anchorOcclusionBefore),
      meanAnchorOccAfter: mean(anchorOcclusionAfter),
    },
    tracklets: {
      multiFrameBursts: multiFrameBursts.length,
      multiPlayerBursts,
      totalTracklets,
      linkedMultiFrameTracklets,
      linkedDetectionRate:
        linkedDetectionsInMultiBursts / Math.max(1, totalDetectionsInMultiBursts),
      meanTrackletLength: mean(trackletLengths),
      medianPanNorm: median(framePanMagnitudes),
      p90PanNorm: quantile(framePanMagnitudes, 0.9),
    },
    realGeometryReplay: {
      totalSlots: replayTotalSlots,
      primarySlots: replayPrimarySlots,
      secondarySlots: replaySecondarySlots,
      baselineRecallAll: baseCorrectAll / Math.max(1, replayTotalSlots),
      baselinePrecisionAll: baseCorrectAll / Math.max(1, baseCorrectAll + baseWrongAll),
      baselinePrimaryRecall: baseCorrectPrimary / Math.max(1, replayPrimarySlots),
      baselineSecondaryRecall: baseCorrectSecondary / Math.max(1, replaySecondarySlots),
      newRecallAll: newCorrectAll / Math.max(1, replayTotalSlots),
      newPrecisionAll: newCorrectAll / Math.max(1, newCorrectAll + newWrongAll),
      newPrimaryRecall: newCorrectPrimary / Math.max(1, replayPrimarySlots),
      newSecondaryRecall: newCorrectSecondary / Math.max(1, replaySecondarySlots),
      newFalsePositives: newWrongAll,
      recallLiftAllPp:
        ((newCorrectAll - baseCorrectAll) / Math.max(1, replayTotalSlots)) * 100,
      recallLiftPrimaryPp:
        ((newCorrectPrimary - baseCorrectPrimary) / Math.max(1, replayPrimarySlots)) * 100,
      recallLiftSecondaryPp:
        ((newCorrectSecondary - baseCorrectSecondary) / Math.max(1, replaySecondarySlots)) * 100,
      sourceCounts,
      fpBySource,
    },
    liveVlmReport,
  };
}

async function runLiveVlmEval(
  groupedPhotos,
  endpointUrl,
  modelId,
  vlmLimit,
  mods,
  roster,
  targetTeamName,
) {
  const config = { ...mods.types.DEFAULT_PIPELINE_CONFIG, targetTeamName };
  const prompt = mods.vlmPrompt.buildHockeyVlmPrompt(config, roster, false, false, "color");
  const sharp = (await import("sharp")).default;
  const subset = groupedPhotos.filter((p) => p._filePath).slice(0, vlmLimit);
  const analyzed = [];
  let directResolved = 0;
  let partialObsCount = 0;
  let nameplateCount = 0;
  let errors = 0;

  for (const photo of subset) {
    try {
      const jpgBuf = await sharp(photo._filePath)
        .rotate()
        .resize({ width: 768, height: 768, fit: "inside", withoutEnlargement: true })
        .jpeg({ quality: 86 })
        .toBuffer();
      const b64 = jpgBuf.toString("base64");
      const resp = await fetch(endpointUrl, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: modelId,
          temperature: 0,
          max_tokens: 350,
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: prompt },
                { type: "image_url", image_url: { url: `data:image/jpeg;base64,${b64}` } },
              ],
            },
          ],
        }),
      });
      if (!resp.ok) {
        errors++;
        continue;
      }
      const data = await resp.json();
      const text = data.choices?.[0]?.message?.content ?? "";
      const parsed = mods.vlmPrompt.parseVlmJsonResponse(text, modelId, targetTeamName);
      const primary = parsed.detectedPlayers?.find((p) => p.isPrimary);
      if (primary?.jerseyNumber) directResolved++;
      const pObs = parsed.partialObservations ?? [];
      partialObsCount += pObs.length;
      nameplateCount += pObs.filter((o) => o.nameplateText).length;

      analyzed.push({
        ...photo,
        _filePath: undefined,
        layer3: {
          siglipActionScore: null,
          siglipPortraitScore: null,
          siglipFramingScore: null,
          ...parsed,
          vlmAnalyzed: true,
        },
      });
    } catch {
      errors++;
    }
  }

  const baseOut = runLegacyBaselinePropagation(
    structuredClone(analyzed),
    targetTeamName,
    roster,
    mods.roster,
  );
  const newOut = structuredClone(analyzed);
  mods.identityPropagation.propagateCrossFrameHockeyIdentities(
    newOut,
    config,
    roster,
  );

  const countPrimaryResolved = (list) =>
    list.filter((p) => p.layer3?.detectedPlayers?.some((d) => d.isPrimary && d.jerseyNumber)).length;
  const countAnyResolved = (list) =>
    list.reduce(
      (sum, p) =>
        sum + (p.layer3?.detectedPlayers?.filter((d) => Boolean(d.jerseyNumber)).length ?? 0),
      0,
    );

  return {
    framesAttempted: subset.length,
    framesAnalyzed: analyzed.length,
    errors,
    directPrimaryResolved: directResolved,
    partialObservationsEmitted: partialObsCount,
    nameplatesEmitted: nameplateCount,
    baselinePrimaryResolved: countPrimaryResolved(baseOut),
    newPrimaryResolved: countPrimaryResolved(newOut),
    baselineTotalPlayerReads: countAnyResolved(baseOut),
    newTotalPlayerReads: countAnyResolved(newOut),
  };
}

function printSyntheticReport(syn) {
  console.log("\n# Partial-Identity Synthetic Benchmark\n");
  console.log(
    formatMarkdownTable(
      ["Suite", "Metric", "Value"],
      [
        ["Runtime", "Total synthetic suite latency", `${formatNumber(syn.elapsedMs, 1)} ms`],
        [
          "1. Partial Digits",
          "Roster candidate recall",
          `${formatNumber(syn.suite1PartialDigits.candidateRecall * 100, 1)}% (${syn.suite1PartialDigits.total} patterns)`,
        ],
        [
          "1. Partial Digits",
          "Unique-narrowing precision",
          `${formatNumber(syn.suite1PartialDigits.uniquePrecision * 100, 1)}% (unique rate ${formatNumber(syn.suite1PartialDigits.uniqueDeductionRate * 100, 1)}%)`,
        ],
        [
          "2. Nameplate OCR",
          "Ponytail-gapped + OCR-noisy top-1",
          `${formatNumber(syn.suite2Nameplate.top1Accuracy * 100, 1)}% (${syn.suite2Nameplate.total} surnames)`,
        ],
        [
          "2. Nameplate OCR",
          "1-letter privacy roster guard",
          `${formatNumber(syn.suite2Nameplate.privacyGuardedRate * 100, 1)}% (${syn.suite2Nameplate.privacyChecked} initials checked)`,
        ],
        [
          "3. STR Decoders",
          "Closed-roster CTC clean accuracy",
          `${formatNumber(syn.suite3StrDecoders.ctcCleanAccuracy * 100, 1)}%`,
        ],
        [
          "3. STR Decoders",
          "2-slot clean / occluded pattern acc",
          `${formatNumber(syn.suite3StrDecoders.slotCleanAccuracy * 100, 1)}% / ${formatNumber(syn.suite3StrDecoders.slotPartialPatternAccuracy * 100, 1)}%`,
        ],
        [
          "3. STR Decoders",
          "Out-of-roster hallucination rejection",
          `${formatNumber(syn.suite3StrDecoders.outOfRosterRejectRate * 100, 1)}%`,
        ],
        [
          "4. AllDifferent",
          "Deducible 3-player exclusion accuracy",
          `${formatNumber(syn.suite4AllDifferent.deducibleAccuracy * 100, 1)}% (${syn.suite4AllDifferent.deducibleTrials} trials, ${syn.suite4AllDifferent.falsePositives} FPs)`,
        ],
        [
          "6. VLM Prompt/JSON",
          "Partial + nameplate + captaincy round-trip",
          syn.suite6PromptParser.passed ? "PASS" : "FAIL",
        ],
        [
          "7. Split 2-Partial",
          "OCR back+sleeve combo / VLM combo acc",
          `${formatNumber(syn.suite7SplitPartialCombo.ocrAccuracy * 100, 1)}% (${syn.suite7SplitPartialCombo.ocrTotal} pairs, ${syn.suite7SplitPartialCombo.ocrFalsePositives} FPs) / ${formatNumber(syn.suite7SplitPartialCombo.vlmComboAccuracy * 100, 1)}% (${syn.suite7SplitPartialCombo.vlmComboFalsePositives} FPs)`,
        ],
      ],
    ),
  );

  console.log("\n## Suite 5: Multi-Player Pan-Compensated Burst A/B Across Occlusion Rates\n");
  console.log(
    formatMarkdownTable(
      [
        "Occlusion",
        "Baseline Recall",
        "Baseline Prec",
        "New Recall",
        "New Prec",
        "New FPs",
        "Recall Lift",
      ],
      syn.suite5BurstCurve.map((r) => [
        `${r.occlusionPct}%`,
        `${formatNumber(r.baselineRecall * 100, 1)}%`,
        `${formatNumber(r.baselinePrecision * 100, 1)}%`,
        `${formatNumber(r.newRecall * 100, 1)}%`,
        `${formatNumber(r.newPrecision * 100, 1)}%`,
        String(r.newFalsePositives),
        `+${formatNumber(r.recallLiftPp, 1)} pp`,
      ]),
    ),
  );
}

function printRealPhotoReport(real) {
  console.log("\n# Real Golden Suite Partial-Identity Evaluation\n");
  console.log(
    formatMarkdownTable(
      ["Metric", "Value"],
      [
        ["Golden suite size", `${real.suiteStats.totalPhotos} photos across ${real.suiteStats.folderCount} folders`],
        [
          "Evaluated sample",
          `${real.sampleCount} photos (sampling=${real.samplingMode}${real.suiteStats.totalMultiFrameBursts != null ? `, ${real.suiteStats.totalMultiFrameBursts} total multi-frame bursts in suite` : ""})`,
        ],
        ["Layer 1 avg latency", `${formatNumber(real.latency.layer1AvgMs, 2)} ms/photo`],
        ["Layer 2 pose avg latency", `${formatNumber(real.latency.layer2AvgMs, 2)} ms/photo`],
        ["Multi-ROI extraction avg", `${formatNumber(real.latency.roiExtractAvgMs, 3)} ms/photo`],
        ["Upright bilinear warp avg", `${formatNumber(real.latency.warpAvgMsPerRoi, 3)} ms/ROI`],
        ["Cross-frame propagation total", `${formatNumber(real.latency.propagationTotalMs, 2)} ms`],
      ],
    ),
  );

  console.log("\n## Keypoint Multi-ROI Yield & Rectification Telemetry\n");
  console.log(
    `Primary pose frames: ${real.roiTelemetry.framesWithPrimaryKeypoints} | Any ROI coverage: ${formatNumber(real.roiTelemetry.roiCoverageRate * 100, 1)}% | Tilted torso (>10°): ${formatNumber(real.roiTelemetry.tiltedTorsoRate * 100, 1)}% (median ${formatNumber(real.roiTelemetry.medianTiltDeg, 1)}°, p90 ${formatNumber(real.roiTelemetry.p90TiltDeg, 1)}°)\n`,
  );
  console.log(
    formatMarkdownTable(
      ["ROI Kind", "Count", "Yield / Posed Frame", "Med Edge Contrast"],
      real.roiTelemetry.byKind.map((r) => [
        r.kind,
        String(r.count),
        `${formatNumber(r.yieldRate * 100, 1)}%`,
        formatNumber(r.medianEdgeContrast, 1),
      ]),
    ),
  );

  console.log("\n## Real Burst Occlusion, Anchor Selection & Multi-Player Tracklets\n");
  console.log(
    formatMarkdownTable(
      ["Metric", "Value"],
      [
        ["Multi-frame bursts evaluated", String(real.tracklets.multiFrameBursts)],
        [
          "Multi-player bursts (>=2 skaters)",
          `${real.tracklets.multiPlayerBursts} (${formatNumber((real.tracklets.multiPlayerBursts / Math.max(1, real.tracklets.multiFrameBursts)) * 100, 1)}%)`,
        ],
        [
          "Linked multi-frame tracklets",
          `${real.tracklets.linkedMultiFrameTracklets} / ${real.tracklets.totalTracklets} (${formatNumber(real.tracklets.linkedDetectionRate * 100, 1)}% of detections linked across >=2 frames)`,
        ],
        [
          "Camera pan magnitude (norm)",
          `median ${formatNumber(real.tracklets.medianPanNorm, 3)}, p90 ${formatNumber(real.tracklets.p90PanNorm, 3)}`,
        ],
        [
          "Primary-box occlusion",
          `mean ${formatNumber(real.occlusionAndAnchors.meanOcclusion * 100, 1)}%, p90 ${formatNumber(real.occlusionAndAnchors.p90Occlusion * 100, 1)}% (${real.occlusionAndAnchors.occludedFrames15} frames >=15%, ${real.occlusionAndAnchors.heavyOccludedFrames35} >=35%)`,
        ],
        [
          "Anchor occlusion upgrades",
          `${real.occlusionAndAnchors.burstsWithAnchorUpgrade} bursts upgraded (mean top-anchor occlusion ${formatNumber(real.occlusionAndAnchors.meanAnchorOccBefore * 100, 1)}% -> ${formatNumber(real.occlusionAndAnchors.meanAnchorOccAfter * 100, 1)}%)`,
        ],
      ],
    ),
  );

  const rep = real.realGeometryReplay;
  console.log("\n## Real-Geometry Partial-Identity A/B Replay (Actual Photo Boxes, Pans & Occlusions)\n");
  console.log(
    formatMarkdownTable(
      ["Scope", "Slots", "Baseline Recall", "New Recall", "Recall Lift", "New Precision", "New FPs"],
      [
        [
          "All target players",
          String(rep.totalSlots),
          `${formatNumber(rep.baselineRecallAll * 100, 1)}%`,
          `${formatNumber(rep.newRecallAll * 100, 1)}%`,
          `+${formatNumber(rep.recallLiftAllPp, 1)} pp`,
          `${formatNumber(rep.newPrecisionAll * 100, 1)}%`,
          String(rep.newFalsePositives),
        ],
        [
          "Primary skater",
          String(rep.primarySlots),
          `${formatNumber(rep.baselinePrimaryRecall * 100, 1)}%`,
          `${formatNumber(rep.newPrimaryRecall * 100, 1)}%`,
          `+${formatNumber(rep.recallLiftPrimaryPp, 1)} pp`,
          "—",
          "—",
        ],
        [
          "Secondary skaters",
          String(rep.secondarySlots),
          `${formatNumber(rep.baselineSecondaryRecall * 100, 1)}%`,
          `${formatNumber(rep.newSecondaryRecall * 100, 1)}%`,
          `+${formatNumber(rep.recallLiftSecondaryPp, 1)} pp`,
          "—",
          "—",
        ],
      ],
    ),
  );

  console.log(
    `\nResolution source breakdown: direct=${rep.sourceCounts.direct ?? 0}, partial_deduction=${rep.sourceCounts.partial_deduction ?? 0}, burst_propagation=${rep.sourceCounts.burst_propagation ?? 0}, goalie_backfill=${rep.sourceCounts.goalie_backfill ?? 0}`,
  );
  if (rep.fpBySource) {
    console.log(
      `False positives by source: direct=${rep.fpBySource.direct ?? 0}, partial_deduction=${rep.fpBySource.partial_deduction ?? 0}, burst_propagation=${rep.fpBySource.burst_propagation ?? 0}, goalie_backfill=${rep.fpBySource.goalie_backfill ?? 0}`,
    );
  }

  if (real.liveVlmReport) {
    const v = real.liveVlmReport;
    console.log("\n## Live VLM Endpoint Comparison\n");
    console.log(
      formatMarkdownTable(
        ["Metric", "Value"],
        [
          ["Frames analyzed", `${v.framesAnalyzed} / ${v.framesAttempted} (${v.errors} errors)`],
          ["Direct VLM primary resolved", String(v.directPrimaryResolved)],
          ["Partial observations / nameplates", `${v.partialObservationsEmitted} / ${v.nameplatesEmitted}`],
          ["Primary resolved (Baseline -> New)", `${v.baselinePrimaryResolved} -> ${v.newPrimaryResolved}`],
          ["Total player reads (Baseline -> New)", `${v.baselineTotalPlayerReads} -> ${v.newTotalPlayerReads}`],
        ],
      ),
    );
  }
}

async function main() {
  const args = parseCliArgs(process.argv.slice(2), {
    synthetic: false,
    limit: "160",
    sampling: "bursts",
    "max-dim": "768",
    dtype: "fp16",
    refine: "none",
    seed: "20260415",
  });

  if (args.help || (!args.synthetic && !args.dir)) {
    printUsage();
    process.exit(args.help ? 0 : 1);
  }
  if ((args.dir || args.roster) && typeof args.roster !== "string") {
    throw new Error("Pass --roster <local-csv> to evaluate real photos or use a custom roster.");
  }

  registerSrcTsHooks();

  const [
    types,
    rosterMod,
    partialIdentity,
    jerseyRoi,
    vlmPrompt,
    identityPropagation,
    canonContainer,
    imageMetrics,
    poseScoring,
    sdScanner,
    jerseyOcr,
    burstReconstruction,
    captureTime,
  ] = await Promise.all([
    import("../src/types.ts"),
    import("../src/lib/roster.ts"),
    import("../src/lib/partialIdentity.ts"),
    import("../src/lib/jerseyRoi.ts"),
    import("../src/lib/vlmPrompt.ts"),
    import("../src/pipeline/identityPropagation.ts"),
    import("../src/lib/canonContainer.ts"),
    import("../src/lib/imageMetrics.ts"),
    import("../src/lib/poseScoring.ts"),
    import("../src/lib/sdScanner.ts"),
    import("../src/lib/jerseyOcr.ts"),
    import("../src/lib/burstReconstruction.ts"),
    import("../src/lib/captureTime.ts"),
  ]);

  const rosterPlayers = args.roster
    ? rosterMod.parseRosterCsv(readFileSync(path.resolve(args.roster), "utf8"))
    : [];
  if (args.roster && !rosterPlayers.length) throw new Error("The roster CSV contains no players.");

  const seed = Number(args.seed) || 20260415;
  const mods = {
    types,
    roster: rosterMod,
    partialIdentity,
    jerseyRoi,
    vlmPrompt,
    identityPropagation,
    canonContainer,
    imageMetrics,
    poseScoring,
    sdScanner,
    jerseyOcr,
    burstReconstruction,
    captureTime,
  };

  const report = {
    generatedAt: new Date().toISOString(),
    seed,
    synthetic: null,
    realPhotos: null,
  };

  if (args.synthetic) {
    report.synthetic = runSyntheticBenchmark(mods, rosterPlayers, seed);
    printSyntheticReport(report.synthetic);
  }

  if (args.dir) {
    const [transformers, inferenceStack, vitposeHelpers] = await Promise.all([
      import("@huggingface/transformers"),
      import("../src/lib/inferenceStack.ts"),
      import("../src/lib/vitposeRefinement.ts"),
    ]);
    mods.transformers = transformers;
    mods.inferenceStack = inferenceStack;
    mods.vitposeHelpers = vitposeHelpers;

    report.realPhotos = await runRealPhotoEval(mods, args, rosterPlayers, seed);
    printRealPhotoReport(report.realPhotos);
  }

  if (args.json) {
    writeFileSync(String(args.json), JSON.stringify(report, null, 2));
    console.log(`\nWrote aggregate JSON report to ${args.json}`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
