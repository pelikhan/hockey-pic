import type {
  BoundingBoxNormalized,
  JerseyScanRoi,
  JerseyScanRoiKind,
  Keypoint2D,
  OcclusionSide,
} from "../types";

const MIN_KP_SCORE = 0.25;

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function kp(keypoints: readonly Keypoint2D[] | null | undefined, index: number): Keypoint2D | null {
  if (!keypoints || index < 0 || index >= keypoints.length) return null;
  const pt = keypoints[index];
  if (!pt || !Number.isFinite(pt.x) || !Number.isFinite(pt.y) || pt.score < MIN_KP_SCORE) {
    return null;
  }
  return pt;
}

function makeClampedBox(
  cx: number,
  cy: number,
  halfW: number,
  halfH: number,
): BoundingBoxNormalized | null {
  const x1 = clamp01(cx - halfW);
  const y1 = clamp01(cy - halfH);
  const x2 = clamp01(cx + halfW);
  const y2 = clamp01(cy + halfH);
  if (x2 - x1 < 0.015 || y2 - y1 < 0.015) {
    return null;
  }
  return { x1, y1, x2, y2 };
}

function midpoint(a: Keypoint2D, b: Keypoint2D): { x: number; y: number; score: number } {
  return {
    x: (a.x + b.x) * 0.5,
    y: (a.y + b.y) * 0.5,
    score: Math.min(a.score, b.score),
  };
}

/**
 * Extracts upright-oriented hockey jersey scanning ROIs from COCO-17 keypoints:
 * - `back_number`: torso center (along 0.22..0.78 along shoulder->hip axis)
 * - `nameplate`: upper shoulder yoke strip (along -0.04..0.24)
 * - `left_sleeve` / `right_sleeve`: upper arm segments (shoulder->elbow)
 * - `helmet`: forehead/back helmet decal zone above shoulders
 *
 * `aspectRatio` is image width / height (defaults to 1.5 for 3:2 DSLR frames) so
 * rotation angles are measured accurately in pixel space rather than stretched normalized coords.
 */
export function extractJerseyScanRois(
  keypoints: readonly Keypoint2D[] | null | undefined,
  subjectBox?: BoundingBoxNormalized | null,
  aspectRatio = 1.5,
): JerseyScanRoi[] {
  const ar = Number.isFinite(aspectRatio) && aspectRatio > 0.2 ? aspectRatio : 1.5;
  const rois: JerseyScanRoi[] = [];

  const lShoulder = kp(keypoints, 5);
  const rShoulder = kp(keypoints, 6);
  const lElbow = kp(keypoints, 7);
  const rElbow = kp(keypoints, 8);
  const lHip = kp(keypoints, 11);
  const rHip = kp(keypoints, 12);

  const shoulderMid =
    lShoulder && rShoulder
      ? midpoint(lShoulder, rShoulder)
      : lShoulder
        ? { x: lShoulder.x, y: lShoulder.y, score: lShoulder.score * 0.7 }
        : rShoulder
          ? { x: rShoulder.x, y: rShoulder.y, score: rShoulder.score * 0.7 }
          : null;

  const hipMid =
    lHip && rHip
      ? midpoint(lHip, rHip)
      : lHip
        ? { x: lHip.x, y: lHip.y, score: lHip.score * 0.7 }
        : rHip
          ? { x: rHip.x, y: rHip.y, score: rHip.score * 0.7 }
          : null;

  // Compute torso coordinate frame (shoulder midpoint -> hip midpoint)
  if (shoulderMid && hipMid) {
    const dxNorm = hipMid.x - shoulderMid.x;
    const dyNorm = hipMid.y - shoulderMid.y;
    const dxPx = dxNorm * ar;
    const dyPx = dyNorm;
    const torsoLenPx = Math.hypot(dxPx, dyPx);

    if (torsoLenPx > 0.03) {
      // Clockwise rotation that aligns the torso vector (dxPx, dyPx) vertically downward (0, +1)
      const torsoAngle = Math.atan2(-dxPx, dyPx);
      const shoulderSpanNorm =
        lShoulder && rShoulder
          ? Math.hypot((rShoulder.x - lShoulder.x) * ar, rShoulder.y - lShoulder.y) / ar
          : Math.max(0.04, (torsoLenPx * 0.65) / ar);
      const torsoHeightNorm = Math.max(0.04, Math.hypot(dxNorm, dyNorm));
      const torsoConf = Math.min(shoulderMid.score, hipMid.score);

      // 1. Back / Chest number ROI (along 0.22 .. 0.78)
      const numCx = shoulderMid.x + dxNorm * 0.5;
      const numCy = shoulderMid.y + dyNorm * 0.5;
      const numBox = makeClampedBox(
        numCx,
        numCy,
        Math.max(shoulderSpanNorm * 0.58, (torsoLenPx * 0.38) / ar),
        Math.max(torsoHeightNorm * 0.34, torsoLenPx * 0.3),
      );
      if (numBox) {
        rois.push({
          kind: "back_number",
          box: numBox,
          angleRad: torsoAngle,
          confidence: torsoConf,
        });
      }

      // 2. Shoulder-yoke Nameplate ROI (along -0.02 .. 0.22)
      const nameCx = shoulderMid.x + dxNorm * 0.1;
      const nameCy = shoulderMid.y + dyNorm * 0.1;
      const nameBox = makeClampedBox(
        nameCx,
        nameCy,
        Math.max(shoulderSpanNorm * 0.65, (torsoLenPx * 0.44) / ar),
        Math.max(torsoHeightNorm * 0.15, torsoLenPx * 0.13),
      );
      if (nameBox) {
        rois.push({
          kind: "nameplate",
          box: nameBox,
          angleRad: torsoAngle,
          confidence: torsoConf * 0.95,
        });
      }
    }
  } else if (subjectBox) {
    // Fallback heuristic boxes when pose keypoints are incomplete
    const bw = subjectBox.x2 - subjectBox.x1;
    const bh = subjectBox.y2 - subjectBox.y1;
    if (bw > 0.04 && bh > 0.08) {
      const backBox = makeClampedBox(
        (subjectBox.x1 + subjectBox.x2) * 0.5,
        subjectBox.y1 + bh * 0.42,
        bw * 0.36,
        bh * 0.2,
      );
      if (backBox) {
        rois.push({ kind: "back_number", box: backBox, angleRad: 0, confidence: 0.4 });
      }
      const nameBox = makeClampedBox(
        (subjectBox.x1 + subjectBox.x2) * 0.5,
        subjectBox.y1 + bh * 0.24,
        bw * 0.4,
        bh * 0.09,
      );
      if (nameBox) {
        rois.push({ kind: "nameplate", box: nameBox, angleRad: 0, confidence: 0.35 });
      }
    }
  }

  // 3. Upper-sleeve ROIs (shoulder -> elbow)
  const sleeves: Array<{
    kind: JerseyScanRoiKind;
    shoulder: Keypoint2D | null;
    elbow: Keypoint2D | null;
  }> = [
    { kind: "left_sleeve", shoulder: lShoulder, elbow: lElbow },
    { kind: "right_sleeve", shoulder: rShoulder, elbow: rElbow },
  ];
  for (const s of sleeves) {
    if (!s.shoulder || !s.elbow) continue;
    const dxNorm = s.elbow.x - s.shoulder.x;
    const dyNorm = s.elbow.y - s.shoulder.y;
    const lenPx = Math.hypot(dxNorm * ar, dyNorm);
    if (lenPx < 0.025) continue;
    const angle = Math.atan2(-(dxNorm * ar), dyNorm);
    const cx = s.shoulder.x + dxNorm * 0.44;
    const cy = s.shoulder.y + dyNorm * 0.44;
    const halfSpan = Math.max(0.022, lenPx * 0.38);
    const sleeveBox = makeClampedBox(cx, cy, halfSpan / ar, halfSpan);
    if (sleeveBox) {
      rois.push({
        kind: s.kind,
        box: sleeveBox,
        angleRad: angle,
        confidence: Math.min(s.shoulder.score, s.elbow.score),
      });
    }
  }

  // 4. Helmet forehead / back decal ROI
  const headPoints = [0, 1, 2, 3, 4]
    .map((idx) => kp(keypoints, idx))
    .filter((pt): pt is Keypoint2D => pt !== null);
  if (headPoints.length > 0) {
    let sumX = 0;
    let sumY = 0;
    let maxScore = 0;
    for (const pt of headPoints) {
      sumX += pt.x;
      sumY += pt.y;
      if (pt.score > maxScore) maxScore = pt.score;
    }
    const hx = sumX / headPoints.length;
    const hy = sumY / headPoints.length;
    const headRadiusY = shoulderMid
      ? Math.max(0.028, Math.min(0.14, Math.hypot((hx - shoulderMid.x) * ar, hy - shoulderMid.y) * 0.65))
      : subjectBox
        ? Math.max(0.028, (subjectBox.y2 - subjectBox.y1) * 0.1)
        : 0.05;
    // Shift slightly upward toward helmet crown / front decal
    const helmetBox = makeClampedBox(
      hx,
      hy - headRadiusY * 0.35,
      (headRadiusY * 0.95) / ar,
      headRadiusY * 0.85,
    );
    if (helmetBox) {
      rois.push({
        kind: "helmet",
        box: helmetBox,
        angleRad: 0,
        confidence: maxScore * 0.9,
      });
    }
  }

  return rois;
}

/**
 * Extracts a bilinearly interpolated, upright-rectified RGBA crop for an ROI.
 * Straightens leaning skaters (30–45° edge lean) into fixed static-shape inputs
 * (e.g. 128x32 for jersey numbers or 192x48 for back nameplates).
 */
export function warpRectifiedCropRgba(
  rgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  roi: Pick<JerseyScanRoi, "box" | "angleRad">,
  outWidth: number,
  outHeight: number,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(outWidth * outHeight * 4);
  if (srcWidth <= 0 || srcHeight <= 0 || outWidth <= 0 || outHeight <= 0) {
    return out;
  }

  const cx = ((roi.box.x1 + roi.box.x2) * 0.5) * srcWidth;
  const cy = ((roi.box.y1 + roi.box.y2) * 0.5) * srcHeight;
  const boxW = Math.max(1, (roi.box.x2 - roi.box.x1) * srcWidth);
  const boxH = Math.max(1, (roi.box.y2 - roi.box.y1) * srcHeight);

  // Inverse rotation maps destination upright offsets back into source pixel coordinates
  const cos = Math.cos(-roi.angleRad);
  const sin = Math.sin(-roi.angleRad);

  const scaleX = boxW / outWidth;
  const scaleY = boxH / outHeight;
  const halfOutW = (outWidth - 1) * 0.5;
  const halfOutH = (outHeight - 1) * 0.5;

  for (let y = 0; y < outHeight; y += 1) {
    const dy = (y - halfOutH) * scaleY;
    for (let x = 0; x < outWidth; x += 1) {
      const dx = (x - halfOutW) * scaleX;
      const sx = cx + dx * cos - dy * sin;
      const sy = cy + dx * sin + dy * cos;

      const clampedX = Math.max(0, Math.min(srcWidth - 1, sx));
      const clampedY = Math.max(0, Math.min(srcHeight - 1, sy));
      const x0 = Math.floor(clampedX);
      const y0 = Math.floor(clampedY);
      const x1 = Math.min(srcWidth - 1, x0 + 1);
      const y1 = Math.min(srcHeight - 1, y0 + 1);
      const fx = clampedX - x0;
      const fy = clampedY - y0;

      const i00 = (y0 * srcWidth + x0) * 4;
      const i10 = (y0 * srcWidth + x1) * 4;
      const i01 = (y1 * srcWidth + x0) * 4;
      const i11 = (y1 * srcWidth + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const dst = (y * outWidth + x) * 4;
      out[dst] = Math.round(rgba[i00]! * w00 + rgba[i10]! * w10 + rgba[i01]! * w01 + rgba[i11]! * w11);
      out[dst + 1] = Math.round(rgba[i00 + 1]! * w00 + rgba[i10 + 1]! * w10 + rgba[i01 + 1]! * w01 + rgba[i11 + 1]! * w11);
      out[dst + 2] = Math.round(rgba[i00 + 2]! * w00 + rgba[i10 + 2]! * w10 + rgba[i01 + 2]! * w01 + rgba[i11 + 2]! * w11);
      out[dst + 3] = 255;
    }
  }

  return out;
}

export interface RectifiedRoiStripResult {
  rgba: Uint8ClampedArray;
  width: number;
  height: number;
  includedKinds: JerseyScanRoiKind[];
  maxAbsAngleRad: number;
}

const STRIP_MIN_TILT_RAD = 0.14; // ~8 degrees lean/tilt threshold
const STRIP_MIN_CONFIDENCE = 0.45;

/**
 * Builds a compact horizontal RGBA strip of upright-rectified jersey/nameplate/sleeve
 * closeups when COCO-17 keypoints indicate a leaning or turned skater.
 * Returns `null` when keypoints are absent or all ROIs are already upright (`< ~8°`),
 * avoiding redundant VLM visual tokens on upright portraits.
 */
export function buildRectifiedJerseyDetailStripRgba(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
  keypoints: readonly Keypoint2D[] | null | undefined,
  subjectBox?: BoundingBoxNormalized | null,
  targetWidth = 384,
): RectifiedRoiStripResult | null {
  if (
    !keypoints ||
    keypoints.length === 0 ||
    srcWidth < 16 ||
    srcHeight < 16 ||
    srcRgba.length < srcWidth * srcHeight * 4
  ) {
    return null;
  }

  const rois = extractJerseyScanRois(keypoints, subjectBox, srcWidth / srcHeight).filter(
    (r) => r.confidence >= STRIP_MIN_CONFIDENCE,
  );
  if (rois.length === 0) {
    return null;
  }

  const backRoi = rois.find((r) => r.kind === "back_number");
  const nameRoi = rois.find((r) => r.kind === "nameplate");
  const torsoRoi = backRoi ?? nameRoi;
  // Only append rectified tiles when the skater's torso itself is tilted/leaning (>= ~8°);
  // normal upright stances with bent elbows holding a stick do not need extra VLM tiles.
  if (!torsoRoi || Math.abs(torsoRoi.angleRad) < STRIP_MIN_TILT_RAD) {
    return null;
  }

  let maxAbsAngleRad = Math.abs(torsoRoi.angleRad);
  for (const r of rois) {
    const absA = Math.abs(r.angleRad);
    if (absA > maxAbsAngleRad) maxAbsAngleRad = absA;
  }

  // Select up to 3 complementary tiles: back/chest number, shoulder nameplate, and clearest sleeve
  const selected: JerseyScanRoi[] = [];
  const sleeveRoi = rois
    .filter((r) => r.kind === "left_sleeve" || r.kind === "right_sleeve")
    .sort((a, b) => b.confidence - a.confidence)[0];

  if (backRoi) selected.push(backRoi);
  if (nameRoi) selected.push(nameRoi);
  if (sleeveRoi) selected.push(sleeveRoi);
  if (selected.length === 0) {
    selected.push(rois[0]!);
  }

  const stripWidth = Math.max(160, Math.round(targetWidth));
  const stripHeight = 112;
  const gap = 6;
  const totalGaps = Math.max(0, selected.length - 1) * gap;
  const usableWidth = Math.max(selected.length * 32, stripWidth - totalGaps);

  const aspectWeight = (kind: JerseyScanRoiKind): number => {
    if (kind === "nameplate") return 1.65;
    if (kind === "back_number") return 1.15;
    return 0.9;
  };
  const weightSum = selected.reduce((acc, r) => acc + aspectWeight(r.kind), 0);

  const out = new Uint8ClampedArray(stripWidth * stripHeight * 4);
  for (let i = 0; i < out.length; i += 4) {
    out[i] = 18;
    out[i + 1] = 22;
    out[i + 2] = 28;
    out[i + 3] = 255;
  }

  let cursorX = 0;
  for (let idx = 0; idx < selected.length; idx += 1) {
    const roi = selected[idx]!;
    const remainingTiles = selected.length - idx;
    const tileW =
      idx === selected.length - 1
        ? Math.max(24, stripWidth - cursorX)
        : Math.max(
            24,
            Math.min(
              stripWidth - cursorX - (remainingTiles - 1) * (24 + gap),
              Math.round((usableWidth * aspectWeight(roi.kind)) / weightSum),
            ),
          );
    const tileRgba = warpRectifiedCropRgba(
      srcRgba,
      srcWidth,
      srcHeight,
      roi,
      tileW,
      stripHeight,
    );
    for (let y = 0; y < stripHeight; y += 1) {
      const srcOffset = y * tileW * 4;
      const dstOffset = (y * stripWidth + cursorX) * 4;
      out.set(tileRgba.subarray(srcOffset, srcOffset + tileW * 4), dstOffset);
    }
    cursorX += tileW + gap;
  }

  return {
    rgba: out,
    width: stripWidth,
    height: stripHeight,
    includedKinds: selected.map((r) => r.kind),
    maxAbsAngleRad,
  };
}

function logSumExp(a: number, b: number): number {
  if (!Number.isFinite(a)) return b;
  if (!Number.isFinite(b)) return a;
  const max = a > b ? a : b;
  return max + Math.log(Math.exp(a - max) + Math.exp(b - max));
}

function rowToLogProbs(row: ArrayLike<number>, isLogits: boolean): Float64Array {
  const n = row.length;
  const out = new Float64Array(n);
  if (isLogits) {
    let maxVal = -Infinity;
    for (let i = 0; i < n; i += 1) {
      if (row[i]! > maxVal) maxVal = row[i]!;
    }
    let sum = 0;
    for (let i = 0; i < n; i += 1) {
      sum += Math.exp(row[i]! - maxVal);
    }
    const logZ = maxVal + Math.log(Math.max(1e-12, sum));
    for (let i = 0; i < n; i += 1) {
      out[i] = row[i]! - logZ;
    }
  } else {
    for (let i = 0; i < n; i += 1) {
      out[i] = Math.log(Math.max(1e-12, row[i]!));
    }
  }
  return out;
}

export interface CtcRosterCandidateScore {
  text: string;
  logProb: number;
  probability: number;
}

export interface ScoreRosterCtcOptions {
  /** Index of the CTC blank symbol in `alphabet` / matrix columns (default 0). */
  blankIndex?: number;
  /** True when `probs` contains raw unnormalized logits rather than softmax probabilities. */
  isLogits?: boolean;
  /** Optional temperature scaling when normalizing candidate posteriors (default 1). */
  temperature?: number;
}

/**
 * Exact closed-vocabulary CTC forward scorer for SVTRv2 / PP-OCRv5 / PP-OCRv6 STR models.
 * Given a `[T × |Σ|]` probability or logit matrix and a closed candidate lexicon
 * (such as the target team's jersey numbers or uppercase back nameplates),
 * computes the exact CTC forward log-probability `log P(y | X)` for each candidate
 * and returns normalized closed-set posteriors sorted highest-first.
 */
export function scoreRosterCtcLogits(
  frames: readonly ArrayLike<number>[],
  alphabet: readonly string[],
  candidates: readonly string[],
  options: ScoreRosterCtcOptions = {},
): CtcRosterCandidateScore[] {
  const T = frames.length;
  if (T === 0 || candidates.length === 0 || alphabet.length === 0) {
    return [];
  }

  const blankIndex = options.blankIndex ?? 0;
  const isLogits = options.isLogits ?? false;
  const temperature = Math.max(0.05, options.temperature ?? 1);

  const charToIdx = new Map<string, number>();
  for (let i = 0; i < alphabet.length; i += 1) {
    if (i === blankIndex) continue;
    const ch = alphabet[i]!.toUpperCase();
    if (!charToIdx.has(ch)) {
      charToIdx.set(ch, i);
    }
  }

  const logFrames = frames.map((row) => rowToLogProbs(row, isLogits));
  const uniqueCandidates = [...new Set(candidates.map((c) => c.trim().toUpperCase()))];
  const scored: Array<{ text: string; logProb: number }> = [];

  for (const text of uniqueCandidates) {
    const tokens: number[] = [];
    let valid = true;
    for (let i = 0; i < text.length; i += 1) {
      const idx = charToIdx.get(text[i]!);
      if (idx === undefined) {
        valid = false;
        break;
      }
      tokens.push(idx);
    }
    if (!valid) continue;

    // Empty string -> all blanks
    if (tokens.length === 0) {
      let lp = 0;
      for (let t = 0; t < T; t += 1) {
        lp += logFrames[t]![blankIndex]!;
      }
      scored.push({ text, logProb: lp });
      continue;
    }

    // Expanded CTC state sequence: [blank, c0, blank, c1, ..., c_{L-1}, blank]
    const S = tokens.length * 2 + 1;
    const stateSym = new Int32Array(S);
    for (let s = 0; s < S; s += 1) {
      stateSym[s] = s % 2 === 0 ? blankIndex : tokens[(s - 1) >> 1]!;
    }

    let prev = new Float64Array(S).fill(-Infinity);
    let curr = new Float64Array(S).fill(-Infinity);
    prev[0] = logFrames[0]![blankIndex]!;
    if (S > 1) {
      prev[1] = logFrames[0]![stateSym[1]!]!;
    }

    for (let t = 1; t < T; t += 1) {
      curr.fill(-Infinity);
      const lf = logFrames[t]!;
      for (let s = 0; s < S; s += 1) {
        const sym = stateSym[s]!;
        let acc = prev[s]!;
        if (s > 0) {
          acc = logSumExp(acc, prev[s - 1]!);
        }
        // Skip over blank between two distinct non-blank labels
        if (s > 1 && sym !== blankIndex && sym !== stateSym[s - 2]!) {
          acc = logSumExp(acc, prev[s - 2]!);
        }
        curr[s] = acc + lf[sym]!;
      }
      const tmp = prev;
      prev = curr;
      curr = tmp;
    }

    const finalLogProb = logSumExp(prev[S - 1]!, S > 1 ? prev[S - 2]! : -Infinity);
    scored.push({ text, logProb: finalLogProb });
  }

  if (scored.length === 0) return [];

  let maxScaled = -Infinity;
  for (const item of scored) {
    const val = item.logProb / temperature;
    if (val > maxScaled) maxScaled = val;
  }
  let sumExp = 0;
  for (const item of scored) {
    sumExp += Math.exp(item.logProb / temperature - maxScaled);
  }
  const denom = Math.max(1e-12, sumExp);

  return scored
    .map((item) => ({
      text: item.text,
      logProb: item.logProb,
      probability: Math.exp(item.logProb / temperature - maxScaled) / denom,
    }))
    .sort((a, b) => b.logProb - a.logProb);
}

export interface DigitSlotRosterScore {
  jerseyNumber: string;
  logProb: number;
  probability: number;
}

export interface DigitSlotDecodeResult {
  candidates: DigitSlotRosterScore[];
  /** Non-null when one digit slot is crisp and the other slot is uncertain/occluded. */
  partialCue: {
    partialDigits: string;
    occludedSide: OcclusionSide;
    digitCountHint: 1 | 2 | null;
    confidence: number;
  } | null;
}

/**
 * Scores 2-slot digit probability distributions `[slot0, slot1]` where each slot has
 * 11 entries `[p('0')..p('9'), p(BLANK)]` (compatible with PARSeq 2-step & digit-compositional ViT).
 * Evaluates closed-roster probabilities AND detects single-slot occlusion to emit partial patterns (`"8_"`, `"_7"`).
 */
export function scoreRosterDigitSlots(
  slotProbs: readonly [ArrayLike<number>, ArrayLike<number>],
  rosterNumbers: readonly string[],
  options: { isLogits?: boolean; crispSlotThreshold?: number; occludedSlotMaxPeak?: number } = {},
): DigitSlotDecodeResult {
  const isLogits = options.isLogits ?? false;
  const crispThreshold = options.crispSlotThreshold ?? 0.72;
  const occludedMaxPeak = options.occludedSlotMaxPeak ?? 0.55;

  const lp0 = rowToLogProbs(slotProbs[0], isLogits);
  const lp1 = rowToLogProbs(slotProbs[1], isLogits);
  const p0 = Array.from(lp0, (v) => Math.exp(v));
  const p1 = Array.from(lp1, (v) => Math.exp(v));
  const BLANK = 10;

  const uniqueNums = [...new Set(rosterNumbers.map((n) => n.trim()).filter((n) => /^\d{1,2}$/.test(n)))];
  const scored: Array<{ jerseyNumber: string; logProb: number }> = [];

  for (const num of uniqueNums) {
    if (num.length === 2) {
      const d0 = Number(num[0]);
      const d1 = Number(num[1]);
      scored.push({
        jerseyNumber: num,
        logProb: lp0[d0]! + lp1[d1]!,
      });
    } else if (num.length === 1) {
      const d = Number(num[0]);
      // 1-digit jersey can align as [d, BLANK] or [BLANK, d]
      const lp = logSumExp(lp0[d]! + lp1[BLANK]!, lp0[BLANK]! + lp1[d]!);
      scored.push({ jerseyNumber: num, logProb: lp });
    }
  }

  let maxLp = -Infinity;
  for (const s of scored) {
    if (s.logProb > maxLp) maxLp = s.logProb;
  }
  let sumExp = 0;
  for (const s of scored) {
    sumExp += Math.exp(s.logProb - maxLp);
  }
  const denom = Math.max(1e-12, sumExp);
  const candidates = scored
    .map((s) => ({
      jerseyNumber: s.jerseyNumber,
      logProb: s.logProb,
      probability: Math.exp(s.logProb - maxLp) / denom,
    }))
    .sort((a, b) => b.logProb - a.logProb);

  // Detect crisp single-slot + occluded neighbor slot
  const topDigit = (probs: number[]) => {
    let bestD = -1;
    let bestP = 0;
    for (let d = 0; d < 10; d += 1) {
      if (probs[d]! > bestP) {
        bestP = probs[d]!;
        bestD = d;
      }
    }
    return { digit: bestD, prob: bestP, blankProb: probs[BLANK] ?? 0 };
  };

  const t0 = topDigit(p0);
  const t1 = topDigit(p1);
  let partialCue: DigitSlotDecodeResult["partialCue"] = null;

  if (t0.prob >= crispThreshold && t1.prob < occludedMaxPeak && t1.blankProb < occludedMaxPeak) {
    partialCue = {
      partialDigits: `${t0.digit}_`,
      occludedSide: "right",
      digitCountHint: t1.blankProb < 0.25 ? 2 : null,
      confidence: t0.prob,
    };
  } else if (t1.prob >= crispThreshold && t0.prob < occludedMaxPeak && t0.blankProb < occludedMaxPeak) {
    partialCue = {
      partialDigits: `_${t1.digit}`,
      occludedSide: "left",
      digitCountHint: t0.blankProb < 0.25 ? 2 : null,
      confidence: t1.prob,
    };
  }

  return { candidates, partialCue };
}
