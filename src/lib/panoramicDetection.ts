/**
 * Panoramic Action detection, anchor pairing, phase classification, and scoring
 * implementing `specs/panoramic-action.md` (prioritizing `shot_on_goal`).
 *
 * Pure, deterministic, zero DOM/Canvas dependencies so it runs identically in
 * InferenceWorker, ComputeWorker, MetricsWorker, and Node offline evaluation scripts.
 *
 * NOTE: Numeric thresholds and scoring weights below are initial experimental
 * hypotheses per `specs/panoramic-action.md` pending local laptop calibration.
 */

import type {
  ActionCorridor,
  BoundingBoxNormalized,
  CandidatePlayerPose,
  JerseyColor,
  JointSharpnessMethod,
  Keypoint2D,
  Layer2PoseAnalysis,
  Layer3SemanticAnalysis,
  MatchedPlayer,
  PanoramicActionAnalysis,
  PanoramicActionType,
  PanoramicAnchor,
  PanoramicNarrativePerspective,
  PanoramicOperatorOverride,
  PanoramicScoreBreakdown,
  PanoramicSiglipSignals,
  PhotoRecord,
  PoseDetection,
  ShotOnGoalPhase,
} from "../types";

export const PANORAMIC_ANALYSIS_VERSION = 1;

/** Stage-A recall-oriented threshold for generating panoramic candidates. */
export const PANO_STAGE_A_MIN_GEOM_SCORE = 0.38;
/** Minimum Stage-A geometric score to prioritize [shooter, goalie] in ViTPose refinement. */
export const PANO_VITPOSE_PRIORITY_MIN_GEOM = 0.50;
/** Confidence threshold above which panoramic ranking & cropping activate automatically. */
export const PANO_ACTIVE_CONFIDENCE_THRESHOLD = 0.55;
/** Confidence threshold below which panoramic scoring stays completely inactive (zero regression). */
export const PANO_INACTIVE_CONFIDENCE_THRESHOLD = 0.40;
/** Minimum normalized horizontal separation between Shooter and Goalie anchors. */
export const PANO_MIN_HORIZONTAL_SPAN = 0.22;
/** Maximum allowed aspect-corrected slope |dy / dx_corr| for diagonal plays (~29 deg). */
export const PANO_MAX_DIAGONAL_SLOPE = 0.55;
/** Allowed relative box-height ratio range h_shooter / h_goalie under wide-angle perspective. */
export const PANO_MIN_SCALE_RATIO = 0.35;
export const PANO_MAX_SCALE_RATIO = 2.60;

/** Reference aspect ratio presets (`specs/panoramic-action.md` §6.1). */
export const PANORAMIC_ASPECT_PRESETS = [
  { label: "16:9", ratio: 16 / 9 },
  { label: "21:9", ratio: 21 / 9 },
  { label: "3:1", ratio: 3.0 },
  { label: "32:9", ratio: 32 / 9 },
  { label: "4:1", ratio: 4.0 },
  { label: "40:9", ratio: 40 / 9 },
  { label: "5:1", ratio: 5.0 },
  { label: "48:9", ratio: 48 / 9 },
] as const;

export const PANORAMIC_MIN_ASPECT = 16 / 9;
export const PANORAMIC_PREFERRED_MIN_ASPECT = 32 / 9; // 3.5556
export const PANORAMIC_PREFERRED_MAX_ASPECT = 48 / 9; // 5.3333

/** Experimental hypothesis weights (`specs/panoramic-action.md` §7.1). */
export const DEFAULT_PANORAMIC_WEIGHTS = {
  shooterQuality: 0.20,
  goalieQuality: 0.15,
  shootingPosture: 0.15,
  goalieReaction: 0.10,
  corridorSpatial: 0.15,
  decisiveMoment: 0.10,
  compositionQuality: 0.10,
  puckEvidence: 0.05,
} as const;

// COCO-17 keypoint indices
const KP_NOSE = 0;
const KP_LEFT_EYE = 1;
const KP_RIGHT_EYE = 2;
const KP_LEFT_EAR = 3;
const KP_RIGHT_EAR = 4;
const KP_LEFT_SHOULDER = 5;
const KP_RIGHT_SHOULDER = 6;
const KP_LEFT_WRIST = 9;
const KP_RIGHT_WRIST = 10;
const KP_LEFT_HIP = 11;
const KP_RIGHT_HIP = 12;
const KP_LEFT_KNEE = 13;
const KP_RIGHT_KNEE = 14;
const KP_LEFT_ANKLE = 15;
const KP_RIGHT_ANKLE = 16;

function clamp(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

function round1(v: number): number {
  return Math.round(clamp(v, 0, 100) * 10) / 10;
}

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function boxWidth(b: BoundingBoxNormalized): number {
  return Math.max(0, b.x2 - b.x1);
}

function boxHeight(b: BoundingBoxNormalized): number {
  return Math.max(0, b.y2 - b.y1);
}

function boxCenter(b: BoundingBoxNormalized): { x: number; y: number } {
  return { x: (b.x1 + b.x2) * 0.5, y: (b.y1 + b.y2) * 0.5 };
}

function unionBox(a: BoundingBoxNormalized, b: BoundingBoxNormalized): BoundingBoxNormalized {
  return {
    x1: Math.min(a.x1, b.x1),
    y1: Math.min(a.y1, b.y1),
    x2: Math.max(a.x2, b.x2),
    y2: Math.max(a.y2, b.y2),
  };
}

function kpVis(kps: Keypoint2D[] | undefined, idx: number, minScore = 0.25): Keypoint2D | null {
  if (!kps || idx < 0 || idx >= kps.length) return null;
  const kp = kps[idx];
  return kp && Number.isFinite(kp.x) && Number.isFinite(kp.y) && kp.score >= minScore ? kp : null;
}

function midPoint(a: Keypoint2D | null, b: Keypoint2D | null): { x: number; y: number } | null {
  if (a && b) return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
  if (a) return { x: a.x, y: a.y };
  if (b) return { x: b.x, y: b.y };
  return null;
}

/**
 * Estimates a player's horizontal facing / action direction (`-1` left .. `+1` right)
 * in aspect-ratio-corrected coordinates using gaze (nose vs ears), torso lean
 * (shoulders vs hips), and extended stick-side wrist reach.
 */
export function computeFacingDirectionX(
  kps: Keypoint2D[] | undefined,
  box: BoundingBoxNormalized,
  aspect = 1.5,
): number {
  if (!kps || kps.length < 13) return 0;
  const bw = Math.max(0.02, boxWidth(box)) * aspect;
  let sum = 0;
  let weight = 0;

  const nose = kpVis(kps, KP_NOSE, 0.2);
  const lEar = kpVis(kps, KP_LEFT_EAR, 0.2);
  const rEar = kpVis(kps, KP_RIGHT_EAR, 0.2);
  const earMid = midPoint(lEar, rEar);
  if (nose && earMid) {
    const dx = ((nose.x - earMid.x) * aspect) / Math.max(0.02, bw * 0.28);
    sum += clamp(dx, -1, 1) * 0.40;
    weight += 0.40;
  } else if (nose) {
    const lEye = kpVis(kps, KP_LEFT_EYE, 0.2);
    const rEye = kpVis(kps, KP_RIGHT_EYE, 0.2);
    const eyeMid = midPoint(lEye, rEye);
    if (eyeMid) {
      const dx = ((nose.x - eyeMid.x) * aspect) / Math.max(0.015, bw * 0.18);
      sum += clamp(dx, -1, 1) * 0.28;
      weight += 0.28;
    }
  }

  const shMid = midPoint(kpVis(kps, KP_LEFT_SHOULDER), kpVis(kps, KP_RIGHT_SHOULDER));
  const hipMid = midPoint(kpVis(kps, KP_LEFT_HIP), kpVis(kps, KP_RIGHT_HIP));
  if (shMid && hipMid) {
    const dx = ((shMid.x - hipMid.x) * aspect) / Math.max(0.025, bw * 0.28);
    sum += clamp(dx, -1, 1) * 0.30;
    weight += 0.30;
  }

  const lWrist = kpVis(kps, KP_LEFT_WRIST, 0.2);
  const rWrist = kpVis(kps, KP_RIGHT_WRIST, 0.2);
  const torsoRef = shMid ?? hipMid ?? boxCenter(box);
  if (lWrist || rWrist) {
    let leadDx: number;
    if (lWrist && rWrist) {
      const dL = (lWrist.x - torsoRef.x) * aspect;
      const dR = (rWrist.x - torsoRef.x) * aspect;
      // Combine mean wrist bias and dominant extended reach
      const dominant = Math.abs(dL) >= Math.abs(dR) ? dL : dR;
      leadDx = 0.65 * dominant + 0.35 * ((dL + dR) * 0.5);
    } else {
      const w = (lWrist ?? rWrist)!;
      leadDx = (w.x - torsoRef.x) * aspect;
    }
    const normReach = leadDx / Math.max(0.03, bw * 0.45);
    sum += clamp(normReach, -1, 1) * 0.35;
    weight += 0.35;
  }

  if (weight <= 1e-4) return 0;
  return round3(clamp(sum / weight, -1, 1));
}

/**
 * Estimates individual player shooter likelihood (`0..1`) from pose cues and kinematics.
 */
function estimateShooterLikelihood(player: CandidatePlayerPose, aspect: number): number {
  const bw = Math.max(0.01, boxWidth(player.box));
  const bh = Math.max(0.01, boxHeight(player.box));
  const boxAspect = (bw * aspect) / bh;

  const shooting = clamp01((player.shootingReachScore ?? 30) / 100);
  const goalieCue = clamp01((player.goalieSaveScore ?? 0) / 100);

  let armExtend = 0.35;
  let kneeBend = 0.35;
  let uprightPenalty = 0;

  if (player.keypoints && player.keypoints.length >= 15) {
    const shMid = midPoint(kpVis(player.keypoints, KP_LEFT_SHOULDER), kpVis(player.keypoints, KP_RIGHT_SHOULDER));
    const hipMid = midPoint(kpVis(player.keypoints, KP_LEFT_HIP), kpVis(player.keypoints, KP_RIGHT_HIP));
    const lW = kpVis(player.keypoints, KP_LEFT_WRIST, 0.2);
    const rW = kpVis(player.keypoints, KP_RIGHT_WRIST, 0.2);
    const torsoH = shMid && hipMid ? Math.max(0.03, Math.hypot((shMid.x - hipMid.x) * aspect, shMid.y - hipMid.y)) : bh * 0.35;

    if (shMid && (lW || rW)) {
      const distL = lW ? Math.hypot((lW.x - shMid.x) * aspect, lW.y - shMid.y) / torsoH : 0;
      const distR = rW ? Math.hypot((rW.x - shMid.x) * aspect, rW.y - shMid.y) / torsoH : 0;
      armExtend = clamp01((Math.max(distL, distR) - 0.55) / 1.15);
    }

    const kneeMid = midPoint(kpVis(player.keypoints, KP_LEFT_KNEE, 0.2), kpVis(player.keypoints, KP_RIGHT_KNEE, 0.2));
    const ankleMid = midPoint(kpVis(player.keypoints, KP_LEFT_ANKLE, 0.2), kpVis(player.keypoints, KP_RIGHT_ANKLE, 0.2));
    if (hipMid && kneeMid && ankleMid) {
      const legFlex = Math.abs(kneeMid.x - ankleMid.x) * aspect / Math.max(0.02, bh * 0.25);
      kneeBend = clamp01(legFlex * 0.85);
    } else if (!kneeMid && !ankleMid && player.box.y1 < 0.28) {
      // Upper-boards bench/spectator figure with no lower body
      uprightPenalty = 0.25;
    }
  }

  // Strongly butterfly/wide low stance is more likely goalie than shooter
  const butterflyPenalty = boxAspect > 1.12 && goalieCue > 0.55 ? 0.28 : 0;

  return clamp01(
    0.46 * shooting +
      0.24 * armExtend +
      0.16 * kneeBend +
      0.14 * clamp01(player.score) -
      butterflyPenalty -
      uprightPenalty,
  );
}

/**
 * Estimates individual player goalie likelihood (`0..1`) from butterfly posture,
 * wide equipment silhouette, low center of mass, and crease-flank positioning.
 */
function estimateGoalieLikelihood(player: CandidatePlayerPose, aspect: number): number {
  const bw = Math.max(0.01, boxWidth(player.box));
  const bh = Math.max(0.01, boxHeight(player.box));
  const boxAspect = (bw * aspect) / bh;
  const cx = (player.box.x1 + player.box.x2) * 0.5;

  const goaliePose = clamp01((player.goalieSaveScore ?? 0) / 100);
  // Goalies wearing chest protector + pads have wider aspect ratio than upright skaters (~0.45..0.65)
  const wideSilhouette = clamp01((boxAspect - 0.58) / 0.65);

  let lowStance = 0.25;
  let widePads = 0.20;
  let gloveReach = 0.20;

  if (player.keypoints && player.keypoints.length >= 17) {
    const hipMid = midPoint(kpVis(player.keypoints, KP_LEFT_HIP, 0.2), kpVis(player.keypoints, KP_RIGHT_HIP, 0.2));
    const lKnee = kpVis(player.keypoints, KP_LEFT_KNEE, 0.2);
    const rKnee = kpVis(player.keypoints, KP_RIGHT_KNEE, 0.2);
    const kneeMid = midPoint(lKnee, rKnee);
    const lAnkle = kpVis(player.keypoints, KP_LEFT_ANKLE, 0.2);
    const rAnkle = kpVis(player.keypoints, KP_RIGHT_ANKLE, 0.2);
    const shMid = midPoint(kpVis(player.keypoints, KP_LEFT_SHOULDER, 0.2), kpVis(player.keypoints, KP_RIGHT_SHOULDER, 0.2));
    const lW = kpVis(player.keypoints, KP_LEFT_WRIST, 0.2);
    const rW = kpVis(player.keypoints, KP_RIGHT_WRIST, 0.2);

    if (hipMid && kneeMid) {
      // Butterfly / squat brings hips down near knees
      const hipKneeDy = (kneeMid.y - hipMid.y) / Math.max(0.03, bh);
      lowStance = clamp01((0.26 - hipKneeDy) / 0.20);
    }
    if (lKnee && rKnee) {
      const kneeSpread = Math.abs(lKnee.x - rKnee.x) * aspect / Math.max(0.03, bh);
      widePads = clamp01((kneeSpread - 0.22) / 0.45);
    }
    if (lAnkle && rAnkle) {
      const ankleSpread = Math.abs(lAnkle.x - rAnkle.x) * aspect / Math.max(0.03, bh);
      widePads = Math.max(widePads, clamp01((ankleSpread - 0.30) / 0.55));
    }
    if (shMid && (lW || rW)) {
      const shW = Math.max(0.03, bw * aspect * 0.45);
      const maxReachX = Math.max(
        lW ? Math.abs(lW.x - shMid.x) * aspect : 0,
        rW ? Math.abs(rW.x - shMid.x) * aspect : 0,
      );
      gloveReach = clamp01((maxReachX / shW - 0.75) / 0.90);
    }
  }

  // Goal creases commonly lie toward either horizontal flank, though breakaways can be offset
  const flankBonus = cx <= 0.34 || cx >= 0.66 ? 0.12 : cx <= 0.42 || cx >= 0.58 ? 0.05 : 0;

  return clamp01(
    0.40 * goaliePose +
      0.20 * wideSilhouette +
      0.16 * lowStance +
      0.12 * widePads +
      0.08 * gloveReach +
      flankBonus,
  );
}

/**
 * Optional pure-TS Stage-C heuristic: looks for high-saturation red goalpost/crossbar pixels
 * in the immediate crease envelope around Anchor B (`goalie.box`).
 * Zero extra ML models; returns `null` if rgba is unavailable or no credible red goal structure is found.
 */
export function detectRedGoalStructureNearAnchor(
  rgba: Uint8ClampedArray | undefined,
  width: number,
  height: number,
  goalieBox: BoundingBoxNormalized,
  playDirection: 1 | -1,
): PanoramicAnchor | null {
  if (!rgba || width < 32 || height < 32 || rgba.length < width * height * 4) return null;

  const gw = boxWidth(goalieBox);
  const gh = boxHeight(goalieBox);
  // Goal frame usually sits behind or surrounding the goalie along playDirection
  const searchX1 = clamp01(goalieBox.x1 - (playDirection === -1 ? gw * 1.35 : gw * 0.55));
  const searchX2 = clamp01(goalieBox.x2 + (playDirection === 1 ? gw * 1.35 : gw * 0.55));
  const searchY1 = clamp01(goalieBox.y1 - gh * 0.45);
  const searchY2 = clamp01(goalieBox.y2 + gh * 0.12);

  const px1 = Math.max(0, Math.floor(searchX1 * width));
  const py1 = Math.max(0, Math.floor(searchY1 * height));
  const px2 = Math.min(width - 1, Math.ceil(searchX2 * width));
  const py2 = Math.min(height - 1, Math.ceil(searchY2 * height));
  if (px2 - px1 < 8 || py2 - py1 < 8) return null;

  let redCount = 0;
  let minRx = px2;
  let maxRx = px1;
  let minRy = py2;
  let maxRy = py1;
  const step = Math.max(1, Math.floor(Math.min(width, height) / 384));

  for (let y = py1; y <= py2; y += step) {
    const rowOff = y * width * 4;
    for (let x = px1; x <= px2; x += step) {
      const off = rowOff + x * 4;
      const r = rgba[off] ?? 0;
      const g = rgba[off + 1] ?? 0;
      const b = rgba[off + 2] ?? 0;
      // Hockey goalpipe red: strong R channel dominance over G and B
      if (r >= 135 && r - g >= 58 && r - b >= 58 && g <= 115 && b <= 115) {
        redCount++;
        if (x < minRx) minRx = x;
        if (x > maxRx) maxRx = x;
        if (y < minRy) minRy = y;
        if (y > maxRy) maxRy = y;
      }
    }
  }

  const sampledTotal = Math.max(1, Math.ceil((px2 - px1) / step) * Math.ceil((py2 - py1) / step));
  const redDensity = redCount / sampledTotal;
  // Require enough red pipe pixels, but reject solid red jerseys/boards (> 28% fill)
  if (redCount < 14 || redDensity < 0.008 || redDensity > 0.28) return null;

  const spanW = (maxRx - minRx) / width;
  const spanH = (maxRy - minRy) / height;
  if (spanW < gw * 0.35 || spanH < gh * 0.35) return null;

  const box: BoundingBoxNormalized = {
    x1: clamp01(minRx / width - 0.01),
    y1: clamp01(minRy / height - 0.01),
    x2: clamp01(maxRx / width + 0.01),
    y2: clamp01(Math.max(maxRy / height, goalieBox.y2) + 0.01),
  };

  return {
    role: "goal_structure",
    box,
    confidence: round3(clamp(0.45 + Math.min(0.40, redDensity * 5), 0.45, 0.85)),
    source: "color_geometry",
  };
}

/**
 * Builds an ActionCorridor connecting Shooter (Anchor A) and Goalie/Goal (Anchor B),
 * identifying intervening corridor defenders and corridor geometry quality.
 */
export function buildActionCorridor(
  shooterBox: BoundingBoxNormalized,
  goalieBox: BoundingBoxNormalized,
  goalStructureBox: BoundingBoxNormalized | null,
  candidates: CandidatePlayerPose[],
  shooterIdx: number | null,
  goalieIdx: number | null,
  aspect: number,
  foregroundObstructionRatio?: number,
): ActionCorridor {
  const sC = boxCenter(shooterBox);
  const gRef = goalStructureBox ? unionBox(goalieBox, goalStructureBox) : goalieBox;
  const gC = boxCenter(gRef);

  const playDirection: 1 | -1 = gC.x >= sC.x ? 1 : -1;
  const start = {
    x: playDirection === 1 ? shooterBox.x2 : shooterBox.x1,
    y: shooterBox.y1 + boxHeight(shooterBox) * 0.52,
  };
  const end = {
    x: playDirection === 1 ? gRef.x1 : gRef.x2,
    y: gRef.y1 + boxHeight(gRef) * 0.50,
  };

  const horizontalSpan = Math.abs(gC.x - sC.x);
  const dxCorr = Math.max(0.01, horizontalSpan * aspect);
  const dyCorr = Math.abs(gC.y - sC.y);
  const slopeRatio = dyCorr / dxCorr;

  const anchorH = Math.max(boxHeight(shooterBox), boxHeight(gRef));
  const minX = Math.min(shooterBox.x1, gRef.x1);
  const maxX = Math.max(shooterBox.x2, gRef.x2);
  const minY = clamp01(Math.min(shooterBox.y1, gRef.y1) - anchorH * 0.06);
  const maxY = clamp01(Math.max(shooterBox.y2, gRef.y2) + anchorH * 0.06);

  const bounds: BoundingBoxNormalized = { x1: minX, y1: minY, x2: maxX, y2: maxY };

  // Find defenders/screens inside or directly bordering the corridor band
  const defenderIndices: number[] = [];
  let defenderWidthSum = 0;
  const corrLeft = Math.min(sC.x, gC.x);
  const corrRight = Math.max(sC.x, gC.x);
  const bandTop = Math.min(shooterBox.y1, gRef.y1) - anchorH * 0.20;
  const bandBottom = Math.max(shooterBox.y2, gRef.y2) + anchorH * 0.20;

  for (const cand of candidates) {
    if (cand.isReferee) continue;
    if (cand.detectionIndex === shooterIdx || cand.detectionIndex === goalieIdx) continue;
    const c = boxCenter(cand.box);
    const h = boxHeight(cand.box);
    // Exclude tiny background crowd or upper-rink bench rows outside the play band
    if (h < anchorH * 0.40 || h > anchorH * 1.90) continue;
    if (c.x >= corrLeft - 0.03 && c.x <= corrRight + 0.03 && c.y >= bandTop && c.y <= bandBottom) {
      defenderIndices.push(cand.detectionIndex);
      defenderWidthSum += boxWidth(cand.box);
    }
  }

  const gapWidth = Math.max(0.05, corrRight - corrLeft);
  const openIceRatio = clamp01(1 - defenderWidthSum / gapWidth);

  // Corridor quality rewards clean separation, gentle diagonal slope, readable corridor (not over-cluttered), low stanchion obstruction
  const spanScore =
    horizontalSpan >= 0.32 && horizontalSpan <= 0.78
      ? 1.0
      : horizontalSpan < 0.32
        ? clamp01((horizontalSpan - 0.16) / 0.16)
        : clamp01(1 - (horizontalSpan - 0.78) / 0.25);
  const slopeScore = clamp01(1 - Math.max(0, slopeRatio - 0.15) / 0.50);
  // 0–2 defenders in corridor adds authentic hockey tension; 4+ starts obscuring the shot line
  const screenScore =
    defenderIndices.length <= 2
      ? 0.92
      : defenderIndices.length === 3
        ? 0.72
        : 0.48;
  const obstructionPenalty = clamp01((foregroundObstructionRatio ?? 0) * 1.8) * 0.35;
  const corridorQualityScore = round1(
    clamp01(0.42 * spanScore + 0.26 * slopeScore + 0.20 * screenScore + 0.12 * openIceRatio - obstructionPenalty) *
      100,
  );

  return {
    bounds,
    start: { x: round3(start.x), y: round3(start.y) },
    end: { x: round3(end.x), y: round3(end.y) },
    playDirection,
    horizontalSpan: round3(horizontalSpan),
    slopeRatio: round3(slopeRatio),
    defenderIndices,
    openIceRatio: round3(openIceRatio),
    corridorQualityScore,
  };
}

interface PairCandidateResult {
  shooter: CandidatePlayerPose;
  goalie: CandidatePlayerPose;
  geomScore: number;
  shooterRoleScore: number;
  goalieRoleScore: number;
  playDirection: 1 | -1;
}

/**
 * Stage-A geometric candidate finder operating on RTMO-l `CandidatePlayerPose[]`.
 * Zero extra GPU inference; evaluates both left-to-right and right-to-left pairs symmetrically.
 */
export function findBestPanoramicPair(
  candidates: CandidatePlayerPose[],
  imageWidth: number,
  imageHeight: number,
): PairCandidateResult | null {
  const skaters = candidates.filter((c) => !c.isReferee && c.score >= 0.25);
  if (skaters.length < 2) return null;

  const aspect = imageWidth > 0 && imageHeight > 0 ? imageWidth / imageHeight : 1.5;
  let best: PairCandidateResult | null = null;

  for (let a = 0; a < skaters.length; a++) {
    const shooter = skaters[a]!;
    const sC = boxCenter(shooter.box);
    const sH = boxHeight(shooter.box);
    if (sH < 0.06) continue;
    const pShooter = estimateShooterLikelihood(shooter, aspect);
    const dirShooter = shooter.facingDirX ?? computeFacingDirectionX(shooter.keypoints, shooter.box, aspect);

    for (let b = 0; b < skaters.length; b++) {
      if (a === b) continue;
      const goalie = skaters[b]!;
      const gC = boxCenter(goalie.box);
      const gH = boxHeight(goalie.box);
      if (gH < 0.06) continue;

      const deltaX = Math.abs(gC.x - sC.x);
      if (deltaX < PANO_MIN_HORIZONTAL_SPAN) continue;

      const scaleRatio = sH / gH;
      if (scaleRatio < PANO_MIN_SCALE_RATIO || scaleRatio > PANO_MAX_SCALE_RATIO) continue;

      const slope = Math.abs(gC.y - sC.y) / (deltaX * aspect);
      if (slope > PANO_MAX_DIAGONAL_SLOPE) continue;

      const playDirection: 1 | -1 = gC.x >= sC.x ? 1 : -1;
      const alignShooter = playDirection * dirShooter;
      // Hard anti-false-positive gate: reject pairs where shooter clearly faces/skates away
      if (alignShooter < -0.35) continue;

      const dirGoalie = goalie.facingDirX ?? computeFacingDirectionX(goalie.keypoints, goalie.box, aspect);
      const alignGoalie = -playDirection * dirGoalie;

      const pGoalie = estimateGoalieLikelihood(goalie, aspect);
      // Require non-trivial role differentiation (avoid pairing two idle upright skaters)
      if (pGoalie < 0.24 || pShooter < 0.22) continue;

      const spanFit =
        deltaX >= 0.32 && deltaX <= 0.78
          ? 1.0
          : deltaX < 0.32
            ? 0.55 + 0.45 * ((deltaX - PANO_MIN_HORIZONTAL_SPAN) / (0.32 - PANO_MIN_HORIZONTAL_SPAN))
            : Math.max(0.55, 1.0 - (deltaX - 0.78) * 1.4);

      const slopeFit = clamp01(1 - Math.max(0, slope - 0.20) / (PANO_MAX_DIAGONAL_SLOPE - 0.20 + 0.15));
      const shooterAlignFit = clamp01((alignShooter + 0.35) / 1.25);
      const goalieAlignFit = clamp01((alignGoalie + 0.45) / 1.35);

      // Compact horizontal action band reward
      const bandTop = Math.min(shooter.box.y1, goalie.box.y1);
      const bandBottom = Math.max(shooter.box.y2, goalie.box.y2);
      const bandH = bandBottom - bandTop;
      const bandFit = bandH >= 0.14 && bandH <= 0.58 ? 1.0 : bandH > 0.58 ? Math.max(0.35, 1 - (bandH - 0.58) * 1.6) : 0.75;

      // Contrasting jersey color is a positive bonus, never a hard requirement
      const jerseyContrastBonus =
        shooter.jerseyColor && goalie.jerseyColor && shooter.jerseyColor !== goalie.jerseyColor ? 0.06 : 0;

      const geomScore = clamp01(
        0.26 * pShooter +
          0.26 * pGoalie +
          0.16 * spanFit +
          0.12 * shooterAlignFit +
          0.06 * goalieAlignFit +
          0.08 * slopeFit +
          0.06 * bandFit +
          jerseyContrastBonus,
      );

      if (!best || geomScore > best.geomScore) {
        best = {
          shooter,
          goalie,
          geomScore: round3(geomScore),
          shooterRoleScore: round1(pShooter * 100),
          goalieRoleScore: round1(pGoalie * 100),
          playDirection,
        };
      }
    }
  }

  return best;
}

/**
 * Selects up to 2 detection indices (`[shooterIdx, goalieIdx]`) to prioritize in Stage-2
 * ViTPose refinement when Stage-1 `RTMO-l` detections form a strong panoramic shot-on-goal pair.
 * Costs zero extra ViTPose inferences (reuses `maxDetections = 2` budget).
 */
export function selectPanoramicVitPosePriorityIndices(
  detections: PoseDetection[],
  imageWidth: number,
  imageHeight: number,
): number[] | undefined {
  if (detections.length < 2) return undefined;
  const aspect = imageWidth > 0 && imageHeight > 0 ? imageWidth / imageHeight : 1.5;

  const syntheticCandidates: CandidatePlayerPose[] = detections
    .map((d, detectionIndex) => {
      const bw = Math.max(1e-4, boxWidth(d.box));
      const bh = Math.max(1e-4, boxHeight(d.box));
      const boxAspect = (bw * aspect) / bh;
      // Lightweight heuristic proxies before full poseScoring runs
      const goalieProxy = clamp((boxAspect - 0.50) * 110, 10, 85);
      const facingDirX = computeFacingDirectionX(d.keypoints, d.box, aspect);
      return {
        detectionIndex,
        box: d.box,
        score: d.score,
        keypoints: d.keypoints,
        shootingReachScore: 52,
        goalieSaveScore: goalieProxy,
        facingDirX,
      };
    })
    .slice(0, 8);

  const pair = findBestPanoramicPair(syntheticCandidates, imageWidth, imageHeight);
  if (!pair || pair.geomScore < PANO_VITPOSE_PRIORITY_MIN_GEOM) return undefined;
  return [pair.shooter.detectionIndex, pair.goalie.detectionIndex];
}

/**
 * Resolves offensive/defensive narrative perspective from target-team jersey and/or confirmed matches.
 */
export function resolvePanoramicPerspective(
  shooter: PanoramicAnchor | null,
  goalie: PanoramicAnchor | null,
  teamJersey: JerseyColor | undefined,
  matchedPlayers?: MatchedPlayer[],
): PanoramicNarrativePerspective {
  const targetMatch = matchedPlayers?.some((m) => m.isTargetTeam && m.confidence >= 0.6) ?? false;

  const shooterIsTarget =
    shooter?.isTargetTeam === true ||
    (teamJersey != null && shooter?.jerseyColor != null && shooter.jerseyColor === teamJersey);
  const goalieIsTarget =
    goalie?.isTargetTeam === true ||
    (teamJersey != null && goalie?.jerseyColor != null && goalie.jerseyColor === teamJersey);

  const shooterIsOpponent =
    shooter?.isTargetTeam === false ||
    (teamJersey != null && shooter?.jerseyColor != null && shooter.jerseyColor !== teamJersey);
  const goalieIsOpponent =
    goalie?.isTargetTeam === false ||
    (teamJersey != null && goalie?.jerseyColor != null && goalie.jerseyColor !== teamJersey);

  if (shooterIsTarget && !goalieIsTarget) return "offensive";
  if (goalieIsTarget && !shooterIsTarget) return "defensive";
  if (shooterIsOpponent && goalieIsOpponent && !targetMatch) return "opponent_only";
  if (shooterIsTarget && goalieIsTarget) return "offensive";
  return "neutral";
}

/**
 * True when a panoramic action candidate includes a target-team principal anchor
 * (either our shooter on an offensive play OR our goalie on a defensive save).
 * Prevents premature opponent suppression on defensive panoramic shots.
 */
export function hasTargetTeamPanoramicAnchor(photo: {
  teamJersey?: JerseyColor;
  matchedPlayers?: MatchedPlayer[];
  panoramicAction?: PanoramicActionAnalysis | null;
  panoramicOverride?: PanoramicOperatorOverride;
}): boolean {
  if (photo.panoramicOverride?.status === "rejected") return false;
  const pano = photo.panoramicAction;
  if (!pano || (!pano.isCandidate && photo.panoramicOverride?.status !== "confirmed")) return false;
  if (pano.perspective === "offensive" || pano.perspective === "defensive") return true;
  if (!photo.teamJersey) return false;
  if (pano.shooter?.jerseyColor === photo.teamJersey || pano.goalie?.jerseyColor === photo.teamJersey) {
    return true;
  }
  return false;
}

/**
 * Classifies the decisive `ShotOnGoalPhase` while strictly enforcing the
 * epistemic guard against asserting `"goal"` without corroborated visual or burst-sequence evidence.
 */
export function classifyShotOnGoalPhase(input: {
  shooter: PanoramicAnchor | null;
  goalie: PanoramicAnchor | null;
  puck: PanoramicAnchor | null;
  layer2: Layer2PoseAnalysis | null;
  layer3: Layer3SemanticAnalysis | null;
  corridor: ActionCorridor | null;
  burstContext?: {
    hasSubsequentCelebration?: boolean;
    shooterWristDeltaTowardGoal?: number;
    goalieLateralDelta?: number;
  };
}): { phase: ShotOnGoalPhase; phaseConfidence: number } {
  const { shooter, goalie, puck, layer2, layer3, corridor, burstContext } = input;
  const moments = layer3?.siglipMoments;
  const actions = layer3?.actions ?? [];
  const effort = moments?.effortScore ?? 0;
  const goalieSave = Math.max(moments?.goalieSaveScore ?? 0, goalie?.roleScore ?? 0);
  const reaction = Math.max(moments?.reactionScore ?? 0, layer2?.poseScores?.celebration ?? 0);
  const shooting = Math.max(shooter?.roleScore ?? 0, layer2?.poseScores?.shootingReach ?? 0);

  // Epistemic guard for "goal": require either explicit puck-in-net detection OR
  // corroborated burst sequence (subsequent celebration spike within <= 2.5s)
  const puckInNet =
    puck != null &&
    puck.confidence >= 0.70 &&
    goalie != null &&
    Math.abs(boxCenter(puck.box).x - boxCenter(goalie.box).x) <= boxWidth(goalie.box) * 0.85;
  const corroboratedGoal =
    puckInNet ||
    (burstContext?.hasSubsequentCelebration === true &&
      (actions.includes("goal") || (moments?.netActionScore ?? 0) >= 65));

  if (corroboratedGoal) {
    return { phase: "goal", phaseConfidence: puckInNet ? 0.85 : 0.72 };
  }

  if (reaction >= 70 || actions.includes("celebration")) {
    return { phase: "aftermath", phaseConfidence: clamp(reaction / 100, 0.55, 0.90) };
  }

  if (puck != null && puck.confidence >= 0.55 && corridor != null) {
    const px = boxCenter(puck.box).x;
    const minX = Math.min(corridor.start.x, corridor.end.x);
    const maxX = Math.max(corridor.start.x, corridor.end.x);
    const span = Math.max(0.05, maxX - minX);
    const t = (px - minX) / span;
    if (t >= 0.15 && t <= 0.85) {
      return { phase: "puck_in_flight", phaseConfidence: clamp(puck.confidence, 0.65, 0.92) };
    }
  }

  const hasActiveShotCue =
    shooting >= 68 ||
    effort >= 68 ||
    actions.includes("shooting") ||
    (burstContext?.shooterWristDeltaTowardGoal ?? 0) >= 0.02;
  const wristWhip = burstContext?.shooterWristDeltaTowardGoal ?? 0;
  const goalieSlide = burstContext?.goalieLateralDelta ?? 0;
  const hasGoalieSaveCue = goalieSave >= 74 || actions.includes("goalie_save");
  const goalieDominatesShot =
    hasGoalieSaveCue &&
    (!hasActiveShotCue ||
      layer2?.poseArchetype === "goalie_save" ||
      (goalieSlide >= 0.025 && wristWhip < 0.025) ||
      (actions.includes("goalie_save") && !actions.includes("shooting") && shooting < 80) ||
      goalieSave >= Math.max(86, shooting + 6));

  if (goalieDominatesShot) {
    if (goalieSlide >= 0.025 || goalieSave >= 82) {
      return { phase: "save", phaseConfidence: clamp(goalieSave / 100, 0.62, 0.88) };
    }
    return { phase: "goalie_reaction", phaseConfidence: clamp(goalieSave / 100, 0.55, 0.82) };
  }

  if (hasActiveShotCue) {
    if (
      effort >= 74 ||
      wristWhip >= 0.025 ||
      (shooting >= 85 && (effort === 0 || effort >= 70))
    ) {
      return { phase: "release", phaseConfidence: clamp(Math.max(shooting, effort) / 100, 0.60, 0.88) };
    }
    return { phase: "windup", phaseConfidence: clamp(Math.max(shooting, effort) / 100, 0.52, 0.82) };
  }

  if (corridor && corridor.defenderIndices.length >= 1 && (moments?.netActionScore ?? 0) >= 62 && effort >= 52) {
    return { phase: "deflection", phaseConfidence: 0.55 };
  }

  if (shooter && goalie) {
    return { phase: "approach", phaseConfidence: 0.45 };
  }

  return { phase: "unknown", phaseConfidence: 0.20 };
}

/**
 * Computes joint subject sharpness across Shooter (`sA`) and Goalie (`sB`)
 * supporting all 3 competing hypotheses (`harmonic_mean` default, `weighted_mean`, `min_gated`).
 */
export function computeJointSubjectSharpness(
  shooterSharp: number | null,
  goalieSharp: number | null,
  perspective: PanoramicNarrativePerspective,
  method: JointSharpnessMethod = "harmonic_mean",
): number | null {
  if (shooterSharp == null && goalieSharp == null) return null;
  if (shooterSharp != null && goalieSharp == null) return round1(shooterSharp * 0.90);
  if (shooterSharp == null && goalieSharp != null) return round1(goalieSharp * 0.90);

  const sA = clamp(shooterSharp!, 0, 100);
  const sB = clamp(goalieSharp!, 0, 100);
  // Defensive plays weight our goalie higher; offensive plays weight our shooter higher
  const wA = perspective === "defensive" ? 0.43 : 0.57;
  const wB = 1 - wA;

  if (method === "weighted_mean") {
    return round1(wA * sA + wB * sB);
  }
  if (method === "min_gated") {
    const arith = wA * sA + wB * sB;
    const consistencyBonus = Math.abs(sA - sB) <= 15 ? 3 : 0;
    return round1(0.70 * arith + 0.30 * Math.min(sA, sB) + consistencyBonus);
  }
  // Harmonic mean (default hypothesis J2): strongly penalizes one critically soft anchor
  const denom = wA / Math.max(1, sA) + wB / Math.max(1, sB);
  return round1(1 / denom);
}

const PHASE_PRIORITY_SCORE: Record<ShotOnGoalPhase, number> = {
  release: 94,
  puck_in_flight: 96,
  save: 93,
  goal: 95,
  deflection: 88,
  goalie_reaction: 86,
  windup: 80,
  aftermath: 68,
  approach: 54,
  unknown: 45,
};

export interface PanoramicScoreOptions {
  jointSharpnessMethod?: JointSharpnessMethod;
  minSharpnessGate?: number;
  allowIntentionalMotionBlur?: boolean;
  compositionQualityOverride?: number | null;
}

/**
 * Computes the specialized `PanoramicScoreBreakdown` (`0..100`) with missing-evidence
 * weight renormalization, perspective-aware weighting, and strict blur gating.
 */
export function computePanoramicScore(
  analysis: Pick<
    PanoramicActionAnalysis,
    "shooter" | "goalie" | "goalStructure" | "puck" | "corridor" | "phase" | "phaseConfidence" | "perspective" | "siglip" | "confidence"
  >,
  layer1: PhotoRecord["layer1"],
  layer2: Layer2PoseAnalysis | null,
  layer3: Layer3SemanticAnalysis | null,
  options: PanoramicScoreOptions = {},
): PanoramicScoreBreakdown {
  const method = options.jointSharpnessMethod ?? "harmonic_mean";
  const minSharpnessGate = options.minSharpnessGate ?? 44;

  const fallbackSharp =
    layer2?.playerSharpnessScore ?? layer2?.subjectSharpnessScore ?? null;
  const sSharpRaw =
    analysis.shooter?.sharpnessHiRes ??
    analysis.shooter?.sharpnessPreview ??
    fallbackSharp;
  const gSharpRaw =
    analysis.goalie?.sharpnessHiRes ??
    analysis.goalie?.sharpnessPreview ??
    (analysis.goalie ? fallbackSharp : null);

  const exposureBonus =
    layer1 != null ? (clamp(layer1.exposureScore, 0, 100) - 65) * 0.15 : 0;

  const shooterQuality =
    sSharpRaw != null
      ? round1(
          clamp(
            sSharpRaw +
              exposureBonus -
              (analysis.shooter?.effectiveHeightPx != null && analysis.shooter.effectiveHeightPx < 150
                ? (150 - analysis.shooter.effectiveHeightPx) * 0.12
                : 0),
            0,
            100,
          ),
        )
      : null;

  const goalieQuality =
    gSharpRaw != null
      ? round1(
          clamp(
            gSharpRaw +
              exposureBonus -
              (analysis.goalie?.effectiveHeightPx != null && analysis.goalie.effectiveHeightPx < 150
                ? (150 - analysis.goalie.effectiveHeightPx) * 0.12
                : 0),
            0,
            100,
          ),
        )
      : null;

  const jointSharpness = computeJointSubjectSharpness(
    sSharpRaw,
    gSharpRaw,
    analysis.perspective,
    method,
  );

  const effortSiglip = layer3?.siglipMoments?.effortScore ?? null;
  const shooterRole = analysis.shooter?.roleScore ?? layer2?.poseScores?.shootingReach ?? null;
  const shootingPosture =
    shooterRole != null || effortSiglip != null
      ? round1(
          shooterRole != null && effortSiglip != null
            ? 0.58 * shooterRole + 0.42 * effortSiglip
            : (shooterRole ?? effortSiglip ?? 50),
        )
      : null;

  const goalieSiglip = layer3?.siglipMoments?.goalieSaveScore ?? null;
  const goalieRole = analysis.goalie?.roleScore ?? layer2?.poseScores?.goalieSave ?? null;
  const goalieReaction =
    goalieRole != null || goalieSiglip != null
      ? round1(
          goalieRole != null && goalieSiglip != null
            ? 0.55 * goalieRole + 0.45 * goalieSiglip
            : (goalieRole ?? goalieSiglip ?? 50),
        )
      : null;

  const netActionSiglip = layer3?.siglipMoments?.netActionScore ?? null;
  const corridorBase = analysis.corridor?.corridorQualityScore ?? null;
  const corridorSpatial =
    corridorBase != null
      ? round1(
          netActionSiglip != null
            ? 0.72 * corridorBase + 0.28 * netActionSiglip
            : corridorBase,
        )
      : null;

  const phaseScore = PHASE_PRIORITY_SCORE[analysis.phase] ?? 45;
  const panoSiglip = analysis.siglip?.panoShotOnGoalScore ?? layer3?.siglipMoments?.panoShotOnGoalScore ?? null;
  const decisiveMoment = round1(
    panoSiglip != null ? 0.58 * phaseScore + 0.42 * panoSiglip : phaseScore,
  );

  const compositionQuality =
    options.compositionQualityOverride != null
      ? round1(options.compositionQualityOverride)
      : analysis.corridor
        ? round1(
            clamp(
              0.65 * analysis.corridor.corridorQualityScore +
                0.35 * (analysis.siglip?.panoActionStoryScore ?? 65),
              0,
              100,
            ),
          )
        : null;

  // Puck evidence: distinguish "unmeasured/absent detector" (null -> renormalize!) from detected puck
  const puckEvidence =
    analysis.puck != null
      ? round1(clamp(analysis.puck.confidence * 100, 50, 100))
      : null;

  // Swap shooter/goalie emphasis on defensive narratives so our goalie's save leads
  const isDef = analysis.perspective === "defensive";
  const entries: Array<{ value: number | null; weight: number }> = [
    { value: shooterQuality, weight: isDef ? 0.15 : DEFAULT_PANORAMIC_WEIGHTS.shooterQuality },
    { value: goalieQuality, weight: isDef ? 0.20 : DEFAULT_PANORAMIC_WEIGHTS.goalieQuality },
    { value: shootingPosture, weight: isDef ? 0.10 : DEFAULT_PANORAMIC_WEIGHTS.shootingPosture },
    { value: goalieReaction, weight: isDef ? 0.15 : DEFAULT_PANORAMIC_WEIGHTS.goalieReaction },
    { value: corridorSpatial, weight: DEFAULT_PANORAMIC_WEIGHTS.corridorSpatial },
    { value: decisiveMoment, weight: DEFAULT_PANORAMIC_WEIGHTS.decisiveMoment },
    { value: compositionQuality, weight: DEFAULT_PANORAMIC_WEIGHTS.compositionQuality },
    { value: puckEvidence, weight: DEFAULT_PANORAMIC_WEIGHTS.puckEvidence },
  ];

  let weightedSum = 0;
  let weightTotal = 0;
  for (const e of entries) {
    if (e.value != null && Number.isFinite(e.value)) {
      weightedSum += e.value * e.weight;
      weightTotal += e.weight;
    }
  }

  let panoramicScore = weightTotal > 1e-4 ? weightedSum / weightTotal : 0;

  // Reduce confidence gently when goalie is occluded (goalStructure only)
  if (!analysis.goalie && analysis.goalStructure) {
    panoramicScore *= 0.85;
  }

  // Strict technical quality / blur gate: blurry panoramic shots are capped in 0..24.9
  if (jointSharpness != null) {
    const primarySharp = isDef ? (gSharpRaw ?? 0) : (sSharpRaw ?? 0);
    const otherSharp = isDef ? (sSharpRaw ?? 0) : (gSharpRaw ?? 0);
    const motionBlurExempt =
      options.allowIntentionalMotionBlur === true &&
      primarySharp >= 75 &&
      otherSharp >= 36 &&
      decisiveMoment >= 75;

    if (!motionBlurExempt && jointSharpness < minSharpnessGate) {
      const ratio = clamp01(jointSharpness / Math.max(1, minSharpnessGate));
      panoramicScore = Math.min(24.9, ratio * 24.9);
    }
  }

  return {
    shooterQuality,
    goalieQuality,
    shootingPosture,
    goalieReaction,
    corridorSpatial,
    decisiveMoment,
    compositionQuality,
    puckEvidence,
    jointSharpness,
    jointSharpnessMethod: method,
    effectiveWeightCoverage: round3(weightTotal),
    panoramicScore: round1(panoramicScore),
  };
}

/**
 * Full Stage-A + Stage-B panoramic action evaluator for a `PhotoRecord`.
 * Respects operator overrides cleanly and never triggers extra GPU inference.
 */
export function evaluatePanoramicAction(
  photo: Pick<
    PhotoRecord,
    "exif" | "layer1" | "layer2" | "layer3" | "teamJersey" | "matchedPlayers" | "panoramicAction" | "panoramicOverride"
  >,
  options: PanoramicScoreOptions & {
    /**
     * When false (default), produces strictly objective pipeline analysis ignoring operator
     * confirm/reject overrides so Reject→Undo never drops hi-res verification and `hockey-3`
     * learning features never leak operator labels. Set true only in read-time override resolvers.
     */
    applyOverrides?: boolean;
    burstContext?: {
      hasSubsequentCelebration?: boolean;
      shooterWristDeltaTowardGoal?: number;
      goalieLateralDelta?: number;
    };
  } = {},
): PanoramicActionAnalysis | null {
  const applyOverrides = options.applyOverrides === true;
  const override = applyOverrides ? photo.panoramicOverride : undefined;
  if (override?.status === "rejected") {
    return null;
  }

  const layer2 = photo.layer2;
  if (!layer2 || layer2.fallbackReason) return null;

  // Never classify posed team photos as panoramic action unless explicitly confirmed by operator
  if (
    override?.status !== "confirmed" &&
    photo.layer3?.actions?.some((a) => a.toLowerCase() === "team")
  ) {
    return {
      version: PANORAMIC_ANALYSIS_VERSION,
      isCandidate: false,
      geomScore: 0,
      type: "unknown",
      confidence: 0,
      phase: "unknown",
      phaseConfidence: 0,
      perspective: "neutral",
      shooter: null,
      goalie: null,
      goalStructure: null,
      puck: null,
      corridor: null,
      hiResVerified: false,
    };
  }

  const imgW = photo.exif.width ?? photo.layer1?.width ?? 5472;
  const imgH = photo.exif.height ?? photo.layer1?.height ?? 3648;
  const aspect = imgW > 0 && imgH > 0 ? imgW / imgH : 1.5;

  // Build candidate list from retained candidatePoses, or synthesize minimal fallback from primary + otherPlayerBoxes
  const candidates: CandidatePlayerPose[] =
    layer2.candidatePoses && layer2.candidatePoses.length > 0
      ? layer2.candidatePoses
      : (() => {
          const list: CandidatePlayerPose[] = [];
          if (layer2.primarySubjectBox) {
            list.push({
              detectionIndex: 0,
              box: layer2.primarySubjectBox,
              score: 0.85,
              keypoints: layer2.primaryKeypoints ?? undefined,
              jerseyColor: layer2.jerseyColor ?? null,
              shootingReachScore: layer2.poseScores?.shootingReach,
              goalieSaveScore: layer2.poseScores?.goalieSave,
              facingDirX: computeFacingDirectionX(
                layer2.primaryKeypoints ?? undefined,
                layer2.primarySubjectBox,
                aspect,
              ),
              sharpnessPreview: layer2.playerSharpnessScore ?? layer2.subjectSharpnessScore ?? null,
            });
          }
          for (const [idx, other] of (layer2.otherPlayerBoxes ?? []).entries()) {
            if (other.isReferee) continue;
            list.push({
              detectionIndex: idx + 1,
              box: other.box,
              score: other.score,
              shootingReachScore: 35,
              goalieSaveScore: 35,
            });
          }
          return list;
        })();

  let shooterAnchor: PanoramicAnchor | null = null;
  let goalieAnchor: PanoramicAnchor | null = null;

  // Check operator anchor overrides first
  const manualShooterCand =
    override?.shooterDetectionIndex != null
      ? candidates.find((c) => c.detectionIndex === override.shooterDetectionIndex) ?? null
      : null;
  const manualGoalieCand =
    override?.goalieDetectionIndex != null
      ? candidates.find((c) => c.detectionIndex === override.goalieDetectionIndex) ?? null
      : null;

  const autoPair = findBestPanoramicPair(candidates, imgW, imgH);
  const prior = photo.panoramicAction;

  // When an operator explicitly confirms panoramic on a false-negative frame whose players
  // missed Stage-A thresholds, fall back to the widest-separated non-referee candidate pair.
  let confirmedFallbackPair: { shooter: CandidatePlayerPose; goalie: CandidatePlayerPose } | null = null;
  if (override?.status === "confirmed" && !autoPair && !manualShooterCand && !manualGoalieCand) {
    const valid = candidates.filter((c) => !c.isReferee);
    if (valid.length >= 2) {
      const sorted = [...valid].sort((a, b) => boxCenter(a.box).x - boxCenter(b.box).x);
      const left = sorted[0]!;
      const right = sorted[sorted.length - 1]!;
      const leftGoalieBias = (left.goalieSaveScore ?? 0) - (left.shootingReachScore ?? 0);
      const rightGoalieBias = (right.goalieSaveScore ?? 0) - (right.shootingReachScore ?? 0);
      confirmedFallbackPair =
        leftGoalieBias > rightGoalieBias
          ? { shooter: right, goalie: left }
          : { shooter: left, goalie: right };
    }
  }

  const chosenShooterCand = manualShooterCand ?? autoPair?.shooter ?? confirmedFallbackPair?.shooter ?? null;
  const chosenGoalieCand = manualGoalieCand ?? autoPair?.goalie ?? confirmedFallbackPair?.goalie ?? null;

  if (override?.shooterBox) {
    shooterAnchor = {
      role: "shooter",
      detectionIndex: null,
      box: override.shooterBox,
      confidence: 1.0,
      effectiveHeightPx: Math.round(boxHeight(override.shooterBox) * imgH),
      sharpnessHiRes: prior?.shooter?.sharpnessHiRes ?? null,
      sharpnessPreview: prior?.shooter?.sharpnessPreview ?? null,
      source: "operator",
    };
  } else if (chosenShooterCand) {
    const priorHiRes =
      prior?.shooter?.detectionIndex === chosenShooterCand.detectionIndex
        ? prior.shooter.sharpnessHiRes
        : chosenShooterCand.sharpnessHiRes;
    shooterAnchor = {
      role: "shooter",
      detectionIndex: chosenShooterCand.detectionIndex,
      box: chosenShooterCand.box,
      confidence: round3(chosenShooterCand.score),
      directionX:
        chosenShooterCand.facingDirX ??
        computeFacingDirectionX(chosenShooterCand.keypoints, chosenShooterCand.box, aspect),
      jerseyColor: chosenShooterCand.jerseyColor ?? null,
      sharpnessPreview: chosenShooterCand.sharpnessPreview ?? null,
      sharpnessHiRes: priorHiRes ?? null,
      effectiveHeightPx: Math.round(boxHeight(chosenShooterCand.box) * imgH),
      roleScore: autoPair?.shooter.detectionIndex === chosenShooterCand.detectionIndex
        ? autoPair.shooterRoleScore
        : chosenShooterCand.shootingReachScore ?? 65,
      source: manualShooterCand ? "operator" : "pose_geometry",
    };
  }

  if (override?.goalieBox) {
    goalieAnchor = {
      role: "goalie",
      detectionIndex: null,
      box: override.goalieBox,
      confidence: 1.0,
      effectiveHeightPx: Math.round(boxHeight(override.goalieBox) * imgH),
      sharpnessHiRes: prior?.goalie?.sharpnessHiRes ?? null,
      sharpnessPreview: prior?.goalie?.sharpnessPreview ?? null,
      source: "operator",
    };
  } else if (chosenGoalieCand) {
    const priorHiRes =
      prior?.goalie?.detectionIndex === chosenGoalieCand.detectionIndex
        ? prior.goalie.sharpnessHiRes
        : chosenGoalieCand.sharpnessHiRes;
    goalieAnchor = {
      role: "goalie",
      detectionIndex: chosenGoalieCand.detectionIndex,
      box: chosenGoalieCand.box,
      confidence: round3(chosenGoalieCand.score),
      directionX:
        chosenGoalieCand.facingDirX ??
        computeFacingDirectionX(chosenGoalieCand.keypoints, chosenGoalieCand.box, aspect),
      jerseyColor: chosenGoalieCand.jerseyColor ?? null,
      sharpnessPreview: chosenGoalieCand.sharpnessPreview ?? null,
      sharpnessHiRes: priorHiRes ?? null,
      effectiveHeightPx: Math.round(boxHeight(chosenGoalieCand.box) * imgH),
      roleScore: autoPair?.goalie.detectionIndex === chosenGoalieCand.detectionIndex
        ? autoPair.goalieRoleScore
        : chosenGoalieCand.goalieSaveScore ?? 65,
      source: manualGoalieCand ? "operator" : "pose_geometry",
    };
  }

  const geomScore = autoPair?.geomScore ?? 0;
  const operatorConfirmed = override?.status === "confirmed";
  const hasManualPair =
    shooterAnchor != null &&
    goalieAnchor != null &&
    (shooterAnchor.source === "operator" || goalieAnchor.source === "operator");

  const isCandidate =
    operatorConfirmed ||
    hasManualPair ||
    (shooterAnchor != null && goalieAnchor != null && geomScore >= PANO_STAGE_A_MIN_GEOM_SCORE);

  if (!isCandidate || !shooterAnchor || !goalieAnchor) {
    return {
      version: PANORAMIC_ANALYSIS_VERSION,
      isCandidate: false,
      geomScore,
      type: "unknown",
      confidence: 0,
      phase: "unknown",
      phaseConfidence: 0,
      perspective: "neutral",
      shooter: null,
      goalie: null,
      goalStructure: null,
      puck: null,
      corridor: null,
      hiResVerified: false,
    };
  }

  const goalStructure = prior?.goalStructure ?? null;
  const puck = prior?.puck ?? null;

  const corridor = buildActionCorridor(
    shooterAnchor.box,
    goalieAnchor.box,
    goalStructure?.box ?? null,
    candidates,
    shooterAnchor.detectionIndex ?? null,
    goalieAnchor.detectionIndex ?? null,
    aspect,
    photo.layer1?.foregroundObstructionRatio,
  );

  // Stage-B SigLIP confirmation fusion
  const moments = photo.layer3?.siglipMoments;
  const panoShotScore =
    prior?.siglip?.panoShotOnGoalScore ?? moments?.panoShotOnGoalScore ?? null;
  const panoStoryScore =
    prior?.siglip?.panoActionStoryScore ?? moments?.panoActionStoryScore ?? null;
  const siglip: PanoramicSiglipSignals = {
    panoShotOnGoalScore: panoShotScore,
    panoActionStoryScore: panoStoryScore,
    inferenceMode: prior?.siglip?.inferenceMode ?? (panoShotScore != null ? "full_frame" : "none"),
    bandDelta: prior?.siglip?.bandDelta ?? null,
  };

  let confidence: number;
  if (operatorConfirmed) {
    confidence = 0.98;
  } else if (panoShotScore != null) {
    const semConf =
      panoStoryScore != null
        ? 0.62 * (panoShotScore / 100) + 0.38 * (panoStoryScore / 100)
        : panoShotScore / 100;
    const corridorBonus = (corridor.corridorQualityScore / 100) * 0.10;
    const goalBonus = goalStructure ? 0.06 : 0;
    confidence = round3(clamp01(0.52 * geomScore + 0.42 * semConf + corridorBonus + goalBonus));
  } else {
    // Stage-A only (before SigLIP runs or when SigLIP is absent)
    const netBonus = moments?.netActionScore != null ? (moments.netActionScore / 100) * 0.14 : 0;
    confidence = round3(clamp01(geomScore * 0.92 + netBonus + (goalStructure ? 0.06 : 0)));
  }

  const perspective = resolvePanoramicPerspective(
    shooterAnchor,
    goalieAnchor,
    photo.teamJersey,
    photo.matchedPlayers,
  );

  const { phase, phaseConfidence } = classifyShotOnGoalPhase({
    shooter: shooterAnchor,
    goalie: goalieAnchor,
    puck,
    layer2,
    layer3: photo.layer3,
    corridor,
    burstContext: options.burstContext,
  });

  // Prioritize shot_on_goal; refine to breakaway/goalie_save/goal_scored when strong evidence exists
  let type: PanoramicActionType = "shot_on_goal";
  if (phase === "goal" && phaseConfidence >= 0.72) {
    type = "goal_scored";
  } else if (perspective === "defensive" && phase === "save" && phaseConfidence >= 0.75) {
    type = "goalie_save";
  } else if (corridor.defenderIndices.length === 0 && corridor.horizontalSpan >= 0.35 && phase === "approach") {
    type = "breakaway";
  }

  const hiResVerified =
    prior?.hiResVerified === true ||
    shooterAnchor.sharpnessHiRes != null ||
    goalieAnchor.sharpnessHiRes != null;

  const partial = {
    shooter: shooterAnchor,
    goalie: goalieAnchor,
    goalStructure,
    puck,
    corridor,
    phase,
    phaseConfidence,
    perspective,
    siglip,
    confidence,
  };

  const scoreBreakdown = computePanoramicScore(partial, photo.layer1, layer2, photo.layer3, options);

  return {
    version: PANORAMIC_ANALYSIS_VERSION,
    isCandidate: true,
    geomScore,
    type,
    confidence,
    phase,
    phaseConfidence: round3(phaseConfidence),
    perspective,
    shooter: shooterAnchor,
    goalie: goalieAnchor,
    goalStructure,
    puck,
    corridor,
    siglip,
    hiResVerified,
    scoreBreakdown,
    recommendedCrop: prior?.recommendedCrop ?? null,
  };
}

/**
 * True when a photo should be treated as an active Panoramic Action composition
 * (either operator-confirmed or exceeding `PANO_ACTIVE_CONFIDENCE_THRESHOLD`).
 */
export function isActivePanoramicPhoto(photo: {
  layer2?: Layer2PoseAnalysis | null;
  panoramicAction?: PanoramicActionAnalysis | null;
  panoramicOverride?: PanoramicOperatorOverride;
}): boolean {
  if (photo.panoramicOverride?.status === "rejected") return false;
  const pano = photo.panoramicAction;
  if (photo.panoramicOverride?.status === "confirmed") {
    if (pano?.shooter && pano?.goalie) return true;
    if (photo.panoramicOverride.shooterBox && photo.panoramicOverride.goalieBox) return true;
    const validPlayers =
      photo.layer2?.candidatePoses?.filter((c) => !c.isReferee).length ??
      photo.layer2?.playerCount ??
      0;
    return validPlayers >= 2 || Boolean(pano?.isCandidate);
  }
  if (!pano || !pano.isCandidate) return false;
  return pano.confidence >= PANO_ACTIVE_CONFIDENCE_THRESHOLD;
}

/**
 * Read-time resolver combining objective `photo.panoramicAction` with operator overrides
 * (`confirmed`, `rejected`, manual boxes/indices) without mutating `photo.panoramicAction`.
 */
export function resolveEffectivePanoramicAction(
  photo: {
    exif?: PhotoRecord["exif"];
    layer1?: PhotoRecord["layer1"];
    layer2?: Layer2PoseAnalysis | null;
    layer3?: PhotoRecord["layer3"];
    teamJersey?: JerseyColor;
    matchedPlayers?: PhotoRecord["matchedPlayers"];
    panoramicAction?: PanoramicActionAnalysis | null;
    panoramicOverride?: PanoramicOperatorOverride | null;
  },
): PanoramicActionAnalysis | null {
  const override = photo.panoramicOverride ?? undefined;
  if (override?.status === "rejected") return null;
  const pano = photo.panoramicAction ?? null;
  const hasAnchorOverride = Boolean(
    override?.shooterBox ||
      override?.goalieBox ||
      override?.shooterDetectionIndex != null ||
      override?.goalieDetectionIndex != null,
  );
  if (
    hasAnchorOverride ||
    (override?.status === "confirmed" && (!pano || !pano.shooter || !pano.goalie))
  ) {
    return evaluatePanoramicAction(
      {
        exif: photo.exif ?? {
          captureTimeMs: null,
          exposureTimeSec: null,
          shutterLabel: null,
          fNumber: null,
          iso: null,
          focalLengthMm: null,
          orientation: 1,
          cameraModel: null,
          width: null,
          height: null,
        },
        layer1: photo.layer1 ?? null,
        layer2: photo.layer2 ?? null,
        layer3: photo.layer3 ?? null,
        teamJersey: photo.teamJersey,
        matchedPlayers: photo.matchedPlayers ?? [],
        panoramicAction: pano,
        panoramicOverride: override,
      },
      { applyOverrides: true },
    );
  }
  if (override?.status === "confirmed" && pano && !pano.isCandidate) {
    return { ...pano, isCandidate: true, confidence: Math.max(pano.confidence, 0.9) };
  }
  return pano;
}

/**
 * Returns the preferred jersey-reading anchor (crop box + measured jersey color) for
 * Layer 3B Qwen3-VL and jersey matching on a panoramic photo: targets the target-team
 * anchor (shooter on offensive plays, goalie on defensive plays) rather than blindly
 * assuming `layer2.primarySubjectBox`.
 */
export function selectPanoramicVlmAnchor(photo: {
  teamJersey?: JerseyColor;
  layer2?: Layer2PoseAnalysis | null;
  panoramicAction?: PanoramicActionAnalysis | null;
  panoramicOverride?: PanoramicOperatorOverride;
}): { box: BoundingBoxNormalized; jerseyColor: JerseyColor | null; detectionIndex?: number | null } | null {
  if (!isActivePanoramicPhoto(photo)) return null;
  const pano = photo.panoramicAction;
  if (!pano) return null;
  if (pano.perspective === "defensive" && pano.goalie) {
    return {
      box: pano.goalie.box,
      jerseyColor: pano.goalie.jerseyColor ?? null,
      detectionIndex: pano.goalie.detectionIndex ?? null,
    };
  }
  if (pano.perspective === "offensive" && pano.shooter) {
    return {
      box: pano.shooter.box,
      jerseyColor: pano.shooter.jerseyColor ?? null,
      detectionIndex: pano.shooter.detectionIndex ?? null,
    };
  }
  return null;
}

/**
 * Returns the preferred jersey-reading crop box for Layer 3B Qwen3-VL on a panoramic photo.
 */
export function selectPanoramicVlmAnchorBox(photo: {
  teamJersey?: JerseyColor;
  layer2: Layer2PoseAnalysis | null;
  panoramicAction?: PanoramicActionAnalysis | null;
  panoramicOverride?: PanoramicOperatorOverride;
}): BoundingBoxNormalized | null {
  return selectPanoramicVlmAnchor(photo)?.box ?? null;
}

/**
 * Applies a partial operator override cleanly while keeping objective `photo.panoramicAction`
 * intact (so Reject->Undo never drops hi-res verification and learning features stay leak-free).
 */
export function applyPanoramicOperatorOverride(
  photo: PhotoRecord,
  patch: Partial<PanoramicOperatorOverride>,
): { panoramicOverride: PanoramicOperatorOverride; panoramicAction: PanoramicActionAnalysis | null } {
  const merged: PanoramicOperatorOverride = {
    ...(photo.panoramicOverride ?? {}),
    ...patch,
  };
  const updatedPhoto: PhotoRecord = {
    ...photo,
    panoramicOverride: merged,
  };
  const panoramicAction = resolveEffectivePanoramicAction(updatedPhoto);
  return { panoramicOverride: merged, panoramicAction };
}
