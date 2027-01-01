import {
  DEFAULT_PORTFOLIO_CONFIG,
  type BoundingBoxNormalized,
  type BurstDecisionReason,
  type BurstSelectionPolicy,
  type HockeyPoseArchetype,
  type Keypoint2D,
  type PhotoRecord,
} from "../types.ts";
import { effectiveExposureScore, hasPreview, isPhotoBlurry, measuredPlayerSharpness } from "./photoAnalysis.ts";
import { computeBoxIoU } from "./poseScoring.ts";
import { assessPrimaryOcclusion } from "./primaryOcclusion.ts";
import { isMainPlayerOpponentByJersey, locateTorso } from "./teamJersey.ts";

const TORSO_KEYPOINTS = [5, 6, 11, 12] as const;
const LIMB_KEYPOINTS = [7, 8, 9, 10, 13, 14, 15, 16] as const;

const MIN_KEYPOINT_CONFIDENCE = 0.35;
const MIN_SHARED_JOINTS = 4;
const MIN_SAME_SUBJECT_IOU = 0.25;
const MAX_SUBJECT_SHIFT_IOU = 0.22;
const JERSEY_CONFLICT_IOU_EXEMPTION = 0.45;
const MAX_TORSO_SCALE_RATIO = 1.5;

export const POSE_REPEAT_MAX_DISTANCE = 0.25;
export const POSE_DISTINCT_MIN_DISTANCE = 0.35;
export const SLOT2_DISTINCT_MIN_DISTANCE = 0.55;
export const SLOT2_MAX_QUALITY_DROP = 6;
export const SLOT2_MAX_FOCUS_DROP = 10;
export const MAX_CLEAN_OBSTRUCTION_RATIO = 0.35;

const EPS = 1e-12;

const HIGH_DRAMA_ARCHETYPES = new Set<HockeyPoseArchetype>([
  "flying",
  "celebration",
  "goalie_save",
  "collision",
  "shooting_reach",
  "falling",
]);

export type PoseComparisonRelation = "repeat" | "different" | "subject_shift" | "unknown";

export interface BurstSelectionOptions {
  /** Minimum player sharpness gate used for safety floors (default: 50). */
  minSharpnessGate?: number;
  /** Optional diagnostic callback invoked once per sub-burst group. */
  onGroupDecision?: (decision: BurstSelectionDecision) => void;
}

export interface BurstCandidateQuality {
  index: number;
  controlRank: number;
  photoId: string;
  focus: number | null;
  focusEffective: number | null;
  action: number | null;
  framing: number | null;
  face: number | null;
  light: number | null;
  quality: number | null;
  hasDefect: boolean;
  defectReasons: string[];
  usable: boolean;
  unusableReason?: string;
}

export interface PoseComparisonResult {
  relation: PoseComparisonRelation;
  sameSubject: boolean;
  subjectShift: boolean;
  distance: number | null;
  sharedJointCount: number;
  boxIoU: number | null;
  torsoLengthRatio: number | null;
  abstainReason?: string;
}

export interface BurstCandidateTrace {
  index: number;
  controlRank: number;
  photoId: string;
  quality: BurstCandidateQuality;
  comparisonToLeader: PoseComparisonResult | null;
  distinctnessBonus: number;
  isRepeat: boolean;
  combinedScore: number | null;
  eligibleForSwap: boolean;
  rejectionReason?: string;
}

export interface BurstSelectionTrace {
  controlLeaderQuality: BurstCandidateQuality | null;
  selectedLeaderQuality: BurstCandidateQuality | null;
  runnerUpQuality: BurstCandidateQuality | null;
  leaderVsRunnerUp: PoseComparisonResult | null;
  candidates: BurstCandidateTrace[];
}

export interface BurstSelectionDecision {
  burstId: string;
  policy: BurstSelectionPolicy;
  controlLeaderIndex: number | null;
  leaderIndex: number | null;
  keptIndices: number[];
  controlKeptIndices: number[];
  proposedKeptIndices: number[];
  /** All eligible indices ordered so `[0..k-1]` are kept survivors and `[0]` is leader. */
  orderedEligibleIndices: number[];
  leaderSwap: { outIndex: number; inIndex: number } | null;
  runnerUpSwap: { outIndex: number; inIndex: number } | null;
  reason: BurstDecisionReason;
  trace: BurstSelectionTrace;
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function clamp100(value: number): number {
  return clamp(value, 0, 100);
}

function isScore0100(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 100;
}

function isValidBox(box: BoundingBoxNormalized | null | undefined): box is BoundingBoxNormalized {
  if (!box) return false;
  const { x1, y1, x2, y2 } = box;
  return (
    Number.isFinite(x1) &&
    Number.isFinite(y1) &&
    Number.isFinite(x2) &&
    Number.isFinite(y2) &&
    x1 >= 0 &&
    y1 >= 0 &&
    x2 <= 1 &&
    y2 <= 1 &&
    x2 > x1 &&
    y2 > y1
  );
}

function isValidKeypoint(
  keypoints: readonly Keypoint2D[] | null | undefined,
  index: number,
  minScore = MIN_KEYPOINT_CONFIDENCE,
): Keypoint2D | null {
  if (!keypoints || index < 0 || index >= keypoints.length) return null;
  const kp = keypoints[index];
  if (!kp) return null;
  if (
    !Number.isFinite(kp.x) ||
    !Number.isFinite(kp.y) ||
    !Number.isFinite(kp.score) ||
    kp.x < 0 ||
    kp.x > 1 ||
    kp.y < 0 ||
    kp.y > 1 ||
    kp.score < minScore ||
    kp.score > 1
  ) {
    return null;
  }
  return kp;
}

export function hasManualPlayerAssignment(photo: PhotoRecord): boolean {
  return Boolean(photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim());
}

export function hasOperatorPin(photo: PhotoRecord): boolean {
  return (
    photo.operatorDecision === "pick" ||
    photo.starRating > 0 ||
    hasManualPlayerAssignment(photo)
  );
}

function hasConflictingJerseyColors(a: PhotoRecord, b: PhotoRecord): boolean {
  const colorA = a.layer2?.jerseyColor ?? null;
  const colorB = b.layer2?.jerseyColor ?? null;
  return Boolean(colorA && colorB && colorA !== colorB);
}

/**
 * Computes control-ordered eligible indices for a single chronological burst group.
 */
export function getControlEligibleIndices(
  group: readonly PhotoRecord[],
  minSharpnessGate?: number,
): number[] {
  const eligibleIndices: number[] = [];
  for (let i = 0; i < group.length; i += 1) {
    const frame = group[i]!;
    if (
      hasPreview(frame) &&
      frame.layer2 &&
      frame.operatorDecision !== "reject" &&
      !isPhotoBlurry(frame, minSharpnessGate)
    ) {
      eligibleIndices.push(i);
    }
  }

  eligibleIndices.sort((idxA, idxB) => {
    const a = group[idxA]!;
    const b = group[idxB]!;
    const focusDiff = (measuredPlayerSharpness(b) ?? -1) - (measuredPlayerSharpness(a) ?? -1);
    if (focusDiff !== 0) return focusDiff;
    const posedDiff = Number(Boolean(b.layer2?.playerCount)) - Number(Boolean(a.layer2?.playerCount));
    if (posedDiff !== 0) return posedDiff;
    const techDiff = (b.layer1?.technicalQuality ?? 0) - (a.layer1?.technicalQuality ?? 0);
    if (Math.abs(techDiff) > 1e-6) return techDiff;
    return idxA - idxB;
  });

  return eligibleIndices;
}

/**
 * Measures within-burst hockey-aesthetic candidate quality `Q` (0..100) using only
 * Layer 1 + Layer 2 signals available at burst-grouping time:
 * - Effective player focus (40%, full slope up to 80, soft saturation 80..100 so tack-sharp
 *   plateaus are decided by hockey aesthetics without ever trading sharpness for blur)
 * - Hockey pose drama, movement & ice-spray/panning motion (24%)
 * - Frontal face & visible eyes behind cage (18%)
 * - Cinematographic hockey framing (`whole_body`/`portrait_closeup` vs `distant_wide`/`awkward_crop`) (13%)
 * - Arena player lighting/exposure (5%)
 * Plus defect penalties for `back_focused`, foreground obstruction, and configured opponent jersey.
 */
export function evaluateBurstCandidateQuality(
  photo: PhotoRecord,
  index = 0,
  controlRank = 0,
): BurstCandidateQuality {
  const l1 = photo.layer1;
  const l2 = photo.layer2;
  const focus = measuredPlayerSharpness(photo);
  const defectReasons: string[] = [];

  const fail = (unusableReason: string): BurstCandidateQuality => ({
    index,
    controlRank,
    photoId: photo.id,
    focus: isScore0100(focus) ? focus : null,
    focusEffective: null,
    action: null,
    framing: null,
    face: null,
    light: null,
    quality: null,
    hasDefect: true,
    defectReasons: [...defectReasons, unusableReason],
    usable: false,
    unusableReason,
  });

  if (!l2) return fail("missing_layer2");
  if (!isScore0100(focus)) return fail("invalid_focus");

  // Soft saturation above 80: 0..80 is full slope, 80..100 tapers at 0.45x (normalized to 0..100).
  const focusEffective =
    focus <= 80 ? (focus / 89) * 100 : ((80 + (focus - 80) * 0.45) / 89) * 100;

  let penalty = 0;
  if (l2.playerFocusQuality === "back_focused") {
    defectReasons.push("back_focused");
    penalty += 14;
  }
  if (l2.framingType === "awkward_crop") {
    defectReasons.push("awkward_crop");
  } else if (l2.framingType === "no_subject") {
    defectReasons.push("no_subject");
  }
  const occlusion = assessPrimaryOcclusion(l2);
  if (occlusion.severity >= 0.4) {
    defectReasons.push("primary_occluded");
  }
  penalty += 16 * occlusion.severity;
  if (isMainPlayerOpponentByJersey(photo)) {
    defectReasons.push("opponent_jersey");
    penalty += 12;
  }

  const rawObs = l1?.foregroundObstructionRatio;
  if (typeof rawObs === "number" && Number.isFinite(rawObs) && rawObs >= 0 && rawObs <= 1) {
    if (rawObs >= MAX_CLEAN_OBSTRUCTION_RATIO) {
      defectReasons.push("foreground_obstruction");
    }
    if (rawObs > 0.15) {
      penalty += (rawObs - 0.15) * 40;
    }
  }

  // 1. Hockey action & pose aesthetics (0..100)
  const rawMovement = isScore0100(l2.poseMovementScore) ? l2.poseMovementScore : 50;
  let poseTerm = rawMovement;
  if (isScore0100(l2.poseAestheticScore)) {
    if (l2.framingType === "portrait_closeup" && l2.eyesVisible) {
      // Expressive close-ups lack legs in frame; preserve portrait merit.
      poseTerm = Math.max(68, 0.5 * l2.poseAestheticScore + 0.5 * rawMovement);
    } else {
      poseTerm = 0.6 * l2.poseAestheticScore + 0.4 * rawMovement;
    }
  }
  const opticalMotion = isScore0100(l1?.opticalMotionScore) ? l1!.opticalMotionScore : poseTerm;
  const action = clamp100(0.8 * poseTerm + 0.2 * opticalMotion);

  // 2. Face & visible eyes behind cage (0..100)
  let face = isScore0100(l2.faceEyeScore) ? l2.faceEyeScore : 50;
  if (l2.eyesVisible && l2.faceOrientation === "frontal") {
    face = clamp100(face + 6);
  } else if (l2.eyesVisible && l2.faceOrientation === "three_quarter") {
    face = clamp100(face + 3);
  }

  // 3. Cinematographic hockey framing (0..100)
  let framing = isScore0100(l2.framingScore) ? l2.framingScore : 50;
  switch (l2.framingType) {
    case "whole_body":
    case "portrait_closeup":
      framing = clamp100(framing + 4);
      if (framing >= 50) {
        framing = Math.max(framing, 72);
      }
      break;
    case "three_quarter":
      break;
    case "distant_wide":
      framing = clamp100(framing - 12);
      break;
    case "awkward_crop":
      framing = clamp100(framing - 22);
      break;
    case "no_subject":
      framing = clamp100(framing - 30);
      break;
  }

  // 4. Arena lighting & exposure (0..100)
  const rawExposure = effectiveExposureScore(photo);
  const light = isScore0100(rawExposure) ? rawExposure : 70;

  const quality = clamp100(
    0.4 * focusEffective +
      0.24 * action +
      0.18 * face +
      0.13 * framing +
      0.05 * light -
      penalty,
  );

  return {
    index,
    controlRank,
    photoId: photo.id,
    focus,
    focusEffective,
    action,
    framing,
    face,
    light,
    quality,
    hasDefect: defectReasons.length > 0,
    defectReasons,
    usable: true,
  };
}

interface NormalizedTorsoFrame {
  width: number;
  height: number;
  midX: number;
  midY: number;
  length: number;
  keypoints: readonly Keypoint2D[];
}

function extractTorsoFrame(photo: PhotoRecord): { frame: NormalizedTorsoFrame | null; reason?: string } {
  const l1 = photo.layer1;
  const l2 = photo.layer2;
  if (!l2) return { frame: null, reason: "missing_layer2" };

  const width = l1 && Number.isFinite(l1.width) && l1.width > 0 ? l1.width : 1500;
  const height = l1 && Number.isFinite(l1.height) && l1.height > 0 ? l1.height : 1000;
  const kps = l2.primaryKeypoints;
  if (!kps || kps.length < 17) return { frame: null, reason: "missing_keypoints" };

  for (const idx of TORSO_KEYPOINTS) {
    if (!isValidKeypoint(kps, idx, MIN_KEYPOINT_CONFIDENCE)) {
      return { frame: null, reason: "missing_torso_keypoints" };
    }
  }

  const torso = locateTorso(kps, width, height);
  if (!torso || !Number.isFinite(torso.length) || torso.length <= 0) {
    return { frame: null, reason: "locate_torso_failed" };
  }

  return {
    frame: {
      width,
      height,
      midX: (torso.top.x + torso.bottom.x) / 2,
      midY: (torso.top.y + torso.bottom.y) / 2,
      length: torso.length,
      keypoints: kps,
    },
  };
}

/**
 * Compares the primary player's pose between two burst frames across both single-player
 * and multi-player hockey scenes using pixel-aspect-corrected torso-normalized limb distance.
 */
export function compareBurstPoses(
  leader: PhotoRecord,
  other: PhotoRecord,
): PoseComparisonResult {
  const l2A = leader.layer2;
  const l2B = other.layer2;
  const unknown = (
    abstainReason: string,
    partial?: Partial<Pick<PoseComparisonResult, "distance" | "sharedJointCount" | "boxIoU" | "torsoLengthRatio">>,
  ): PoseComparisonResult => ({
    relation: "unknown",
    sameSubject: false,
    subjectShift: false,
    distance: partial?.distance ?? null,
    sharedJointCount: partial?.sharedJointCount ?? 0,
    boxIoU: partial?.boxIoU ?? null,
    torsoLengthRatio: partial?.torsoLengthRatio ?? null,
    abstainReason,
  });

  if (!l2A || !l2B) {
    return unknown("missing_layer2");
  }
  if (l2A.fallbackReason || l2B.fallbackReason) {
    return unknown("fallback_pose");
  }

  const validBoxA = isValidBox(l2A.primarySubjectBox);
  const validBoxB = isValidBox(l2B.primarySubjectBox);
  const boxIoU =
    validBoxA && validBoxB
      ? computeBoxIoU(l2A.primarySubjectBox!, l2B.primarySubjectBox!)
      : null;

  if (boxIoU === null) {
    return unknown("missing_subject_box");
  }

  const multiPlayer = l2A.playerCount >= 2 || l2B.playerCount >= 2;

  // In multi-player hockey bursts, a very low box IoU indicates the primary subject shifted
  // cleanly to a different skater/goalie on ice — a visually distinct moment rather than a repeat.
  if (multiPlayer && boxIoU < MAX_SUBJECT_SHIFT_IOU) {
    return {
      relation: "subject_shift",
      sameSubject: false,
      subjectShift: true,
      distance: null,
      sharedJointCount: 0,
      boxIoU,
      torsoLengthRatio: null,
    };
  }

  if (
    hasConflictingJerseyColors(leader, other) &&
    boxIoU < JERSEY_CONFLICT_IOU_EXEMPTION
  ) {
    return unknown("jersey_color_conflict", { boxIoU });
  }

  if (boxIoU + EPS < MIN_SAME_SUBJECT_IOU) {
    return unknown("low_box_iou", { boxIoU });
  }

  const torsoA = extractTorsoFrame(leader);
  if (!torsoA.frame) {
    return unknown(torsoA.reason ?? "missing_torso_keypoints", { boxIoU });
  }
  const torsoB = extractTorsoFrame(other);
  if (!torsoB.frame) {
    return unknown(torsoB.reason ?? "missing_torso_keypoints", { boxIoU });
  }

  const torsoLengthRatio =
    Math.max(torsoA.frame.length, torsoB.frame.length) /
    Math.min(torsoA.frame.length, torsoB.frame.length);
  if (!Number.isFinite(torsoLengthRatio) || torsoLengthRatio - EPS > MAX_TORSO_SCALE_RATIO) {
    return unknown("torso_scale_mismatch", { boxIoU, torsoLengthRatio });
  }

  const displacements: number[] = [];
  for (const jointIdx of LIMB_KEYPOINTS) {
    const kpA = isValidKeypoint(torsoA.frame.keypoints, jointIdx, MIN_KEYPOINT_CONFIDENCE);
    const kpB = isValidKeypoint(torsoB.frame.keypoints, jointIdx, MIN_KEYPOINT_CONFIDENCE);
    if (!kpA || !kpB) continue;

    const rxA = (kpA.x * torsoA.frame.width - torsoA.frame.midX) / torsoA.frame.length;
    const ryA = (kpA.y * torsoA.frame.height - torsoA.frame.midY) / torsoA.frame.length;
    const rxB = (kpB.x * torsoB.frame.width - torsoB.frame.midX) / torsoB.frame.length;
    const ryB = (kpB.y * torsoB.frame.height - torsoB.frame.midY) / torsoB.frame.length;
    displacements.push(Math.hypot(rxA - rxB, ryA - ryB));
  }

  const sharedJointCount = displacements.length;
  if (sharedJointCount < MIN_SHARED_JOINTS) {
    return unknown("insufficient_shared_joints", {
      sharedJointCount,
      boxIoU,
      torsoLengthRatio,
    });
  }

  // 2nd-largest limb displacement: sensitive to hockey stick reach / stride kick / arm raise
  // while rejecting single-joint keypoint glitches.
  displacements.sort((a, b) => b - a);
  const distance = displacements[1]!;

  if (distance + EPS >= POSE_DISTINCT_MIN_DISTANCE) {
    return {
      relation: "different",
      sameSubject: true,
      subjectShift: false,
      distance,
      sharedJointCount,
      boxIoU,
      torsoLengthRatio,
    };
  }

  if (distance - EPS <= POSE_REPEAT_MAX_DISTANCE) {
    return {
      relation: "repeat",
      sameSubject: true,
      subjectShift: false,
      distance,
      sharedJointCount,
      boxIoU,
      torsoLengthRatio,
    };
  }

  return {
    relation: "unknown",
    sameSubject: true,
    subjectShift: false,
    distance,
    sharedJointCount,
    boxIoU,
    torsoLengthRatio,
    abstainReason: "intermediate_distance",
  };
}

interface PairDistinctnessEval {
  bonus: number;
  isRepeat: boolean;
  comparison: PoseComparisonResult;
  diffArch: boolean;
  faceBreakthrough: boolean;
  framingContrast: boolean;
}

function evaluatePairDistinctness(
  group: readonly PhotoRecord[],
  selectedIdx: number,
  candidateIdx: number,
): PairDistinctnessEval {
  const s = group[selectedIdx]!;
  const x = group[candidateIdx]!;
  const comparison = compareBurstPoses(s, x);
  const gap = Math.abs(candidateIdx - selectedIdx);

  const archS = s.layer2?.poseArchetype ?? "unknown";
  const archX = x.layer2?.poseArchetype ?? "unknown";
  const diffArch = archS !== archX && archS !== "unknown" && archX !== "unknown";

  const faceBreakthrough =
    (s.layer2?.faceOrientation === "away" || !s.layer2?.eyesVisible) &&
    Boolean(
      x.layer2?.eyesVisible &&
        (x.layer2?.faceOrientation === "frontal" || x.layer2?.faceOrientation === "three_quarter"),
    );

  const framingContrast =
    (s.layer2?.framingType === "whole_body" &&
      x.layer2?.framingType === "portrait_closeup" &&
      Boolean(x.layer2?.eyesVisible)) ||
    (s.layer2?.framingType === "portrait_closeup" && x.layer2?.framingType === "whole_body");

  let bonus = 0;
  let isRepeat = false;

  if (comparison.sameSubject && comparison.distance !== null) {
    if (
      comparison.distance <= POSE_REPEAT_MAX_DISTANCE &&
      !diffArch &&
      !faceBreakthrough &&
      !framingContrast
    ) {
      isRepeat = true;
      bonus -= 10;
    } else if (
      gap === 1 &&
      comparison.distance < POSE_DISTINCT_MIN_DISTANCE &&
      !diffArch &&
      !faceBreakthrough &&
      !framingContrast
    ) {
      isRepeat = true;
      bonus -= 6;
    } else if (comparison.distance >= POSE_DISTINCT_MIN_DISTANCE) {
      bonus += Math.min(7.5, 2.5 + (comparison.distance - POSE_DISTINCT_MIN_DISTANCE) * 10);
    } else if (comparison.distance > POSE_REPEAT_MAX_DISTANCE) {
      bonus += 1.5;
    }
  } else if (comparison.subjectShift) {
    bonus += 4.5;
  } else {
    // Fallback when pose keypoints are missing/unreliable: mild temporal spacing preference.
    if (gap === 1 && !diffArch && !faceBreakthrough && !framingContrast) {
      isRepeat = true;
      bonus -= 4;
    } else if (gap >= 2) {
      bonus += 2;
    }
  }

  // Hockey-moment variety bonuses (applied cleanly without a gap>=2 cliff).
  if (
    diffArch &&
    (comparison.distance === null ||
      comparison.distance >= 0.15 ||
      comparison.subjectShift ||
      gap >= 2)
  ) {
    bonus += HIGH_DRAMA_ARCHETYPES.has(archX) ? 3.5 : 2;
  }
  if (faceBreakthrough) {
    bonus += 4;
  }
  if (framingContrast) {
    bonus += 3;
  }
  if (comparison.sameSubject && !diffArch && gap >= 2 && !isRepeat) {
    bonus += 0.5;
  }

  return {
    bonus,
    isRepeat,
    comparison,
    diffArch,
    faceBreakthrough,
    framingContrast,
  };
}

function hasStrongDistinctnessEvidence(
  group: readonly PhotoRecord[],
  candidateIdx: number,
  pair: PairDistinctnessEval,
): boolean {
  if (pair.isRepeat) return false;
  if (
    pair.comparison.sameSubject &&
    pair.comparison.distance !== null &&
    pair.comparison.distance >= SLOT2_DISTINCT_MIN_DISTANCE
  ) {
    return true;
  }
  if (pair.comparison.subjectShift) return true;
  if (pair.faceBreakthrough || pair.framingContrast) return true;
  const archCand = group[candidateIdx]!.layer2?.poseArchetype ?? "unknown";
  if (
    pair.diffArch &&
    HIGH_DRAMA_ARCHETYPES.has(archCand) &&
    (pair.comparison.distance === null || pair.comparison.distance >= POSE_REPEAT_MAX_DISTANCE)
  ) {
    return true;
  }
  if (
    pair.diffArch &&
    pair.comparison.sameSubject &&
    pair.comparison.distance !== null &&
    pair.comparison.distance >= POSE_DISTINCT_MIN_DISTANCE
  ) {
    return true;
  }
  return false;
}

/**
 * Pure burst survival selector for one chronological burst group.
 * Supports `"control"`, `"shadow"`, and `"distinct-v1"` (hockey-aesthetic + multi-player pose distinctness).
 * Never mutates input `PhotoRecord` objects.
 */
export function selectBurstSurvivors(
  group: readonly PhotoRecord[],
  controlEligibleIndices: readonly number[],
  effectiveLimit: number,
  policy: BurstSelectionPolicy = "distinct-v1",
  options: BurstSelectionOptions = {},
): BurstSelectionDecision {
  const kSurvivors = Math.max(1, Math.floor(effectiveLimit));
  const minSharpnessGate = options.minSharpnessGate ?? DEFAULT_PORTFOLIO_CONFIG.minSharpnessGate;
  const burstId = group[0]?.burstId ?? "burst_0000";
  const controlKeptIndices = controlEligibleIndices.slice(0, kSurvivors);
  const controlLeaderIndex = controlEligibleIndices[0] ?? null;

  const emptyTrace: BurstSelectionTrace = {
    controlLeaderQuality: null,
    selectedLeaderQuality: null,
    runnerUpQuality: null,
    leaderVsRunnerUp: null,
    candidates: [],
  };

  const finalize = (decision: BurstSelectionDecision): BurstSelectionDecision => {
    options.onGroupDecision?.(decision);
    return decision;
  };

  const keepControl = (
    reason: BurstDecisionReason,
    trace: BurstSelectionTrace = emptyTrace,
  ): BurstSelectionDecision =>
    finalize({
      burstId,
      policy,
      controlLeaderIndex,
      leaderIndex: controlLeaderIndex,
      keptIndices: controlKeptIndices,
      controlKeptIndices,
      proposedKeptIndices: controlKeptIndices,
      orderedEligibleIndices: [...controlEligibleIndices],
      leaderSwap: null,
      runnerUpSwap: null,
      reason,
      trace,
    });

  if (controlEligibleIndices.length <= 1) {
    return keepControl("outside_scope");
  }

  if (policy === "control") {
    return keepControl("control_policy");
  }

  const qualities = new Map<number, BurstCandidateQuality>();
  for (let rank = 0; rank < controlEligibleIndices.length; rank += 1) {
    const idx = controlEligibleIndices[rank]!;
    qualities.set(idx, evaluateBurstCandidateQuality(group[idx]!, idx, rank));
  }

  // Step 1: Select Burst Leader (slot 1) with strict sharpness safety + hockey-aesthetic promotion.
  const focusLeaderIdx = controlEligibleIndices[0]!;
  const focusLeaderQ = qualities.get(focusLeaderIdx)!;
  let leaderIdx = focusLeaderIdx;
  let bestLeaderQ = focusLeaderQ.quality ?? -Infinity;

  if (
    !hasOperatorPin(group[focusLeaderIdx]!) &&
    focusLeaderQ.usable &&
    focusLeaderQ.focus !== null &&
    focusLeaderQ.quality !== null
  ) {
    const minLeaderFocus = Math.max(60, minSharpnessGate + 8);
    for (let pos = 1; pos < controlEligibleIndices.length; pos += 1) {
      const candIdx = controlEligibleIndices[pos]!;
      const candQ = qualities.get(candIdx)!;
      if (!candQ.usable || candQ.quality === null || candQ.focus === null || candQ.hasDefect) {
        continue;
      }
      if (candQ.focus + EPS < minLeaderFocus) continue;

      const maxFocusDrop = focusLeaderQ.hasDefect || candQ.focus >= 82 ? 12 : 8;
      if (candQ.focus + EPS < focusLeaderQ.focus - maxFocusDrop) continue;

      const focusNearTie = Math.abs(focusLeaderQ.focus - candQ.focus) <= 1.5;
      const requiredGain = focusLeaderQ.hasDefect ? 0.5 : focusNearTie ? 2.0 : 3.5;

      if (candQ.quality >= focusLeaderQ.quality + requiredGain - EPS && candQ.quality > bestLeaderQ + EPS) {
        bestLeaderQ = candQ.quality;
        leaderIdx = candIdx;
      }
    }
  }

  const leaderSwap =
    leaderIdx !== focusLeaderIdx ? { outIndex: focusLeaderIdx, inIndex: leaderIdx } : null;
  const selected: number[] = [leaderIdx];
  const remaining = controlEligibleIndices.filter((idx) => idx !== leaderIdx);

  if (kSurvivors <= 1 || remaining.length === 0) {
    const proposedOrdered = [...selected, ...remaining];
    const proposedKeptIndices = proposedOrdered.slice(0, kSurvivors);
    const trace: BurstSelectionTrace = {
      controlLeaderQuality: focusLeaderQ,
      selectedLeaderQuality: qualities.get(leaderIdx) ?? null,
      runnerUpQuality: null,
      leaderVsRunnerUp: null,
      candidates: [],
    };
    const isShadow = policy === "shadow";
    return finalize({
      burstId,
      policy,
      controlLeaderIndex,
      leaderIndex: isShadow ? controlLeaderIndex : leaderIdx,
      keptIndices: isShadow ? controlKeptIndices : proposedKeptIndices,
      controlKeptIndices,
      proposedKeptIndices,
      orderedEligibleIndices: isShadow ? [...controlEligibleIndices] : proposedOrdered,
      leaderSwap,
      runnerUpSwap: null,
      reason: leaderSwap ? "hockey_aesthetic" : "outside_scope",
      trace,
    });
  }

  // Step 2: Greedily select slots 2..k maximizing hockey aesthetics + min distinctness
  // relative to all already-selected survivors, bounded by sharpness and defect safety gates.
  // Any operator-pinned member of controlKeptIndices is guaranteed a surviving slot.
  const controlKeptSet = new Set(controlKeptIndices);
  let slot2Comparison: PoseComparisonResult | null = null;
  let slot2RunnerUpQuality: BurstCandidateQuality | null = null;
  let slot2RepeatDetected = false;
  let slot2RepeatResolved = false;
  let slot2OperatorProtected = false;
  let runnerUpSwap: { outIndex: number; inIndex: number } | null = null;
  let additionalSlotSwapped = false;
  let additionalSlotRepeatSwapped = false;
  const slot2Traces: BurstCandidateTrace[] = [];

  const targetCount = Math.min(kSurvivors, controlEligibleIndices.length);
  while (selected.length < targetCount && remaining.length > 0) {
    const isSlot2 = selected.length === 1;
    const slotsLeft = targetCount - selected.length;
    const remainingPinnedControl = remaining.filter(
      (idx) => controlKeptSet.has(idx) && hasOperatorPin(group[idx]!),
    );

    // Reserve remaining slots whenever needed so no pinned control survivor can be evicted.
    if (remainingPinnedControl.length >= slotsLeft) {
      const pinnedIdx = remainingPinnedControl[0]!;
      if (isSlot2) {
        slot2RunnerUpQuality = qualities.get(pinnedIdx)!;
        slot2Comparison = compareBurstPoses(group[leaderIdx]!, group[pinnedIdx]!);
        slot2OperatorProtected = true;
      }
      selected.push(pinnedIdx);
      const removePos = remaining.indexOf(pinnedIdx);
      if (removePos >= 0) remaining.splice(removePos, 1);
      continue;
    }

    const focusNextIdx = remaining[0]!;
    const focusNextQ = qualities.get(focusNextIdx)!;

    if (isSlot2) {
      slot2RunnerUpQuality = focusNextQ;
    }

    if (hasOperatorPin(group[focusNextIdx]!)) {
      if (isSlot2) {
        slot2Comparison = compareBurstPoses(group[leaderIdx]!, group[focusNextIdx]!);
        slot2OperatorProtected = true;
      }
      selected.push(focusNextIdx);
      remaining.shift();
      continue;
    }

    const evalCandidate = (candIdx: number) => {
      let minBonus = Infinity;
      let anyRepeat = false;
      let strongDistinctFromAll = true;
      let comparisonToLeader: PoseComparisonResult | null = null;
      for (let s = 0; s < selected.length; s += 1) {
        const pair = evaluatePairDistinctness(group, selected[s]!, candIdx);
        if (s === 0) comparisonToLeader = pair.comparison;
        if (pair.bonus < minBonus) minBonus = pair.bonus;
        if (pair.isRepeat) anyRepeat = true;
        if (!hasStrongDistinctnessEvidence(group, candIdx, pair)) {
          strongDistinctFromAll = false;
        }
      }
      const q = qualities.get(candIdx)!;
      const combinedScore = q.quality !== null ? q.quality + minBonus : null;
      return {
        idx: candIdx,
        q,
        bonus: minBonus,
        isRepeat: anyRepeat,
        strongDistinctFromAll,
        combinedScore,
        comparisonToLeader,
      };
    };

    const baseline = evalCandidate(focusNextIdx);
    if (isSlot2) {
      slot2Comparison = baseline.comparisonToLeader;
      slot2RepeatDetected = baseline.isRepeat;
    }

    let best = baseline;
    const baselineFocus = focusNextQ.focus ?? 0;

    for (let pos = 1; pos < remaining.length; pos += 1) {
      const candIdx = remaining[pos]!;
      const candQ = qualities.get(candIdx)!;
      const recordTrace = isSlot2;

      if (!candQ.usable || candQ.quality === null || candQ.focus === null) {
        if (recordTrace) {
          slot2Traces.push({
            index: candIdx,
            controlRank: candQ.controlRank,
            photoId: candQ.photoId,
            quality: candQ,
            comparisonToLeader: null,
            distinctnessBonus: 0,
            isRepeat: false,
            combinedScore: null,
            eligibleForSwap: false,
            rejectionReason: candQ.unusableReason ?? "unusable_quality",
          });
        }
        continue;
      }

      // Compare defects individually: never introduce a defect not already present on the baseline.
      const introducedDefect = candQ.defectReasons.find(
        (defect) => !focusNextQ.defectReasons.includes(defect),
      );
      if (introducedDefect !== undefined) {
        if (recordTrace) {
          slot2Traces.push({
            index: candIdx,
            controlRank: candQ.controlRank,
            photoId: candQ.photoId,
            quality: candQ,
            comparisonToLeader: null,
            distinctnessBonus: 0,
            isRepeat: false,
            combinedScore: null,
            eligibleForSwap: false,
            rejectionReason: introducedDefect,
          });
        }
        continue;
      }

      const removesDefect = focusNextQ.defectReasons.some(
        (defect) => !candQ.defectReasons.includes(defect),
      );
      const evaluated = evalCandidate(candIdx);
      const resolvesRepeat = baseline.isRepeat && !evaluated.isRepeat;
      const maxDrop = removesDefect
        ? 14
        : resolvesRepeat
          ? candQ.focus >= 82
            ? 12
            : 10
          : candQ.focus >= 82
            ? 10
            : 8;

      if (candQ.focus + EPS < Math.max(minSharpnessGate, baselineFocus - maxDrop)) {
        if (recordTrace) {
          slot2Traces.push({
            index: candIdx,
            controlRank: candQ.controlRank,
            photoId: candQ.photoId,
            quality: candQ,
            comparisonToLeader: evaluated.comparisonToLeader,
            distinctnessBonus: evaluated.bonus,
            isRepeat: evaluated.isRepeat,
            combinedScore: evaluated.combinedScore,
            eligibleForSwap: false,
            rejectionReason: "below_focus_margin",
          });
        }
        continue;
      }

      const requiredMargin = !resolvesRepeat && !removesDefect ? 1.5 : 0.01;
      const beatsBaseline =
        evaluated.combinedScore !== null &&
        baseline.combinedScore !== null &&
        evaluated.combinedScore >= baseline.combinedScore + requiredMargin - EPS;

      if (recordTrace) {
        slot2Traces.push({
          index: candIdx,
          controlRank: candQ.controlRank,
          photoId: candQ.photoId,
          quality: candQ,
          comparisonToLeader: evaluated.comparisonToLeader,
          distinctnessBonus: evaluated.bonus,
          isRepeat: evaluated.isRepeat,
          combinedScore: evaluated.combinedScore,
          eligibleForSwap: beatsBaseline,
          rejectionReason: beatsBaseline ? undefined : "below_combined_score",
        });
      }

      if (
        beatsBaseline &&
        evaluated.combinedScore !== null &&
        (best.combinedScore === null || evaluated.combinedScore > best.combinedScore + EPS)
      ) {
        best = evaluated;
      }
    }

    if (best.idx !== focusNextIdx) {
      const resolvedRepeat = baseline.isRepeat && !best.isRepeat;
      if (isSlot2) {
        runnerUpSwap = { outIndex: focusNextIdx, inIndex: best.idx };
        slot2RepeatResolved = resolvedRepeat;
      } else {
        additionalSlotSwapped = true;
        if (resolvedRepeat) {
          additionalSlotRepeatSwapped = true;
        }
      }
    }

    // Under distinct-v1's default 1-or-2-at-most mode (k=2), prefer 1 survivor per burst
    // and only admit a 2nd survivor when it is operator-pinned or shows concrete distinctness
    // within leader sharpness and quality bounds.
    const leaderQ = qualities.get(leaderIdx)!;
    const isPinnedBest = hasOperatorPin(group[best.idx]!);
    if (isSlot2 && kSurvivors === 2 && !isPinnedBest) {
      const introducesLeaderDefect = best.q.defectReasons.some(
        (defect) => !leaderQ.defectReasons.includes(defect),
      );
      const meetsLeaderFocus =
        best.q.focus !== null &&
        leaderQ.focus !== null &&
        best.q.focus + EPS >= Math.max(minSharpnessGate, leaderQ.focus - SLOT2_MAX_FOCUS_DROP);
      const meetsLeaderQuality =
        best.q.quality !== null &&
        leaderQ.quality !== null &&
        best.q.quality + EPS >= leaderQ.quality - SLOT2_MAX_QUALITY_DROP;
      const earnsSlot2 =
        best.q.usable &&
        !best.isRepeat &&
        !introducesLeaderDefect &&
        meetsLeaderFocus &&
        meetsLeaderQuality &&
        best.strongDistinctFromAll;

      if (!earnsSlot2) {
        if (runnerUpSwap && runnerUpSwap.inIndex === best.idx) {
          runnerUpSwap = null;
          slot2RepeatResolved = false;
        }
        break;
      }
    }

    selected.push(best.idx);
    const removePos = remaining.indexOf(best.idx);
    if (removePos >= 0) remaining.splice(removePos, 1);
  }

  const proposedOrdered = [...selected, ...remaining];
  const proposedKeptIndices = selected.slice(0, kSurvivors);

  let reason: BurstDecisionReason;
  if (slot2RepeatResolved || additionalSlotRepeatSwapped) {
    reason = "different_pose";
  } else if (leaderSwap || runnerUpSwap || additionalSlotSwapped) {
    reason = "hockey_aesthetic";
  } else if (slot2OperatorProtected) {
    reason = "operator_protected";
  } else if (controlEligibleIndices.length < 3) {
    reason = "outside_scope";
  } else if (slot2RepeatDetected) {
    reason = "no_safe_alternative";
  } else {
    reason = "not_repeat";
  }

  const trace: BurstSelectionTrace = {
    controlLeaderQuality: focusLeaderQ,
    selectedLeaderQuality: qualities.get(leaderIdx) ?? null,
    runnerUpQuality: slot2RunnerUpQuality,
    leaderVsRunnerUp: slot2Comparison,
    candidates: slot2Traces,
  };

  const isShadow = policy === "shadow";
  return finalize({
    burstId,
    policy,
    controlLeaderIndex,
    leaderIndex: isShadow ? controlLeaderIndex : leaderIdx,
    keptIndices: isShadow ? controlKeptIndices : proposedKeptIndices,
    controlKeptIndices,
    proposedKeptIndices,
    orderedEligibleIndices: isShadow ? [...controlEligibleIndices] : proposedOrdered,
    leaderSwap,
    runnerUpSwap,
    reason,
    trace,
  });
}
