/**
 * Pure, deterministic player-aware auto-cropping solver for ice hockey photos.
 *
 * Implements the constraint-first "do no harm" composition rules specified in
 * `specs/enhance-auto-crop.md`:
 *   1. Hard eligibility & confidence gates (never crop fallback/team/low-res shots).
 *   2. Anatomical + hockey-equipment safety hull (helmet, skates, gloves, stick, goalie pads).
 *   3. Anti-amputation forbidden joint-cut zones & safe plane snapping.
 *   4. Shot-type fill targets, eye-line placement, directional lead room, and edge cleanliness.
 *   5. Pixel resolution floor (1200x1600) and ISO/sharpness-scaled zoom limits.
 *
 * Zero DOM/Canvas dependencies so it runs identically in Web Workers and Node tests.
 */

import type {
  AutoCropResult,
  BoundingBoxNormalized,
  CandidatePlayerPose,
  CropAggressiveness,
  EnhanceCropMode,
  GroupInteractionCategory,
  GroupSubjectRecord,
  HockeyAction,
  Keypoint2D,
  Layer2PoseAnalysis,
  PanoramicActionAnalysis,
  PanoramicOperatorOverride,
  PhotoRecord,
  SecondaryPlayerBox,
  SmartCropInput,
} from "../types";
import { DEFAULT_CROP_AGGRESSIVENESS } from "../types";
import {
  isActivePanoramicPhoto,
  PANORAMIC_ASPECT_PRESETS,
  PANORAMIC_MIN_ASPECT,
  PANORAMIC_PREFERRED_MAX_ASPECT,
  PANORAMIC_PREFERRED_MIN_ASPECT,
  resolveEffectivePanoramicAction,
} from "./panoramicDetection";

export type CropShotProfile =
  | "portrait"
  | "three_quarter"
  | "full_body"
  | "shooting"
  | "goalie_save"
  | "celebration"
  | "multi_player"
  | "group_portrait"
  | "group_celebration"
  | "two_player_interaction"
  | "three_player_interaction"
  | "panoramic_action";

export type CropSkipReason =
  | "disabled"
  | "no_subject"
  | "fallback_pose"
  | "low_keypoint_confidence"
  | "team_or_wide_group"
  | "below_resolution_floor"
  | "already_well_framed"
  | "no_valid_crop";

export interface CropDecision {
  applied: boolean;
  reason: CropSkipReason | "cropped";
  profile: CropShotProfile | null;
  /** Final normalized crop rectangle in oriented image space (`[0, 1]`). */
  rect: BoundingBoxNormalized;
  /** Hard anatomical + equipment safety hull that was preserved. */
  safetyHull: BoundingBoxNormalized | null;
  /** Directional lead room cue: `-1` (left) .. `+1` (right). */
  leadDirection: number;
  /** Effective linear zoom factor (`min(origW/cropW, origH/cropH)`). */
  zoomFactor: number;
  /** Pixel aspect ratio of the chosen crop. */
  aspectRatio: number;
}

export interface PixelCropRect {
  sx: number;
  sy: number;
  sw: number;
  sh: number;
}

// COCO-17 keypoint indices (matches poseScoring.ts)
const KP_NOSE = 0;
const KP_LEFT_EYE = 1;
const KP_RIGHT_EYE = 2;
const KP_LEFT_EAR = 3;
const KP_RIGHT_EAR = 4;
const KP_LEFT_SHOULDER = 5;
const KP_RIGHT_SHOULDER = 6;
const KP_LEFT_ELBOW = 7;
const KP_RIGHT_ELBOW = 8;
const KP_LEFT_WRIST = 9;
const KP_RIGHT_WRIST = 10;
const KP_LEFT_HIP = 11;
const KP_RIGHT_HIP = 12;
const KP_LEFT_KNEE = 13;
const KP_RIGHT_KNEE = 14;
const KP_LEFT_ANKLE = 15;
const KP_RIGHT_ANKLE = 16;

const MIN_SHORT_EDGE_PX = 1200;
const MIN_LONG_EDGE_PX = 1600;
/** Instagram's official high-res 4:5 portrait feed standard (1080×1350). */
const MIN_PORTRAIT_SHORT_EDGE_PX = 1080;
const MIN_PORTRAIT_LONG_EDGE_PX = 1350;
const INSTAGRAM_PORTRAIT_ASPECT = 0.8; // 4:5 portrait
const KP_CONF = 0.30;
const FULL_FRAME: BoundingBoxNormalized = { x1: 0, y1: 0, x2: 1, y2: 1 };

function resolutionFloorForAspect(
  aspect: number,
  cropAdjustment = 0,
): { shortEdge: number; longEdge: number } {
  const base =
    aspect < 0.95
      ? { shortEdge: MIN_PORTRAIT_SHORT_EDGE_PX, longEdge: MIN_PORTRAIT_LONG_EDGE_PX }
      : { shortEdge: MIN_SHORT_EDGE_PX, longEdge: MIN_LONG_EDGE_PX };
  if (cropAdjustment <= 0) return base;
  // Explicit operator "crop more" relaxes the pixel floor smoothly down to 60%
  // so tighter crops remain available on mid-resolution photos without changing auto defaults.
  const relax = clamp(1 - (cropAdjustment / 100) * 0.40, 0.60, 1);
  return {
    shortEdge: Math.round(base.shortEdge * relax),
    longEdge: Math.round(base.longEdge * relax),
  };
}

const AGGRESSIVENESS_OFFSET: Record<CropAggressiveness, number> = {
  conservative: -0.35,
  balanced: 0,
  aggressive: 0.35,
  very_aggressive: 0.70,
};

export const CROP_AGGRESSIVENESS_DESCRIPTIONS: Record<CropAggressiveness, string> = {
  conservative: "Keeps extra rink context and skips minor trims.",
  balanced: "Default hockey framing with safe helmet, skate, and stick room.",
  aggressive: "Crops tighter onto players with smaller margins and higher zoom.",
  very_aggressive: "Maximum close-up framing with minimal surrounding ice.",
};

/**
 * Clamp a raw per-photo crop adjustment into the canonical integer range `[-100, +100]`.
 */
export function normalizeCropAdjustment(value: number | null | undefined): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return 0;
  return clamp(Math.round(value), -100, 100);
}

/**
 * Compose global cropping aggressiveness and per-photo operator adjustment into a single
 * strictly monotonic tightness scalar `t ∈ [-1.0, +1.35]` (`0` = balanced auto default).
 */
export function resolveEffectiveTightness(
  aggressiveness: CropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
  cropAdjustment = 0,
): number {
  const aggOffset = AGGRESSIVENESS_OFFSET[aggressiveness] ?? 0;
  const op = normalizeCropAdjustment(cropAdjustment) / 100;
  if (op === 0) return aggOffset;
  if (op > 0) {
    return aggOffset + op * (1.35 - aggOffset);
  }
  return aggOffset + op * (aggOffset + 1.0);
}

function adjustTargetsForTightness(targets: ProfileTargets, tightness: number): ProfileTargets {
  if (tightness === 0) return targets;
  if (tightness > 0) {
    const targetFillH = clamp(targets.targetFillH + tightness * 0.16, 0.25, 0.94);
    const minFillH = clamp(targets.minFillH + tightness * 0.14, 0.15, Math.max(0.15, targetFillH - 0.04));
    const maxFillH = clamp(targets.maxFillH + tightness * 0.12, Math.min(0.98, targetFillH + 0.04), 0.98);
    const marginScale = clamp(1 - tightness * 0.45, 0.25, 1);
    return {
      ...targets,
      targetFillH,
      minFillH,
      maxFillH,
      headroomRatio: targets.headroomRatio * marginScale,
      footroomRatio: targets.footroomRatio * marginScale,
      minTrailingRatio: targets.minTrailingRatio * marginScale,
    };
  }
  const loose = -tightness;
  const targetFillH = clamp(targets.targetFillH * (1 - loose * 0.50), 0.18, targets.targetFillH);
  const minFillH = clamp(targets.minFillH * (1 - loose * 0.55), 0.10, targetFillH);
  const maxFillH = clamp(targets.maxFillH * (1 - loose * 0.35), Math.min(0.95, targetFillH + 0.06), 0.95);
  const marginScale = 1 + loose * 0.85;
  return {
    ...targets,
    targetFillH,
    minFillH,
    maxFillH,
    headroomRatio: Math.min(0.28, targets.headroomRatio * marginScale),
    footroomRatio: Math.min(0.24, targets.footroomRatio * marginScale),
    minTrailingRatio: Math.min(0.22, targets.minTrailingRatio * marginScale),
  };
}

interface ForbiddenBand {
  yMin: number;
  yMax: number;
  label: string;
}

interface ProfileTargets {
  targetFillH: number;
  minFillH: number;
  maxFillH: number;
  targetEyeY: number;
  headroomRatio: number;
  footroomRatio: number;
  minTrailingRatio: number;
  preferLandscape: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function clamp01(v: number): number {
  return clamp(v, 0, 1);
}

function kpAt(kps: Keypoint2D[] | null, idx: number): Keypoint2D | null {
  if (!kps || idx < 0 || idx >= kps.length) return null;
  const kp = kps[idx];
  return kp && Number.isFinite(kp.x) && Number.isFinite(kp.y) ? kp : null;
}

function visKp(kps: Keypoint2D[] | null, idx: number, minScore = KP_CONF): Keypoint2D | null {
  const kp = kpAt(kps, idx);
  return kp && kp.score >= minScore ? kp : null;
}

function midpoint(a: Keypoint2D | null, b: Keypoint2D | null): { x: number; y: number } | null {
  if (a && b) return { x: (a.x + b.x) * 0.5, y: (a.y + b.y) * 0.5 };
  if (a) return { x: a.x, y: a.y };
  if (b) return { x: b.x, y: b.y };
  return null;
}

function boxWidth(b: BoundingBoxNormalized): number {
  return Math.max(0, b.x2 - b.x1);
}

function boxHeight(b: BoundingBoxNormalized): number {
  return Math.max(0, b.y2 - b.y1);
}

function boxArea(b: BoundingBoxNormalized): number {
  return boxWidth(b) * boxHeight(b);
}

function boxIoU(a: BoundingBoxNormalized, b: BoundingBoxNormalized): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1);
  if (inter <= 0) return 0;
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

function unionBox(a: BoundingBoxNormalized, b: BoundingBoxNormalized): BoundingBoxNormalized {
  return {
    x1: Math.min(a.x1, b.x1),
    y1: Math.min(a.y1, b.y1),
    x2: Math.max(a.x2, b.x2),
    y2: Math.max(a.y2, b.y2),
  };
}

function expandToPoint(b: BoundingBoxNormalized, x: number, y: number): BoundingBoxNormalized {
  return {
    x1: Math.min(b.x1, clamp01(x)),
    y1: Math.min(b.y1, clamp01(y)),
    x2: Math.max(b.x2, clamp01(x)),
    y2: Math.max(b.y2, clamp01(y)),
  };
}

function skipDecision(
  reason: CropSkipReason,
  imageWidth: number,
  imageHeight: number,
  profile: CropShotProfile | null = null,
  safetyHull: BoundingBoxNormalized | null = null,
  leadDirection = 0,
): CropDecision {
  return {
    applied: false,
    reason,
    profile,
    rect: FULL_FRAME,
    safetyHull,
    leadDirection,
    zoomFactor: 1,
    aspectRatio: imageHeight > 0 ? imageWidth / imageHeight : 1.5,
  };
}

function hasAnyAction(actions: HockeyAction[] | undefined, list: readonly HockeyAction[]): boolean {
  if (!actions || actions.length === 0) return false;
  return actions.some((a) => list.includes(a));
}

/**
 * Find non-referee players actively interacting with the primary subject
 * (same approximate depth and overlapping or within 25% of primary width).
 */
function findInteractingPeers(
  primaryBox: BoundingBoxNormalized,
  others: SecondaryPlayerBox[] | undefined,
): SecondaryPlayerBox[] {
  if (!others || others.length === 0) return [];
  const pW = boxWidth(primaryBox);
  const pH = boxHeight(primaryBox);
  if (pW <= 1e-4 || pH <= 1e-4) return [];

  return others.filter((other) => {
    if (other.isReferee || other.score < 0.30) return false;
    const oH = boxHeight(other.box);
    const oW = boxWidth(other.box);
    if (oH <= 1e-4 || oW <= 1e-4) return false;

    // Require comparable visual scale (same depth plane, not far background bystanders)
    const heightRatio = oH / pH;
    if (heightRatio < 0.65 || heightRatio > 1.55) return false;

    if (boxIoU(primaryBox, other.box) >= 0.08) return true;

    const hGap = Math.max(0, Math.max(primaryBox.x1 - other.box.x2, other.box.x1 - primaryBox.x2));
    const vOverlap =
      Math.max(0, Math.min(primaryBox.y2, other.box.y2) - Math.max(primaryBox.y1, other.box.y1)) /
      Math.min(pH, oH);
    const avgW = (pW + oW) * 0.5;
    return hGap <= 0.25 * avgW && vOverlap >= 0.45;
  });
}

function getActiveGroupSubjects(
  layer2: Layer2PoseAnalysis,
  disableGroupAutoCrop?: boolean,
  manualGroupCategory?: GroupInteractionCategory | null,
  manualExcludedSubjectIds?: string[],
): GroupSubjectRecord[] {
  if (disableGroupAutoCrop) return [];
  const gi = layer2.groupInteraction;
  if (!gi) return [];
  const activeCategory = manualGroupCategory ?? gi.primaryCategory;
  if (activeCategory === "incidental_group" || activeCategory === "unknown") {
    return [];
  }
  const excluded = new Set(manualExcludedSubjectIds ?? []);
  const active =
    excluded.size > 0
      ? gi.subjects.filter((s) => !excluded.has(s.subjectId))
      : gi.subjects;
  if (active.length < 2 || active.length > 3) {
    return [];
  }
  return active;
}

function classifyShotProfile(
  layer2: Layer2PoseAnalysis,
  actions: HockeyAction[] | undefined,
  kps: Keypoint2D[] | null,
  interactingPeers: SecondaryPlayerBox[],
  groupSubjects: GroupSubjectRecord[],
  manualGroupCategory?: GroupInteractionCategory | null,
): CropShotProfile {
  if (groupSubjects.length >= 2) {
    const cat = manualGroupCategory ?? layer2.groupInteraction?.primaryCategory;
    if (cat === "shared_portrait") return "group_portrait";
    if (cat === "group_celebration" || cat === "group_reaction") {
      return "group_celebration";
    }
    return groupSubjects.length >= 3
      ? "three_player_interaction"
      : "two_player_interaction";
  }

  const arch = layer2.poseArchetype;
  const lAnkle = visKp(kps, KP_LEFT_ANKLE, 0.35);
  const rAnkle = visKp(kps, KP_RIGHT_ANKLE, 0.35);
  const hasUnclippedAnkle =
    (lAnkle !== null && lAnkle.y < 0.985) || (rAnkle !== null && rAnkle.y < 0.985);

  if (arch === "goalie_save" || hasAnyAction(actions, ["goalie_save"])) {
    return "goalie_save";
  }
  if (
    arch === "celebration" ||
    hasAnyAction(actions, ["celebration"]) ||
    (hasAnyAction(actions, ["goal"]) && (layer2.poseScores?.celebration ?? 0) >= 45)
  ) {
    return "celebration";
  }
  if (
    arch === "collision" ||
    hasAnyAction(actions, ["battle", "checking", "faceoff"]) ||
    interactingPeers.length > 0
  ) {
    return "multi_player";
  }
  if (
    arch === "shooting_reach" ||
    hasAnyAction(actions, ["shooting", "passing", "stickhandling"])
  ) {
    return "shooting";
  }
  if (
    layer2.framingType === "portrait_closeup" ||
    arch === "portrait_upper" ||
    (hasAnyAction(actions, ["portrait"]) && !hasUnclippedAnkle)
  ) {
    return "portrait";
  }
  if (
    hasUnclippedAnkle ||
    layer2.framingType === "whole_body" ||
    arch === "flying" ||
    arch === "falling"
  ) {
    return "full_body";
  }
  return "three_quarter";
}

function getProfileTargets(profile: CropShotProfile, hasUnclippedAnkle: boolean): ProfileTargets {
  switch (profile) {
    case "group_portrait":
      return {
        targetFillH: 0.78,
        minFillH: 0.64,
        maxFillH: 0.90,
        targetEyeY: 0.31,
        headroomRatio: 0.10,
        footroomRatio: hasUnclippedAnkle ? 0.08 : 0.04,
        minTrailingRatio: 0.08,
        preferLandscape: false,
      };
    case "group_celebration":
      return {
        targetFillH: 0.70,
        minFillH: 0.56,
        maxFillH: 0.85,
        targetEyeY: 0.27,
        headroomRatio: 0.12,
        footroomRatio: hasUnclippedAnkle ? 0.08 : 0.04,
        minTrailingRatio: 0.08,
        preferLandscape: true,
      };
    case "two_player_interaction":
      return {
        targetFillH: 0.68,
        minFillH: 0.55,
        maxFillH: 0.84,
        targetEyeY: 0.26,
        headroomRatio: 0.10,
        footroomRatio: hasUnclippedAnkle ? 0.09 : 0.04,
        minTrailingRatio: 0.08,
        preferLandscape: true,
      };
    case "three_player_interaction":
      return {
        targetFillH: 0.65,
        minFillH: 0.52,
        maxFillH: 0.82,
        targetEyeY: 0.25,
        headroomRatio: 0.10,
        footroomRatio: hasUnclippedAnkle ? 0.09 : 0.04,
        minTrailingRatio: 0.09,
        preferLandscape: true,
      };
    case "portrait":
      return {
        targetFillH: 0.84,
        minFillH: 0.72,
        maxFillH: 0.93,
        targetEyeY: 0.33,
        headroomRatio: 0.09,
        footroomRatio: 0.02,
        minTrailingRatio: 0.08,
        preferLandscape: false,
      };
    case "three_quarter":
      return {
        targetFillH: 0.76,
        minFillH: 0.64,
        maxFillH: 0.88,
        targetEyeY: 0.30,
        headroomRatio: 0.09,
        footroomRatio: 0.03,
        minTrailingRatio: 0.07,
        preferLandscape: false,
      };
    case "shooting":
      return {
        targetFillH: hasUnclippedAnkle ? 0.68 : 0.75,
        minFillH: 0.56,
        maxFillH: 0.84,
        targetEyeY: hasUnclippedAnkle ? 0.23 : 0.29,
        headroomRatio: 0.09,
        footroomRatio: hasUnclippedAnkle ? 0.09 : 0.04,
        minTrailingRatio: 0.07,
        preferLandscape: true,
      };
    case "goalie_save":
      return {
        targetFillH: 0.66,
        minFillH: 0.54,
        maxFillH: 0.80,
        targetEyeY: 0.24,
        headroomRatio: 0.11,
        footroomRatio: 0.10,
        minTrailingRatio: 0.09,
        preferLandscape: true,
      };
    case "celebration":
      return {
        targetFillH: hasUnclippedAnkle ? 0.68 : 0.76,
        minFillH: 0.56,
        maxFillH: 0.84,
        targetEyeY: 0.28,
        headroomRatio: 0.11,
        footroomRatio: hasUnclippedAnkle ? 0.08 : 0.03,
        minTrailingRatio: 0.08,
        preferLandscape: true,
      };
    case "multi_player":
      return {
        targetFillH: 0.68,
        minFillH: 0.55,
        maxFillH: 0.84,
        targetEyeY: 0.24,
        headroomRatio: 0.09,
        footroomRatio: hasUnclippedAnkle ? 0.09 : 0.04,
        minTrailingRatio: 0.08,
        preferLandscape: true,
      };
    case "full_body":
    default:
      return {
        targetFillH: 0.70,
        minFillH: 0.58,
        maxFillH: 0.84,
        targetEyeY: 0.23,
        headroomRatio: 0.09,
        footroomRatio: 0.09,
        minTrailingRatio: 0.07,
        preferLandscape: false,
      };
  }
}

/**
 * Compute directional lead-room bias `dirX ∈ [-1, +1]`:
 *   +1 = facing/moving/shooting right (allocate extra space to right)
 *   -1 = facing/moving/shooting left  (allocate extra space to left)
 *    0 = symmetric / frontal / unknown
 */
function computeLeadDirection(
  layer2: Layer2PoseAnalysis,
  kps: Keypoint2D[] | null,
  profile: CropShotProfile,
  imageAspect: number,
): number {
  if (profile === "goalie_save") return 0;

  const nose = visKp(kps, KP_NOSE, 0.30);
  const lEye = visKp(kps, KP_LEFT_EYE, 0.30);
  const rEye = visKp(kps, KP_RIGHT_EYE, 0.30);
  const lEar = visKp(kps, KP_LEFT_EAR, 0.30);
  const rEar = visKp(kps, KP_RIGHT_EAR, 0.30);
  const lSh = visKp(kps, KP_LEFT_SHOULDER, 0.30);
  const rSh = visKp(kps, KP_RIGHT_SHOULDER, 0.30);
  const lHip = visKp(kps, KP_LEFT_HIP, 0.30);
  const rHip = visKp(kps, KP_RIGHT_HIP, 0.30);
  const lWr = visKp(kps, KP_LEFT_WRIST, 0.30);
  const rWr = visKp(kps, KP_RIGHT_WRIST, 0.30);

  let num = 0;
  let den = 0;

  // 1. Head / gaze vector
  const orientationGain =
    layer2.faceOrientation === "profile"
      ? 1.0
      : layer2.faceOrientation === "three_quarter"
        ? 0.75
        : layer2.faceOrientation === "frontal"
          ? 0.15
          : layer2.faceOrientation === "away"
            ? 0.0
            : 0.45;

  if (orientationGain > 0) {
    const faceFront = nose ?? midpoint(lEye, rEye);
    let gaze = 0;
    let hasGaze = false;
    if (faceFront && lEar && rEar && Math.abs(lEar.x - rEar.x) > 1e-3) {
      const earMidX = (lEar.x + rEar.x) * 0.5;
      const halfEarSpan = Math.abs(lEar.x - rEar.x) * 0.5;
      gaze = clamp((faceFront.x - earMidX) / Math.max(halfEarSpan, 0.008), -1, 1);
      hasGaze = true;
    } else if (faceFront && (lEar || rEar)) {
      const ear = (lEar ?? rEar)!;
      const dx = faceFront.x - ear.x;
      if (Math.abs(dx) > 0.004) {
        gaze = dx > 0 ? 0.85 : -0.85;
        hasGaze = true;
      }
    }
    if (hasGaze) {
      const w = 0.50 * orientationGain;
      num += w * gaze;
      den += w;
    }
  }

  const shMid = midpoint(lSh, rSh);
  const hipMid = midpoint(lHip, rHip);

  // 2. Torso lean / skating stride momentum
  if (shMid && hipMid) {
    const torsoLenY = Math.max(Math.abs(hipMid.y - shMid.y), 0.06);
    const leanDxInY = (shMid.x - hipMid.x) * imageAspect;
    const lean = clamp(leanDxInY / (0.45 * torsoLenY), -1, 1);
    const w = 0.30;
    num += w * lean;
    den += w;
  }

  // 3. Active stick / wrist reach bias
  if (shMid && (lWr || rWr)) {
    const shSpanX = lSh && rSh ? Math.max(Math.abs(lSh.x - rSh.x), 0.03) : 0.06;
    const torsoCx = hipMid ? (shMid.x + hipMid.x) * 0.5 : shMid.x;
    let leadWrist: Keypoint2D;
    if (lWr && rWr) {
      // On hockey sticks, the extended / further-from-torso wrist indicates stick direction
      leadWrist =
        Math.abs(lWr.x - torsoCx) >= Math.abs(rWr.x - torsoCx) ? lWr : rWr;
    } else {
      leadWrist = (lWr ?? rWr)!;
    }
    const reach = clamp((leadWrist.x - torsoCx) / (shSpanX * 1.1), -1, 1);
    const w = profile === "shooting" ? 0.38 : 0.20;
    num += w * reach;
    den += w;
  }

  if (den <= 1e-4) return 0;
  const dir = clamp(num / den, -1, 1);
  return Math.abs(dir) < 0.14 ? 0 : dir;
}

interface SafetyGeometry {
  hull: BoundingBoxNormalized;
  helmetTopY: number;
  eyeAnchorY: number;
  bladeBottomY: number | null;
  hasUnclippedAnkle: boolean;
  torsoLenY: number;
  forbiddenBands: ForbiddenBand[];
  safeBottomPlanes: number[];
  clusterBoxes: BoundingBoxNormalized[];
  bystanderBoxes: SecondaryPlayerBox[];
}

function buildSafetyGeometry(
  layer2: Layer2PoseAnalysis,
  kps: Keypoint2D[] | null,
  profile: CropShotProfile,
  leadDirection: number,
  interactingPeers: SecondaryPlayerBox[],
  imageAspect: number,
  foregroundObstructionRatio?: number,
  groupSubjects: GroupSubjectRecord[] = [],
  tightness = 0,
  cropAdjustment = 0,
): SafetyGeometry {
  const pBox = layer2.primarySubjectBox!;
  const boxW = boxWidth(pBox);
  const boxH = boxHeight(pBox);
  const padTrim = tightness > 0 ? clamp(1 - tightness * 0.45, 0.35, 1) : 1;

  const nose = visKp(kps, KP_NOSE, 0.30);
  const lEye = visKp(kps, KP_LEFT_EYE, 0.30);
  const rEye = visKp(kps, KP_RIGHT_EYE, 0.30);
  const lEar = visKp(kps, KP_LEFT_EAR, 0.30);
  const rEar = visKp(kps, KP_RIGHT_EAR, 0.30);
  const lSh = visKp(kps, KP_LEFT_SHOULDER, 0.30);
  const rSh = visKp(kps, KP_RIGHT_SHOULDER, 0.30);
  const lElb = visKp(kps, KP_LEFT_ELBOW, 0.30);
  const rElb = visKp(kps, KP_RIGHT_ELBOW, 0.30);
  const lWr = visKp(kps, KP_LEFT_WRIST, 0.30);
  const rWr = visKp(kps, KP_RIGHT_WRIST, 0.30);
  const lHip = visKp(kps, KP_LEFT_HIP, 0.30);
  const rHip = visKp(kps, KP_RIGHT_HIP, 0.30);
  const lKnee = visKp(kps, KP_LEFT_KNEE, 0.30);
  const rKnee = visKp(kps, KP_RIGHT_KNEE, 0.30);
  const lAnkle = visKp(kps, KP_LEFT_ANKLE, 0.35);
  const rAnkle = visKp(kps, KP_RIGHT_ANKLE, 0.35);

  const eyeMid = midpoint(lEye, rEye);
  const shMid = midpoint(lSh, rSh);
  const hipMid = midpoint(lHip, rHip);
  const kneeMid = midpoint(lKnee, rKnee);

  // Wire-cage aware eye anchor: trust strong eyes even if cage occludes nose
  const eyeAnchorY =
    eyeMid?.y ??
    nose?.y ??
    (layer2.eyeFocusBox ? (layer2.eyeFocusBox.y1 + layer2.eyeFocusBox.y2) * 0.5 : null) ??
    midpoint(lEar, rEar)?.y ??
    (pBox.y1 + 0.14 * boxH);

  // Aspect-consistent vertical head unit
  const eyeSpanY =
    lEye && rEye ? Math.hypot((lEye.x - rEye.x) * imageAspect, lEye.y - rEye.y) : 0;
  const shToEyeY = shMid ? Math.max(0, shMid.y - eyeAnchorY) : 0;
  const headUnitY = Math.max(eyeSpanY * 1.4, shToEyeY * 0.65, boxH * 0.085);

  const torsoLenY =
    shMid && hipMid
      ? Math.max(Math.abs(hipMid.y - shMid.y), boxH * 0.18)
      : Math.max(boxH * 0.32, headUnitY * 2.2);

  // 1. Helmet crown protection
  const helmetUnitFactor = tightness > 0 ? 1.35 - 0.15 * clamp(tightness, 0, 1) : 1.35;
  let helmetTopY = Math.min(pBox.y1 - 0.02 * padTrim * boxH, eyeAnchorY - helmetUnitFactor * headUnitY);
  if (layer2.eyeFocusBox) {
    helmetTopY = Math.min(helmetTopY, layer2.eyeFocusBox.y1 - 0.015 * padTrim * boxH);
  }
  helmetTopY = clamp01(helmetTopY);

  // 2. Skate boots & steel blades protection
  const unclippedAnkles = [lAnkle, rAnkle].filter(
    (a): a is Keypoint2D => a !== null && a.y < 0.985,
  );
  const hasUnclippedAnkle = unclippedAnkles.length > 0;
  let bladeBottomY: number | null = null;
  if (hasUnclippedAnkle) {
    const maxAnkleY = Math.max(...unclippedAnkles.map((a) => a.y));
    const shinSamples: number[] = [];
    if (lAnkle && lKnee) shinSamples.push(Math.abs(lAnkle.y - lKnee.y));
    if (rAnkle && rKnee) shinSamples.push(Math.abs(rAnkle.y - rKnee.y));
    const shinLen = shinSamples.length > 0 ? Math.max(...shinSamples) : 0.22 * boxH;
    const shinFactor = tightness > 0 ? 0.38 * clamp(1 - tightness * 0.35, 0.55, 1) : 0.38;
    bladeBottomY = clamp01(Math.max(pBox.y2 + 0.03 * padTrim * boxH, maxAnkleY + shinFactor * shinLen));
  }

  // Explicit operator punch-in (`cropAdjustment > 40`) on a large solo full-body subject:
  // allow gradually lifting the bottom safety boundary from skates toward mid-thigh / waist
  // while keeping head, eyes, shoulders, and jersey protected (and still avoiding joint cuts).
  const allowOperatorUpperPunch =
    cropAdjustment > 40 &&
    groupSubjects.length < 2 &&
    interactingPeers.length === 0 &&
    boxH >= 0.45 &&
    profile !== "goalie_save";

  let relaxedBottomY: number | null = null;
  if (allowOperatorUpperPunch) {
    const midThighY =
      hipMid && kneeMid && kneeMid.y > hipMid.y + 0.03
        ? clamp01(hipMid.y + 0.50 * (kneeMid.y - hipMid.y))
        : clamp01(pBox.y1 + 0.68 * boxH);
    const hipPlaneY = hipMid
      ? clamp01(hipMid.y + 0.08 * torsoLenY)
      : clamp01(pBox.y1 + 0.56 * boxH);
    const targetFloorY = cropAdjustment >= 75 ? hipPlaneY : midThighY;
    const punchT = clamp((cropAdjustment - 40) / 60, 0, 1);
    const fullBottom = bladeBottomY ?? pBox.y2;
    relaxedBottomY = clamp01(fullBottom - punchT * Math.max(0, fullBottom - targetFloorY));
  }

  // Start hull with primary subject box + helmet crown
  let hull: BoundingBoxNormalized = {
    x1: pBox.x1,
    y1: Math.min(pBox.y1, helmetTopY),
    x2: pBox.x2,
    y2:
      relaxedBottomY !== null
        ? relaxedBottomY
        : bladeBottomY !== null
          ? Math.max(pBox.y2, bladeBottomY)
          : pBox.y2,
  };

  if (layer2.eyeFocusBox) {
    hull = unionBox(hull, layer2.eyeFocusBox);
  }
  if (layer2.jerseyCropBox) {
    hull = unionBox(hull, layer2.jerseyCropBox);
  }

  // Ensure all visible keypoints stay strictly inside hull (skip lower-leg keypoints only during explicit operator upper punch-in)
  if (kps) {
    for (let idx = 0; idx < kps.length; idx++) {
      const kp = kps[idx]!;
      if (kp.score < KP_CONF) continue;
      if (relaxedBottomY !== null && idx >= KP_LEFT_KNEE && kp.y > relaxedBottomY) continue;
      hull = expandToPoint(hull, kp.x, kp.y);
    }
  }

  // 3. Shoulder pad lateral thickness
  const shSpanX =
    lSh && rSh ? Math.max(Math.abs(lSh.x - rSh.x), boxW * 0.22) : boxW * 0.35;
  const padExpand = (profile === "goalie_save" ? 0.55 : 0.38) * shSpanX * padTrim;
  if (lSh) {
    hull.x1 = clamp01(Math.min(hull.x1, lSh.x - padExpand));
    hull.x2 = clamp01(Math.max(hull.x2, lSh.x + padExpand));
  }
  if (rSh) {
    hull.x1 = clamp01(Math.min(hull.x1, rSh.x - padExpand));
    hull.x2 = clamp01(Math.max(hull.x2, rSh.x + padExpand));
  }

  // 4. Hockey glove extrapolation along forearm vector (wrist + 0.40 * (wrist - elbow))
  const extendGlove = (wrist: Keypoint2D | null, elbow: Keypoint2D | null): void => {
    if (!wrist) return;
    // If wrist is already clipped at original frame edge, don't force an impossible expansion
    if (wrist.x <= 0.015 || wrist.x >= 0.985) return;
    if (elbow) {
      const gx = wrist.x + 0.40 * (wrist.x - elbow.x);
      const gy = wrist.y + 0.40 * (wrist.y - elbow.y);
      hull = expandToPoint(hull, gx, gy);
    } else {
      const gPadX = (0.08 * torsoLenY) / Math.max(imageAspect, 0.5);
      hull.x1 = clamp01(Math.min(hull.x1, wrist.x - gPadX));
      hull.x2 = clamp01(Math.max(hull.x2, wrist.x + gPadX));
    }
  };
  extendGlove(lWr, lElb);
  extendGlove(rWr, rElb);

  // 5. Profile-specific equipment & action safety expansions
  if (profile === "goalie_save") {
    const goaliePadX = 0.20 * padTrim * boxW;
    hull.x1 = clamp01(hull.x1 - goaliePadX);
    hull.x2 = clamp01(hull.x2 + goaliePadX);
    hull.y2 = clamp01(hull.y2 + 0.06 * padTrim * boxH);
  } else if (profile === "shooting") {
    // Stick-blade & release zone bias
    const stickBiasX = (0.22 * padTrim * torsoLenY) / Math.max(imageAspect, 0.5);
    if (leadDirection > 0.15) {
      hull.x2 = clamp01(hull.x2 + stickBiasX);
    } else if (leadDirection < -0.15) {
      hull.x1 = clamp01(hull.x1 - stickBiasX);
    } else {
      hull.x1 = clamp01(hull.x1 - stickBiasX * 0.55);
      hull.x2 = clamp01(hull.x2 + stickBiasX * 0.55);
    }
  } else if (profile === "celebration") {
    // Raised arms & sticks celebration clearance above highest raised wrist
    const raisedWrists = [lWr, rWr].filter(
      (w): w is Keypoint2D => w !== null && w.y < (shMid?.y ?? eyeAnchorY + 0.12),
    );
    if (raisedWrists.length > 0) {
      const topWristY = Math.min(...raisedWrists.map((w) => w.y));
      hull.y1 = clamp01(Math.min(hull.y1, topWristY - 0.14 * padTrim * torsoLenY));
    }
  }

  // Flying / falling ice-plane preservation
  if (
    relaxedBottomY === null &&
    (layer2.poseArchetype === "flying" || layer2.poseArchetype === "falling")
  ) {
    hull.y2 = clamp01(Math.max(hull.y2, pBox.y2 + 0.10 * padTrim * boxH));
  }

  // Boards / foreground occlusion at bottom border: keep anchored to bottom frame edge
  if (
    relaxedBottomY === null &&
    !hasUnclippedAnkle &&
    (pBox.y2 >= 0.96 || (foregroundObstructionRatio ?? 0) >= 0.25)
  ) {
    hull.y2 = Math.max(hull.y2, pBox.y2);
  }

  // 6. Multi-player battle / celebration / group interaction participant union
  const clusterBoxes: BoundingBoxNormalized[] = [pBox];
  const clusterSet = new Set<SecondaryPlayerBox>();
  let anyParticipantUnclippedAnkle = relaxedBottomY !== null ? false : hasUnclippedAnkle;

  if (groupSubjects.length >= 2) {
    for (const subj of groupSubjects) {
      const sBox = subj.box;
      const sW = boxWidth(sBox);
      const sH = boxHeight(sBox);
      if (boxIoU(sBox, pBox) < 0.5) {
        clusterBoxes.push(sBox);
      }
      // Subject box + helmet crown & horizontal shoulder cushion
      let sHull: BoundingBoxNormalized = {
        x1: clamp01(sBox.x1 - 0.03 * sW),
        y1: clamp01(sBox.y1 - 0.04 * sH),
        x2: clamp01(sBox.x2 + 0.03 * sW),
        y2: clamp01(sBox.y2 + 0.03 * sH),
      };
      if (subj.eyeFocusBox) {
        sHull = unionBox(sHull, {
          x1: subj.eyeFocusBox.x1,
          y1: clamp01(subj.eyeFocusBox.y1 - 0.02 * sH),
          x2: subj.eyeFocusBox.x2,
          y2: subj.eyeFocusBox.y2,
        });
      }
      if (subj.keypoints) {
        for (const kp of subj.keypoints) {
          if (kp.score >= KP_CONF) {
            sHull = expandToPoint(sHull, kp.x, kp.y);
          }
        }
        const slAnkle = visKp(subj.keypoints, KP_LEFT_ANKLE, 0.35);
        const srAnkle = visKp(subj.keypoints, KP_RIGHT_ANKLE, 0.35);
        const slKnee = visKp(subj.keypoints, KP_LEFT_KNEE, 0.30);
        const srKnee = visKp(subj.keypoints, KP_RIGHT_KNEE, 0.30);
        const sUnclipped = [slAnkle, srAnkle].filter(
          (a): a is Keypoint2D => a !== null && a.y < 0.985,
        );
        if (sUnclipped.length > 0) {
          anyParticipantUnclippedAnkle = true;
          const sMaxAnkle = Math.max(...sUnclipped.map((a) => a.y));
          const sShins: number[] = [];
          if (slAnkle && slKnee) sShins.push(Math.abs(slAnkle.y - slKnee.y));
          if (srAnkle && srKnee) sShins.push(Math.abs(srAnkle.y - srKnee.y));
          const sShinLen = sShins.length > 0 ? Math.max(...sShins) : 0.22 * sH;
          sHull.y2 = clamp01(Math.max(sHull.y2, sBox.y2 + 0.03 * sH, sMaxAnkle + 0.38 * sShinLen));
        }
        if (profile === "group_celebration") {
          const slWr = visKp(subj.keypoints, KP_LEFT_WRIST, 0.30);
          const srWr = visKp(subj.keypoints, KP_RIGHT_WRIST, 0.30);
          const sSh = midpoint(
            visKp(subj.keypoints, KP_LEFT_SHOULDER, 0.30),
            visKp(subj.keypoints, KP_RIGHT_SHOULDER, 0.30),
          );
          const raised = [slWr, srWr].filter(
            (w): w is Keypoint2D => w !== null && w.y < (sSh?.y ?? sBox.y1 + 0.25 * sH),
          );
          if (raised.length > 0) {
            sHull.y1 = clamp01(Math.min(sHull.y1, Math.min(...raised.map((w) => w.y)) - 0.08 * sH));
          }
        }
      }
      hull = unionBox(hull, sHull);
    }
  } else if (
    profile === "multi_player" ||
    profile === "celebration" ||
    interactingPeers.length > 0
  ) {
    for (const peer of interactingPeers) {
      clusterSet.add(peer);
      clusterBoxes.push(peer.box);
      const peerH = boxHeight(peer.box);
      hull = unionBox(hull, {
        x1: clamp01(peer.box.x1 - 0.03 * boxWidth(peer.box)),
        y1: clamp01(peer.box.y1 - 0.04 * peerH),
        x2: clamp01(peer.box.x2 + 0.03 * boxWidth(peer.box)),
        y2: clamp01(peer.box.y2 + 0.04 * peerH),
      });
    }
  }

  // Fallback conservative horizontal cushion when multi_player has no persisted otherPlayerBoxes
  if (
    profile === "multi_player" &&
    interactingPeers.length === 0 &&
    layer2.playerCount >= 2 &&
    (!layer2.otherPlayerBoxes || layer2.otherPlayerBoxes.length === 0)
  ) {
    hull.x1 = clamp01(hull.x1 - 0.12 * boxW);
    hull.x2 = clamp01(hull.x2 + 0.12 * boxW);
  }

  const bystanderBoxes = (layer2.otherPlayerBoxes ?? []).filter(
    (other) =>
      !clusterSet.has(other) &&
      !groupSubjects.some((subj) => boxIoU(subj.box, other.box) >= 0.5),
  );

  // 7. Forbidden vertical bottom-edge bands (anti-amputation joint zones)
  const forbiddenBands: ForbiddenBand[] = [];
  const addBand = (centerY: number, halfSpan: number, label: string): void => {
    const pad = Math.max(0.025, halfSpan);
    forbiddenBands.push({
      yMin: clamp01(centerY - pad),
      yMax: clamp01(centerY + pad),
      label,
    });
  };

  // Chin / neck zone
  if (shMid) {
    const neckY = (eyeAnchorY + shMid.y) * 0.5;
    addBand(neckY, 0.25 * Math.max(shMid.y - eyeAnchorY, headUnitY), "neck");
  }

  // Knees
  const femurLen =
    hipMid && kneeMid ? Math.max(Math.abs(kneeMid.y - hipMid.y), 0.06) : torsoLenY * 0.7;
  if (lKnee) addBand(lKnee.y, 0.18 * femurLen, "left_knee");
  if (rKnee) addBand(rKnee.y, 0.18 * femurLen, "right_knee");

  // Ankles & skates (entire ankle-to-blade region is forbidden when unclipped)
  if (hasUnclippedAnkle && bladeBottomY !== null) {
    const minAnkleY = Math.min(...unclippedAnkles.map((a) => a.y));
    forbiddenBands.push({
      yMin: clamp01(minAnkleY - 0.03),
      yMax: clamp01(bladeBottomY + 0.01),
      label: "ankles_blades",
    });
  }

  // Elbows & wrists (only when below chest so portrait cuts don't slice hands/elbows)
  const armSeg = torsoLenY * 0.45;
  if (lElb && shMid && lElb.y > shMid.y + 0.15 * torsoLenY) {
    addBand(lElb.y, 0.16 * armSeg, "left_elbow");
  }
  if (rElb && shMid && rElb.y > shMid.y + 0.15 * torsoLenY) {
    addBand(rElb.y, 0.16 * armSeg, "right_elbow");
  }
  if (lWr && shMid && lWr.y > shMid.y + 0.25 * torsoLenY) {
    addBand(lWr.y, 0.16 * armSeg, "left_wrist");
  }
  if (rWr && shMid && rWr.y > shMid.y + 0.25 * torsoLenY) {
    addBand(rWr.y, 0.16 * armSeg, "right_wrist");
  }

  // Collective anti-amputation forbidden bands for participating group subjects P2/P3
  if (groupSubjects.length >= 2) {
    for (const subj of groupSubjects) {
      if (boxIoU(subj.box, pBox) >= 0.5 || !subj.keypoints) continue;
      const skps = subj.keypoints;
      const sH = boxHeight(subj.box);
      const sSh = midpoint(visKp(skps, KP_LEFT_SHOULDER, 0.30), visKp(skps, KP_RIGHT_SHOULDER, 0.30));
      const sHip = midpoint(visKp(skps, KP_LEFT_HIP, 0.30), visKp(skps, KP_RIGHT_HIP, 0.30));
      const sLKnee = visKp(skps, KP_LEFT_KNEE, 0.30);
      const sRKnee = visKp(skps, KP_RIGHT_KNEE, 0.30);
      const sLAnkle = visKp(skps, KP_LEFT_ANKLE, 0.35);
      const sRAnkle = visKp(skps, KP_RIGHT_ANKLE, 0.35);
      const sEye = midpoint(visKp(skps, KP_LEFT_EYE, 0.30), visKp(skps, KP_RIGHT_EYE, 0.30)) ?? visKp(skps, KP_NOSE, 0.30);
      const sTorso = sSh && sHip ? Math.max(Math.abs(sHip.y - sSh.y), sH * 0.18) : sH * 0.32;
      if (sSh && sEye) {
        addBand((sEye.y + sSh.y) * 0.5, 0.25 * Math.max(sSh.y - sEye.y, sH * 0.08), `${subj.subjectId}_neck`);
      }
      const sFemur = sHip && midpoint(sLKnee, sRKnee)
        ? Math.max(Math.abs(midpoint(sLKnee, sRKnee)!.y - sHip.y), 0.05)
        : sTorso * 0.7;
      if (sLKnee) addBand(sLKnee.y, 0.18 * sFemur, `${subj.subjectId}_left_knee`);
      if (sRKnee) addBand(sRKnee.y, 0.18 * sFemur, `${subj.subjectId}_right_knee`);
      const sUnclipped = [sLAnkle, sRAnkle].filter((a): a is Keypoint2D => a !== null && a.y < 0.985);
      if (sUnclipped.length > 0) {
        const sMinA = Math.min(...sUnclipped.map((a) => a.y));
        const sMaxA = Math.max(...sUnclipped.map((a) => a.y));
        forbiddenBands.push({
          yMin: clamp01(sMinA - 0.03),
          yMax: clamp01(Math.max(subj.box.y2 + 0.03 * sH, sMaxA + 0.08 * sH)),
          label: `${subj.subjectId}_ankles_blades`,
        });
      }
    }
  }

  // 8. Safe vertical bottom-edge planes
  const safeBottomPlanes: number[] = [];
  if (bladeBottomY !== null) {
    safeBottomPlanes.push(clamp01(bladeBottomY + 0.06 * boxH));
  }
  if (hipMid && kneeMid && kneeMid.y > hipMid.y + 0.04) {
    safeBottomPlanes.push(clamp01(hipMid.y + 0.50 * (kneeMid.y - hipMid.y)));
  }
  if (hipMid) {
    safeBottomPlanes.push(clamp01(hipMid.y + 0.06 * torsoLenY));
  }
  if (shMid) {
    safeBottomPlanes.push(clamp01(shMid.y + 0.62 * torsoLenY));
  }
  safeBottomPlanes.push(1.0);

  return {
    hull,
    helmetTopY,
    eyeAnchorY,
    bladeBottomY,
    hasUnclippedAnkle: anyParticipantUnclippedAnkle,
    torsoLenY,
    forbiddenBands,
    safeBottomPlanes,
    clusterBoxes,
    bystanderBoxes,
  };
}

function isInsideForbiddenBand(y2: number, bands: ForbiddenBand[]): ForbiddenBand | null {
  // Original bottom frame edge is exempt — we aren't creating a new cut there
  if (y2 >= 0.992) return null;
  for (const band of bands) {
    if (y2 >= band.yMin && y2 <= band.yMax) return band;
  }
  return null;
}

function computeMaxZoom(
  iso: number | null | undefined,
  layer2: Layer2PoseAnalysis,
  missingMultiBoxes: boolean,
  tightness = 0,
  cropAdjustment = 0,
): number {
  let cap = 2.0;
  if (iso !== null && iso !== undefined && Number.isFinite(iso)) {
    if (iso > 8000) cap = 1.30;
    else if (iso > 4000) cap = 1.50;
    else if (iso > 1600) cap = 1.75;
  }
  if (
    layer2.playerSharpnessScore !== undefined &&
    layer2.playerSharpnessScore < 58
  ) {
    cap = Math.min(cap, 1.35);
  }
  if (missingMultiBoxes) {
    cap = Math.max(1.20, cap - 0.25);
  }
  if (tightness === 0) return cap;
  if (tightness > 0) {
    const upperLimit = cropAdjustment > 0 ? 4.0 : 3.2;
    return Math.min(upperLimit, cap * (1 + tightness * 0.70));
  }
  const loose = -tightness;
  return 1 + (cap - 1) * clamp(1 - loose * 0.85, 0.10, 1);
}

function getAllowedAspectRatios(
  mode: SmartCropInput["mode"],
  nativeAspect: number,
  profile: CropShotProfile,
  hull: BoundingBoxNormalized,
  interactingPeers: SecondaryPlayerBox[],
  layer2: Layer2PoseAnalysis,
  groupSubjectCount = 0,
): number[] {
  if (mode === "original") return [nativeAspect];

  const ratios = [nativeAspect];
  const pushUnique = (ratio: number) => {
    if (!ratios.some((r) => Math.abs(r - ratio) < 0.03)) {
      ratios.push(ratio);
    }
  };

  const hullPixelAspect = (boxWidth(hull) * nativeAspect) / Math.max(boxHeight(hull), 1e-4);

  // Instagram-optimized 4:5 portrait candidate:
  // - solo subjects whose safety hull fits vertically without sprawling horizontally
  // - tight 2-player shared portraits or embraces when hullPixelAspect < 0.90
  // Keeps 3-player interactions, duels/battles, goalie saves, and dives in landscape.
  const canUseSoloPortrait =
    groupSubjectCount < 2 &&
    interactingPeers.length === 0 &&
    profile !== "goalie_save" &&
    profile !== "multi_player" &&
    layer2.poseArchetype !== "flying" &&
    layer2.poseArchetype !== "falling" &&
    hullPixelAspect < 0.95;

  const canUseTightTwoPlayerPortrait =
    groupSubjectCount === 2 &&
    (profile === "group_portrait" || profile === "group_celebration") &&
    hullPixelAspect < 0.90;

  if (canUseSoloPortrait || canUseTightTwoPlayerPortrait) {
    pushUnique(INSTAGRAM_PORTRAIT_ASPECT);
  }

  // Tight Instagram-friendly 4:3 landscape for wide 3:2 action or wide horizontal subjects in portrait frames
  if (
    (nativeAspect > 1.42 && profile !== "portrait" && profile !== "group_portrait") ||
    (nativeAspect < 0.95 && hullPixelAspect >= 1.1)
  ) {
    pushUnique(4 / 3);
  }

  return ratios;
}

function effectiveEyeLineForAspect(targets: ProfileTargets, aspect: number): number {
  return aspect < 0.95 ? Math.min(0.34, targets.targetEyeY + 0.06) : targets.targetEyeY;
}

function placeAndClampRect(
  w: number,
  h: number,
  hull: BoundingBoxNormalized,
  eyeAnchorY: number,
  leadDirection: number,
  targets: ProfileTargets,
  targetEyeY: number,
  nudgeX: number,
  nudgeY: number,
  anchorBottomToFrame: boolean,
): BoundingBoxNormalized | null {
  const hullW = boxWidth(hull);
  const hullH = boxHeight(hull);
  if (w > 1 + 1e-6 || h > 1 + 1e-6) return null;
  if (w < hullW - 1e-6 || h < hullH - 1e-6) return null;

  const cw = Math.min(1, w);
  const ch = Math.min(1, h);

  // Horizontal placement using directional lead-room split
  const slackX = Math.max(0, cw - hullW);
  const leadShare = 0.50 + 0.18 * Math.abs(leadDirection); // 50/50 up to 68/32
  const minTrail = Math.min(slackX * 0.45, targets.minTrailingRatio * cw);

  let leftSlack: number;
  if (leadDirection > 0) {
    // Moving/looking right → more slack on right, min trailing on left
    leftSlack = Math.max(minTrail, slackX * (1 - leadShare));
  } else if (leadDirection < 0) {
    // Moving/looking left → more slack on left, min trailing on right
    const rightSlack = Math.max(minTrail, slackX * (1 - leadShare));
    leftSlack = slackX - rightSlack;
  } else {
    leftSlack = slackX * 0.5;
  }

  let x1 = hull.x1 - leftSlack + nudgeX * cw;
  // Guarantee hull stays inside [x1, x1 + cw] and rect stays inside [0, 1]
  const minX1 = Math.max(0, hull.x2 - cw);
  const maxX1 = Math.min(1 - cw, hull.x1);
  if (minX1 > maxX1 + 1e-6) return null;
  x1 = clamp(x1, minX1, maxX1);

  // Vertical placement targeting ideal eye-line while honoring headroom/footroom
  let y1: number;
  if (anchorBottomToFrame && hull.y2 >= 0.96) {
    y1 = 1 - ch;
  } else {
    const idealY1FromEye = eyeAnchorY - targetEyeY * ch;
    const minTopByHeadroom = hull.y1 - targets.headroomRatio * ch;
    // Blend eye-line target with headroom preference
    y1 = Math.min(idealY1FromEye, minTopByHeadroom) + nudgeY * ch;
  }

  const minY1 = Math.max(0, hull.y2 - ch);
  const maxY1 = Math.min(1 - ch, hull.y1);
  if (minY1 > maxY1 + 1e-6) return null;
  y1 = clamp(y1, minY1, maxY1);

  return {
    x1,
    y1,
    x2: x1 + cw,
    y2: y1 + ch,
  };
}

function snapAwayFromForbiddenJoints(
  rect: BoundingBoxNormalized,
  aspect: number,
  nativeAspect: number,
  geom: SafetyGeometry,
  leadDirection: number,
  targets: ProfileTargets,
  anchorBottomToFrame: boolean,
): BoundingBoxNormalized | null {
  const hit = isInsideForbiddenBand(rect.y2, geom.forbiddenBands);
  if (!hit) return rect;

  const h = boxHeight(rect);
  const wRatio = aspect / nativeAspect;

  // Prefer expanding downward to clear the joint; fallback to pulling upward to safe plane
  const tryNewY2 = (targetY2: number): BoundingBoxNormalized | null => {
    const clampedY2 = clamp01(targetY2);
    if (clampedY2 < geom.hull.y2 - 1e-4) return null;
    if (isInsideForbiddenBand(clampedY2, geom.forbiddenBands)) return null;

    // Keep top edge anchored or adjust height to satisfy aspect ratio
    const newH = clamp(clampedY2 - rect.y1, boxHeight(geom.hull), Math.min(1, 1 / wRatio));
    const newW = newH * wRatio;
    if (newW > 1 + 1e-5 || newH > 1 + 1e-5 || newW < boxWidth(geom.hull) - 1e-5) {
      return null;
    }
    const candidate = placeAndClampRect(
      newW,
      newH,
      geom.hull,
      geom.eyeAnchorY,
      leadDirection,
      targets,
      effectiveEyeLineForAspect(targets, aspect),
      0,
      0,
      anchorBottomToFrame,
    );
    if (!candidate) return null;
    // Shift vertically toward targetY2 while preserving hull & bounds
    const minY1 = Math.max(0, geom.hull.y2 - newH);
    const maxY1 = Math.min(1 - newH, geom.hull.y1);
    const desiredY1 = clamp(clampedY2 - newH, minY1, maxY1);
    const adjusted: BoundingBoxNormalized = {
      x1: candidate.x1,
      y1: desiredY1,
      x2: candidate.x2,
      y2: desiredY1 + newH,
    };
    return isInsideForbiddenBand(adjusted.y2, geom.forbiddenBands) ? null : adjusted;
  };

  // 1. Expand downward just past the forbidden band or to next safe plane below
  const downTargets = [
    hit.yMax + 0.015,
    ...geom.safeBottomPlanes.filter((p) => p > hit.yMax),
    1.0,
  ].sort((a, b) => a - b);

  for (const target of downTargets) {
    if (target - rect.y1 <= h * 1.35) {
      const snapped = tryNewY2(target);
      if (snapped) return snapped;
    }
  }

  // 2. Pull upward to nearest safe plane above the forbidden band (never if it drops unclipped ankles)
  if (!geom.hasUnclippedAnkle) {
    const upTargets = [
      ...geom.safeBottomPlanes.filter((p) => p < hit.yMin),
      hit.yMin - 0.015,
    ].sort((a, b) => b - a);
    for (const target of upTargets) {
      const snapped = tryNewY2(target);
      if (snapped) return snapped;
    }
  }

  return null;
}

function edgeBisectionPenalty(
  rect: BoundingBoxNormalized,
  bystanders: SecondaryPlayerBox[],
): number {
  if (bystanders.length === 0) return 0;
  let penalty = 0;

  for (const other of bystanders) {
    const b = other.box;
    const oW = boxWidth(b);
    const oH = boxHeight(b);
    if (oW <= 0.02 || oH <= 0.05) continue;

    // Only care if bystander vertically overlaps the crop
    const vOverlap = Math.min(rect.y2, b.y2) - Math.max(rect.y1, b.y1);
    if (vOverlap <= 0.20 * oH) continue;

    // Penalize vertical crop edges slicing cleanly through the middle 20%..80% of another person
    const leftCut = (rect.x1 - b.x1) / oW;
    if (leftCut > 0.18 && leftCut < 0.82) {
      penalty += other.isReferee ? 0.45 : 0.60;
    }
    const rightCut = (rect.x2 - b.x1) / oW;
    if (rightCut > 0.18 && rightCut < 0.82) {
      penalty += other.isReferee ? 0.45 : 0.60;
    }
  }

  return Math.min(1, penalty);
}

function scoreCandidate(
  rect: BoundingBoxNormalized,
  geom: SafetyGeometry,
  targets: ProfileTargets,
  leadDirection: number,
  nativeAspect: number,
  aspect: number,
  maxZoom: number,
  mode: SmartCropInput["mode"],
  tightness = 0,
): number {
  const cw = boxWidth(rect);
  const ch = boxHeight(rect);
  const hullH = boxHeight(geom.hull);
  const hullW = boxWidth(geom.hull);

  // 1. Fill optimality (35%)
  const fillH = hullH / ch;
  const fillDelta = Math.abs(fillH - targets.targetFillH);
  const fillBandPenalty =
    fillH < targets.minFillH
      ? (targets.minFillH - fillH) * 1.4
      : fillH > targets.maxFillH
        ? (fillH - targets.maxFillH) * 1.8
        : 0;
  const fillHScore = clamp01(1 - fillDelta * 2.2 - fillBandPenalty);

  // In adaptive mode, also evaluate horizontal fill efficiency so tall solo players naturally
  // prefer Instagram 4:5 portrait while wide lateral action / battles stay landscape.
  let fillScore = fillHScore;
  if (mode === "adaptive") {
    const fillW = hullW / cw;
    const needsWideLead = Math.abs(leadDirection) >= 0.45 || targets.preferLandscape;
    const baseTargetFillW = needsWideLead ? 0.50 : 0.58;
    const baseMinFillW = needsWideLead ? 0.34 : 0.36;
    const baseMaxFillW = needsWideLead ? 0.80 : 0.86;
    const targetFillW =
      tightness === 0 ? baseTargetFillW : clamp(baseTargetFillW + tightness * 0.12, 0.24, 0.90);
    const minFillW =
      tightness === 0 ? baseMinFillW : clamp(baseMinFillW + tightness * 0.10, 0.14, targetFillW);
    const maxFillW =
      tightness === 0 ? baseMaxFillW : clamp(baseMaxFillW + tightness * 0.08, targetFillW + 0.06, 0.96);
    const fillWBandPenalty =
      fillW < minFillW
        ? (minFillW - fillW) * 1.8
        : fillW > maxFillW
          ? (fillW - maxFillW) * 2.2
          : 0;
    const fillWScore = clamp01(1 - Math.abs(fillW - targetFillW) * 1.6 - fillWBandPenalty);
    fillScore = 0.55 * fillHScore + 0.45 * fillWScore;
  }

  // 2. Eye-line & directional lead room alignment (25%)
  const relEyeY = (geom.eyeAnchorY - rect.y1) / ch;
  const targetEyeY = effectiveEyeLineForAspect(targets, aspect);
  const eyeScore = clamp01(1 - Math.abs(relEyeY - targetEyeY) / 0.18);

  const leftMargin = (geom.hull.x1 - rect.x1) / cw;
  const rightMargin = (rect.x2 - geom.hull.x2) / cw;
  const totalMarginX = Math.max(leftMargin + rightMargin, 1e-4);
  const actualRightShare = rightMargin / totalMarginX;
  const desiredRightShare =
    leadDirection > 0
      ? 0.50 + 0.18 * leadDirection
      : leadDirection < 0
        ? 0.50 + 0.18 * leadDirection
        : 0.50;
  const leadScore = clamp01(1 - Math.abs(actualRightShare - desiredRightShare) / 0.35);
  const compositionScore = 0.55 * eyeScore + 0.45 * leadScore;

  // 3. Margin & joint safety (20%) — 1.0 whenever safe clearance is met; steep penalty when too tight (clipping risk)
  const headroom = (geom.helmetTopY - rect.y1) / ch;
  const headroomScore =
    headroom >= targets.headroomRatio
      ? 1.0
      : headroom < 0.04 && geom.helmetTopY > 0.02
        ? 0.2
        : clamp01(1 - (targets.headroomRatio - headroom) / Math.max(targets.headroomRatio, 0.06));

  let footroomScore = 1.0;
  if (geom.hasUnclippedAnkle && geom.bladeBottomY !== null) {
    const footroom = (rect.y2 - geom.bladeBottomY) / ch;
    footroomScore =
      footroom >= targets.footroomRatio
        ? 1.0
        : footroom < 0.03 && geom.bladeBottomY < 0.97
          ? 0.2
          : clamp01(1 - (targets.footroomRatio - footroom) / Math.max(targets.footroomRatio, 0.06));
  }
  const trailingMargin = leadDirection >= 0 ? leftMargin : rightMargin;
  const trailingScore =
    trailingMargin >= targets.minTrailingRatio || (hullW / cw > 0.88)
      ? 1.0
      : clamp01(trailingMargin / Math.max(targets.minTrailingRatio, 0.01));

  const safetyScore = 0.40 * headroomScore + 0.35 * footroomScore + 0.25 * trailingScore;

  // 4. Edge cleanliness (15%)
  const edgeScore = 1 - edgeBisectionPenalty(rect, geom.bystanderBoxes);

  // 5. Resolution preservation & gentle native-ratio tie-breaker (5%)
  const zoom = Math.min(1 / cw, 1 / ch);
  const resScore = clamp01(1 - Math.max(0, zoom - 1) / Math.max(maxZoom, 1));
  const aspectSwitchTieBreaker = Math.abs(aspect - nativeAspect) > 0.05 ? -0.01 : 0;

  const resWeight = tightness > 0 ? Math.max(0.01, 0.05 - tightness * 0.03) : 0.05;
  const fillWeight = 0.35 + (0.05 - resWeight);

  return (
    fillWeight * fillScore +
    0.25 * compositionScore +
    0.20 * safetyScore +
    0.15 * edgeScore +
    resWeight * resScore +
    aspectSwitchTieBreaker
  );
}

/**
 * Convert a normalized crop rectangle into exact, non-empty integer pixel bounds.
 */
export function normalizedRectToPixelRect(
  rect: BoundingBoxNormalized,
  imageWidth: number,
  imageHeight: number,
): PixelCropRect {
  const sx = clamp(Math.round(rect.x1 * imageWidth), 0, Math.max(0, imageWidth - 1));
  const sy = clamp(Math.round(rect.y1 * imageHeight), 0, Math.max(0, imageHeight - 1));
  const ex = clamp(Math.round(rect.x2 * imageWidth), sx + 1, imageWidth);
  const ey = clamp(Math.round(rect.y2 * imageHeight), sy + 1, imageHeight);
  return {
    sx,
    sy,
    sw: Math.max(1, ex - sx),
    sh: Math.max(1, ey - sy),
  };
}

const PANO_MIN_ORIG_WIDTH_PX = 2400;
const PANO_MIN_PREVIEW_WIDTH_PX = 1920;
const PANO_MIN_HEIGHT_PX = 720;
const PANO_MIN_HIGH_ISO_HEIGHT_PX = 800;
const PANO_MIN_PLAYER_HEIGHT_PX = 110;
const PANO_MIN_ORIG_MP = 3_500_000;
const PANO_MIN_PREVIEW_MP = 2_000_000;

const PANO_CANDIDATE_ASPECTS = [
  16 / 9,
  2.0,
  21 / 9,
  8 / 3,
  3.0,
  3.25,
  32 / 9,
  3.8,
  4.0,
  4.2,
  40 / 9,
  4.7,
  5.0,
  48 / 9,
] as const;

function computePanoramicMaxHorizontalZoom(iso: number | null | undefined): number {
  const isoVal = iso ?? 1600;
  if (isoVal <= 1600) return 1.45;
  if (isoVal <= 4000) return 1.30;
  if (isoVal <= 8000) return 1.18;
  return 1.10;
}

function findCandidateKeypoints(
  layer2: Layer2PoseAnalysis | null,
  detectionIndex: number | null | undefined,
): Keypoint2D[] | null {
  if (!layer2 || detectionIndex == null) return null;
  const cand: CandidatePlayerPose | undefined = layer2.candidatePoses?.find(
    (c) => c.detectionIndex === detectionIndex,
  );
  if (cand?.keypoints && cand.keypoints.length >= 17) return cand.keypoints;
  if (detectionIndex === 0 && layer2.primaryKeypoints) return layer2.primaryKeypoints;
  return null;
}

/**
 * Builds the inviolable Panoramic Safety Hull (`S_pano`) protecting:
 * - Shooter helmet, skates, gloves, and stick-release / windup envelope
 * - Goalie mask, butterfly pads, gloves, and detected goal structure (posts/crossbar)
 * - Action corridor, detected puck, and participating corridor defenders
 */
export function buildPanoramicSafetyHull(
  pano: PanoramicActionAnalysis,
  layer2: Layer2PoseAnalysis | null,
): BoundingBoxNormalized | null {
  if (!pano.shooter && !pano.goalie && !pano.goalStructure) return null;

  let hull: BoundingBoxNormalized | null = null;
  const include = (b: BoundingBoxNormalized) => {
    const clamped: BoundingBoxNormalized = {
      x1: clamp01(b.x1),
      y1: clamp01(b.y1),
      x2: clamp01(b.x2),
      y2: clamp01(b.y2),
    };
    hull = hull ? unionBox(hull, clamped) : clamped;
  };

  const playDir = pano.corridor?.playDirection ?? 1;

  if (pano.shooter) {
    const sb = pano.shooter.box;
    const sw = boxWidth(sb);
    const sh = boxHeight(sb);
    const sKps = findCandidateKeypoints(layer2, pano.shooter.detectionIndex);
    const torsoH = Math.max(sh * 0.36, 0.04);

    let x1 = sb.x1 - sw * 0.14;
    let x2 = sb.x2 + sw * 0.14;
    let y1 = sb.y1 - sh * 0.06;
    let y2 = sb.y2 + sh * 0.07;

    // Expand toward corridor for stick release & follow-through
    const forwardPad = torsoH * 0.30;
    const windupBackPad = pano.phase === "windup" ? torsoH * 0.20 : torsoH * 0.08;
    if (playDir === 1) {
      x2 += forwardPad;
      x1 -= windupBackPad;
    } else {
      x1 -= forwardPad;
      x2 += windupBackPad;
    }

    if (sKps) {
      const lEye = visKp(sKps, KP_LEFT_EYE);
      const rEye = visKp(sKps, KP_RIGHT_EYE);
      const nose = visKp(sKps, KP_NOSE);
      const headRef = midpoint(lEye, rEye) ?? nose;
      if (headRef) {
        y1 = Math.min(y1, headRef.y - sh * 0.14);
      }
      const lAnkle = visKp(sKps, KP_LEFT_ANKLE);
      const rAnkle = visKp(sKps, KP_RIGHT_ANKLE);
      if (lAnkle || rAnkle) {
        const maxAnkY = Math.max(lAnkle?.y ?? 0, rAnkle?.y ?? 0);
        y2 = Math.max(y2, maxAnkY + sh * 0.08);
      }
      for (const [wIdx, eIdx] of [
        [KP_LEFT_WRIST, KP_LEFT_ELBOW],
        [KP_RIGHT_WRIST, KP_RIGHT_ELBOW],
      ] as const) {
        const w = visKp(sKps, wIdx, 0.2);
        const e = visKp(sKps, eIdx, 0.2);
        if (w) {
          const extX = e ? (w.x - e.x) * 0.40 : 0;
          const extY = e ? (w.y - e.y) * 0.40 : 0;
          x1 = Math.min(x1, w.x + extX - 0.012);
          x2 = Math.max(x2, w.x + extX + 0.012);
          y1 = Math.min(y1, w.y + extY - 0.012);
          y2 = Math.max(y2, w.y + extY + 0.012);
        }
      }
    }
    include({ x1, y1, x2, y2 });
  }

  if (pano.goalie) {
    const gb = pano.goalie.box;
    const gw = boxWidth(gb);
    const gh = boxHeight(gb);
    const leadGoalPad = gw * 0.24;
    include({
      x1: gb.x1 - (playDir === -1 ? leadGoalPad * 1.15 : leadGoalPad),
      y1: gb.y1 - gh * 0.12,
      x2: gb.x2 + (playDir === 1 ? leadGoalPad * 1.15 : leadGoalPad),
      y2: gb.y2 + gh * 0.10,
    });
  }

  if (pano.goalStructure) {
    const b = pano.goalStructure.box;
    include({
      x1: b.x1 - 0.015,
      y1: b.y1 - 0.02,
      x2: b.x2 + 0.015,
      y2: b.y2 + 0.015,
    });
  }

  if (pano.corridor) {
    include(pano.corridor.bounds);
    if (hull && layer2?.candidatePoses && pano.corridor.defenderIndices.length > 0) {
      const baseTop = (hull as BoundingBoxNormalized).y1;
      const baseBottom = (hull as BoundingBoxNormalized).y2;
      const baseH = Math.max(0.05, baseBottom - baseTop);
      for (const defIdx of pano.corridor.defenderIndices) {
        const def = layer2.candidatePoses.find((c) => c.detectionIndex === defIdx);
        if (!def) continue;
        if (def.box.y1 >= baseTop - baseH * 0.25 && def.box.y2 <= baseBottom + baseH * 0.25) {
          include({
            x1: def.box.x1,
            y1: def.box.y1 - boxHeight(def.box) * 0.04,
            x2: def.box.x2,
            y2: def.box.y2 + boxHeight(def.box) * 0.04,
          });
        }
      }
    }
  }

  if (pano.puck) {
    include({
      x1: pano.puck.box.x1 - 0.015,
      y1: pano.puck.box.y1 - 0.015,
      x2: pano.puck.box.x2 + 0.015,
      y2: pano.puck.box.y2 + 0.015,
    });
  }

  return hull;
}

/**
 * Dedicated ultra-wide continuous auto-crop solver for `"panoramic_action"` photos
 * (`specs/panoramic-action.md` §6). Targets `3.56:1` through `5.33:1` with graceful
 * fallback down to `16:9` (`1.78:1`) and dedicated panoramic pixel/ISO constraints.
 */
function computePanoramicCropDecision(
  pano: PanoramicActionAnalysis,
  override: PanoramicOperatorOverride | null | undefined,
  layer2: Layer2PoseAnalysis | null,
  iso: number | null | undefined,
  imageWidth: number,
  imageHeight: number,
  tightness = 0,
  cropAdjustment = 0,
): CropDecision {
  const nativeAspect = imageWidth / imageHeight;
  const leadDirection = pano.corridor?.playDirection ?? 1;

  if (override?.disablePanoramicCrop) {
    return skipDecision("disabled", imageWidth, imageHeight, "panoramic_action", null, leadDirection);
  }

  const hull = buildPanoramicSafetyHull(pano, layer2);
  if (!hull) {
    return skipDecision("no_subject", imageWidth, imageHeight, "panoramic_action", null, leadDirection);
  }

  const isFullResOriginal = imageWidth * imageHeight >= 10_000_000;
  const minWidthPx = isFullResOriginal
    ? PANO_MIN_ORIG_WIDTH_PX
    : Math.min(PANO_MIN_PREVIEW_WIDTH_PX, imageWidth);
  const minHeightPx = (iso ?? 1600) > 6400 ? PANO_MIN_HIGH_ISO_HEIGHT_PX : PANO_MIN_HEIGHT_PX;
  const minMegapixels = isFullResOriginal ? PANO_MIN_ORIG_MP : PANO_MIN_PREVIEW_MP;

  const shooterPxH = pano.shooter ? boxHeight(pano.shooter.box) * imageHeight : Infinity;
  const goaliePxH = pano.goalie ? boxHeight(pano.goalie.box) * imageHeight : Infinity;
  const minAnchorPxH = Math.min(shooterPxH, goaliePxH);
  if (
    imageWidth < minWidthPx ||
    imageHeight < minHeightPx ||
    (Number.isFinite(minAnchorPxH) && minAnchorPxH < PANO_MIN_PLAYER_HEIGHT_PX)
  ) {
    return skipDecision("below_resolution_floor", imageWidth, imageHeight, "panoramic_action", hull, leadDirection);
  }

  const baseMaxHorizZoom = computePanoramicMaxHorizontalZoom(iso);
  const maxHorizZoom =
    tightness === 0
      ? baseMaxHorizZoom
      : tightness > 0
        ? Math.min(2.2, baseMaxHorizZoom * (1 + tightness * 0.30))
        : 1 + (baseMaxHorizZoom - 1) * clamp(1 + tightness * 0.85, 0.10, 1);
  const hullW = boxWidth(hull);
  const hullH = boxHeight(hull);
  const minHeadroomFrac = tightness === 0 ? 0.09 : clamp(0.09 - tightness * 0.04, 0.03, 0.18);
  const minFootroomFrac = tightness === 0 ? 0.09 : clamp(0.09 - tightness * 0.04, 0.03, 0.18);
  const targetMarginFrac = tightness === 0 ? 0.12 : clamp(0.12 - tightness * 0.05, 0.04, 0.24);
  const vertFillMin = tightness === 0 ? 0.62 : clamp(0.62 + tightness * 0.12, 0.34, 0.84);
  const vertFillMax = tightness === 0 ? 0.78 : clamp(0.78 + tightness * 0.10, vertFillMin + 0.10, 0.94);

  const operatorAspect =
    typeof override?.preferredAspect === "number" &&
    Number.isFinite(override.preferredAspect) &&
    override.preferredAspect >= 1.5
      ? clamp(override.preferredAspect, PANORAMIC_MIN_ASPECT, PANORAMIC_PREFERRED_MAX_ASPECT)
      : null;

  const rawWidthCandidates =
    tightness > 0
      ? [1.0, 0.96, 0.92, 0.88, 0.84, 0.78, 0.72, 0.66]
      : [1.0, 0.96, 0.92, 0.88, 0.84, 0.78];
  const widthCandidates = rawWidthCandidates.filter(
    (w) => w >= hullW && 1 / w <= maxHorizZoom + 1e-4 && w * imageWidth >= minWidthPx - 0.5,
  );
  if (widthCandidates.length === 0) {
    widthCandidates.push(1.0);
  }

  const participatingIndices = new Set<number>([
    ...(pano.shooter?.detectionIndex != null ? [pano.shooter.detectionIndex] : []),
    ...(pano.goalie?.detectionIndex != null ? [pano.goalie.detectionIndex] : []),
    ...(pano.corridor?.defenderIndices ?? []),
  ]);
  const bystanders: BoundingBoxNormalized[] = (layer2?.candidatePoses ?? [])
    .filter((c) => !participatingIndices.has(c.detectionIndex))
    .map((c) => c.box);

  let bestRect: BoundingBoxNormalized | null = null;
  let bestAspect = nativeAspect;
  let bestScore = -Infinity;

  const yNudges = [-0.03, -0.015, 0, 0.015, 0.03];

  for (const w of widthCandidates) {
    const minNeededH = clamp(hullH / (1 - minHeadroomFrac - minFootroomFrac), hullH, 1.0);
    const tightHullAspect = clamp(
      (w * nativeAspect) / Math.max(0.05, minNeededH),
      PANORAMIC_MIN_ASPECT,
      PANORAMIC_PREFERRED_MAX_ASPECT,
    );

    const aspectSet: number[] = operatorAspect
      ? [operatorAspect]
      : [...PANO_CANDIDATE_ASPECTS, tightHullAspect];

    for (const aspect of aspectSet) {
      const h = (w * nativeAspect) / aspect;
      if (h > 1 + 1e-5 || h < hullH - 1e-4) continue;

      const sw = w * imageWidth;
      const sh = h * imageHeight;
      if (sw < minWidthPx - 0.5 || sh < minHeightPx - 0.5 || sw * sh < minMegapixels - 100) {
        continue;
      }

      const hullCx = (hull.x1 + hull.x2) * 0.5;
      let x1 = clamp(hullCx - w * 0.5, 0, 1 - w);
      if (x1 > hull.x1) x1 = Math.max(0, hull.x1);
      if (x1 + w < hull.x2) x1 = Math.min(1 - w, hull.x2 - w);
      if (x1 > hull.x1 + 1e-4 || x1 + w < hull.x2 - 1e-4) continue;

      const baseY1 = clamp(hull.y1 - (h - hullH) * 0.50, 0, 1 - h);

      for (const dy of yNudges) {
        let y1 = clamp(baseY1 + dy, 0, 1 - h);
        if (y1 > hull.y1) y1 = Math.max(0, hull.y1);
        if (y1 + h < hull.y2) y1 = Math.min(1 - h, hull.y2 - h);
        if (y1 > hull.y1 + 1e-4 || y1 + h < hull.y2 - 1e-4) continue;

        const rect: BoundingBoxNormalized = {
          x1: clamp01(x1),
          y1: clamp01(y1),
          x2: clamp01(x1 + w),
          y2: clamp01(y1 + h),
        };

        const headMargin = (hull.y1 - rect.y1) / h;
        const footMargin = (rect.y2 - hull.y2) / h;
        const headScore = clamp01(1 - Math.abs(headMargin - targetMarginFrac) / 0.18);
        const footScore = clamp01(1 - Math.abs(footMargin - targetMarginFrac) / 0.18);
        const coverageScore = 0.50 * headScore + 0.50 * footScore;

        const vertTrim = 1 - h;
        const emptyReductionScore = clamp01(vertTrim / 0.68);

        const horizKeepScore = clamp01(1 - (1 - w) * (tightness > 0 ? 1.8 : 3.0));
        const spanFill = hullW / w;
        const spanMin = tightness === 0 ? 0.58 : clamp(0.58 + tightness * 0.12, 0.38, 0.82);
        const spanMax = tightness === 0 ? 0.88 : clamp(0.88 + tightness * 0.06, spanMin + 0.10, 0.96);
        const spanScore =
          spanFill >= spanMin && spanFill <= spanMax
            ? 1.0
            : spanFill < spanMin
              ? clamp01(spanFill / spanMin)
              : clamp01(1 - (spanFill - spanMax) / 0.18);
        const horizUtilScore = 0.60 * horizKeepScore + 0.40 * spanScore;

        let aspectScore: number;
        if (aspect >= PANORAMIC_PREFERRED_MIN_ASPECT && aspect <= PANORAMIC_PREFERRED_MAX_ASPECT) {
          aspectScore = 1.0;
        } else if (aspect < PANORAMIC_PREFERRED_MIN_ASPECT) {
          aspectScore =
            0.42 +
            0.58 *
              clamp01(
                (aspect - PANORAMIC_MIN_ASPECT) /
                  (PANORAMIC_PREFERRED_MIN_ASPECT - PANORAMIC_MIN_ASPECT),
              );
        } else {
          aspectScore = 0.85;
        }
        const nearCanonical = PANORAMIC_ASPECT_PRESETS.some(
          (p) => Math.abs(p.ratio - aspect) <= 0.08,
        );
        if (nearCanonical) aspectScore = Math.min(1.02, aspectScore + 0.015);

        const vertFill = hullH / h;
        const vertCompScore =
          vertFill >= vertFillMin && vertFill <= vertFillMax
            ? 1.0
            : vertFill < vertFillMin
              ? clamp01(vertFill / vertFillMin)
              : clamp01(1 - (vertFill - vertFillMax) / 0.28);

        let edgePenalty = 0;
        for (const b of bystanders) {
          const bw = boxWidth(b);
          if (bw <= 1e-4) continue;
          const cutL = b.x1 < rect.x1 && b.x2 > rect.x1 ? (rect.x1 - b.x1) / bw : 0;
          const cutR = b.x1 < rect.x2 && b.x2 > rect.x2 ? (b.x2 - rect.x2) / bw : 0;
          if ((cutL >= 0.20 && cutL <= 0.80) || (cutR >= 0.20 && cutR <= 0.80)) {
            edgePenalty += 0.25;
          }
        }
        const leftBreath = (hull.x1 - rect.x1) / w;
        const rightBreath = (rect.x2 - hull.x2) / w;
        const balanceScore = clamp01(1 - Math.abs(leftBreath - rightBreath) * 2.5 - edgePenalty);

        const interactionScore = clamp01((pano.corridor?.corridorQualityScore ?? 75) / 100);
        const resScore = clamp01((sw * sh) / Math.max(1, imageWidth * imageHeight * 0.45));

        const totalScore =
          0.22 * coverageScore +
          0.16 * emptyReductionScore +
          0.15 * horizUtilScore +
          0.14 * aspectScore +
          0.10 * vertCompScore +
          0.09 * balanceScore +
          0.08 * interactionScore +
          0.06 * resScore;

        if (totalScore > bestScore) {
          bestScore = totalScore;
          bestRect = rect;
          bestAspect = aspect;
        }
      }
    }
  }

  if (!bestRect) {
    if (operatorAspect) {
      // Honor explicit operator aspect preset instead of silently disabling cropping
      // when the preset is tighter than the strict hull or preview-res height floor.
      const fallbackW = 1.0;
      const fallbackH = clamp((fallbackW * nativeAspect) / operatorAspect, 0.12, 1.0);
      const hullCy = (hull.y1 + hull.y2) * 0.5;
      const fallbackY1 = clamp(hullCy - fallbackH * 0.5, 0, 1 - fallbackH);
      bestRect = {
        x1: 0,
        y1: clamp01(fallbackY1),
        x2: 1,
        y2: clamp01(fallbackY1 + fallbackH),
      };
      bestAspect = (fallbackW * imageWidth) / Math.max(1, fallbackH * imageHeight);
    } else {
      return skipDecision("no_valid_crop", imageWidth, imageHeight, "panoramic_action", hull, leadDirection);
    }
  }

  let finalRect = bestRect;
  let finalAspect = bestAspect;
  const effectiveHeightScale =
    override?.heightScale && override.heightScale !== 1
      ? override.heightScale
      : cropAdjustment !== 0
        ? clamp(1 - (cropAdjustment / 100) * 0.22, 0.75, 1.35)
        : 1;
  if ((override && override.verticalOffset) || effectiveHeightScale !== 1) {
    const curW = boxWidth(finalRect);
    const curH = boxHeight(finalRect);
    const curCy = (finalRect.y1 + finalRect.y2) * 0.5;
    const scale = clamp(effectiveHeightScale, 0.70, 1.60);
    const nextH = clamp(curH * scale, Math.max(0.10, minHeightPx / imageHeight), 1.0);
    const nextCy = curCy + (override?.verticalOffset ?? 0);
    const nextY1 = clamp(nextCy - nextH * 0.5, 0, 1 - nextH);
    finalRect = {
      x1: finalRect.x1,
      y1: clamp01(nextY1),
      x2: finalRect.x2,
      y2: clamp01(nextY1 + nextH),
    };
    finalAspect = (curW * imageWidth) / Math.max(1, nextH * imageHeight);
  }

  const horizZoom = 1 / Math.max(1e-4, boxWidth(finalRect));
  return {
    applied: true,
    reason: "cropped",
    profile: "panoramic_action",
    rect: finalRect,
    safetyHull: hull,
    leadDirection,
    zoomFactor: Math.round(horizZoom * 100) / 100,
    aspectRatio: Math.round(finalAspect * 1000) / 1000,
  };
}

/**
 * Compute a safe, composition-aware crop decision for an analyzed hockey photo.
 */
export function computeSmartCrop(
  input: SmartCropInput,
  imageWidth: number,
  imageHeight: number,
): CropDecision {
  if (input.mode === "none") {
    return skipDecision("disabled", imageWidth, imageHeight);
  }

  const layer2 = input.layer2;
  if (
    !layer2 ||
    layer2.playerCount === 0 ||
    layer2.framingType === "no_subject" ||
    !layer2.primarySubjectBox
  ) {
    return skipDecision("no_subject", imageWidth, imageHeight);
  }

  if (layer2.fallbackReason) {
    return skipDecision("fallback_pose", imageWidth, imageHeight);
  }

  // Team posed-photo guard always takes priority
  if (hasAnyAction(input.actions, ["team"])) {
    return skipDecision("team_or_wide_group", imageWidth, imageHeight);
  }

  const aggressiveness: CropAggressiveness = input.aggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS;
  const cropAdjustment = normalizeCropAdjustment(input.cropAdjustment);
  const tightness = resolveEffectiveTightness(aggressiveness, cropAdjustment);

  // Dispatch active Panoramic Action photos BEFORE the `team_or_wide_group` skip guard
  // and BEFORE standard 1200px short-edge / 4:5 Instagram constraints.
  if (
    isActivePanoramicPhoto({
      layer2,
      panoramicAction: input.panoramicAction,
      panoramicOverride: input.panoramicOverride ?? undefined,
    })
  ) {
    const effectivePano = resolveEffectivePanoramicAction({
      layer2,
      panoramicAction: input.panoramicAction,
      panoramicOverride: input.panoramicOverride ?? undefined,
    });
    if (effectivePano) {
      if (!Number.isFinite(imageWidth) || !Number.isFinite(imageHeight) || imageWidth < 320 || imageHeight < 240) {
        return skipDecision("below_resolution_floor", imageWidth, imageHeight, "panoramic_action");
      }
      return computePanoramicCropDecision(
        effectivePano,
        input.panoramicOverride,
        layer2,
        input.iso,
        imageWidth,
        imageHeight,
        tightness,
        cropAdjustment,
      );
    }
  }

  // Resolution floor check on actual decoded pixels
  const sourceFloor = resolutionFloorForAspect(
    input.mode === "adaptive" ? INSTAGRAM_PORTRAIT_ASPECT : 1.5,
    cropAdjustment,
  );
  if (
    !Number.isFinite(imageWidth) ||
    !Number.isFinite(imageHeight) ||
    Math.min(imageWidth, imageHeight) < sourceFloor.shortEdge ||
    Math.max(imageWidth, imageHeight) < sourceFloor.longEdge
  ) {
    return skipDecision("below_resolution_floor", imageWidth, imageHeight);
  }

  const kps = layer2.primaryKeypoints;
  const confidentKps = kps ? kps.filter((kp) => kp.score >= KP_CONF).length : 0;
  const hasUpperAnchor = kps
    ? kps.slice(0, 7).some((kp) => kp.score >= 0.25)
    : false;
  if (confidentKps < 4 || !hasUpperAnchor) {
    return skipDecision("low_keypoint_confidence", imageWidth, imageHeight);
  }

  const groupSubjects = getActiveGroupSubjects(
    layer2,
    input.disableGroupAutoCrop,
    input.manualGroupCategory,
    input.manualExcludedSubjectIds,
  );

  // Team / wide-group guard (non-panoramic wide shots; true 2-3 subject interactions bypass only when compact <= 0.85 width)
  if (groupSubjects.length >= 2) {
    let groupSpan = groupSubjects[0]!.box;
    for (let i = 1; i < groupSubjects.length; i++) {
      groupSpan = unionBox(groupSpan, groupSubjects[i]!.box);
    }
    if (boxWidth(groupSpan) > 0.85) {
      return skipDecision("team_or_wide_group", imageWidth, imageHeight);
    }
  } else {
    if (hasAnyAction(input.actions, ["team"])) {
      return skipDecision("team_or_wide_group", imageWidth, imageHeight);
    }
    if (layer2.playerCount >= 4) {
      const others = layer2.otherPlayerBoxes ?? [];
      if (others.length >= 3) {
        let allSpan = layer2.primarySubjectBox;
        for (const o of others) {
          if (!o.isReferee && o.score >= 0.35) allSpan = unionBox(allSpan, o.box);
        }
        if (boxWidth(allSpan) > 0.65) {
          return skipDecision("team_or_wide_group", imageWidth, imageHeight);
        }
      } else if (layer2.playerCount >= 5) {
        return skipDecision("team_or_wide_group", imageWidth, imageHeight);
      }
    }
  }

  const nativeAspect = imageWidth / imageHeight;
  const pBox = layer2.primarySubjectBox;
  const suppressPeerUnion =
    groupSubjects.length >= 2 ||
    Boolean(input.disableGroupAutoCrop) ||
    input.manualGroupCategory === "incidental_group";
  const interactingPeers = suppressPeerUnion
    ? []
    : findInteractingPeers(pBox, layer2.otherPlayerBoxes);
  const profile = classifyShotProfile(
    layer2,
    input.actions,
    kps,
    interactingPeers,
    groupSubjects,
    input.manualGroupCategory,
  );
  const leadDirection = computeLeadDirection(layer2, kps, profile, nativeAspect);

  const geom = buildSafetyGeometry(
    layer2,
    kps,
    profile,
    leadDirection,
    interactingPeers,
    nativeAspect,
    input.foregroundObstructionRatio,
    groupSubjects,
    tightness,
    cropAdjustment,
  );
  const targets = adjustTargetsForTightness(
    getProfileTargets(profile, geom.hasUnclippedAnkle),
    tightness,
  );
  const missingMultiBoxes =
    profile === "multi_player" &&
    interactingPeers.length === 0 &&
    layer2.playerCount >= 2 &&
    (!layer2.otherPlayerBoxes || layer2.otherPlayerBoxes.length === 0);
  const maxZoom = computeMaxZoom(input.iso, layer2, missingMultiBoxes, tightness, cropAdjustment);
  const allowedAspects = getAllowedAspectRatios(
    input.mode,
    nativeAspect,
    profile,
    geom.hull,
    interactingPeers,
    layer2,
    groupSubjects.length,
  );

  const anchorBottomToFrame =
    !geom.hasUnclippedAnkle &&
    !(cropAdjustment > 40 && groupSubjects.length < 2 && interactingPeers.length === 0) &&
    (pBox.y2 >= 0.96 || (input.foregroundObstructionRatio ?? 0) >= 0.25);

  const hullW = boxWidth(geom.hull);
  const hullH = boxHeight(geom.hull);

  // Generate and evaluate candidate rectangles across allowed aspects, scales, and small nudges
  const scaleFactors =
    tightness === 0
      ? [0.94, 1.0, 1.08, 1.16, 1.26, 1.38]
      : [0.84, 0.90, 0.95, 1.0, 1.06, 1.14, 1.24, 1.38, 1.54, 1.75];
  const nudges: Array<[number, number]> = [
    [0, 0],
    [-0.03, 0],
    [0.03, 0],
    [0, -0.025],
    [0, 0.025],
  ];

  let bestRect: BoundingBoxNormalized | null = null;
  let bestAspect = nativeAspect;
  let bestScore = -Infinity;

  for (const aspect of allowedAspects) {
    const wRatio = aspect / nativeAspect; // w = h * wRatio
    const maxH = Math.min(1, 1 / wRatio);
    const { shortEdge, longEdge } = resolutionFloorForAspect(aspect, cropAdjustment);

    // Minimum normalized height satisfying hull, headroom/footroom, resolution floor, and max zoom
    const minHForHull = Math.max(hullH, hullW / wRatio);
    const minHForMargins = hullH / Math.max(targets.maxFillH, 0.5);
    const minHForPx =
      aspect >= 1
        ? Math.max(shortEdge / imageHeight, longEdge / (imageWidth * wRatio))
        : Math.max(longEdge / imageHeight, shortEdge / (imageWidth * wRatio));
    const minHForZoom = Math.min(1 / maxZoom, 1 / (maxZoom * wRatio));

    const minValidH = Math.max(minHForHull, minHForPx, minHForZoom);
    if (minValidH > maxH + 1e-5) continue;

    const idealH = clamp(hullH / targets.targetFillH, Math.max(minValidH, minHForMargins), maxH);

    for (const s of scaleFactors) {
      const h = clamp(idealH * s, minValidH, maxH);
      const w = h * wRatio;
      if (w > 1 + 1e-5 || h > 1 + 1e-5) continue;

      // Verify pixel floor and zoom hard limits
      const cropPxW = w * imageWidth;
      const cropPxH = h * imageHeight;
      if (
        Math.min(cropPxW, cropPxH) < shortEdge - 0.5 ||
        Math.max(cropPxW, cropPxH) < longEdge - 0.5
      ) {
        continue;
      }
      const zoom = Math.min(1 / w, 1 / h);
      if (zoom > maxZoom + 1e-4) continue;

      for (const [nx, ny] of nudges) {
        const placed = placeAndClampRect(
          w,
          h,
          geom.hull,
          geom.eyeAnchorY,
          leadDirection,
          targets,
          effectiveEyeLineForAspect(targets, aspect),
          nx,
          ny,
          anchorBottomToFrame,
        );
        if (!placed) continue;

        const repaired = snapAwayFromForbiddenJoints(
          placed,
          aspect,
          nativeAspect,
          geom,
          leadDirection,
          targets,
          anchorBottomToFrame,
        );
        if (!repaired) continue;

        // Re-verify hard invariants after snapping
        const rW = boxWidth(repaired);
        const rH = boxHeight(repaired);
        const rPxW = rW * imageWidth;
        const rPxH = rH * imageHeight;
        if (
          Math.min(rPxW, rPxH) < shortEdge - 0.5 ||
          Math.max(rPxW, rPxH) < longEdge - 0.5
        ) {
          continue;
        }
        if (Math.min(1 / rW, 1 / rH) > maxZoom + 1e-4) continue;
        if (
          repaired.x1 > geom.hull.x1 + 1e-4 ||
          repaired.x2 < geom.hull.x2 - 1e-4 ||
          repaired.y1 > geom.hull.y1 + 1e-4 ||
          repaired.y2 < geom.hull.y2 - 1e-4
        ) {
          continue;
        }

        const score = scoreCandidate(
          repaired,
          geom,
          targets,
          leadDirection,
          nativeAspect,
          aspect,
          maxZoom,
          input.mode,
          tightness,
        );
        if (score > bestScore) {
          bestScore = score;
          bestRect = repaired;
          bestAspect = aspect;
        }
      }
    }
  }

  if (!bestRect) {
    return skipDecision("no_valid_crop", imageWidth, imageHeight, profile, geom.hull, leadDirection);
  }

  const areaTrim = 1 - boxArea(bestRect);
  const fullScore = scoreCandidate(
    FULL_FRAME,
    geom,
    targets,
    leadDirection,
    nativeAspect,
    nativeAspect,
    maxZoom,
    input.mode,
    tightness,
  );

  // Already well-framed / do-no-harm gate (modulated by global aggressiveness and explicit per-photo adjustment)
  let skipAsWellFramed: boolean;
  if (cropAdjustment > 0) {
    // Explicit operator "crop more": honor even subtle tightenings unless virtually full frame.
    skipAsWellFramed = areaTrim < 0.015;
  } else if (cropAdjustment < 0) {
    // Explicit operator "crop less": keep looser crop steps visible until essentially full frame.
    skipAsWellFramed = areaTrim < 0.04 || (cropAdjustment <= -95 && areaTrim < 0.12);
  } else if (aggressiveness === "conservative") {
    const alreadyIdealFraming =
      (layer2.framingType === "whole_body" || layer2.framingType === "portrait_closeup") &&
      layer2.framingScore >= 80 &&
      boxHeight(pBox) >= 0.50 &&
      boxHeight(pBox) <= 0.90 &&
      areaTrim < 0.24;
    const trivialCrop = areaTrim < 0.14;
    const marginalCrop = areaTrim < 0.24 && bestScore - fullScore < 0.12;
    const noImprovement = bestScore <= fullScore + 0.05;
    skipAsWellFramed = alreadyIdealFraming || trivialCrop || marginalCrop || noImprovement;
  } else if (aggressiveness === "aggressive") {
    const alreadyIdealFraming =
      (layer2.framingType === "whole_body" || layer2.framingType === "portrait_closeup") &&
      layer2.framingScore >= 92 &&
      boxHeight(pBox) >= 0.72 &&
      boxHeight(pBox) <= 0.90 &&
      areaTrim < 0.08;
    const trivialCrop = areaTrim < 0.04;
    const marginalCrop = areaTrim < 0.08 && bestScore - fullScore < 0.03;
    const noImprovement = bestScore <= fullScore + 0.005;
    skipAsWellFramed = alreadyIdealFraming || trivialCrop || marginalCrop || noImprovement;
  } else if (aggressiveness === "very_aggressive") {
    const trivialCrop = areaTrim < 0.02;
    const noImprovement = bestScore <= fullScore - 0.03;
    skipAsWellFramed = trivialCrop || noImprovement;
  } else {
    // Balanced (default): exact original do-no-harm thresholds.
    const alreadyIdealFraming =
      (layer2.framingType === "whole_body" || layer2.framingType === "portrait_closeup") &&
      layer2.framingScore >= 86 &&
      boxHeight(pBox) >= 0.58 &&
      boxHeight(pBox) <= 0.88 &&
      areaTrim < 0.15;
    const trivialCrop = areaTrim < 0.08;
    const marginalCrop = areaTrim < 0.15 && bestScore - fullScore < 0.08;
    const noImprovement = bestScore <= fullScore + 0.025;
    skipAsWellFramed = alreadyIdealFraming || trivialCrop || marginalCrop || noImprovement;
  }

  if (skipAsWellFramed) {
    return skipDecision(
      "already_well_framed",
      imageWidth,
      imageHeight,
      profile,
      geom.hull,
      leadDirection,
    );
  }

  const zoomFactor = Math.min(1 / boxWidth(bestRect), 1 / boxHeight(bestRect));
  return {
    applied: true,
    reason: "cropped",
    profile,
    rect: bestRect,
    safetyHull: geom.hull,
    leadDirection,
    zoomFactor: Math.round(zoomFactor * 100) / 100,
    aspectRatio: Math.round(bestAspect * 1000) / 1000,
  };
}

export const CROP_PROFILE_LABELS: Record<CropShotProfile, string> = {
  portrait: "Portrait",
  three_quarter: "Three-quarter",
  full_body: "Full-body",
  shooting: "Shooting",
  goalie_save: "Goalie save",
  celebration: "Celebration",
  multi_player: "Battle / multi-player",
  group_portrait: "Group portrait",
  group_celebration: "Group celebration",
  two_player_interaction: "Two-player interaction",
  three_player_interaction: "Three-player interaction",
  panoramic_action: "Panoramic action",
};

export function cropProfileLabel(profile: string | null | undefined): string {
  if (!profile) return "Full frame";
  return (CROP_PROFILE_LABELS as Record<string, string>)[profile] ?? profile;
}

/** Human-readable crop aspect ratio label (e.g. "4:5 portrait", "4:1 panoramic"). */
export function formatCropAspectLabel(aspectRatio: number): string {
  if (!Number.isFinite(aspectRatio) || aspectRatio <= 0) return "Original";
  if (Math.abs(aspectRatio - 0.8) < 0.03) return "4:5 portrait";
  if (Math.abs(aspectRatio - 2 / 3) < 0.03) return "2:3 portrait";
  if (Math.abs(aspectRatio - 0.75) < 0.03) return "3:4 portrait";
  if (Math.abs(aspectRatio - 4 / 3) < 0.03) return "4:3 landscape";
  if (Math.abs(aspectRatio - 1.5) < 0.03) return "3:2 landscape";
  if (Math.abs(aspectRatio - 16 / 9) < 0.04) return "16:9 landscape";
  if (Math.abs(aspectRatio - 21 / 9) < 0.06) return "21:9 panoramic";
  if (Math.abs(aspectRatio - 3.0) < 0.08) return "3:1 panoramic";
  if (Math.abs(aspectRatio - 32 / 9) < 0.08) return "32:9 panoramic";
  if (Math.abs(aspectRatio - 4.0) < 0.08) return "4:1 panoramic";
  if (Math.abs(aspectRatio - 40 / 9) < 0.08) return "40:9 panoramic";
  if (Math.abs(aspectRatio - 5.0) < 0.08) return "5:1 panoramic";
  if (Math.abs(aspectRatio - 48 / 9) < 0.09) return "48:9 panoramic";
  if (Math.abs(aspectRatio - 1) < 0.03) return "1:1 square";
  if (aspectRatio >= 2.2) return `${aspectRatio.toFixed(2)}:1 panoramic`;
  const orient = aspectRatio < 1 ? "portrait" : "landscape";
  return `${aspectRatio.toFixed(2)}:1 ${orient}`;
}

/**
 * Resolve oriented full-frame dimensions from EXIF metadata + Layer 1 oriented preview dims.
 * Aligns portrait/landscape orientation with Layer 2 normalized coordinates when EXIF is unrotated.
 */
export function resolveOrientedFullDimensions(
  exif: { width: number | null; height: number | null; orientation?: number },
  layer1?: { width: number; height: number } | null,
): { width: number; height: number } {
  let w = exif.width ?? 0;
  let h = exif.height ?? 0;
  if (w > 0 && h > 0) {
    const swapByExif =
      exif.orientation !== undefined && exif.orientation >= 5 && exif.orientation <= 8;
    const layer1Disagrees =
      layer1 &&
      layer1.width > 0 &&
      layer1.height > 0 &&
      (layer1.width > layer1.height) !== (w > h);
    if (layer1Disagrees || (!layer1 && swapByExif)) {
      const tmp = w;
      w = h;
      h = tmp;
    }
    return { width: w, height: h };
  }
  if (layer1 && layer1.width > 0 && layer1.height > 0) {
    return { width: layer1.width, height: layer1.height };
  }
  return { width: 0, height: 0 };
}

/**
 * Build a complete `SmartCropInput` from a `PhotoRecord` so pipeline previews and
 * full-resolution Enhanced Picks exports honor identical group, panoramic,
 * aggressiveness, and per-photo crop overrides.
 */
export function buildSmartCropInput(
  photo: Pick<
    PhotoRecord,
    | "exif"
    | "layer1"
    | "layer2"
    | "layer3"
    | "cropAdjustment"
    | "cropModeOverride"
    | "disableGroupAutoCrop"
    | "manualGroupCategory"
    | "manualExcludedSubjectIds"
    | "panoramicAction"
    | "panoramicOverride"
  >,
  mode: EnhanceCropMode = "original",
  aggressiveness: CropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
): SmartCropInput {
  const effectiveMode: EnhanceCropMode =
    mode === "none" ? "none" : (photo.cropModeOverride ?? mode);
  return {
    mode: effectiveMode,
    aggressiveness,
    cropAdjustment: normalizeCropAdjustment(photo.cropAdjustment),
    layer2: photo.layer2,
    actions: photo.layer3?.actions,
    iso: photo.exif.iso,
    foregroundObstructionRatio: photo.layer1?.foregroundObstructionRatio,
    disableGroupAutoCrop: photo.disableGroupAutoCrop,
    manualGroupCategory: photo.manualGroupCategory,
    manualExcludedSubjectIds: photo.manualExcludedSubjectIds,
    panoramicAction: photo.panoramicAction,
    panoramicOverride: photo.panoramicOverride,
  };
}

/**
 * Compute and package the pipeline-level auto-crop recommendation for a `PhotoRecord`.
 * Ignores `photo.disableAutoCrop` so toggling the operator override back on restores the crop
 * immediately without re-running the pipeline.
 */
export function computePhotoAutoCrop(
  photo: Pick<
    PhotoRecord,
    | "exif"
    | "layer1"
    | "layer2"
    | "layer3"
    | "cropAdjustment"
    | "cropModeOverride"
    | "disableGroupAutoCrop"
    | "manualGroupCategory"
    | "manualExcludedSubjectIds"
    | "panoramicAction"
    | "panoramicOverride"
  >,
  mode: EnhanceCropMode = "original",
  aggressiveness: CropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
): AutoCropResult {
  const { width, height } = resolveOrientedFullDimensions(photo.exif, photo.layer1);
  const input = buildSmartCropInput(photo, mode, aggressiveness);
  const decision = computeSmartCrop(input, width, height);
  const cropAdjustment = normalizeCropAdjustment(photo.cropAdjustment);
  return {
    applied: decision.applied,
    reason: decision.reason,
    profile: decision.profile,
    rect: decision.rect,
    leadDirection: decision.leadDirection,
    zoomFactor: decision.zoomFactor,
    aspectRatio: decision.aspectRatio,
    mode: input.mode,
    aggressiveness,
    cropAdjustment: cropAdjustment !== 0 ? cropAdjustment : undefined,
  };
}

/**
 * Returns the active auto-crop to display in previews or apply on export, respecting the
 * operator's per-photo `disableAutoCrop` opt-out.
 */
export function effectivePhotoAutoCrop(
  photo: Pick<PhotoRecord, "autoCrop" | "disableAutoCrop">,
): AutoCropResult | null {
  if (photo.disableAutoCrop || !photo.autoCrop?.applied) return null;
  return photo.autoCrop;
}

