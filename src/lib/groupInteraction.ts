import type {
  BoundingBoxNormalized,
  FramingType,
  GroupCategoryEvidence,
  GroupConfirmationState,
  GroupGeometrySummary,
  GroupInteractionAnalysis,
  GroupInteractionCategory,
  GroupModelFeatureSummary,
  GroupSharpnessSummary,
  GroupSubjectRecord,
  GroupSubjectRole,
  GroupSubjectSharpnessOutput,
  HockeyPoseArchetype,
  JerseyColor,
  Keypoint2D,
  Layer2PoseAnalysis,
  PhotoRecord,
  PoseDetection,
  SiglipGroupScores,
  SubjectInteractionParticipation,
  SubjectProminenceMetrics,
  SubjectSharpnessMetrics,
  SubjectTeamAffiliation,
  SubjectVisibilityMetrics,
  TeamAffiliation,
  TeamAffiliationSource,
} from "../types";
import { normalizeJerseyNumber } from "./roster";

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

const MAX_GROUP_CANDIDATES = 6;
const TRIPLE_PROMOTION_MARGIN = 2.0;
const MAX_RANKING_BONUS = 6.0;
const DEFAULT_MIN_SHARPNESS_GATE = 44;

const TEAMMATE_CATEGORIES = new Set<GroupInteractionCategory>([
  "group_celebration",
  "shared_portrait",
  "player_connection",
  "coordinated_play",
  "group_reaction",
]);

const CATEGORY_MAX_BONUS: Record<GroupInteractionCategory, number> = {
  group_celebration: 6.0,
  shared_portrait: 5.5,
  player_connection: 5.0,
  goal_mouth_action: 4.5,
  duel: 4.0,
  coordinated_play: 3.5,
  group_reaction: 3.0,
  incidental_group: 0,
  unknown: 0,
};

export const GROUP_CATEGORY_LABELS: Record<GroupInteractionCategory, string> = {
  group_celebration: "Group celebration",
  shared_portrait: "Shared portrait",
  player_connection: "Player connection",
  duel: "1v1 duel / battle",
  coordinated_play: "Coordinated play",
  goal_mouth_action: "Goal-mouth action",
  group_reaction: "Bench / group reaction",
  incidental_group: "Incidental group",
  unknown: "Uncertain group",
};

export function groupCategoryLabel(category: GroupInteractionCategory): string {
  return GROUP_CATEGORY_LABELS[category] ?? "Group";
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}

function clamp01(value: number): number {
  return clamp(value, 0, 1);
}

function roundScore(value: number, min = 0, max = 100): number {
  return Math.round(clamp(value, min, max) * 10) / 10;
}

function kpAt(keypoints: Keypoint2D[], idx: number): Keypoint2D {
  const k = keypoints[idx];
  return k && Number.isFinite(k.x) && Number.isFinite(k.y) && Number.isFinite(k.score)
    ? k
    : { x: 0, y: 0, score: 0 };
}

function kpVisible(kp: Keypoint2D, thresh = 0.25): boolean {
  return kp.score >= thresh;
}

function boxWidth(b: BoundingBoxNormalized): number {
  return Math.max(1e-4, b.x2 - b.x1);
}

function boxHeight(b: BoundingBoxNormalized): number {
  return Math.max(1e-4, b.y2 - b.y1);
}

function boxArea(b: BoundingBoxNormalized): number {
  return boxWidth(b) * boxHeight(b);
}

function boxCenter(b: BoundingBoxNormalized): { x: number; y: number } {
  return { x: 0.5 * (b.x1 + b.x2), y: 0.5 * (b.y1 + b.y2) };
}

function iou(a: BoundingBoxNormalized, b: BoundingBoxNormalized): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 0 ? inter / union : 0;
}

function pointInsideBox(x: number, y: number, b: BoundingBoxNormalized, pad = 0): boolean {
  return x >= b.x1 - pad && x <= b.x2 + pad && y >= b.y1 - pad && y <= b.y2 + pad;
}

function keypointVisibilityRatio(keypoints: Keypoint2D[]): number {
  if (!keypoints || keypoints.length === 0) return 0;
  let visible = 0;
  const total = Math.min(17, keypoints.length);
  for (let i = 0; i < total; i++) {
    if (kpVisible(keypoints[i]!, 0.25)) visible += 1;
  }
  return Math.round((visible / total) * 100) / 100;
}

/**
 * Per-subject normalized body-scale geometry extracted from COCO-17 keypoints + box.
 * Uses aspect-corrected coordinates (`x * aspect`, `y`) so horizontal distances are isotropic.
 */
interface SubjectAnchorGeometry {
  cx: number;
  cy: number;
  headX: number;
  headY: number;
  shoulderMidX: number;
  shoulderMidY: number;
  hipMidX: number;
  hipMidY: number;
  torsoLen: number;
  shoulderSpan: number;
  /** Signed horizontal gaze/facing direction (-1 left, +1 right, 0 frontal/unknown). */
  facingX: number;
  facingStrength: number; // 0..1
  /** Raised wrists above shoulder/head level (0..1). */
  raisedArms: number;
  /** Lean vector from hip-mid toward shoulder-mid (normalized). */
  leanX: number;
  /** Visible wrists & hands in normalized frame coordinates. */
  wrists: Array<{ x: number; y: number }>;
  /** Visible shoulder/helmet contact targets in normalized frame coordinates. */
  upperTargets: Array<{ x: number; y: number }>;
  boxH: number;
  boxW: number;
}

function extractSubjectAnchors(
  box: BoundingBoxNormalized,
  keypoints: Keypoint2D[],
  aspect: number,
): SubjectAnchorGeometry {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 1.5;
  const bW = boxWidth(box);
  const bH = boxHeight(box);
  const center = boxCenter(box);

  const nose = kpAt(keypoints, KP_NOSE);
  const lEye = kpAt(keypoints, KP_LEFT_EYE);
  const rEye = kpAt(keypoints, KP_RIGHT_EYE);
  const lEar = kpAt(keypoints, KP_LEFT_EAR);
  const rEar = kpAt(keypoints, KP_RIGHT_EAR);
  const lSh = kpAt(keypoints, KP_LEFT_SHOULDER);
  const rSh = kpAt(keypoints, KP_RIGHT_SHOULDER);
  const lElb = kpAt(keypoints, KP_LEFT_ELBOW);
  const rElb = kpAt(keypoints, KP_RIGHT_ELBOW);
  const lWr = kpAt(keypoints, KP_LEFT_WRIST);
  const rWr = kpAt(keypoints, KP_RIGHT_WRIST);
  const lHip = kpAt(keypoints, KP_LEFT_HIP);
  const rHip = kpAt(keypoints, KP_RIGHT_HIP);

  const shPts = [lSh, rSh].filter((k) => kpVisible(k));
  const hipPts = [lHip, rHip].filter((k) => kpVisible(k));
  const headPts = [nose, lEye, rEye, lEar, rEar].filter((k) => kpVisible(k, 0.22));

  const shoulderMidX =
    shPts.length > 0 ? shPts.reduce((s, p) => s + p.x, 0) / shPts.length : center.x;
  const shoulderMidY =
    shPts.length > 0 ? shPts.reduce((s, p) => s + p.y, 0) / shPts.length : box.y1 + bH * 0.26;

  const hipMidX =
    hipPts.length > 0 ? hipPts.reduce((s, p) => s + p.x, 0) / hipPts.length : center.x;
  const hipMidY =
    hipPts.length > 0 ? hipPts.reduce((s, p) => s + p.y, 0) / hipPts.length : box.y1 + bH * 0.60;

  const headX =
    headPts.length > 0 ? headPts.reduce((s, p) => s + p.x, 0) / headPts.length : center.x;
  const headY =
    headPts.length > 0 ? headPts.reduce((s, p) => s + p.y, 0) / headPts.length : box.y1 + bH * 0.14;

  const shoulderSpan =
    kpVisible(lSh) && kpVisible(rSh)
      ? Math.hypot((lSh.x - rSh.x) * safeAspect, lSh.y - rSh.y)
      : Math.max(bW * safeAspect * 0.45, bH * 0.18);

  const torsoRaw = Math.hypot((shoulderMidX - hipMidX) * safeAspect, shoulderMidY - hipMidY);
  const torsoLen = Math.max(
    shPts.length > 0 && hipPts.length > 0 ? torsoRaw : bH * 0.34,
    shoulderSpan * 0.9,
    bH * 0.22,
    0.04,
  );

  // Horizontal gaze / body facing proxy:
  // If nose is offset from ear/shoulder midpoint, nose points toward where the player looks.
  let facingX = 0;
  let facingStrength = 0;
  if (kpVisible(nose, 0.25)) {
    const earPts = [lEar, rEar].filter((k) => kpVisible(k, 0.22));
    const refX =
      earPts.length > 0
        ? earPts.reduce((s, p) => s + p.x, 0) / earPts.length
        : shoulderMidX;
    const dx = ((nose.x - refX) * safeAspect) / Math.max(0.03, shoulderSpan * 0.5);
    if (Math.abs(dx) > 0.18) {
      facingX = clamp(dx, -1, 1);
      facingStrength = clamp01((Math.abs(dx) - 0.18) / 0.7);
    }
  } else if (kpVisible(lEar, 0.25) !== kpVisible(rEar, 0.25)) {
    // Only one ear visible -> side profile facing away from the visible ear
    facingX = kpVisible(lEar, 0.25) ? 0.75 : -0.75;
    facingStrength = 0.5;
  }

  // Raised arms (celebration / reaction)
  let raisedArms = 0;
  const lUp = kpVisible(lWr, 0.3) ? (shoulderMidY - lWr.y) / torsoLen : -1;
  const rUp = kpVisible(rWr, 0.3) ? (shoulderMidY - rWr.y) / torsoLen : -1;
  const bothUp = lUp > 0.12 && rUp > 0.12;
  const maxUp = Math.max(lUp, rUp);
  if (bothUp) {
    raisedArms = clamp01(0.6 + 0.4 * clamp01((0.5 * (lUp + rUp) - 0.12) / 0.5));
  } else if (maxUp > 0.35 && Math.min(kpVisible(lWr, 0.3) ? lWr.y : 1, kpVisible(rWr, 0.3) ? rWr.y : 1) < headY + 0.05 * torsoLen) {
    raisedArms = clamp01(0.5 + 0.45 * clamp01((maxUp - 0.35) / 0.45));
  }

  const leanX = clamp(((shoulderMidX - hipMidX) * safeAspect) / Math.max(0.04, torsoLen), -1, 1);

  const wrists: Array<{ x: number; y: number }> = [];
  if (kpVisible(lWr, 0.25)) wrists.push({ x: lWr.x, y: lWr.y });
  if (kpVisible(rWr, 0.25)) wrists.push({ x: rWr.x, y: rWr.y });
  if (wrists.length === 0) {
    if (kpVisible(lElb, 0.25)) wrists.push({ x: lElb.x, y: lElb.y });
    if (kpVisible(rElb, 0.25)) wrists.push({ x: rElb.x, y: rElb.y });
  }

  const upperTargets: Array<{ x: number; y: number }> = [
    { x: headX, y: headY },
    { x: shoulderMidX, y: shoulderMidY },
  ];
  if (kpVisible(lSh)) upperTargets.push({ x: lSh.x, y: lSh.y });
  if (kpVisible(rSh)) upperTargets.push({ x: rSh.x, y: rSh.y });

  return {
    cx: center.x,
    cy: center.y,
    headX,
    headY,
    shoulderMidX,
    shoulderMidY,
    hipMidX,
    hipMidY,
    torsoLen,
    shoulderSpan,
    facingX,
    facingStrength,
    raisedArms,
    leanX,
    wrists,
    upperTargets,
    boxH: bH,
    boxW: bW,
  };
}

interface PairGeometryMetrics {
  centerDistNorm: number;
  headDistNorm: number;
  headLevelDiffNorm: number;
  scaleRatio: number;
  mutualFacing: number;        // 0..100
  coFacingCamera: number;      // 0..100
  divergentOrientation: number; // 0..100
  contactEmbrace: number;      // 0..100
  armReach: number;            // 0..100
  raisedArmsGroup: number;     // 0..100
  sharedAttention: number;     // 0..100
  overlappingNonOccluding: number; // 0..100
  compactness: number;         // 0..100
  boxIoU: number;
}

function computePairGeometry(
  a: GroupSubjectRecord,
  b: GroupSubjectRecord,
  aspect: number,
): PairGeometryMetrics {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 1.5;
  const ga = extractSubjectAnchors(a.box, a.keypoints, safeAspect);
  const gb = extractSubjectAnchors(b.box, b.keypoints, safeAspect);

  const scale = Math.max(0.05, 0.5 * (ga.torsoLen + gb.torsoLen));
  const dxCenter = (gb.cx - ga.cx) * safeAspect;
  const dyCenter = gb.cy - ga.cy;
  const centerDistNorm = Math.hypot(dxCenter, dyCenter) / scale;

  const dxHead = (gb.headX - ga.headX) * safeAspect;
  const dyHead = gb.headY - ga.headY;
  const headDistNorm = Math.hypot(dxHead, dyHead) / scale;
  const headLevelDiffNorm = Math.abs(ga.headY - gb.headY) / scale;

  const scaleRatio = Math.min(ga.boxH, gb.boxH) / Math.max(1e-4, Math.max(ga.boxH, gb.boxH));

  // Direction sign from A -> B (+1 if B is to the right of A, -1 if left)
  const dirAB = Math.abs(dxCenter) < 1e-4 ? 0 : dxCenter > 0 ? 1 : -1;

  // Mutual facing: A faces toward B and B faces toward A
  const aFacesB = dirAB !== 0 ? clamp01(ga.facingX * dirAB) * ga.facingStrength : 0;
  const bFacesA = dirAB !== 0 ? clamp01(gb.facingX * -dirAB) * gb.facingStrength : 0;
  const leanTowardEachOther =
    dirAB !== 0
      ? clamp01(0.5 * (clamp01(ga.leanX * dirAB) + clamp01(gb.leanX * -dirAB)))
      : 0;
  const mutualFacing = roundScore(
    100 * clamp01(0.45 * (0.5 * (aFacesB + bFacesA)) + 0.35 * Math.min(aFacesB, bFacesA) + 0.20 * leanTowardEachOther),
  );

  // Co-facing camera: both have frontal or three-quarter face orientation toward camera
  const camScore = (v: SubjectVisibilityMetrics) =>
    v.faceOrientation === "frontal"
      ? 1.0
      : v.faceOrientation === "three_quarter"
        ? 0.72
        : v.eyesVisible
          ? 0.55
          : 0.0;
  const camA = camScore(a.visibility);
  const camB = camScore(b.visibility);
  const coFacingCamera = roundScore(
    100 * clamp01(Math.min(camA, camB) * 0.75 + 0.5 * (camA + camB) * 0.25),
  );

  // Divergent orientation: facing away from each other or one/both facing away from camera while separated
  const aFacesAway = dirAB !== 0 ? clamp01(-ga.facingX * dirAB) * ga.facingStrength : 0;
  const bFacesAway = dirAB !== 0 ? clamp01(-gb.facingX * -dirAB) * gb.facingStrength : 0;
  const bothAwayFromCam =
    a.visibility.faceOrientation === "away" && b.visibility.faceOrientation === "away" ? 0.65 : 0;
  const divergentOrientation = roundScore(
    100 * clamp01(Math.max(0.5 * (aFacesAway + bFacesAway), bothAwayFromCam)),
  );

  // Arm reach & hand-to-shoulder/helmet embrace contact
  let minWristTargetDist = Infinity;
  let wristInPeerBox = false;
  let maxArmReach = 0;

  const evalArmReach = (src: SubjectAnchorGeometry, dst: SubjectAnchorGeometry, dstBox: BoundingBoxNormalized) => {
    const sign = dst.cx >= src.cx ? 1 : -1;
    for (const w of src.wrists) {
      const reach = ((w.x - src.shoulderMidX) * safeAspect * sign) / Math.max(0.04, src.torsoLen);
      if (reach > maxArmReach) maxArmReach = reach;
      if (pointInsideBox(w.x, w.y, dstBox, 0.02)) {
        wristInPeerBox = true;
      }
      for (const t of dst.upperTargets) {
        const d = Math.hypot((w.x - t.x) * safeAspect, w.y - t.y) / scale;
        if (d < minWristTargetDist) minWristTargetDist = d;
      }
    }
  };
  evalArmReach(ga, gb, b.box);
  evalArmReach(gb, ga, a.box);

  const armReach = roundScore(100 * clamp01((maxArmReach - 0.35) / 0.85));

  const handProximity = Number.isFinite(minWristTargetDist)
    ? clamp01(1 - (minWristTargetDist - 0.35) / 1.15)
    : 0;
  const boxIoU = iou(a.box, b.box);
  const closeBodyContact = clamp01(1 - (centerDistNorm - 0.7) / 1.3);
  const headCloseness = clamp01(1 - (headDistNorm - 0.55) / 1.25);

  const contactEmbrace = roundScore(
    100 *
      clamp01(
        0.38 * handProximity +
          (wristInPeerBox ? 0.22 : 0) +
          0.22 * closeBodyContact +
          0.18 * headCloseness,
      ),
  );

  // Raised arms across pair
  const bothRaised = Math.min(ga.raisedArms, gb.raisedArms);
  const maxRaised = Math.max(ga.raisedArms, gb.raisedArms);
  const raisedArmsGroup = roundScore(
    100 * clamp01(0.65 * bothRaised + 0.35 * maxRaised),
  );

  // Shared attention: co-facing camera OR same horizontal facing sign OR mutual facing on close play
  const sameFacing =
    ga.facingStrength >= 0.3 &&
    gb.facingStrength >= 0.3 &&
    Math.sign(ga.facingX) === Math.sign(gb.facingX)
      ? Math.min(ga.facingStrength, gb.facingStrength)
      : 0;
  const sharedAttention = roundScore(
    100 *
      clamp01(
        Math.max(
          (coFacingCamera / 100) * clamp01(1 - (centerDistNorm - 1.2) / 3.0),
          sameFacing * clamp01(1 - (centerDistNorm - 1.5) / 3.5),
          (mutualFacing / 100) * 0.9,
        ),
      ),
  );

  // Overlapping/adjacent non-occluding regions:
  // Ideal: clean adjacency or light overlap (IoU 0.02..0.36) without head-on-head severe occlusion (IoU > 0.55)
  let overlappingNonOccluding = 0;
  if (boxIoU >= 0.01 && boxIoU <= 0.42) {
    overlappingNonOccluding = 100 * (1 - Math.abs(boxIoU - 0.16) / 0.32);
  } else if (boxIoU > 0.42) {
    overlappingNonOccluding = Math.max(0, 70 * (1 - (boxIoU - 0.42) / 0.30));
  } else if (centerDistNorm <= 2.6) {
    overlappingNonOccluding = 85 * clamp01(1 - (centerDistNorm - 1.0) / 2.2);
  }
  overlappingNonOccluding = roundScore(overlappingNonOccluding);

  const compactness = roundScore(
    100 *
      clamp01(
        0.55 * clamp01(1 - (centerDistNorm - 0.9) / 2.8) +
          0.25 * clamp01((scaleRatio - 0.45) / 0.5) +
          0.20 * clamp01(1 - headLevelDiffNorm / 1.4),
      ),
  );

  return {
    centerDistNorm: Math.round(centerDistNorm * 100) / 100,
    headDistNorm: Math.round(headDistNorm * 100) / 100,
    headLevelDiffNorm: Math.round(headLevelDiffNorm * 100) / 100,
    scaleRatio: Math.round(scaleRatio * 100) / 100,
    mutualFacing,
    coFacingCamera,
    divergentOrientation,
    contactEmbrace,
    armReach,
    raisedArmsGroup,
    sharedAttention,
    overlappingNonOccluding,
    compactness,
    boxIoU: Math.round(boxIoU * 100) / 100,
  };
}

function summarizeGroupGeometry(
  subjects: GroupSubjectRecord[],
  aspect: number,
): { summary: GroupGeometrySummary; pairs: PairGeometryMetrics[] } {
  const pairs: PairGeometryMetrics[] = [];
  for (let i = 0; i < subjects.length; i++) {
    for (let j = i + 1; j < subjects.length; j++) {
      pairs.push(computePairGeometry(subjects[i]!, subjects[j]!, aspect));
    }
  }
  if (pairs.length === 0) {
    return {
      pairs,
      summary: {
        pairCount: 0,
        minCenterDistNorm: 99,
        meanCenterDistNorm: 99,
        headLevelDiffNorm: 99,
        meanScaleRatio: 0,
        mutualFacingScore: 0,
        coFacingCameraScore: 0,
        divergentOrientationScore: 0,
        contactEmbraceScore: 0,
        armReachScore: 0,
        raisedArmsGroupScore: 0,
        sharedAttentionScore: 0,
        overlappingNonOccludingScore: 0,
        groupCompactnessScore: 0,
      },
    };
  }

  const avg = (fn: (p: PairGeometryMetrics) => number) =>
    pairs.reduce((s, p) => s + fn(p), 0) / pairs.length;
  const max = (fn: (p: PairGeometryMetrics) => number) =>
    Math.max(...pairs.map(fn));
  const min = (fn: (p: PairGeometryMetrics) => number) =>
    Math.min(...pairs.map(fn));

  return {
    pairs,
    summary: {
      pairCount: pairs.length,
      minCenterDistNorm: Math.round(min((p) => p.centerDistNorm) * 100) / 100,
      meanCenterDistNorm: Math.round(avg((p) => p.centerDistNorm) * 100) / 100,
      headLevelDiffNorm: Math.round(avg((p) => p.headLevelDiffNorm) * 100) / 100,
      meanScaleRatio: Math.round(avg((p) => p.scaleRatio) * 100) / 100,
      mutualFacingScore: roundScore(max((p) => p.mutualFacing)),
      coFacingCameraScore: roundScore(avg((p) => p.coFacingCamera)),
      divergentOrientationScore: roundScore(avg((p) => p.divergentOrientation)),
      contactEmbraceScore: roundScore(max((p) => p.contactEmbrace)),
      armReachScore: roundScore(max((p) => p.armReach)),
      raisedArmsGroupScore: roundScore(max((p) => p.raisedArmsGroup)),
      sharedAttentionScore: roundScore(avg((p) => p.sharedAttention)),
      overlappingNonOccludingScore: roundScore(avg((p) => p.overlappingNonOccluding)),
      groupCompactnessScore: roundScore(avg((p) => p.compactness)),
    },
  };
}

/**
 * Classifies all 9 interaction categories purely from multi-subject geometry & pose archetypes.
 */
function classifyCategoriesGeometrically(
  subjects: GroupSubjectRecord[],
  geometry: GroupGeometrySummary,
): GroupCategoryEvidence[] {
  const n = subjects.length;
  if (n < 2) {
    return [
      {
        category: "unknown",
        geometricScore: 0,
        semanticScore: null,
        fusedScore: 0,
        confidence: 0,
      },
    ];
  }

  const closeProximity = clamp01(1 - (geometry.minCenterDistNorm - 0.8) / 2.2);
  const mediumProximity = clamp01(1 - (geometry.meanCenterDistNorm - 1.0) / 3.0);
  const headAligned = clamp01(1 - geometry.headLevelDiffNorm / 0.85);
  const scaleSimilar = clamp01((geometry.meanScaleRatio - 0.50) / 0.45);
  const visibleFaces = subjects.filter((s) => s.visibility.eyesVisible).length;
  const frontalOr3Q = subjects.filter(
    (s) =>
      s.visibility.faceOrientation === "frontal" ||
      s.visibility.faceOrientation === "three_quarter",
  ).length;
  const hasGoalie = subjects.some((s) => s.visibility.poseArchetype === "goalie_save");
  const hasCollision = subjects.some((s) => s.visibility.poseArchetype === "collision");
  const hasCelebrationPose = subjects.some((s) => s.visibility.poseArchetype === "celebration");
  const meanMovement =
    subjects.reduce((s, sub) => s + sub.visibility.poseMovementScore, 0) / n;
  const lowDynamic = clamp01(1 - (meanMovement - 35) / 50);
  const highDynamic = clamp01((meanMovement - 38) / 48);
  const anyOpp = subjects.some((s) => s.team.affiliation === "opponent");
  const allSameProvisional =
    subjects.every((s) => s.team.jerseyColor != null && s.team.jerseyColor === subjects[0]!.team.jerseyColor);
  const colorContrast =
    subjects.some((s) => s.team.jerseyColor === "color") &&
    subjects.some((s) => s.team.jerseyColor === "white");

  // 1. group_celebration: raised arms, huddle/embrace, celebratory posture, close teammates
  const celebEnergy = Math.max(
    geometry.contactEmbraceScore / 100,
    (geometry.raisedArmsGroupScore / 100) * 0.85,
  );
  const celebRaw =
    100 *
    clamp01(
      0.36 * (geometry.raisedArmsGroupScore / 100) +
        0.24 * celebEnergy +
        0.16 * closeProximity +
        0.14 * (hasCelebrationPose ? 1 : 0.25) +
        0.10 * (geometry.mutualFacingScore / 100),
    ) *
    (anyOpp ? 0.65 : 1.0);

  // 2. shared_portrait: 2-3 players co-facing camera, aligned heads, similar scale, close, calm posture
  const portraitRaw =
    100 *
    clamp01(
      0.34 * (geometry.coFacingCameraScore / 100) +
        0.20 * headAligned +
        0.16 * scaleSimilar +
        0.16 * closeProximity +
        0.14 * lowDynamic,
    ) *
    (visibleFaces >= 2 ? 1.0 : frontalOr3Q >= 2 ? 0.78 : 0.38) *
    (geometry.divergentOrientationScore > 65 ? 0.55 : 1.0);

  // 3. player_connection: warm physical/eye connection (arm around shoulder, fist bump, mutual gaze) without full raised-arms celebration
  const connectionRaw =
    100 *
    clamp01(
      0.34 * (geometry.contactEmbraceScore / 100) +
        0.24 * (geometry.mutualFacingScore / 100) +
        0.20 * closeProximity +
        0.12 * (geometry.armReachScore / 100) +
        0.10 * (geometry.coFacingCameraScore / 100),
    ) *
    (anyOpp ? 0.55 : allSameProvisional ? 1.08 : 1.0);

  // 4. duel: 1v1 puck battle / body check / physical confrontation
  const duelRaw =
    100 *
    clamp01(
      0.26 * highDynamic +
        0.24 * (geometry.overlappingNonOccludingScore / 100) +
        0.20 * closeProximity +
        0.16 * Math.max(geometry.mutualFacingScore / 100, geometry.armReachScore / 100) +
        0.14 * (hasCollision ? 1 : 0.35),
    ) *
    (anyOpp || colorContrast ? 1.12 : 0.85) *
    (geometry.coFacingCameraScore > 75 && lowDynamic > 0.65 ? 0.55 : 1.0);

  // 5. goal_mouth_action: goalie butterfly/save + nearby shooter/screen/rebounder
  const goalMouthRaw = hasGoalie
    ? 100 *
      clamp01(
        0.48 +
          0.22 * mediumProximity +
          0.16 * highDynamic +
          0.14 * (geometry.sharedAttentionScore / 100),
      )
    : 12 * highDynamic * closeProximity;

  // 6. coordinated_play: teammates moving in sync / passing lane / shared attention
  const coordinatedRaw =
    100 *
    clamp01(
      0.30 * (geometry.sharedAttentionScore / 100) +
        0.25 * mediumProximity +
        0.22 * highDynamic +
        0.13 * scaleSimilar +
        0.10 * (geometry.armReachScore / 100),
    ) *
    (anyOpp ? 0.6 : 1.0) *
    (geometry.divergentOrientationScore > 65 ? 0.55 : 1.0);

  // 7. group_reaction: bench/sideline reaction, shared attention & aligned heads, moderate energy
  const reactionRaw =
    100 *
    clamp01(
      0.32 * (geometry.sharedAttentionScore / 100) +
        0.24 * headAligned +
        0.20 * (geometry.raisedArmsGroupScore / 100) +
        0.14 * mediumProximity +
        0.10 * scaleSimilar,
    ) *
    (hasCelebrationPose && geometry.raisedArmsGroupScore >= 65 ? 0.82 : 1.0);

  // 8. incidental_group: separated, divergent, mismatched depth, or non-interacting crowd
  const positiveMax = Math.max(
    celebRaw,
    portraitRaw,
    connectionRaw,
    duelRaw,
    goalMouthRaw,
    coordinatedRaw,
    reactionRaw,
  );
  const separationCue = clamp01((geometry.minCenterDistNorm - 2.0) / 2.2);
  const incidentalRaw =
    100 *
    clamp01(
      0.40 * separationCue +
        0.30 * (geometry.divergentOrientationScore / 100) +
        0.30 * clamp01((55 - positiveMax) / 45),
    );

  const rawEntries: Array<[GroupInteractionCategory, number]> = [
    ["group_celebration", celebRaw],
    ["shared_portrait", portraitRaw],
    ["player_connection", connectionRaw],
    ["duel", duelRaw],
    ["goal_mouth_action", goalMouthRaw],
    ["coordinated_play", coordinatedRaw],
    ["group_reaction", reactionRaw],
    ["incidental_group", incidentalRaw],
  ];

  const entries: GroupCategoryEvidence[] = rawEntries
    .map(([category, geo]) => {
      const rounded = roundScore(geo);
      const confidence = Math.round(clamp01(rounded / 100) * 100) / 100;
      return {
        category,
        geometricScore: rounded,
        semanticScore: null,
        fusedScore: rounded,
        confidence,
      };
    })
    .sort((a, b) => b.fusedScore - a.fusedScore);

  return entries;
}

function selectPrimaryCategory(categories: GroupCategoryEvidence[]): {
  primaryCategory: GroupInteractionCategory;
  interactionConfidence: number;
} {
  if (categories.length === 0) {
    return { primaryCategory: "unknown", interactionConfidence: 0 };
  }
  const positive = categories.filter(
    (c) => c.category !== "incidental_group" && c.category !== "unknown",
  );
  const bestPositive = positive[0];
  const incidental = categories.find((c) => c.category === "incidental_group");

  if (!bestPositive || bestPositive.fusedScore < 42) {
    if (incidental && incidental.fusedScore >= 40) {
      return {
        primaryCategory: "incidental_group",
        interactionConfidence: Math.round(clamp01(incidental.fusedScore / 100) * 100) / 100,
      };
    }
    return {
      primaryCategory: "unknown",
      interactionConfidence: Math.round(clamp01((bestPositive?.fusedScore ?? 0) / 100) * 100) / 100,
    };
  }

  if (incidental && incidental.fusedScore > bestPositive.fusedScore + 12) {
    return {
      primaryCategory: "incidental_group",
      interactionConfidence: Math.round(clamp01(incidental.fusedScore / 100) * 100) / 100,
    };
  }

  return {
    primaryCategory: bestPositive.category,
    interactionConfidence: bestPositive.confidence,
  };
}

/**
 * Computes collective sharpness metrics across 1..3 selected subjects.
 * Strictly preserves `null` when pixel sharpness has not been measured yet.
 */
export function summarizeGroupSharpness(
  subjects: GroupSubjectRecord[],
  minSharpnessGate = DEFAULT_MIN_SHARPNESS_GATE,
): GroupSharpnessSummary {
  const weights = subjects.length >= 3 ? [0.50, 0.30, 0.20] : [0.60, 0.40];
  const measured: Array<{ score: number; weight: number; eyesVisible: boolean }> = [];

  for (let i = 0; i < subjects.length; i++) {
    const sub = subjects[i]!;
    const raw =
      sub.sharpness.playerSharpnessScore ?? sub.sharpness.subjectSharpnessScore;
    if (raw !== null && raw !== undefined && Number.isFinite(raw)) {
      measured.push({
        score: clamp(raw, 0, 100),
        weight: weights[i] ?? 0.2,
        eyesVisible: sub.visibility.eyesVisible,
      });
    }
  }

  if (measured.length === 0) {
    return {
      weightedSharpness: null,
      minSubjectSharpness: null,
      harmonicMeanSharpness: null,
      sharpnessVariance: null,
      sharpSubjectCount: 0,
      sharpVisibleFaceCount: 0,
      measuredSubjectCount: 0,
    };
  }

  const totalW = measured.reduce((s, m) => s + m.weight, 0);
  const weighted = measured.reduce((s, m) => s + m.score * m.weight, 0) / Math.max(1e-6, totalW);
  const scores = measured.map((m) => m.score);
  const minSharp = Math.min(...scores);
  const mean = scores.reduce((s, v) => s + v, 0) / scores.length;
  const variance = scores.reduce((s, v) => s + (v - mean) * (v - mean), 0) / scores.length;
  const invSum = scores.reduce((s, v) => s + 1 / Math.max(1, v), 0);
  const harmonic = scores.length / Math.max(1e-6, invSum);

  const sharpSubjectCount = measured.filter((m) => m.score >= minSharpnessGate).length;
  const sharpVisibleFaceCount = measured.filter(
    (m) => m.score >= minSharpnessGate && m.eyesVisible,
  ).length;

  return {
    weightedSharpness: roundScore(weighted),
    minSubjectSharpness: roundScore(minSharp),
    harmonicMeanSharpness: roundScore(harmonic),
    sharpnessVariance: Math.round(variance * 10) / 10,
    sharpSubjectCount,
    sharpVisibleFaceCount,
    measuredSubjectCount: measured.length,
  };
}

/**
 * Computes normalized 0..100 `groupInteractionScore` using category-specific weights
 * and weak-link caps (Section 8.2).
 */
export function computeGroupInteractionScore(
  analysis: Pick<
    GroupInteractionAnalysis,
    | "subjects"
    | "primaryCategory"
    | "categories"
    | "interactionConfidence"
    | "geometry"
    | "sharpness"
    | "sameTeamConfirmedCount"
    | "opponentCount"
  >,
): number {
  const n = analysis.subjects.length;
  if (
    n < 2 ||
    analysis.primaryCategory === "incidental_group" ||
    analysis.primaryCategory === "unknown"
  ) {
    return 0;
  }

  const primaryEvidence = analysis.categories.find(
    (c) => c.category === analysis.primaryCategory,
  );
  const semanticEmotion =
    primaryEvidence?.semanticScore ?? primaryEvidence?.fusedScore ?? 50;

  // Collective sharpness (fallback to neutral 55 only for pre-sharpness provisional sorting)
  const collectiveSharpness = analysis.sharpness.weightedSharpness ?? 55;

  // Visibility quality across subjects
  const avgFaceEye =
    analysis.subjects.reduce((s, sub) => s + sub.visibility.faceEyeScore, 0) / n;
  const avgKeypointVis =
    (analysis.subjects.reduce((s, sub) => s + sub.visibility.keypointVisibilityRatio, 0) / n) * 100;
  const visibilityQuality = 0.72 * avgFaceEye + 0.28 * avgKeypointVis;

  // Compositional balance: compactness + non-occluding overlap + scale similarity
  const compositionalBalance =
    0.45 * analysis.geometry.groupCompactnessScore +
    0.30 * analysis.geometry.overlappingNonOccludingScore +
    0.25 * (analysis.geometry.meanScaleRatio * 100);

  // Team coherence (category-aware: teammates rewarded for teammate categories, contrast rewarded for duels)
  let teamCoherence = 50;
  if (TEAMMATE_CATEGORIES.has(analysis.primaryCategory)) {
    if (analysis.sameTeamConfirmedCount >= 2 && analysis.opponentCount === 0) {
      teamCoherence = 95;
    } else if (analysis.opponentCount > 0) {
      teamCoherence = 25;
    } else {
      const colors = analysis.subjects
        .map((s) => s.team.jerseyColor)
        .filter((c): c is JerseyColor => c === "color" || c === "white");
      teamCoherence =
        colors.length >= 2 && colors.every((c) => c === colors[0]) ? 75 : 50;
    }
  } else if (analysis.primaryCategory === "duel" || analysis.primaryCategory === "goal_mouth_action") {
    teamCoherence = analysis.sameTeamConfirmedCount >= 1 && analysis.opponentCount >= 1 ? 92 : 65;
  }

  // Category-specific weight profiles (Section 8.2)
  let wSharp = 0.30;
  let wConf = 0.25;
  let wVis = 0.15;
  let wComp = 0.15;
  let wTeam = 0.10;
  let wSem = 0.05;

  if (analysis.primaryCategory === "shared_portrait") {
    wSharp = 0.32;
    wConf = 0.20;
    wVis = 0.23;
    wComp = 0.15;
    wTeam = 0.06;
    wSem = 0.04;
  } else if (analysis.primaryCategory === "group_celebration") {
    wSharp = 0.26;
    wConf = 0.26;
    wVis = 0.14;
    wComp = 0.12;
    wTeam = 0.12;
    wSem = 0.10;
  } else if (analysis.primaryCategory === "duel" || analysis.primaryCategory === "goal_mouth_action") {
    wSharp = 0.32;
    wConf = 0.24;
    wVis = 0.10;
    wComp = 0.18;
    wTeam = 0.08;
    wSem = 0.08;
  }

  let score =
    wSharp * collectiveSharpness +
    wConf * (analysis.interactionConfidence * 100) +
    wVis * visibilityQuality +
    wComp * compositionalBalance +
    wTeam * teamCoherence +
    wSem * semanticEmotion;

  // Weak-link cap for shared portraits: a blurred second player cannot hide behind a sharp primary
  if (
    analysis.primaryCategory === "shared_portrait" &&
    analysis.sharpness.minSubjectSharpness !== null
  ) {
    score = Math.min(score, analysis.sharpness.minSubjectSharpness + 12);
  }

  return roundScore(score, 0, 100);
}

/**
 * Computes the bounded ranking bonus (0..6.0) with anti-double-counting and all 8 guardrails
 * from Section 8.3 & 8.4 of `specs/group-interaction.md`.
 */
export function computeGroupRankingBonus(
  photo: Pick<PhotoRecord, "layer2" | "exceptionalGroup">,
  analysis: GroupInteractionAnalysis | null | undefined,
  minSharpnessGate = DEFAULT_MIN_SHARPNESS_GATE,
  alreadyCreditedBoost = 0,
): number {
  if (!analysis || analysis.subjects.length < 2) return 0;

  // Guardrail 2: non-positive category -> 0
  if (
    analysis.primaryCategory === "incidental_group" ||
    analysis.primaryCategory === "unknown"
  ) {
    return 0;
  }

  // Guardrail 4 (Two-stage policy): ranking promotion requires Stage-2 confirmation or operator override
  if (analysis.confirmationState === "provisional") {
    return 0;
  }

  // Guardrail 3: interaction confidence floor
  if (analysis.interactionConfidence < 0.55) {
    return 0;
  }

  // Guardrail 1: primary & collective sharpness + back-focus guard
  const primarySharp =
    analysis.subjects[0]?.sharpness.playerSharpnessScore ??
    photo.layer2?.playerSharpnessScore ??
    photo.layer2?.subjectSharpnessScore ??
    null;
  const primaryQuality =
    analysis.subjects[0]?.sharpness.playerFocusQuality ??
    photo.layer2?.playerFocusQuality ??
    null;

  if (primaryQuality === "blurry" || primaryQuality === "back_focused") {
    return 0;
  }
  if (primarySharp !== null && primarySharp < minSharpnessGate) {
    return 0;
  }
  if (
    analysis.sharpness.weightedSharpness !== null &&
    analysis.sharpness.weightedSharpness < minSharpnessGate
  ) {
    return 0;
  }

  // Guardrail 5: team coherence for teammate categories
  if (
    TEAMMATE_CATEGORIES.has(analysis.primaryCategory) &&
    analysis.confirmationState !== "operator_override" &&
    (analysis.opponentCount > 0 || analysis.sameTeamConfirmedCount < 2)
  ) {
    return 0;
  }

  // Guardrail 6: shared portrait requires >= 2 visible faces (and >= 2 sharp visible faces when measured)
  if (analysis.primaryCategory === "shared_portrait") {
    const visibleFaces = analysis.subjects.filter((s) => s.visibility.eyesVisible).length;
    if (visibleFaces < 2) return 0;
    if (
      analysis.sharpness.measuredSubjectCount >= 2 &&
      analysis.sharpness.sharpVisibleFaceCount < 2
    ) {
      return 0;
    }
  }

  // Guardrail 7: scale & prominence floor for at least 2 participants
  const prominentCount = analysis.subjects.filter(
    (s) =>
      s.prominence.heightFraction >= 0.14 &&
      s.prominence.relativeScaleToPrimary >= 0.45 &&
      !s.prominence.isOccludedForeground,
  ).length;
  if (prominentCount < 2) return 0;

  const categoryCap = CATEGORY_MAX_BONUS[analysis.primaryCategory] ?? 0;
  if (categoryCap <= 0) return 0;

  // Smooth ramp from groupInteractionScore 50 -> 95
  const scoreFactor = clamp01((analysis.groupInteractionScore - 48) / 45);
  const confFactor = clamp01((analysis.interactionConfidence - 0.50) / 0.45);
  const rawBonus = categoryCap * (0.65 * scoreFactor + 0.35 * confFactor);

  // Anti-double-counting discount against existing Layer 4 editorial/celebration/collision boosts
  const discounted = Math.max(0, rawBonus - 0.50 * Math.max(0, alreadyCreditedBoost));

  // Guardrail 8: hard cap <= 6.0 (operator exceptionalGroup may reach 6.0 smoothly)
  const exceptionalLift = photo.exceptionalGroup ? 1.5 : 0;
  return Math.round(clamp(discounted + exceptionalLift, 0, MAX_RANKING_BONUS) * 100) / 100;
}

/**
 * Builds concise human-readable explanation tags for the Loupe inspector & eval reports.
 */
function buildExplanationTags(analysis: {
  subjects: GroupSubjectRecord[];
  primaryCategory: GroupInteractionCategory;
  confirmationState: GroupConfirmationState;
  sharpness: GroupSharpnessSummary;
  geometry: GroupGeometrySummary;
  sameTeamConfirmedCount: number;
  appliedRankingBonus: number;
}): string[] {
  const tags: string[] = [];
  const n = analysis.subjects.length;
  if (n >= 2) tags.push(`${n} interacting players`);

  if (analysis.primaryCategory !== "incidental_group" && analysis.primaryCategory !== "unknown") {
    tags.push(groupCategoryLabel(analysis.primaryCategory));
  }

  if (analysis.sharpness.measuredSubjectCount >= 2 && analysis.sharpness.sharpSubjectCount >= 2) {
    tags.push(`${analysis.sharpness.sharpSubjectCount}/${n} sharp`);
  }
  if (analysis.sharpness.sharpVisibleFaceCount >= 2) {
    tags.push(`${analysis.sharpness.sharpVisibleFaceCount} sharp visible faces`);
  }

  if (analysis.sameTeamConfirmedCount >= 2) {
    tags.push("same-team confirmed");
  } else if (analysis.confirmationState === "provisional") {
    tags.push("provisional (awaiting team confirmation)");
  } else if (analysis.confirmationState === "operator_override") {
    tags.push("operator verified");
  }

  if (analysis.geometry.contactEmbraceScore >= 60) {
    tags.push("embrace / contact");
  } else if (analysis.geometry.raisedArmsGroupScore >= 60) {
    tags.push("raised arms");
  } else if (analysis.geometry.coFacingCameraScore >= 70) {
    tags.push("co-facing camera");
  }

  if (analysis.appliedRankingBonus > 0) {
    tags.push(`+${analysis.appliedRankingBonus.toFixed(1)} ranking boost`);
  }
  return tags;
}

export interface GroupCandidateInput {
  detectionIndex: number;
  box: BoundingBoxNormalized;
  score: number;
  keypoints: Keypoint2D[];
  refinedWithVitPose?: boolean;
  eyeFocusBox: BoundingBoxNormalized | null;
  jerseyCropBox: BoundingBoxNormalized | null;
  faceEyeScore: number;
  eyesVisible: boolean;
  faceOrientation: Layer2PoseAnalysis["faceOrientation"];
  framingType: FramingType;
  poseArchetype: HockeyPoseArchetype;
  poseMovementScore: number;
  poseAestheticScore: number;
  jerseyColor: JerseyColor | null;
  playerExposureScore: number | null;
  sharpness?: SubjectSharpnessMetrics;
  isPrimary?: boolean;
}

function emptySharpness(): SubjectSharpnessMetrics {
  return {
    playerSharpnessScore: null,
    headSharpnessScore: null,
    eyeDetailScore: null,
    torsoSharpnessScore: null,
    subjectSharpnessScore: null,
    subjectFocusRatio: null,
    subjectBackgroundBlurRatio: null,
    playerFocusQuality: null,
    sharpnessChecked: false,
  };
}

function buildSubjectRecord(
  candidate: GroupCandidateInput,
  role: GroupSubjectRole,
  subjectId: string,
  primaryHeight: number,
  primarySharpness: number | null,
): GroupSubjectRecord {
  const bH = boxHeight(candidate.box);
  const bW = boxWidth(candidate.box);
  const area = bW * bH;
  const center = boxCenter(candidate.box);
  const distFromCenter = Math.hypot(center.x - 0.5, center.y - 0.5);
  const centralityScore = roundScore(100 * clamp01(1 - distFromCenter / 0.72));
  const relScale = Math.round((bH / Math.max(1e-4, primaryHeight)) * 100) / 100;

  const sharp = candidate.sharpness ?? emptySharpness();
  const candSharp = sharp.playerSharpnessScore ?? sharp.subjectSharpnessScore;
  // Soft foreground occluder: huge, turned away, and notably softer than primary
  const isOccludedForeground =
    !candidate.isPrimary &&
    relScale > 1.25 &&
    candidate.faceOrientation === "away" &&
    primarySharpness !== null &&
    candSharp !== null &&
    candSharp <= primarySharpness - 22;

  const prominence: SubjectProminenceMetrics = {
    areaFraction: Math.round(area * 10000) / 10000,
    heightFraction: Math.round(bH * 1000) / 1000,
    relativeScaleToPrimary: relScale,
    centralityScore,
    detectionScore: Math.round(clamp01(candidate.score) * 100) / 100,
    isOccludedForeground,
  };

  const visibility: SubjectVisibilityMetrics = {
    faceEyeScore: candidate.faceEyeScore,
    eyesVisible: candidate.eyesVisible,
    faceOrientation: candidate.faceOrientation,
    framingType: candidate.framingType,
    poseArchetype: candidate.poseArchetype,
    poseMovementScore: candidate.poseMovementScore,
    poseAestheticScore: candidate.poseAestheticScore,
    playerExposureScore: candidate.playerExposureScore,
    keypointVisibilityRatio: keypointVisibilityRatio(candidate.keypoints),
  };

  const team: SubjectTeamAffiliation = {
    affiliation: "unknown",
    confidence: candidate.jerseyColor ? 0.45 : 0,
    source: candidate.jerseyColor ? "jersey_color_provisional" : "none",
    jerseyColor: candidate.jerseyColor,
    jerseyNumber: null,
    playerName: null,
  };

  const participation: SubjectInteractionParticipation = {
    participationScore: 0,
    facingPeerScore: 0,
    facingCameraScore: roundScore(candidate.faceEyeScore),
    raisedArmsScore: candidate.poseArchetype === "celebration" ? 85 : 0,
    embraceContactScore: 0,
    sharedAttentionScore: 0,
  };

  return {
    subjectId,
    role,
    detectionIndex: candidate.detectionIndex,
    box: candidate.box,
    eyeFocusBox: candidate.eyeFocusBox,
    jerseyCropBox: candidate.jerseyCropBox,
    keypoints: candidate.keypoints,
    refinedWithVitPose: Boolean(candidate.refinedWithVitPose),
    sharpness: sharp,
    visibility,
    prominence,
    team,
    participation,
  };
}

function populateSubjectParticipation(
  subjects: GroupSubjectRecord[],
  aspect: number,
): void {
  const safeAspect = Number.isFinite(aspect) && aspect > 0.2 ? aspect : 1.5;
  for (let i = 0; i < subjects.length; i++) {
    const sub = subjects[i]!;
    const anchors = extractSubjectAnchors(sub.box, sub.keypoints, safeAspect);
    let bestMutual = 0;
    let bestContact = 0;
    let bestShared = 0;
    for (let j = 0; j < subjects.length; j++) {
      if (i === j) continue;
      const pm = computePairGeometry(sub, subjects[j]!, safeAspect);
      bestMutual = Math.max(bestMutual, pm.mutualFacing);
      bestContact = Math.max(bestContact, pm.contactEmbrace);
      bestShared = Math.max(bestShared, pm.sharedAttention);
    }
    const camFacing =
      sub.visibility.faceOrientation === "frontal"
        ? 95
        : sub.visibility.faceOrientation === "three_quarter"
          ? 72
          : sub.visibility.eyesVisible
            ? 55
            : 15;
    const raised = roundScore(anchors.raisedArms * 100);
    const participationScore = roundScore(
      0.30 * Math.max(bestMutual, camFacing) +
        0.28 * bestContact +
        0.22 * bestShared +
        0.20 * Math.max(raised, sub.prominence.centralityScore * 0.6),
    );
    sub.participation = {
      participationScore,
      facingPeerScore: bestMutual,
      facingCameraScore: camFacing,
      raisedArmsScore: raised,
      embraceContactScore: bestContact,
      sharedAttentionScore: bestShared,
    };
  }
}

function scoreCandidateSet(
  subjects: GroupSubjectRecord[],
  aspect: number,
  minSharpnessGate: number,
): {
  score: number;
  geometry: GroupGeometrySummary;
  categories: GroupCategoryEvidence[];
  primaryCategory: GroupInteractionCategory;
  interactionConfidence: number;
  sharpness: GroupSharpnessSummary;
} {
  const { summary: geometry } = summarizeGroupGeometry(subjects, aspect);
  const categories = classifyCategoriesGeometrically(subjects, geometry);
  const { primaryCategory, interactionConfidence } = selectPrimaryCategory(categories);
  const sharpness = summarizeGroupSharpness(subjects, minSharpnessGate);

  const score = computeGroupInteractionScore({
    subjects,
    primaryCategory,
    categories,
    interactionConfidence,
    geometry,
    sharpness,
    sameTeamConfirmedCount: 0,
    opponentCount: 0,
  });

  // Tie-break on best positive category score + compactness when score is 0 (incidental)
  const bestPositive =
    categories.find((c) => c.category !== "incidental_group" && c.category !== "unknown")
      ?.fusedScore ?? 0;
  const rankScore =
    score > 0 ? score : bestPositive * 0.45 + geometry.groupCompactnessScore * 0.25;

  return {
    score: rankScore,
    geometry,
    categories,
    primaryCategory,
    interactionConfidence,
    sharpness,
  };
}

/**
 * Layer 2 multi-subject selector & geometric interaction analyzer (Sections 3, 4, 5, 6, 7).
 * Returns `null` when fewer than 2 qualifying non-referee players exist (zero solo overhead).
 */
export function analyzeGroupInteraction(params: {
  candidates: GroupCandidateInput[];
  refereeCount: number;
  imageWidth: number;
  imageHeight: number;
  minSharpnessGate?: number;
}): GroupInteractionAnalysis | null {
  const { candidates, refereeCount, imageWidth, imageHeight } = params;
  const minSharpnessGate = params.minSharpnessGate ?? DEFAULT_MIN_SHARPNESS_GATE;
  const aspect =
    imageWidth > 0 && imageHeight > 0 ? imageWidth / imageHeight : 1.5;

  if (candidates.length < 2) return null;

  const primary = candidates.find((c) => c.isPrimary) ?? candidates[0]!;
  const primaryH = boxHeight(primary.box);
  const primarySharp =
    primary.sharpness?.playerSharpnessScore ??
    primary.sharpness?.subjectSharpnessScore ??
    null;

  // Stage-1 Candidate filtering (Section 4.1)
  const filtered: GroupCandidateInput[] = [primary];
  for (const cand of candidates) {
    if (cand === primary) continue;
    const h = boxHeight(cand.box);
    const w = boxWidth(cand.box);
    const area = w * h;
    if (cand.score < 0.25) continue;
    if (h < 0.14 || area < 0.015) continue;
    // Severe border-edge partial sliver
    const atEdge = cand.box.x1 < 0.005 || cand.box.x2 > 0.995;
    if (atEdge && w < 0.04) continue;
    // Distant background skater far smaller than primary
    if (primaryH >= 0.25 && h < 0.45 * primaryH) continue;
    filtered.push(cand);
  }

  if (filtered.length < 2) return null;

  // Bound to top M <= 6 candidates (always keeping primary at index 0)
  const secondaryRanked = filtered
    .slice(1)
    .map((c) => {
      const h = boxHeight(c.box);
      const area = boxArea(c.box);
      const prominence = clamp01(area / Math.max(0.02, boxArea(primary.box))) * 100;
      const sharp = c.sharpness?.playerSharpnessScore ?? c.sharpness?.subjectSharpnessScore ?? 55;
      const vis = c.faceEyeScore;
      const rank = 0.45 * prominence + 0.35 * sharp + 0.20 * vis + 15 * clamp01(h / primaryH);
      return { c, rank };
    })
    .sort((a, b) => b.rank - a.rank)
    .slice(0, MAX_GROUP_CANDIDATES - 1)
    .map((x) => x.c);

  const bounded = [primary, ...secondaryRanked];

  // Build temporary subject records for combinatorial search
  const records = bounded.map((c, idx) =>
    buildSubjectRecord(
      c,
      idx === 0 ? "primary" : idx === 1 ? "secondary" : "tertiary",
      `p${idx + 1}`,
      primaryH,
      primarySharp,
    ),
  );

  // Filter out soft foreground occluders from peer candidates
  const eligiblePeers = records.slice(1).filter((r) => !r.prominence.isOccludedForeground);
  if (eligiblePeers.length === 0) return null;

  // Deterministic Pair Search: all pairs (primary, peer)
  let bestPair: GroupSubjectRecord[] = [records[0]!, eligiblePeers[0]!];
  let bestPairEval = scoreCandidateSet(bestPair, aspect, minSharpnessGate);

  for (let i = 1; i < eligiblePeers.length; i++) {
    const pair = [records[0]!, eligiblePeers[i]!];
    const ev = scoreCandidateSet(pair, aspect, minSharpnessGate);
    if (ev.score > bestPairEval.score) {
      bestPair = pair;
      bestPairEval = ev;
    }
  }

  // Deterministic Triple Search: all triples (primary, peerA, peerB) with anti-bloat margin (+2.0)
  let selected = bestPair;
  let bestEval = bestPairEval;

  if (eligiblePeers.length >= 2) {
    let bestTriple: GroupSubjectRecord[] | null = null;
    let bestTripleEval: ReturnType<typeof scoreCandidateSet> | null = null;

    for (let i = 0; i < eligiblePeers.length; i++) {
      for (let j = i + 1; j < eligiblePeers.length; j++) {
        const p2 = eligiblePeers[i]!;
        const p3 = eligiblePeers[j]!;
        // Both peers must meet scale floor for a 3-player interaction
        if (
          p2.prominence.relativeScaleToPrimary < 0.50 ||
          p3.prominence.relativeScaleToPrimary < 0.50
        ) {
          continue;
        }
        const triple = [records[0]!, p2, p3];
        const ev = scoreCandidateSet(triple, aspect, minSharpnessGate);
        if (!bestTripleEval || ev.score > bestTripleEval.score) {
          bestTriple = triple;
          bestTripleEval = ev;
        }
      }
    }

    if (
      bestTriple &&
      bestTripleEval &&
      bestTripleEval.score >= bestPairEval.score + TRIPLE_PROMOTION_MARGIN &&
      bestTripleEval.primaryCategory !== "incidental_group" &&
      bestTripleEval.primaryCategory !== "unknown"
    ) {
      populateSubjectParticipation(bestTriple, aspect);
      const third = bestTriple[2]!;
      if (third.participation.participationScore >= 40) {
        selected = bestTriple;
        bestEval = bestTripleEval;
      }
    }
  }

  // Normalize final subject IDs and roles deterministically (p1, p2, [p3])
  const finalSubjects: GroupSubjectRecord[] = selected.map((s, idx) => ({
    ...s,
    subjectId: `p${idx + 1}`,
    role: idx === 0 ? "primary" : idx === 1 ? "secondary" : "tertiary",
  }));
  populateSubjectParticipation(finalSubjects, aspect);

  const groupInteractionScore = computeGroupInteractionScore({
    subjects: finalSubjects,
    primaryCategory: bestEval.primaryCategory,
    categories: bestEval.categories,
    interactionConfidence: bestEval.interactionConfidence,
    geometry: bestEval.geometry,
    sharpness: bestEval.sharpness,
    sameTeamConfirmedCount: 0,
    opponentCount: 0,
  });

  const explanationTags = buildExplanationTags({
    subjects: finalSubjects,
    primaryCategory: bestEval.primaryCategory,
    confirmationState: "provisional",
    sharpness: bestEval.sharpness,
    geometry: bestEval.geometry,
    sameTeamConfirmedCount: 0,
    appliedRankingBonus: 0,
  });

  return {
    schemaVersion: 1,
    confirmationState: "provisional",
    subjects: finalSubjects,
    candidateCount: bounded.length,
    refereeCount,
    primaryCategory: bestEval.primaryCategory,
    categories: bestEval.categories,
    interactionConfidence: bestEval.interactionConfidence,
    geometry: bestEval.geometry,
    sharpness: bestEval.sharpness,
    sameTeamConfirmedCount: 0,
    opponentCount: 0,
    unknownTeamCount: finalSubjects.length,
    groupInteractionScore,
    appliedRankingBonus: 0,
    explanationTags,
  };
}

/**
 * Conditional 3rd-player ViTPose refinement gate (Section 3.2):
 * Returns `3` only when a 3rd candidate passes scale (`>= 0.55 * primaryH`),
 * proximity (`<= 3.5` torso lengths), and confidence (`>= 0.35`) gates; otherwise `2`.
 */
export function selectVitPoseMaxDetections(
  detections: PoseDetection[],
  imageWidth = 768,
  imageHeight = 512,
): number {
  const valid = detections.filter(
    (d) =>
      d &&
      d.box &&
      d.score >= 0.35 &&
      boxHeight(d.box) >= 0.14 &&
      boxArea(d.box) >= 0.015,
  );
  if (valid.length < 3) return 2;

  const sorted = [...valid].sort((a, b) => {
    const scoreA = a.score * boxArea(a.box);
    const scoreB = b.score * boxArea(b.box);
    return scoreB - scoreA;
  });

  const p1 = sorted[0]!;
  const p3 = sorted[2]!;
  const p1H = boxHeight(p1.box);
  const p3H = boxHeight(p3.box);
  if (p3H < 0.55 * p1H) return 2;

  const aspect = imageWidth > 0 && imageHeight > 0 ? imageWidth / imageHeight : 1.5;
  const c1 = boxCenter(p1.box);
  const c3 = boxCenter(p3.box);
  const approxTorso = Math.max(0.06, 0.36 * p1H);
  const distNorm = Math.hypot((c3.x - c1.x) * aspect, c3.y - c1.y) / approxTorso;
  return distNorm <= 3.5 ? 3 : 2;
}

/**
 * Applies multi-subject sharpness measurements from Layer 2B (`MetricsWorkerPool`)
 * onto an existing `GroupInteractionAnalysis` and updates collective sharpness & score.
 */
export function applyGroupSubjectSharpness(
  analysis: GroupInteractionAnalysis | null | undefined,
  outputs: GroupSubjectSharpnessOutput[] | undefined,
  minSharpnessGate = DEFAULT_MIN_SHARPNESS_GATE,
): GroupInteractionAnalysis | null {
  if (!analysis) return null;
  if (!outputs || outputs.length === 0) return analysis;

  const byId = new Map(outputs.map((o) => [o.subjectId, o.sharpness]));
  const updatedSubjects = analysis.subjects.map((sub) => {
    const measured = byId.get(sub.subjectId);
    return measured ? { ...sub, sharpness: measured } : sub;
  });

  const sharpness = summarizeGroupSharpness(updatedSubjects, minSharpnessGate);
  const groupInteractionScore = computeGroupInteractionScore({
    ...analysis,
    subjects: updatedSubjects,
    sharpness,
  });

  const explanationTags = buildExplanationTags({
    subjects: updatedSubjects,
    primaryCategory: analysis.primaryCategory,
    confirmationState: analysis.confirmationState,
    sharpness,
    geometry: analysis.geometry,
    sameTeamConfirmedCount: analysis.sameTeamConfirmedCount,
    appliedRankingBonus: analysis.appliedRankingBonus,
  });

  return {
    ...analysis,
    subjects: updatedSubjects,
    sharpness,
    groupInteractionScore,
    explanationTags,
  };
}

function semanticScoreForCategory(
  category: GroupInteractionCategory,
  siglipGroup: SiglipGroupScores | undefined,
  siglipReaction: number | null,
  vlmActions: readonly string[],
): number | null {
  const hasAction = (a: string) => vlmActions.includes(a);
  const vlmBonus =
    category === "group_celebration" && (hasAction("celebration") || hasAction("goal"))
      ? 14
      : category === "shared_portrait" && (hasAction("portrait") || hasAction("team"))
        ? 14
        : category === "duel" && (hasAction("battle") || hasAction("checking"))
          ? 14
          : category === "goal_mouth_action" && hasAction("goalie_save")
            ? 14
            : category === "player_connection" && (hasAction("celebration") || hasAction("team"))
              ? 10
              : 0;

  let base: number | null = null;
  if (siglipGroup) {
    switch (category) {
      case "group_celebration":
        base =
          siglipReaction !== null
            ? 0.65 * siglipGroup.celebrationGroupScore + 0.35 * siglipReaction
            : siglipGroup.celebrationGroupScore;
        break;
      case "shared_portrait":
        base = siglipGroup.sharedPortraitScore;
        break;
      case "player_connection":
        base = siglipGroup.connectionGroupScore;
        break;
      case "duel":
        base = siglipGroup.duelGroupScore;
        break;
      case "goal_mouth_action":
        base = siglipGroup.duelGroupScore;
        break;
      case "group_reaction":
        base = siglipReaction ?? siglipGroup.celebrationGroupScore * 0.85;
        break;
      case "coordinated_play":
        base = 0.5 * siglipGroup.connectionGroupScore + 0.5 * siglipGroup.duelGroupScore;
        break;
      default:
        base = null;
    }
  } else if (vlmBonus > 0) {
    base = 72;
  }

  if (base === null) return null;
  return roundScore(base + vlmBonus, 0, 100);
}

function buildModelFeatureSummary(
  subjects: readonly GroupSubjectRecord[],
  geometry: GroupGeometrySummary,
  sharpness: GroupSharpnessSummary,
  groupInteractionScore: number,
): GroupModelFeatureSummary {
  const colors = subjects
    .map((s) => s.team.jerseyColor)
    .filter((c): c is "white" | "color" => c === "white" || c === "color");
  return {
    subjectCount: subjects.length,
    compactness: geometry.groupCompactnessScore,
    meanScaleRatio: geometry.meanScaleRatio,
    mutualFacing: geometry.mutualFacingScore,
    contactEmbrace: geometry.contactEmbraceScore,
    weightedSharpness: sharpness.weightedSharpness,
    minSubjectSharpness: sharpness.minSubjectSharpness,
    sharpVisibleFaceRatio: sharpness.sharpVisibleFaceCount / Math.max(1, subjects.length),
    groupInteractionScore,
    sameTeamByColor:
      colors.length >= 2 ? Number(colors.every((c) => c === colors[0])) : null,
    mixedTeamsByColor:
      colors.length >= 2
        ? Number(colors.includes("color") && colors.includes("white"))
        : null,
  };
}

/**
 * Updates `appliedRankingBonus` and refreshes explanation tags after the ranker
 * computes the actual anti-double-counted & blur-gated bonus applied to `finalScore`.
 */
export function withAppliedGroupRankingBonus(
  analysis: GroupInteractionAnalysis,
  appliedRankingBonus: number,
): GroupInteractionAnalysis {
  const rounded = Math.round(clamp(appliedRankingBonus, 0, MAX_RANKING_BONUS) * 100) / 100;
  if (analysis.appliedRankingBonus === rounded) return analysis;
  const updated: GroupInteractionAnalysis = {
    ...analysis,
    appliedRankingBonus: rounded,
  };
  updated.explanationTags = buildExplanationTags(updated);
  return updated;
}

/**
 * Stage-2 semantic fusion, team confirmation, and operator-override reconciliation
 * (Sections 4.3, 6.4, 8, 11.4). Pure, lossless & idempotent: safe to call in Layer 3,
 * Layer 4, and live UI reranks whenever VLM reads, `teamJersey`, or operator group edits change.
 */
export function fuseGroupSemanticsAndTeam(
  photo: PhotoRecord,
  options?: {
    targetTeamName?: string;
    minSharpnessGate?: number;
    alreadyCreditedBoost?: number;
  },
): GroupInteractionAnalysis | null {
  const base = photo.layer2?.groupInteraction;
  if (!base) return null;

  // Reconstruct the full canonical pool (active + previously excluded) in stable subjectId order
  // so repeated fusion calls, Restore, and Undo are 100% lossless and idempotent.
  const poolById = new Map<string, GroupSubjectRecord>();
  for (const s of [...base.subjects, ...(base.excludedSubjects ?? [])]) {
    if (!poolById.has(s.subjectId)) {
      poolById.set(s.subjectId, { ...s, team: { ...s.team } });
    }
  }
  const canonicalPool = [...poolById.values()].sort((a, b) =>
    a.subjectId.localeCompare(b.subjectId, "en", { numeric: true }),
  );
  if (canonicalPool.length < 2) return base;

  const minSharpnessGate = options?.minSharpnessGate ?? DEFAULT_MIN_SHARPNESS_GATE;
  const targetTeamLower = (options?.targetTeamName ?? "").trim().toLowerCase();
  const aspect =
    photo.layer1 && photo.layer1.width > 0 && photo.layer1.height > 0
      ? photo.layer1.width / photo.layer1.height
      : 1.5;

  // 1. Stage-2 Team Affiliation resolved deterministically on the canonical pool (by subjectId,
  //    not post-swap array position) so repeated calls never flip-flop team assignments.
  const vlmPlayers = photo.layer3?.detectedPlayers ?? [];
  const matched = photo.matchedPlayers ?? [];
  const targetMatched = matched.filter((m) => m.isTargetTeam);
  const oppMatched = matched.filter((m) => !m.isTargetTeam);
  const peerMatches = matched.filter((m) => !m.isPrimary);
  const targetVlm = vlmPlayers.filter((d) => {
    const t = (d.team ?? "").toLowerCase();
    return Boolean(t && targetTeamLower && (t.includes(targetTeamLower) || targetTeamLower.includes(t)));
  });

  const hasOperatorTeam = Boolean(photo.teamJersey);
  const vlmAnalyzed = Boolean(photo.layer3?.vlmAnalyzed);
  const excluded = new Set(photo.manualExcludedSubjectIds ?? []);
  const hasManualOverride =
    (photo.manualGroupCategory !== undefined && photo.manualGroupCategory !== null) ||
    excluded.size > 0 ||
    Boolean(photo.manualPrimarySubjectId) ||
    Boolean(photo.exceptionalGroup);

  let peerIdx = 0;
  const resolvedPool = canonicalPool.map((sub) => {
    const jersey = sub.team.jerseyColor ?? null;
    let affiliation: TeamAffiliation = "unknown";
    let confidence = jersey ? 0.45 : 0;
    let source: TeamAffiliationSource = jersey ? "jersey_color_provisional" : "none";
    let jerseyNumber: string | null = null;
    let playerName: string | null = null;

    if (hasOperatorTeam && jersey) {
      const vote = jersey === photo.teamJersey ? 1 : -1;
      if (vote > 0) {
        affiliation = "target";
        confidence = Math.max(confidence, 0.72);
        source = "jersey_color_provisional";
      } else if (vote < 0) {
        affiliation = "opponent";
        confidence = Math.max(confidence, 0.72);
        source = "jersey_color_provisional";
      }
    }

    const isOriginalPrimary = sub.subjectId === "p1";
    if (isOriginalPrimary) {
      const primaryMatch = matched.find((m) => m.isPrimary) ?? matched[0];
      if (primaryMatch) {
        affiliation = primaryMatch.isTargetTeam ? "target" : "opponent";
        confidence = Math.max(confidence, clamp01(primaryMatch.confidence));
        source = primaryMatch.playerName ? "roster_confirmed" : "vlm_confirmed";
        jerseyNumber = normalizeJerseyNumber(primaryMatch.jerseyNumber);
        playerName = primaryMatch.playerName;
      } else if (photo.manualJerseyNumber) {
        affiliation = "target";
        confidence = 1.0;
        source = "operator_override";
        jerseyNumber = normalizeJerseyNumber(photo.manualJerseyNumber);
        playerName = photo.manualPlayerName ?? null;
      }
    } else {
      const peerMatch = peerMatches[peerIdx++];
      if (peerMatch) {
        affiliation = peerMatch.isTargetTeam ? "target" : "opponent";
        confidence = Math.max(confidence, clamp01(peerMatch.confidence));
        source = peerMatch.playerName ? "roster_confirmed" : "vlm_confirmed";
        jerseyNumber = normalizeJerseyNumber(peerMatch.jerseyNumber);
        playerName = peerMatch.playerName;
      } else if (
        vlmAnalyzed &&
        affiliation === "target" &&
        (targetMatched.length >= 1 || targetVlm.length >= 1)
      ) {
        source = "vlm_confirmed";
        confidence = Math.max(confidence, 0.80);
      } else if (vlmAnalyzed && oppMatched.length > 0 && affiliation === "opponent") {
        source = "vlm_confirmed";
        confidence = Math.max(confidence, 0.80);
      }
    }

    return {
      ...sub,
      team: {
        affiliation,
        confidence: Math.round(confidence * 100) / 100,
        source,
        jerseyColor: jersey,
        jerseyNumber,
        playerName,
      },
    };
  });

  // Helper to compute categories + score from any subject list without operator category overrides
  const siglipGroup = photo.layer3?.siglipGroup;
  const siglipReaction = photo.layer3?.siglipMoments?.reactionScore ?? null;
  const vlmActions = photo.layer3?.actions ?? [];
  const fuseCategoriesFor = (
    list: GroupSubjectRecord[],
    geom: GroupGeometrySummary,
  ): GroupCategoryEvidence[] =>
    classifyCategoriesGeometrically(list, geom)
      .map((c) => {
        const sem = semanticScoreForCategory(c.category, siglipGroup, siglipReaction, vlmActions);
        if (sem === null) return c;
        const conflictDamping = Math.abs(c.geometricScore - sem) > 40 ? 0.65 : 1.0;
        const fused = roundScore((0.55 * c.geometricScore + 0.45 * sem) * conflictDamping);
        const confidence = Math.round(clamp01(fused / 100) * 100) / 100;
        return {
          category: c.category,
          geometricScore: c.geometricScore,
          semanticScore: sem,
          fusedScore: fused,
          confidence,
        };
      })
      .sort((a, b) => b.fusedScore - a.fusedScore);

  const countTeams = (list: readonly GroupSubjectRecord[]) => {
    const sameTeamConfirmedCount = list.filter(
      (s) =>
        s.team.affiliation === "target" &&
        (s.team.source === "vlm_confirmed" ||
          s.team.source === "roster_confirmed" ||
          s.team.source === "operator_override" ||
          (hasOperatorTeam && s.team.confidence >= 0.72)),
    ).length;
    const opponentCount = list.filter((s) => s.team.affiliation === "opponent").length;
    const unknownTeamCount = list.filter((s) => s.team.affiliation === "unknown").length;
    return { sameTeamConfirmedCount, opponentCount, unknownTeamCount };
  };

  // Preserve pure pre-override model metrics whenever an operator override exists so
  // learning features never change or disappear when the user labels/edits a group.
  let modelFeatureSummary: GroupModelFeatureSummary | undefined;
  if (hasManualOverride) {
    const modelPool = resolvedPool.map((s) => ({ ...s }));
    if (modelPool[0]!.team.affiliation === "opponent") {
      const targetIdx = modelPool.findIndex((s) => s.team.affiliation === "target");
      if (targetIdx > 0) {
        const [promoted] = modelPool.splice(targetIdx, 1);
        modelPool.unshift(promoted!);
      }
    }
    const { summary: modelGeom } = summarizeGroupGeometry(modelPool, aspect);
    const modelSharp = summarizeGroupSharpness(modelPool, minSharpnessGate);
    const modelCats = fuseCategoriesFor(modelPool, modelGeom);
    const modelPick = selectPrimaryCategory(modelCats);
    const modelTeams = countTeams(modelPool);
    const modelScore = computeGroupInteractionScore({
      subjects: modelPool,
      primaryCategory: modelPick.primaryCategory,
      categories: modelCats,
      interactionConfidence: modelPick.interactionConfidence,
      geometry: modelGeom,
      sharpness: modelSharp,
      sameTeamConfirmedCount: modelTeams.sameTeamConfirmedCount,
      opponentCount: modelTeams.opponentCount,
    });
    modelFeatureSummary = buildModelFeatureSummary(
      modelPool,
      modelGeom,
      modelSharp,
      modelScore,
    );
  }

  // 2. Apply operator-excluded subjects (retained in `excludedSubjects` for lossless Restore/Undo)
  let subjects = resolvedPool.filter((s) => !excluded.has(s.subjectId));
  const excludedSubjects = resolvedPool.filter((s) => excluded.has(s.subjectId));

  if (subjects.length < 2) {
    return {
      ...base,
      confirmationState: excluded.size > 0 ? "operator_override" : base.confirmationState,
      subjects,
      ...(excludedSubjects.length > 0 ? { excludedSubjects } : { excludedSubjects: undefined }),
      ...(modelFeatureSummary ? { modelFeatureSummary } : {}),
      primaryCategory: "incidental_group",
      interactionConfidence: 0,
      groupInteractionScore: 0,
      appliedRankingBonus: 0,
      explanationTags: ["single subject after operator exclusion"],
    };
  }

  // Deterministic role ordering:
  // 1) Operator primary promotion wins if specified.
  // 2) Otherwise, if primary is confirmed opponent while a confirmed target teammate participates,
  //    swap target teammate to primary (Section 4.3).
  if (photo.manualPrimarySubjectId) {
    const idx = subjects.findIndex((s) => s.subjectId === photo.manualPrimarySubjectId);
    if (idx > 0) {
      const [promoted] = subjects.splice(idx, 1);
      subjects.unshift(promoted!);
    }
  } else if (subjects[0]!.team.affiliation === "opponent") {
    const targetIdx = subjects.findIndex((s) => s.team.affiliation === "target");
    if (targetIdx > 0) {
      const [promoted] = subjects.splice(targetIdx, 1);
      subjects.unshift(promoted!);
    }
  }

  subjects = subjects.map((s, idx) => ({
    ...s,
    role: idx === 0 ? "primary" : idx === 1 ? "secondary" : "tertiary",
  }));

  // 3. Recompute geometry & sharpness on active subjects
  const { summary: geometry } = summarizeGroupGeometry(subjects, aspect);
  const sharpness = summarizeGroupSharpness(subjects, minSharpnessGate);

  // 4. Fuse Geometric + SigLIP-2 v3 + VLM semantic evidence (Section 6.4)
  const fusedCategories = fuseCategoriesFor(subjects, geometry);
  let { primaryCategory, interactionConfidence } = selectPrimaryCategory(fusedCategories);

  // Apply explicit operator category override if set
  if (photo.manualGroupCategory) {
    primaryCategory = photo.manualGroupCategory;
    interactionConfidence =
      primaryCategory === "incidental_group" || primaryCategory === "unknown"
        ? 0.95
        : Math.max(interactionConfidence, 0.92);
  }

  const { sameTeamConfirmedCount, opponentCount, unknownTeamCount } = countTeams(subjects);

  // Determine Stage-2 confirmation state
  const hasSemanticConfirmation = Boolean(siglipGroup || vlmAnalyzed);
  let confirmationState: GroupConfirmationState = "provisional";
  if (hasManualOverride) {
    confirmationState = "operator_override";
  } else if (
    (sameTeamConfirmedCount >= 2 && (vlmAnalyzed || hasOperatorTeam || hasSemanticConfirmation)) ||
    ((primaryCategory === "duel" || primaryCategory === "goal_mouth_action") &&
      sameTeamConfirmedCount >= 1 &&
      hasSemanticConfirmation)
  ) {
    confirmationState = "confirmed";
  }

  const groupInteractionScore = computeGroupInteractionScore({
    subjects,
    primaryCategory,
    categories: fusedCategories,
    interactionConfidence,
    geometry,
    sharpness,
    sameTeamConfirmedCount,
    opponentCount,
  });

  const draft: GroupInteractionAnalysis = {
    schemaVersion: 1,
    confirmationState,
    subjects,
    ...(excludedSubjects.length > 0 ? { excludedSubjects } : {}),
    ...(modelFeatureSummary ? { modelFeatureSummary } : {}),
    candidateCount: base.candidateCount,
    refereeCount: base.refereeCount,
    primaryCategory,
    categories: fusedCategories,
    interactionConfidence,
    geometry,
    sharpness,
    sameTeamConfirmedCount,
    opponentCount,
    unknownTeamCount,
    groupInteractionScore,
    appliedRankingBonus: 0,
    explanationTags: [],
  };

  const appliedRankingBonus = computeGroupRankingBonus(
    photo,
    draft,
    minSharpnessGate,
    options?.alreadyCreditedBoost ?? 0,
  );
  draft.appliedRankingBonus = appliedRankingBonus;
  draft.explanationTags = buildExplanationTags(draft);

  return draft;
}
