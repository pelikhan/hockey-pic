import type { BoundingBoxNormalized, Keypoint2D, Layer2PoseAnalysis } from "../types";

export type PrimaryOcclusionReason = "edge_cut" | "head_hidden" | "overlapped";

export interface PrimaryOcclusionAssessment {
  /** 0 = fully visible main player, 1 = mostly hidden or cut off. */
  severity: number;
  reasons: PrimaryOcclusionReason[];
}

const NONE: PrimaryOcclusionAssessment = { severity: 0, reasons: [] };

const SIDE_EDGE = 0.015;
const EDGE_HUG = 0.04;
const KP_VISIBLE = 0.3;
const HEAD_VISIBLE = 0.25;
// COCO-17 left/right pairs: shoulders, elbows, wrists, hips, knees, ankles.
const BODY_PAIRS: ReadonlyArray<readonly [number, number]> = [
  [5, 6],
  [7, 8],
  [9, 10],
  [11, 12],
  [13, 14],
  [15, 16],
];

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

function score(keypoints: readonly Keypoint2D[], index: number): number {
  const kp = keypoints[index];
  return kp && Number.isFinite(kp.score) ? kp.score : 0;
}

function iou(a: BoundingBoxNormalized, b: BoundingBoxNormalized): number {
  const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = ix * iy;
  const union =
    (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Detects a main player that is only partly visible: sliced by the left or right
 * frame edge, with the head hidden, or buried behind another player.
 * Top-of-head and below-knee chops are already scored as `awkward_crop`.
 */
export function assessPrimaryOcclusion(
  layer2: Layer2PoseAnalysis | null | undefined,
): PrimaryOcclusionAssessment {
  const box = layer2?.primarySubjectBox;
  const keypoints = layer2?.primaryKeypoints;
  if (!layer2 || !box || !keypoints || keypoints.length < 17 || layer2.fallbackReason) return NONE;
  if (layer2.framingType === "no_subject" || layer2.framingType === "distant_wide") return NONE;

  const reasons: PrimaryOcclusionReason[] = [];
  const parts: number[] = [];

  const headVisible = [0, 1, 2, 3, 4].some((i) => score(keypoints, i) >= HEAD_VISIBLE);
  const shouldersVisible = [5, 6].filter((i) => score(keypoints, i) >= KP_VISIBLE).length;
  const visibleBody = keypoints
    .map((kp, i) => ({ kp, i }))
    .filter(({ kp, i }) => i >= 5 && kp.score >= KP_VISIBLE);
  const onePerPair = BODY_PAIRS.filter(
    ([l, r]) => (score(keypoints, l) >= KP_VISIBLE) !== (score(keypoints, r) >= KP_VISIBLE),
  ).length;

  // 1. Body sliced by the left or right frame edge.
  const edge = box.x1 <= SIDE_EDGE ? "left" : box.x2 >= 1 - SIDE_EDGE ? "right" : null;
  if (edge) {
    const hugsEdge = visibleBody.some(({ kp }) =>
      edge === "left" ? kp.x <= EDGE_HUG : kp.x >= 1 - EDGE_HUG,
    );
    const evidence =
      (hugsEdge ? 1 : 0) + (headVisible ? 0 : 1) + (onePerPair >= 2 ? 1 : 0);
    if (evidence >= 2) {
      reasons.push("edge_cut");
      parts.push(clamp01(0.45 + 0.15 * (evidence - 2) + 0.05 * Math.min(onePerPair, 4)));
    }
  }

  // 2. Torso is visible but the head is not, and it is not a top-of-frame chop.
  if (!headVisible && shouldersVisible >= 1 && layer2.framingType !== "awkward_crop") {
    reasons.push("head_hidden");
    parts.push(0.35);
  }

  // 3. Buried behind another player. Deliberate battles are scored by group interaction.
  if (!layer2.groupInteraction) {
    const maxOverlap = Math.max(
      0,
      ...(layer2.otherPlayerBoxes ?? []).map((other) => iou(box, other.box)),
    );
    const overlapSeverity = 0.5 * clamp01((maxOverlap - 0.3) / 0.35);
    if (overlapSeverity > 0 && visibleBody.length < 8) {
      reasons.push("overlapped");
      parts.push(overlapSeverity);
    }
  }

  if (parts.length === 0) return NONE;
  const severity = 1 - parts.reduce((keep, s) => keep * (1 - s), 1);
  return { severity: Math.round(clamp01(severity) * 100) / 100, reasons };
}
