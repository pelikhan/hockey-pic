import type { BoundingBoxNormalized, HockeyDetection, PhotoRecord } from "../types";
import { HOCKEY_DETECTION_VERSION } from "./hockeyDetector";

export const HOCKEY_VISION_PUCK_BONUS = 3;
export const HOCKEY_VISION_GOALIE_BONUS = 2;
const MIN_PUCK_SCORE = 0.4;
const MIN_ROLE_SCORE = 0.5;
const SAME_SUBJECT_IOU = 0.3;
const PLAYER_LABELS = new Set(["goalie_a", "goalie_b", "team_a_player", "team_b_player"]);
const GOALIE_LABELS = new Set(["goalie_a", "goalie_b"]);

export interface HockeyVisionEvidence {
  /** 0..3: a confident puck on or within one subject-box size of the main player. */
  puckBonus: number;
  /** 0..2: a confident goalie box that is not the main subject. */
  goalieBonus: number;
  /** The player detector sees only officials, one of them on the main subject. */
  officialOnly: boolean;
}

const NO_EVIDENCE: HockeyVisionEvidence = { puckBonus: 0, goalieBonus: 0, officialOnly: false };

function iou(a: BoundingBoxNormalized, b: BoundingBoxNormalized): number {
  const w = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1));
  const h = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
  const inter = w * h;
  const union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
  return union > 0 ? inter / union : 0;
}

function centerInside(inner: BoundingBoxNormalized, outer: BoundingBoxNormalized): boolean {
  const cx = (inner.x1 + inner.x2) / 2;
  const cy = (inner.y1 + inner.y2) / 2;
  return cx >= outer.x1 && cx <= outer.x2 && cy >= outer.y1 && cy <= outer.y2;
}

function isSameSubject(box: BoundingBoxNormalized, subject: BoundingBoxNormalized): boolean {
  return iou(box, subject) >= SAME_SUBJECT_IOU || centerInside(box, subject);
}

/** Gap from the puck center to the subject box, in subject-box widths/heights (0 inside). */
function puckGap(puck: BoundingBoxNormalized, subject: BoundingBoxNormalized): number {
  const cx = (puck.x1 + puck.x2) / 2;
  const cy = (puck.y1 + puck.y2) / 2;
  const dx = Math.max(subject.x1 - cx, 0, cx - subject.x2) / Math.max(1e-6, subject.x2 - subject.x1);
  const dy = Math.max(subject.y1 - cy, 0, cy - subject.y2) / Math.max(1e-6, subject.y2 - subject.y1);
  return Math.hypot(dx, dy);
}

/**
 * Turns stored Hockey-Vision boxes into bounded ranking evidence. Photos without current
 * detections, or without a posed main subject, get no adjustment.
 */
export function evaluateHockeyVisionEvidence(photo: PhotoRecord): HockeyVisionEvidence {
  const shadow = photo.hockeyDetections;
  const subject = photo.layer2?.primarySubjectBox;
  if (!shadow || shadow.version !== HOCKEY_DETECTION_VERSION || !subject) return NO_EVIDENCE;

  const all: HockeyDetection[] = shadow.models.flatMap((entry) => entry.detections);
  const roles = shadow.models.find((entry) => entry.detectorId === "hockey-vision-player");

  let proximity = 0;
  for (const det of all) {
    if (det.label !== "puck" || det.score < MIN_PUCK_SCORE) continue;
    proximity = Math.max(proximity, 1 - Math.min(1, puckGap(det.box, subject)));
  }

  let goalieBonus = 0;
  let officialOnly = false;
  if (roles) {
    const confident = roles.detections.filter((det) => det.score >= MIN_ROLE_SCORE);
    const players = confident.filter((det) => PLAYER_LABELS.has(det.label));
    if (players.some((det) => GOALIE_LABELS.has(det.label) && !isSameSubject(det.box, subject))) {
      goalieBonus = HOCKEY_VISION_GOALIE_BONUS;
    }
    officialOnly = players.length === 0 &&
      confident.some((det) => det.label === "referee" && isSameSubject(det.box, subject));
  }

  return {
    puckBonus: Math.round(HOCKEY_VISION_PUCK_BONUS * proximity * 100) / 100,
    goalieBonus,
    officialOnly,
  };
}
