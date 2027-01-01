import type { OffBalanceCue, PhotoRecord } from "../types";

/** Only consider prominent skaters. Contact around any candidate vetoes the whole frame. */
export function offBalanceCue(photo: PhotoRecord): OffBalanceCue | null {
  const pose = photo.layer2;
  if (!pose?.playerCount || pose.fallbackReason || !pose.candidatePoses) return null;
  let best: OffBalanceCue | null = null;
  for (const player of pose.candidatePoses) {
    const { box, offBalance } = player;
    if (!offBalance || player.isReferee || player.score < 0.5) continue;
    if ((box.x2 - box.x1) * (box.y2 - box.y1) < 0.025) continue;
    if (offBalance.possibleContact) return offBalance;
    if (!best || offBalance.score > best.score) best = offBalance;
  }
  return best;
}

const CONCERN_IN_CAPTION =
  /\b(injur(?:y|ed|ies)|hurt|in pain|motionless|medical attention|foul|tripp(?:ed|ing)|cross[- ]?check(?:ed|ing)?|high[- ]?stick(?:ed|ing)?|boarding|hook(?:ed|ing))\b/i;

export const OFF_BALANCE_MAX_INJURY = 30;
export const OFF_BALANCE_MAX_FOUL = 80;
export const OFF_BALANCE_HAZARD_INJURY = 65;
export const OFF_BALANCE_MIN_LOSS_OF_CONTROL = 60;

/**
 * "review" withholds automatic recommendations, not a diagnosis or penalty call.
 * Re-evaluate from the saved evidence so later jersey reads can veto a match.
 */
export function evaluateOffBalance(photo: PhotoRecord): OffBalanceCue["kind"] | "review" | null {
  const scene = photo.layer3;
  const scores = scene?.siglipFallbackReason ? undefined : scene?.siglipMoments?.offBalance;
  if (scene?.vlmAnalyzed && CONCERN_IN_CAPTION.test(scene.caption)) return "review";
  if (scores && (scores.injury >= OFF_BALANCE_HAZARD_INJURY || scores.foul > OFF_BALANCE_MAX_FOUL)) return "review";

  const cue = offBalanceCue(photo);
  if (!cue) return null;
  if (
    !scene || !scores || cue.possibleContact || scene.actions.includes("checking") ||
    !(
      scores.injury >= 0 &&
      scores.injury < OFF_BALANCE_MAX_INJURY &&
      scores.foul >= 0 &&
      scores.foul <= OFF_BALANCE_MAX_FOUL
    )
  ) return "review";

  if (
    scene.actions.includes("goalie_save") || scene.actions.includes("celebration") ||
    scene.actions.includes("battle") || scene.actions.includes("shooting")
  ) return null;
  return scores.lossOfControl >= OFF_BALANCE_MIN_LOSS_OF_CONTROL ? cue.kind : null;
}
