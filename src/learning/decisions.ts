import type { OperatorHistoryEntry, OperatorHistoryStep } from "../lib/operatorEdits";
import type { CullingDecision, TrainingSample } from "./contracts";

type Identity = Pick<CullingDecision, "photoId" | "gameId" | "burstId" | "context">;

// History entries survive undo/redo by reference. Only retain links while the
// corresponding entry is still in history; replay itself needs only the log.
const captured = new WeakMap<OperatorHistoryEntry, CullingDecision[]>();
let lastOperationMs = 0;

export function captureDecisions(
  step: OperatorHistoryStep,
  direction: "apply" | "undo" | "redo",
  resolve: (photoId: string) => Identity | undefined,
): CullingDecision[] {
  lastOperationMs = Math.max(Date.now(), lastOperationMs + 1);
  const timestamp = new Date(lastOperationMs).toISOString();
  const operationId = crypto.randomUUID();
  const event = ({ gameId, photoId, burstId, context }: Identity) => ({
    id: crypto.randomUUID(), operationId, schemaVersion: 1, timestamp,
    gameId, photoId, burstId, context,
  });
  const events: CullingDecision[] = [];
  if (direction === "apply") {
    for (const change of step.entry.changes) {
      if (!change.intents?.length) continue;
      const identity = resolve(change.photoId);
      if (!identity) continue;
      for (const { surface, preferredOver, ...intent } of change.intents) {
        const decision: CullingDecision = {
          ...event(identity),
          ...intent,
          context: { ...identity.context, surface },
        };
        if (preferredOver) {
          const alternatives = new Set<string>();
          for (const localId of preferredOver) {
            const other = resolve(localId);
            if (other && other.gameId === identity.gameId && other.photoId !== identity.photoId &&
                identity.burstId && other.burstId === identity.burstId) {
              alternatives.add(other.photoId);
            }
          }
          if (!alternatives.size && intent.action === "prefer") continue;
          decision.preferredOver = [...alternatives];
        }
        events.push(decision);
      }
    }
  } else {
    // Never infer the inverse from an old photo snapshot: its rating may be synthetic.
    for (const previous of captured.get(step.entry) ?? []) {
      events.push({ ...event(previous), action: direction, reversesDecisionId: previous.id });
    }
  }
  captured.set(step.entry, events);
  return events;
}

/** Return effective source events in their original order, not the order of redo. */
export function replayDecisions(events: readonly CullingDecision[]): CullingDecision[] {
  const roots = new Map<string, CullingDecision>();
  const disabled = new Set<string>();
  const sources: CullingDecision[] = [];
  const ordered = [...events].sort((a, b) =>
    a.timestamp.localeCompare(b.timestamp) || a.id.localeCompare(b.id),
  );
  for (const decision of ordered) {
    if (roots.has(decision.id) || decision.schemaVersion !== 1) continue;
    if (decision.action !== "undo" && decision.action !== "redo") {
      roots.set(decision.id, decision);
      sources.push(decision);
      continue;
    }
    const source = decision.reversesDecisionId && roots.get(decision.reversesDecisionId);
    if (!source || source.gameId !== decision.gameId || source.photoId !== decision.photoId) continue;
    roots.set(decision.id, source);
    if (decision.action === "undo") disabled.add(source.id);
    else disabled.delete(source.id);
  }
  return sources.filter(({ id }) => !disabled.has(id));
}

export const DEFAULT_LABEL_STRENGTHS = {
  pick: 1,
  confirm: 0.75,
  reject: 1,
  reject_blurry: 1,
  reject_wrong_team: 1,
  replace: 1,
  prefer: 1,
  tie: 0.5,
  rating: { 1: 0.5, 2: 0.25, 3: 0.25, 4: 0.75, 5: 1 },
};

type LabelStrengths = Partial<Omit<typeof DEFAULT_LABEL_STRENGTHS, "rating">> & {
  rating?: Partial<typeof DEFAULT_LABEL_STRENGTHS.rating>;
};

const key = (gameId: string, photoId: string) => JSON.stringify([gameId, photoId]);

const GROUP_METADATA_ACTIONS = new Set<CullingDecision["action"]>([
  "group_confirm",
  "group_relabel",
  "group_reject",
  "group_remove_subject",
  "group_set_primary",
  "group_crop_disable",
]);

/** Unknown rows stay in the candidate set. Only explicit decisions can add labels. */
export function applyLabels(
  samples: readonly TrainingSample[],
  events: readonly CullingDecision[],
  strengths: LabelStrengths = {},
): TrainingSample[] {
  const weights = { ...DEFAULT_LABEL_STRENGTHS, ...strengths };
  const ratingWeights: Record<number, number> = { ...DEFAULT_LABEL_STRENGTHS.rating, ...strengths.rating };
  const rows = samples.map((sample) => sample.pairs
    ? { ...sample, pairs: [...sample.pairs] } : { ...sample },
  );
  const byId = new Map(rows.map((row) => [key(row.gameId, row.photoId), row]));
  const verdicts = new Map<string, CullingDecision["action"]>();
  const ratings = new Map<string, number>();
  const cleared = new Map<string, number>();
  const comparisons = new Map<string, {
    winner: string; other: string; tie: boolean; weight: number; order: number;
  }>();

  for (const [order, event] of replayDecisions(events).entries()) {
    const { action, gameId, photoId, rating } = event;
    const id = key(gameId, photoId);
    const row = byId.get(id);
    if (!row) continue;
    if (
      GROUP_METADATA_ACTIONS.has(action) ||
      action === "confirm_panoramic" ||
      action === "reject_panoramic" ||
      action === "disable_panoramic_crop" ||
      action === "adjust_panoramic_crop"
    ) {
      continue;
    } else if (action === "group_exceptional") {
      if (!verdicts.has(id)) {
        verdicts.set(id, "confirm");
      }
      continue;
    } else if (action === "restore") {
      verdicts.delete(id);
      ratings.delete(id);
      cleared.set(id, order);
    } else if (action === "rate") {
      if (rating === 0) ratings.delete(id);
      else if (rating && Number.isInteger(rating) && rating >= 1 && rating <= 5) ratings.set(id, rating);
    } else if (action !== "prefer") {
      verdicts.set(id, action);
      if (action.startsWith("reject")) ratings.delete(id);
    }
    if (action !== "prefer" && action !== "replace") continue;
    for (const alternative of event.preferredOver ?? []) {
      const other = key(gameId, alternative);
      if (id === other || !row.burstId || row.burstId !== byId.get(other)?.burstId ||
          (event.burstId && event.burstId !== row.burstId)) continue;
      const tie = event.tie === true;
      // The last comparison of this unordered pair wins, even if the order flipped.
      comparisons.set(JSON.stringify([id, other].sort()), {
        winner: id, other, tie, weight: tie ? weights.tie : weights[action], order,
      });
    }
  }

  for (const [id, row] of byId) {
    const action = verdicts.get(id);
    const rating = ratings.get(id);
    if (action === "pick" || action === "confirm" || action === "replace") {
      row.editorial = 1;
      row.technical = 1;
      row.weight = weights[action];
    } else if (action === "reject") {
      row.editorial = 0;
      row.weight = weights.reject;
    } else if (action === "reject_wrong_team") {
      row.editorial = 0;
      row.weight = weights.reject_wrong_team;
    } else if (action === "reject_blurry") {
      row.technical = 0;
      row.weight = weights.reject_blurry;
    }
    if (rating && !action?.startsWith("reject")) {
      row.exceptional = rating === 5 ? 1 : 0;
      if (!action) {
        if (rating !== 3) row.editorial = rating >= 4 ? 1 : 0;
        row.weight = ratingWeights[rating];
      }
    }
  }
  for (const { winner, other, tie, weight, order } of comparisons.values()) {
    if ((cleared.get(winner) ?? -1) > order || (cleared.get(other) ?? -1) > order) continue;
    const row = byId.get(winner)!;
    (row.pairs ??= []).push({ alternativePhotoId: byId.get(other)!.photoId, tie, weight });
  }
  return rows;
}
