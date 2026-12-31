import { describe, expect, it } from "vitest";
import type { PhotoRecord } from "../src/types";
import type { TrainingSample } from "../src/learning/contracts";
import { applyLabels, captureDecisions, replayDecisions } from "../src/learning/decisions";
import {
  burstEdits,
  decisionEdit,
  EMPTY_OPERATOR_HISTORY,
  ratingEdit,
  recordEdits,
  redoEdits,
  undoEdits,
  type OperatorEdit,
} from "../src/lib/operatorEdits";

const frame = (id: string) => ({
  id, burstId: "run", operatorDecision: "auto", starRating: 5,
} as PhotoRecord);
const resolve = (id: string) => ({
  gameId: "game", photoId: `durable-${id}`, burstId: "game:run",
  context: {
    surface: "gallery" as const, pipelineVersion: "1", automaticallySelected: true,
    suggestedScore: 82, sampling: { strategy: "random", order: 2, probability: 0.25 },
  },
});
const sample = (id: string): TrainingSample => ({
  ...resolve(id), weight: 1, features: {} as TrainingSample["features"],
});
const [a, b, c] = ["a", "b", "c"].map(frame);
const rows = ["a", "b", "c"].map(sample);
const record = (edits: OperatorEdit[]) =>
  recordEdits(EMPTY_OPERATOR_HISTORY, frame, "Arbitrary display text", edits)!;
const capture = (...edits: OperatorEdit[]) => captureDecisions(record(edits), "apply", resolve);

describe("operator learning decisions", () => {
  it("captures explicit intent and context, never derived stars, XMP or manual player edits", () => {
    const pick = capture(decisionEdit(a, "pick", "loupe"));
    expect(pick).toMatchObject([{
      photoId: "durable-a", action: "pick",
      context: { surface: "loupe", sampling: { probability: 0.25 }, suggestedScore: 82 },
    }]);
    expect(pick[0].rating).toBeUndefined();
    const reject = capture(decisionEdit(a, "reject"));
    expect(reject.map((d) => d.action)).toEqual(["reject"]);
    expect(capture({ photoId: a.id, patch: { starRating: 4, manualPlayerName: "Player" } })).toEqual([]);
    expect(applyLabels(rows, pick)[0].exceptional).toBeUndefined();

    // The user explicitly enters the same five stars already present in XMP.
    const rated = capture(ratingEdit(a, 5));
    expect(applyLabels(rows, rated)[0]).toMatchObject({ editorial: 1, exceptional: 1 });
    const rerated = [...rated, ...capture(ratingEdit(a, 2))];
    expect(applyLabels(rows, rerated, { rating: { 2: 0.1 } })[0])
      .toMatchObject({ editorial: 0, exceptional: 0, weight: 0.1 });
    expect(applyLabels(rows, [...rated, ...capture(ratingEdit(a, 0))])).toEqual(rows);
  });

  it("replays a replacement and its chained reversals from a reordered, duplicated log", () => {
    const step = record(burstEdits("replace", [b, a]));
    const swap = captureDecisions(step, "apply", resolve);
    expect(swap).toMatchObject([
      { photoId: "durable-b", action: "replace", preferredOver: ["durable-a"] },
      { photoId: "durable-a", action: "reject_duplicate" },
    ]);
    expect(new Set(swap.map((d) => d.operationId)).size).toBe(1);
    const undo = undoEdits(step.history)!;
    const undone = captureDecisions(undo, "undo", resolve);
    expect(undone.map((d) => d.reversesDecisionId)).toEqual(swap.map((d) => d.id));
    expect(applyLabels(rows, [...undone, ...swap])).toEqual(rows);
    const redo = redoEdits(undo.history)!;
    const redone = captureDecisions(redo, "redo", resolve);
    const log = [...redone, ...swap, ...undone, ...swap];
    const result = applyLabels(rows, log);
    expect(result[1]).toMatchObject({ editorial: 1, pairs: [{ alternativePhotoId: "durable-a", tie: false }] });
    expect(result[0]).toEqual(rows[0]);
    expect(result[2]).toEqual(rows[2]);
    const again = captureDecisions(undoEdits(redo.history)!, "undo", resolve);
    expect(replayDecisions([...log, ...again])).toEqual([]);
  });

  it("compares only shown frames, replaces conflicting preferences and records ties without verdicts", () => {
    const best = capture(...burstEdits("best", [a, b, c]));
    const tied = capture(...burstEdits("tie", [a, b]));
    const result = applyLabels(rows, [...best, ...tied], { tie: 0.2 });
    expect(result[0].editorial).toBeUndefined();
    expect(result[0].pairs).toEqual([
      { alternativePhotoId: "durable-b", tie: true, weight: 0.2 },
      { alternativePhotoId: "durable-c", tie: false, weight: 1 },
    ]);
    expect(result.slice(1)).toEqual(rows.slice(1));
    const onlyTie = applyLabels(rows, tied);
    expect(onlyTie.every((r) => r.editorial === undefined && r.technical === undefined)).toBe(true);
    const separated = applyLabels([rows[0], { ...rows[1], burstId: "different" }], tied);
    expect(separated[0].pairs).toBeUndefined();
  });

  it("distinguishes explicit bulk positives, none usable, blur and confirmation from automatic selection", () => {
    const keep = capture(...burstEdits("keep", [b, c]));
    expect(applyLabels(rows, keep).map((r) => r.editorial)).toEqual([undefined, 1, 1]);
    expect(applyLabels(rows, keep).every((r) => !r.pairs)).toBe(true);
    const none = capture(...burstEdits("none", [a, b]));
    expect(applyLabels(rows, none).map((r) => r.editorial)).toEqual([0, 0, undefined]);
    const blurry = capture(decisionEdit(a, "blurry"));
    const result = applyLabels(rows, [...none, ...blurry], { reject_blurry: 2 });
    expect(result[0].technical).toBe(0);
    expect(result[0].editorial).toBeUndefined();
    expect(result[0].weight).toBe(2);
    const wrongTeam = capture(decisionEdit(b, "wrong_team"));
    const wrongTeamResult = applyLabels(rows, wrongTeam, { reject_wrong_team: 1.5 });
    expect(wrongTeamResult[1].editorial).toBe(0);
    expect(wrongTeamResult[1].technical).toBeUndefined();
    expect(wrongTeamResult[1].weight).toBe(1.5);
    const confirm = capture({
      photoId: c.id, patch: {}, intents: [{ surface: "gallery", action: "confirm" }],
    });
    expect(applyLabels(rows, confirm).map((r) => r.editorial)).toEqual([undefined, undefined, 1]);
  });

  it("retains historical positives and unknown candidates; restoring a verdict drops its labels", () => {
    const historical = { ...sample("d"), historical: true, editorial: 1, weight: 0.25 };
    const input = [...rows, historical];
    const pick = capture(decisionEdit(a, "pick"));
    const favorite = { ...a, operatorDecision: "pick" as const };
    const reset = recordEdits(EMPTY_OPERATOR_HISTORY, () => favorite, "Clear", [decisionEdit(favorite, "auto")]);
    const restore = captureDecisions(reset!, "apply", resolve);
    expect(applyLabels(input, [...pick, ...restore])).toEqual(input);
    expect(applyLabels(input, pick)[0].editorial).toBe(1);
    expect(input[0].editorial).toBeUndefined();
  });
});
