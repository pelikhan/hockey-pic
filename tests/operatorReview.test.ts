import { describe, expect, it } from "vitest";
import type { PhotoRecord } from "../src/types";
import { CONFIRM_MS, createDecisionGuard, MIN_VIEW_MS } from "../src/components/decisionGuard";
import {
  bucketByCaptureTime,
  FUNNEL_STEPS,
  summarizeFunnel,
  type DroppableStepId,
} from "../src/components/filterFunnel";
import { DEFAULT_GALLERY_VIEW, filterAndSortPhotos } from "../src/components/photoPresentation";
import {
  applyEdits,
  decisionEdit,
  EMPTY_OPERATOR_HISTORY,
  recordEdits,
  redoEdits,
  undoEdits,
  type OperatorHistory,
  type OperatorHistoryStep,
} from "../src/lib/operatorEdits";
import { createInitialProgress } from "../src/pipeline/pipelineController";

const photo = (id: string, overrides: Partial<PhotoRecord> = {}) =>
  ({
    id,
    fileName: `${id}.JPG`,
    relativePath: `DCIM/${id}.JPG`,
    lastModified: 0,
    exif: { captureTimeMs: null },
    stageStatus: "discovered",
    layer1: null,
    layer2: null,
    layer3: null,
    matchedPlayers: [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 3,
    globalRank: 1,
    selectionRank: null,
    selectedForGame: false,
    ...overrides,
  }) as PhotoRecord;

describe("decision guard", () => {
  const press = (over: object = {}) => ({
    photoId: "a",
    current: "auto" as const,
    next: "pick" as const,
    repeat: false,
    now: 1000,
    ...over,
  });
  const ready = () => {
    const guard = createDecisionGuard();
    guard.photoShown("a", 0);
    return guard;
  };

  it("ignores held keys and photos that were not on screen long enough", () => {
    const guard = ready();
    expect(guard.check(press({ repeat: true }))).toMatchObject({ reason: "repeat" });
    expect(guard.check(press({ photoId: "b" }))).toMatchObject({ reason: "not_seen" });
    expect(guard.check(press({ now: MIN_VIEW_MS - 1 }))).toMatchObject({ reason: "not_seen" });
    expect(guard.check(press({ now: MIN_VIEW_MS }))).toEqual({ accepted: true });
  });

  it("counts only the first of two keys hit together", () => {
    const guard = ready();
    expect(guard.check(press()).accepted).toBe(true);
    expect(guard.check(press({ current: "pick", next: "auto", now: 1010 })).accepted).toBe(false);
  });

  it("needs a second press in time to reverse a decision", () => {
    const guard = ready();
    const reverse = (now: number) => guard.check(press({ current: "pick", next: "reject", now }));
    expect(reverse(1000)).toMatchObject({ reason: "confirm" });
    expect(reverse(1001 + CONFIRM_MS)).toMatchObject({ reason: "confirm" });
    expect(reverse(1500 + CONFIRM_MS)).toEqual({ accepted: true });
  });

  it("forgets a pending reversal when another photo is shown", () => {
    const guard = ready();
    const reverse = (now: number) => guard.check(press({ current: "pick", next: "reject", now }));
    reverse(1000);
    guard.photoShown("b", 1100);
    guard.photoShown("a", 1200);
    expect(reverse(1500)).toMatchObject({ reason: "confirm" });
  });

  it("locks when three keys are held together, but not for overlapping typing", () => {
    const guard = ready();
    guard.keyPressed("KeyP");
    guard.keyPressed("ArrowRight");
    guard.keyReleased("KeyP");
    guard.keyPressed("KeyX");
    expect(guard.isLocked()).toBe(false);
    guard.keyPressed("KeyC");
    expect(guard.check(press())).toMatchObject({ reason: "locked" });
    guard.setLocked(false);
    expect(guard.check(press()).accepted).toBe(true);
  });
});

describe("operator history", () => {
  const apply = (photos: PhotoRecord[], step: OperatorHistoryStep | null) =>
    applyEdits(photos, step!.edits, (p) =>
      p.manualJerseyNumber
        ? [
            {
              team: "T",
              jerseyNumber: p.manualJerseyNumber,
              playerName: null,
              confidence: 1,
              isTargetTeam: true,
              isPrimary: true,
            },
          ]
        : [],
    );

  it("undoes and redoes a swap as one action, restoring the stars", () => {
    const start = [photo("a", { operatorDecision: "pick", starRating: 5 }), photo("b")];
    const find = (id: string) => start.find((p) => p.id === id);
    const swap = recordEdits(EMPTY_OPERATOR_HISTORY, find, "Swap", [
      decisionEdit(start[1]!, "pick"),
      decisionEdit(start[0]!, "reject"),
    ]);
    const swapped = apply(start, swap);
    expect(swapped.map((p) => [p.operatorDecision, p.starRating])).toEqual([
      ["reject", 0],
      ["pick", 4],
    ]);
    const undone = undoEdits(swap!.history);
    expect(apply(swapped, undone)).toEqual(start);
    expect(apply(start, redoEdits(undone!.history))).toEqual(swapped);
  });

  it("restores the matched players when a manual player is undone", () => {
    const start = [photo("a")];
    const step = recordEdits(EMPTY_OPERATOR_HISTORY, () => start[0], "Player", [
      { photoId: "a", patch: { manualJerseyNumber: "14" } },
    ]);
    const assigned = apply(start, step);
    expect(assigned[0]!.matchedPlayers[0]?.jerseyNumber).toBe("14");
    expect(apply(assigned, undoEdits(step!.history))[0]!.matchedPlayers).toEqual([]);
  });

  it("records nothing for an edit that changes nothing, and drops redo after a new edit", () => {
    const a = photo("a");
    const rate = (history: OperatorHistory, starRating: number) =>
      recordEdits(history, () => a, "Stars", [{ photoId: "a", patch: { starRating } }]);
    expect(rate(EMPTY_OPERATOR_HISTORY, 3)).toBeNull();
    const undone = undoEdits(rate(EMPTY_OPERATOR_HISTORY, 5)!.history)!;
    expect(undone.history.future).toHaveLength(1);
    expect(rate(undone.history, 1)!.history.future).toEqual([]);
  });
});

describe("filter funnel", () => {
  const sharp = { isBlurry: false } as PhotoRecord["layer1"];
  const pose = {} as PhotoRecord["layer2"];
  const semantic = { actions: [], caption: "" } as unknown as PhotoRecord["layer3"];
  const photos = [
    photo("blurry", {
      stageStatus: "rejected_blur",
      layer1: { isBlurry: true } as PhotoRecord["layer1"],
    }),
    photo("unreadable", { stageStatus: "error" }),
    photo("duplicate", { stageStatus: "burst_duplicate", layer1: sharp }),
    photo("noPose", { stageStatus: "layer1_passed", layer1: sharp }),
    photo("posed", { stageStatus: "layer2_scored", layer1: sharp, layer2: pose }),
    photo("checked", {
      stageStatus: "layer3_scored",
      layer1: sharp,
      layer2: pose,
      layer3: semantic,
    }),
    photo("chosen", { stageStatus: "layer1_passed", layer1: sharp, selectedForGame: true }),
  ];

  it("drops at each step exactly the photos that its gallery filter lists", () => {
    const steps = summarizeFunnel(photos, {
      ...createInitialProgress(photos.length),
      phase: "complete",
    });
    expect(steps.map((s) => s.kept)).toEqual([7, 5, 4, 3, 2, 1]);
    for (const id of FUNNEL_STEPS.slice(1) as DroppableStepId[]) {
      const listed = filterAndSortPhotos(photos, {
        ...DEFAULT_GALLERY_VIEW,
        filter: `dropped:${id}`,
      });
      expect(listed, id).toHaveLength(steps.find((s) => s.id === id)!.dropped!);
    }
  });

  it("uses live progress while the sharpness step runs", () => {
    const steps = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "layer1_metrics",
      layer1Completed: 40,
      layer1Survivors: 30,
    });
    expect(steps[1]).toMatchObject({
      status: "current",
      kept: 30,
      dropped: 10,
      done: 40,
      total: 100,
    });
    expect(steps[2]).toMatchObject({ status: "upcoming", kept: null });
  });

  it("places photos on the game timeline and refuses spans of several days", () => {
    const at = (id: string, ms: number, over: Partial<PhotoRecord> = {}) =>
      photo(id, { lastModified: ms, ...over });
    const buckets = bucketByCaptureTime(
      [at("a", 0), at("b", 950, { layer1: sharp, selectedForGame: true }), at("c", 1000)],
      10,
    );
    expect(buckets?.map((b) => b.captured)).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
    expect(buckets?.[9]).toMatchObject({ sharp: 1, selected: 1 });
    expect(bucketByCaptureTime([at("a", 0), at("b", 48 * 3_600_000)], 10)).toBeNull();
  });
});
