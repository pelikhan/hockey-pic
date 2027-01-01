import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { DiscoveredAsset, PhotoRecord, RosterPlayer } from "../src/types";
import { CONFIRM_MS, createDecisionGuard, MIN_VIEW_MS } from "../src/components/decisionGuard";
import { galleryHash, linkedPhoto, parseGalleryLink } from "../src/components/galleryLink";
import {
  bucketByCaptureTime,
  FUNNEL_STEPS,
  summarizeFunnel,
  type DroppableStepId,
} from "../src/components/filterFunnel";
import { LoupeModal, computeEnhanceClipPercent } from "../src/components/LoupeModal";
import { WeightControls } from "../src/components/WeightControls";
import {
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
} from "../src/types";
import {
  countByFilter,
  DEFAULT_GALLERY_VIEW,
  filterAndSortPhotos,
  formatPlayer,
  resolvePhotoPlayer,
} from "../src/components/photoPresentation";
import {
  applyEdits,
  autoCropEdit,
  cropAdjustmentEdit,
  cropModeOverrideEdit,
  decisionEdit,
  EMPTY_OPERATOR_HISTORY,
  livePhotoFields,
  operatorVerdict,
  playerAssignmentEdit,
  recordEdits,
  redoEdits,
  resolvePlayerIdInput,
  undoEdits,
  type OperatorHistory,
  type OperatorHistoryStep,
  type OperatorVerdict,
} from "../src/lib/operatorEdits";
import { resolvePhotoPlayers } from "../src/lib/roster";
import {
  clearAnalysis,
  hasOperatorEdits,
  hasResettableData,
  isProcessed,
  matchPhotoFiles,
  withLatestAnalysis,
  withSavedFile,
} from "../src/lib/photoAnalysis";
import { croppedImageStyles } from "../src/components/PhotoImage";
import { buildDiscoveryResult, createInitialProgress } from "../src/pipeline/pipelineController";

const sharp = { exposureScore: 80 } as PhotoRecord["layer1"];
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

describe("shareable gallery links", () => {
  const fingerprint = "e3a469d192b0486eb6daebd3610f79b7";
  const link = {
    team: "18UC",
    game: 1700000000000,
    filter: "dropped:player_sharp",
    sort: "capture_time",
    photo: fingerprint,
  } as const;

  it("round trips the public view, never local fields or a pre-analysis path", () => {
    const view = { ...link, player: "Private::42", query: "Private Name", time: null };
    const hash = galleryHash(view);
    expect(parseGalleryLink(hash)).toEqual(link);
    expect(hash).not.toContain("Private");
    const unprocessed = galleryHash({ ...view, photo: "DCIM/Private.JPG:12345:6789" });
    expect(parseGalleryLink(unprocessed)).toEqual({ ...link, photo: null });
    expect(unprocessed).not.toContain("Private");
  });

  it("defaults omitted controls and ignores unrelated, ambiguous or invalid fragments", () => {
    expect(parseGalleryLink("#team=14UAA")).toEqual({
      team: "14UAA", filter: "selected", sort: "rank", game: null, photo: null,
    });
    for (const filter of ["distinct", "pose", "player_sharp", "jersey_ocr", "action", "off_balance"]) {
      expect(parseGalleryLink(`#team=14UAA&filter=${filter}`)?.filter).toBe(filter);
    }
    for (const hash of [
      "", "#photo-gallery-main", "#team=unknown", "#team=18UC&team=14UAA",
      "#team=18UC&filter=sharp", "#team=18UC&filter=dropped:sharp",
      "#team=18UC&filter=dropped:captured", "#team=18UC&filter=captured", "#team=18UC&sort=constructor",
      "#team=18UC&game=-1", "#team=18UC&game=1e9", "#team=18UC&photo=DCIM%2FABC",
      "#team=18UC&run=true", "#team=18UC&photo=%ZZ",
    ]) {
      expect(parseGalleryLink(hash), hash).toBeNull();
    }
  });

  it("requires one exact fingerprint and an unambiguous Loupe ID, never a rank or filename", () => {
    const target = photo("frame", { fingerprint });
    const otherCard = photo("frame", { fingerprint: "a".repeat(32) });
    expect(linkedPhoto([photo("first"), target], fingerprint)).toBe(target);
    expect(linkedPhoto([otherCard], fingerprint)).toBeNull();
    expect(linkedPhoto([otherCard, target], fingerprint)).toBeNull();
    expect(linkedPhoto([target, photo("copy", { fingerprint })], fingerprint)).toBeNull();
  });
});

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

  it("treats a blurry flag like an exclusion when it reverses a favorite", () => {
    const guard = ready();
    const check = (current: "pick" | "reject" | "blurry", next: "pick" | "reject" | "blurry") =>
      guard.check(press({ current, next }));
    expect(check("pick", "blurry")).toMatchObject({ reason: "confirm" });
    expect(check("blurry", "pick")).toMatchObject({ reason: "confirm" });
    expect(check("reject", "blurry")).toEqual({ accepted: true });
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

  it("records a blurry flag as an exclusion, and removes it with any other decision", () => {
    const start = [photo("a")];
    const decide = (from: PhotoRecord[], verdict: OperatorVerdict) =>
      apply(from, recordEdits(EMPTY_OPERATOR_HISTORY, () => from[0], "", [decisionEdit(from[0]!, verdict)]));
    const flagged = decide(start, "blurry");
    expect(flagged[0]).toMatchObject({ operatorDecision: "reject", starRating: 0 });
    expect(operatorVerdict(flagged[0]!)).toBe("blurry");
    for (const verdict of ["pick", "reject", "auto"] as const) {
      expect(decide(flagged, verdict)[0]).toMatchObject({
        operatorDecision: verdict,
        operatorBlurry: false,
      });
    }

    const wrongTeam = decide(start, "wrong_team");
    expect(wrongTeam[0]).toMatchObject({
      operatorDecision: "reject",
      operatorBlurry: false,
      operatorWrongTeam: true,
      starRating: 0,
    });
    expect(operatorVerdict(wrongTeam[0]!)).toBe("wrong_team");
    expect(decide(wrongTeam, "blurry")[0]).toMatchObject({
      operatorDecision: "reject",
      operatorBlurry: true,
      operatorWrongTeam: false,
    });
    expect(
      filterAndSortPhotos(wrongTeam, {
        ...DEFAULT_GALLERY_VIEW,
        filter: "all",
        query: "wrong team",
      }).map((p) => p.id),
    ).toEqual(["a"]);
  });

  it("requires confirmation to reverse between favorite and wrong team", () => {
    const guard = createDecisionGuard();
    guard.photoShown("a", 0);
    const toWrongTeam = guard.check({
      photoId: "a",
      current: "pick",
      next: "wrong_team",
      repeat: false,
      now: MIN_VIEW_MS,
    });
    expect(toWrongTeam).toMatchObject({
      accepted: false,
      reason: "confirm",
      message: "This photo is a favorite. Press T again to flag it as wrong team.",
    });
    expect(
      guard.check({
        photoId: "a",
        current: "pick",
        next: "wrong_team",
        repeat: false,
        now: MIN_VIEW_MS + 100,
      }),
    ).toEqual({ accepted: true });

    const toFavorite = guard.check({
      photoId: "a",
      current: "wrong_team",
      next: "pick",
      repeat: false,
      now: MIN_VIEW_MS * 2 + 100,
    });
    expect(toFavorite).toMatchObject({
      accepted: false,
      reason: "confirm",
      message: "You flagged this photo as wrong team. Press F again to make it a favorite.",
    });
  });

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
  const pose = { playerSharpnessChecked: true, playerSharpnessScore: 80, playerFocusQuality: "sharp" } as PhotoRecord["layer2"];
  it("finds only remeasured top-grade photos when searching for ultra sharp", () => {
    const top = { ...pose!, playerFocusQuality: "tack_sharp" as const };
    const results = filterAndSortPhotos([
      photo("cached", { layer2: top }),
      photo("ordinary", { layer2: pose }),
      photo("remeasured", { layer2: { ...top, torsoSharpnessScore: 86 } }),
    ], { ...DEFAULT_GALLERY_VIEW, filter: "all", query: "ultra sharp" });
    expect(results.map((p) => p.id)).toEqual(["remeasured"]);
  });

  const blurryPlayerPose = {
    playerSharpnessChecked: true,
    playerSharpnessScore: 28,
    subjectSharpnessScore: 26,
    playerFocusQuality: "back_focused",
  } as PhotoRecord["layer2"];
  const semantic = { actions: [], caption: "", siglipActionScore: 80 } as unknown as PhotoRecord["layer3"];
  const photos = [
    photo("missingPreview", { stageStatus: "error", layer1: sharp }),
    photo("unreadable", { stageStatus: "error" }),
    photo("duplicate", {
      stageStatus: "burst_duplicate",
      layer1: sharp,
      layer2: pose,
      layer3: semantic,
    }),
    photo("noPose", { stageStatus: "layer1_passed", layer1: sharp }),
    photo("playerBlurry", {
      stageStatus: "rejected_blur",
      layer1: sharp,
      layer2: blurryPlayerPose,
    }),
    photo("posed", { stageStatus: "layer2_scored", layer1: sharp, layer2: pose }),
    photo("checked", {
      stageStatus: "layer3_scored",
      layer1: sharp,
      layer2: pose,
      layer3: semantic,
    }),
    photo("chosen", { stageStatus: "layer1_passed", layer1: sharp, selectedForGame: true }),
  ];

  it("shows every survivor counted by a stage, including photos that advanced further", () => {
    const shots = [...photos, photo("pending")];
    const steps = summarizeFunnel(shots, {
      ...createInitialProgress(shots.length),
      phase: "complete",
    });
    const expected = [
      ["missingPreview", "unreadable", "duplicate", "noPose", "playerBlurry", "posed", "checked", "chosen", "pending"],
      ["duplicate", "playerBlurry", "posed", "checked", "chosen"],
      ["duplicate", "posed", "checked", "chosen"],
      ["duplicate", "checked", "chosen"],
      ["checked", "chosen"],
      ["chosen"],
      ["chosen"],
    ];
    for (const [i, { id, kept }] of steps.entries()) {
      const listed = filterAndSortPhotos(shots, {
        ...DEFAULT_GALLERY_VIEW,
        filter: id === "captured" ? "all" : id,
      });
      expect(listed.map((p) => p.id), id).toEqual(expected[i]);
      expect(listed, id).toHaveLength(kept!);
    }
  });

  it("drops at each step exactly the photos that its gallery filter lists", () => {
    const steps = summarizeFunnel(photos, {
      ...createInitialProgress(photos.length),
      phase: "complete",
    });
    expect(steps.map((s) => s.id)).toEqual([
      "captured",
      "pose",
      "player_sharp",
      "action",
      "distinct",
      "jersey_ocr",
      "selected",
    ]);
    expect(steps.map((s) => s.kept)).toEqual([8, 5, 4, 3, 2, 1, 1]);
    for (const id of FUNNEL_STEPS.slice(1) as DroppableStepId[]) {
      const listed = filterAndSortPhotos(photos, {
        ...DEFAULT_GALLERY_VIEW,
        filter: `dropped:${id}`,
      });
      expect(listed, id).toHaveLength(steps.find((s) => s.id === id)!.dropped!);
    }
    const playerBlurryList = filterAndSortPhotos(photos, {
      ...DEFAULT_GALLERY_VIEW,
      filter: "dropped:player_sharp",
    });
    expect(playerBlurryList.map((p) => p.id)).toEqual(["playerBlurry"]);
  });

  it("keeps Action complete during jersey reads, including paused verification without fast OCR", () => {
    const progress = {
      ...createInitialProgress(8),
      layer1Completed: 8,
      layer3Total: 4,
      layer3Completed: 2,
      layer3Survivors: 6,
    };
    const steps = summarizeFunnel([], { ...progress, phase: "paused", verifyingJerseys: true });
    expect(steps[3]).toMatchObject({ id: "action", status: "done", kept: 6 });
    expect(steps[5]).toMatchObject({ id: "jersey_ocr", status: "current", done: 2, total: 4 });
  });

  it("counts just the captured subset while the remaining stages run or pause", () => {
    const progress = {
      ...createInitialProgress(9999),
      capturePaused: true,
      layer1Completed: 930,
      layer2Total: 125,
      layer2Completed: 123,
      playerSharpTotal: 125,
      playerSharpCompleted: 110,
      playerSharpSurvivors: 85,
      distinctTotal: 85,
      distinctCompleted: 64,
      distinctSurvivors: 40,
      distinctDuplicates: 24,
    };
    for (const phase of ["layer2_pose", "paused"] as const) {
      const steps = summarizeFunnel([], { ...progress, phase });
      expect(steps[0]).toMatchObject({ kept: 930, status: "done", done: null });
      expect(steps[1]).toMatchObject({ status: "current", done: 123, total: 125 });
      expect(steps[4]).toMatchObject({
        id: "distinct",
        status: "current",
        done: 64,
        total: 85,
        kept: 40,
        dropped: 24,
      });
    }
  });

  it("reports overlapping capture, pose, player focus and Distinct progress", () => {
    const steps = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "scanning",
      layer1Completed: 40,
    });
    expect(steps[0]).toMatchObject({
      status: "current",
      kept: 100,
      dropped: null,
      done: 40,
      total: 100,
    });
    expect(steps[1]).toMatchObject({ id: "pose", status: "upcoming", kept: null });

    const parallelScanning = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "scanning",
      layer1Completed: 40,
      layer2Total: 20,
      layer2PlannedTotal: 50,
      layer2Completed: 12,
      playerSharpTotal: 20,
      playerSharpPlannedTotal: 50,
      playerSharpCompleted: 8,
      playerSharpSurvivors: 6,
    });
    expect(parallelScanning[0]).toMatchObject({ id: "captured", status: "current", done: 40, total: 100 });
    expect(parallelScanning[1]).toMatchObject({ id: "pose", status: "current", done: 12, total: 50 });
    expect(parallelScanning[2]).toMatchObject({
      id: "player_sharp",
      status: "current",
      done: 8,
      total: 50,
      kept: 6,
      dropped: 2,
    });
    expect(parallelScanning[3]).toMatchObject({ id: "action", status: "upcoming", kept: null });
    expect(parallelScanning[4]).toMatchObject({ id: "distinct", status: "upcoming", kept: null });

    const paused = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "paused",
      layer2Total: 50,
      layer2Completed: 20,
      playerSharpTotal: 50,
      playerSharpCompleted: 18,
    });
    expect(paused[1]).toMatchObject({ id: "pose", status: "current", done: 20 });

    // Streamed Jersey OCR and Action progress during scanning promote their respective cards
    // to current, and pausing mid-scan keeps Captured current rather than marking earlier stages done.
    const streamedJerseyOcr = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "scanning",
      layer1Completed: 45,
      layer2Total: 50,
      layer2Completed: 30,
      playerSharpTotal: 50,
      playerSharpCompleted: 26,
      playerSharpSurvivors: 20,
      distinctTotal: 20,
      distinctCompleted: 18,
      distinctSurvivors: 12,
      distinctDuplicates: 6,
      jerseyOcrTotal: 12,
      jerseyOcrPlannedTotal: 12,
      jerseyOcrCompleted: 6,
      jerseyOcrResolved: 4,
    });
    expect(streamedJerseyOcr[5]).toMatchObject({
      id: "jersey_ocr",
      status: "current",
      done: 6,
      total: 12,
      kept: 6,
      dropped: null,
      resolved: 4,
    });
    expect(streamedJerseyOcr[3]).toMatchObject({ id: "action", status: "upcoming", kept: null });
    expect(streamedJerseyOcr[4]).toMatchObject({
      id: "distinct",
      status: "current",
      done: 18,
      total: 20,
      kept: 12,
      dropped: 6,
    });

    // A photo resolved by Jersey OCR before SigLIP Action has scored it stays at jersey_ocr depth,
    // and queued-but-not-yet-checked Jersey OCR does not echo Distinct survivors as kept.
    const ocrOnlyPhoto = photo("ocrOnly", {
      stageStatus: "layer3_scored",
      layer1: sharp,
      layer2: pose,
      layer3: {
        siglipActionScore: null,
        siglipPortraitScore: null,
        siglipFramingScore: null,
        vlmAnalyzed: true,
        detectedPlayers: [],
        actions: [],
        caption: "",
        vlmCoolnessScore: null,
        vlmFaceEyesVisible: null,
        needsJerseyReview: false,
        modelUsed: "onnx-community/Florence-2-base-ft",
      },
    });
    const ocrQueuedOnly = summarizeFunnel([ocrOnlyPhoto], {
      ...createInitialProgress(100),
      phase: "scanning",
      layer1Completed: 45,
      distinctTotal: 20,
      distinctCompleted: 18,
      distinctSurvivors: 12,
      distinctDuplicates: 6,
      jerseyOcrTotal: 4,
      jerseyOcrPlannedTotal: 450,
      jerseyOcrCompleted: 0,
      jerseyOcrResolved: 0,
    });
    expect(ocrQueuedOnly[5]).toMatchObject({
      id: "jersey_ocr",
      status: "current",
      done: 0,
      total: 450,
      kept: null,
      resolved: null,
    });
    expect(ocrQueuedOnly[3]).toMatchObject({ id: "action", status: "upcoming", kept: null });

    const streamedAction = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "scanning",
      layer1Completed: 45,
      layer2Total: 50,
      layer2Completed: 30,
      playerSharpTotal: 50,
      playerSharpCompleted: 26,
      playerSharpSurvivors: 20,
      distinctTotal: 20,
      distinctCompleted: 18,
      distinctSurvivors: 12,
      distinctDuplicates: 6,
      layer3Total: 12,
      layer3PlannedTotal: 12,
      layer3Completed: 6,
      layer3Survivors: 6,
      layer3Dropped: 0,
    });
    expect(streamedAction[0]).toMatchObject({ id: "captured", status: "current", done: 45, total: 100 });
    expect(streamedAction[3]).toMatchObject({
      id: "action",
      status: "current",
      done: 6,
      total: 12,
      kept: 6,
      dropped: 0,
    });
    expect(streamedAction[4]).toMatchObject({
      id: "distinct",
      status: "current",
      done: 18,
      total: 20,
      kept: 12,
      dropped: 6,
    });

    const pausedWithStreamedAction = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "paused",
      layer1Completed: 45,
      layer2Total: 50,
      layer2Completed: 30,
      playerSharpTotal: 50,
      playerSharpCompleted: 26,
      playerSharpSurvivors: 20,
      distinctTotal: 20,
      distinctCompleted: 18,
      layer3Total: 12,
      layer3Completed: 6,
      layer3Survivors: 6,
    });
    expect(pausedWithStreamedAction[0]).toMatchObject({ id: "captured", status: "current" });
    expect(pausedWithStreamedAction[3]).toMatchObject({ id: "action", status: "current", done: 6, total: 12, kept: 6 });
    expect(pausedWithStreamedAction[4]).toMatchObject({ id: "distinct", status: "current", done: 18, total: 20 });

    // Interrupted/errored/paused mid-scan before Pose finishes any photo must keep Captured current
    // and Pose upcoming even though layer2Total is precomputed at scan start.
    for (const phase of ["idle", "error", "paused"] as const) {
      const midScan = summarizeFunnel([], {
        ...createInitialProgress(100),
        phase,
        layer1Completed: 0,
        layer2Total: 50,
        layer2Completed: 0,
      });
      expect(midScan[0], phase).toMatchObject({ id: "captured", status: "current" });
      expect(midScan[1], phase).toMatchObject({ id: "pose", status: "upcoming" });
    }

    const playerSharpSteps = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "layer2_player_sharp",
      layer1Completed: 100,
      layer2Total: 50,
      layer2Completed: 50,
      playerSharpTotal: 50,
      playerSharpCompleted: 30,
      playerSharpSurvivors: 22,
      distinctTotal: 22,
      distinctCompleted: 17,
      distinctSurvivors: 12,
      distinctDuplicates: 5,
    });
    expect(playerSharpSteps[1]).toMatchObject({ id: "pose", status: "done", kept: 50, dropped: 50 });
    expect(playerSharpSteps[2]).toMatchObject({
      id: "player_sharp",
      status: "current",
      kept: 22,
      dropped: 8,
      done: 30,
      total: 50,
    });
    expect(playerSharpSteps[4]).toMatchObject({
      id: "distinct",
      status: "current",
      kept: 12,
      dropped: 5,
      done: 17,
      total: 22,
    });
    const grouping = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "grouping_bursts",
      layer1Completed: 100,
      playerSharpTotal: 50,
      playerSharpCompleted: 50,
      playerSharpSurvivors: 42,
    });
    expect(grouping[2]).toMatchObject({ status: "done", kept: 42, dropped: 8 });
    expect(grouping[4]).toMatchObject({ id: "distinct", status: "current" });

    // When Capture finishes while Pose, Player Sharp, Action, Distinct, and Jersey OCR still have
    // pending items in their separate queues, none of those draining steps are marked "done".
    const drainingQueues = summarizeFunnel([], {
      ...createInitialProgress(100),
      phase: "layer3_siglip",
      layer1Completed: 100,
      layer2Total: 60,
      layer2Completed: 45,
      poseSurvivors: 40,
      playerSharpTotal: 40,
      playerSharpCompleted: 30,
      playerSharpSurvivors: 25,
      distinctTotal: 25,
      distinctCompleted: 15,
      distinctSurvivors: 12,
      distinctDuplicates: 3,
      jerseyOcrTotal: 12,
      jerseyOcrCompleted: 8,
      layer3Total: 12,
      layer3Completed: 4,
      layer3Survivors: 4,
    });
    expect(drainingQueues[0]).toMatchObject({ id: "captured", status: "done" });
    expect(drainingQueues[1]).toMatchObject({ id: "pose", status: "current", done: 45, total: 60 });
    expect(drainingQueues[2]).toMatchObject({ id: "player_sharp", status: "current", done: 30, total: 40 });
    expect(drainingQueues[3]).toMatchObject({ id: "action", status: "current", done: 4, total: 12 });
    expect(drainingQueues[4]).toMatchObject({ id: "distinct", status: "current", done: 15, total: 25 });
    expect(drainingQueues[5]).toMatchObject({ id: "jersey_ocr", status: "current", done: 8, total: 12 });
  });

  it("places photos on the game timeline", () => {
    const at = (id: string, ms: number, over: Partial<PhotoRecord> = {}) =>
      photo(id, { lastModified: ms, ...over });
    const buckets = bucketByCaptureTime(
      [at("a", 0), at("b", 950, { layer1: sharp, layer2: pose, selectedForGame: true }), at("c", 1000, { layer1: sharp })],
      10,
    );
    expect(buckets?.map((b) => b.captured)).toEqual([1, 0, 0, 0, 0, 0, 0, 0, 0, 2]);
    expect(buckets?.[9]).toMatchObject({ sharp: 1, selected: 1 });
    expect(bucketByCaptureTime([at("a", 0), at("b", 0)], 10)).toBeNull();
  });

  it("shares the timeline between games and leaves out the breaks between them", () => {
    const hour = 3_600_000;
    const at = (id: string, ms: number) => photo(id, { lastModified: 1_700_000_000_000 + ms });
    const shots = [
      ...Array.from({ length: 31 }, (_, i) => at(`g1-${i}`, i * 60_000)),
      at("lone", 5 * hour),
      ...Array.from({ length: 11 }, (_, i) => at(`g2-${i}`, 48 * hour + i * 60_000)),
    ];
    const buckets = bucketByCaptureTime(shots, 10)!;
    expect(buckets.map((b) => b.game)).toEqual([0, 0, 0, 0, 0, 0, 1, 2, 2, 2]);
    expect(buckets.map((b) => b.captured)).toEqual([5, 5, 5, 5, 5, 6, 1, 4, 3, 4]);
    for (const { startMs, endMs, captured } of buckets) {
      const shown = filterAndSortPhotos(shots, { ...DEFAULT_GALLERY_VIEW, filter: "all", time: { startMs, endMs } });
      expect(shown).toHaveLength(captured);
    }
  });

  it("counts each multi-frame burst once per occupied slot and ignores single photos", () => {
    const at = (id: string, offset: number, burstId = "", burstSize = 1) =>
      photo(id, { lastModified: 1_700_000_000_000 + offset, burstId, burstSize });
    const buckets = bucketByCaptureTime([
      at("a", 0, "first", 3),
      at("b", 100, "first", 3),
      at("c", 550, "first", 3),
      at("d", 600, "second", 2),
      at("e", 800, "second", 2),
      at("f", 900, "single"),
      at("g", 1000),
    ], 2);
    expect(buckets?.map(({ captured, bursts }) => [captured, bursts])).toEqual([[2, 1], [5, 2]]);
  });

  it("shows exactly the photos that a timeline slot counts", () => {
    const shots = Array.from({ length: 500 }, (_, i) =>
      photo(`p${i}`, { lastModified: 1_700_000_000_000 + ((i * 7919) % 5_400_001) }),
    );
    const buckets = bucketByCaptureTime(shots, 60)!;
    for (const { startMs, endMs, captured } of buckets) {
      const time = { startMs, endMs };
      const shown = filterAndSortPhotos(shots, { ...DEFAULT_GALLERY_VIEW, filter: "all", time });
      expect(shown).toHaveLength(captured);
      expect(countByFilter(shots, "all", time).all).toBe(captured);
    }
    expect(buckets.reduce((sum, b) => sum + b.captured, 0)).toBe(500);
  });
});

describe("stored filter results", () => {
  const layer3 = { vlmAnalyzed: true, detectedPlayers: [] } as unknown as PhotoRecord["layer3"];
  const player = { jerseyNumber: "4", isTargetTeam: true } as PhotoRecord["matchedPlayers"][number];

  it("clears all filter results and operator data including player assignments", () => {
    const processed = photo("a", {
      stageStatus: "layer3_scored",
      layer1: sharp,
      layer3,
      matchedPlayers: [player],
      selectedForGame: true,
      operatorDecision: "reject",
      operatorBlurry: true,
      operatorWrongTeam: false,
      starRating: 4,
      manualJerseyNumber: "7",
      manualPlayerName: "Marin W",
      disableAutoCrop: true,
      cropAdjustment: 30,
      cropModeOverride: "adaptive",
      disableGroupAutoCrop: true,
      panoramicOverride: { status: "confirmed" },
      scoreboardAnchor: { eventId: "sb-1", confidence: 90 } as unknown as PhotoRecord["scoreboardAnchor"],
      scoreboardBacktrack: { eventId: "sb-1", anchorPhotoId: "sb-1" } as unknown as PhotoRecord["scoreboardBacktrack"],
      scoreboardOverride: "confirmed",
      manualGroupCategory: "group_celebration",
      manualExcludedSubjectIds: ["p2"],
      manualPrimarySubjectId: "p1",
      exceptionalGroup: true,
    });
    const cleared = clearAnalysis(processed);
    expect(isProcessed(processed)).toBe(true);
    expect(hasResettableData(processed)).toBe(true);
    expect(isProcessed(cleared)).toBe(false);
    expect(hasOperatorEdits(cleared)).toBe(false);
    expect(hasResettableData(cleared)).toBe(false);
    expect(cleared).toMatchObject({
      stageStatus: "discovered",
      layer1: null,
      layer2: null,
      layer3: null,
      autoCrop: null,
      panoramicAction: null,
      panoramicOverride: undefined,
      scoreboardAnchor: null,
      scoreboardBacktrack: null,
      scoreboardOverride: undefined,
      matchedPlayers: [],
      manualJerseyNumber: null,
      manualPlayerName: null,
      operatorDecision: "auto",
      operatorBlurry: undefined,
      operatorWrongTeam: undefined,
      starRating: 0,
      disableAutoCrop: undefined,
      cropAdjustment: undefined,
      cropModeOverride: undefined,
      disableGroupAutoCrop: undefined,
      manualGroupCategory: undefined,
      manualExcludedSubjectIds: undefined,
      manualPrimarySubjectId: undefined,
      exceptionalGroup: undefined,
      selectedForGame: false,
    });
    expect(operatorVerdict(cleared)).toBe("auto");

    // Even an unprocessed photo with only a manual player assignment is resettable and cleared.
    const assignedOnly = photo("b", {
      stageStatus: "discovered",
      manualJerseyNumber: "4",
      manualPlayerName: "Lauren M",
    });
    expect(isProcessed(assignedOnly)).toBe(false);
    expect(hasOperatorEdits(assignedOnly)).toBe(true);
    expect(hasResettableData(assignedOnly)).toBe(true);
    const clearedAssigned = clearAnalysis(assignedOnly);
    expect(clearedAssigned.manualJerseyNumber).toBeNull();
    expect(clearedAssigned.manualPlayerName).toBeNull();
    expect(hasResettableData(clearedAssigned)).toBe(false);
  });

  it("does not take a file with the same name from another card", () => {
    const photos = [photo("a", { fileSize: 10 }), photo("b", { fileSize: 10 }), photo("c")];
    const asset = (id: string, fileSize: number) =>
      [id, { id, fileSize, lastModified: 0 } as DiscoveredAsset] as const;
    const files = matchPhotoFiles(photos, new Map([asset("a", 10), asset("b", 11)]));
    expect([...files.keys()]).toEqual(["a"]);
  });

  it("recognizes a saved photo and keeps it in its game", () => {
    const gameTime = Date.UTC(2025, 0, 4, 18);
    const nextWeek = gameTime + 7 * 24 * 3_600_000;
    const analyzed = ["a", "b"].map((id) =>
      photo(id, { fileSize: 8_000_000, lastModified: gameTime, stageStatus: "layer1_passed" }),
    );
    const saved = withSavedFile(analyzed[0]!, { photoId: "a", fileSize: 8_004_096, lastModified: nextWeek });
    const asset = (id: string, fileSize: number, lastModified: number) =>
      ({ id, fileName: `${id}.JPG`, relativePath: `DCIM/${id}.JPG`, fileSize, lastModified }) as DiscoveredAsset;
    const reopened = buildDiscoveryResult(
      [asset("a", 8_004_096, nextWeek + 1000), asset("b", 8_000_000, gameTime)],
      "s",
      new Map([saved, analyzed[1]!].map((p) => [p.id, p])),
    );
    expect(reopened.games).toHaveLength(1);
    expect(reopened.initialPhotos.map(isProcessed)).toEqual([true, true]);
  });

  it("shows new results until the ranked list has its own", () => {
    const latest = photo("a", { layer1: sharp, layer3, matchedPlayers: [player] });
    expect(withLatestAnalysis(photo("a", { globalRank: 3 }), latest)).toMatchObject({
      globalRank: 3,
      layer3,
      matchedPlayers: [player],
    });
    const ranked = photo("a", { layer1: sharp, layer3, matchedPlayers: [] });
    expect(withLatestAnalysis(ranked, latest).matchedPlayers).toEqual([]);
  });

  it("supports disabling auto-crop per photo with undo/redo and preserves it across resets and pipeline merges", () => {
    const crop = {
      applied: true,
      reason: "cropped",
      profile: "full_body",
      rect: { x1: 0.25, y1: 0.2, x2: 0.75, y2: 0.7 },
      leadDirection: 1,
      zoomFactor: 2,
      aspectRatio: 1.5,
      mode: "original" as const,
    };
    let photos = [photo("a", { layer1: sharp, autoCrop: crop })];
    let history = EMPTY_OPERATOR_HISTORY;
    const findById = (id: string) => photos.find((p) => p.id === id);
    const keepPlayers = (p: PhotoRecord) => p.matchedPlayers;

    const disableStep = recordEdits(history, findById, "Disabled auto-crop on a.JPG", [
      autoCropEdit(photos[0]!, true),
    ]);
    expect(disableStep).not.toBeNull();
    history = disableStep!.history;
    photos = applyEdits(photos, disableStep!.edits, keepPlayers);
    expect(photos[0]!.disableAutoCrop).toBe(true);

    // Preserved across pipeline worker merges, and cleared on reset.
    const merged = { ...photo("a", { autoCrop: crop }), ...livePhotoFields(photo("a"), photos[0]!) };
    expect(merged.disableAutoCrop).toBe(true);
    const cleared = clearAnalysis(photos[0]!);
    expect(cleared.autoCrop).toBeNull();
    expect(cleared.disableAutoCrop).toBeUndefined();

    // Undo / redo cleanly restores disableAutoCrop.
    const undone = undoEdits(history)!;
    history = undone.history;
    photos = applyEdits(photos, undone.edits, keepPlayers);
    expect(Boolean(photos[0]!.disableAutoCrop)).toBe(false);

    const redone = redoEdits(history)!;
    photos = applyEdits(photos, redone.edits, keepPlayers);
    expect(photos[0]!.disableAutoCrop).toBe(true);

    // Preview CSS crop styles map normalized [0.25..0.75, 0.2..0.7] to exact percentages.
    const styles = croppedImageStyles(crop);
    expect(styles.imageStyle).toEqual({
      width: "200.0000%",
      height: "200.0000%",
      left: "-50.0000%",
      top: "-40.0000%",
    });
  });

  it("supports undoable per-photo crop tightness and ratio overrides, and renders crop controls", () => {
    let photos = [
      photo("a", {
        finalScore: 78,
        faceEyeSubScore: 80,
        movementSubScore: 70,
        framingSubScore: 75,
        editorialSubScore: 72,
        layer1: { ...sharp, opticalMotionScore: 60 } as PhotoRecord["layer1"],
        disableAutoCrop: true,
        layer2: {
          playerCount: 1,
          primarySubjectBox: { x1: 0.35, y1: 0.3, x2: 0.65, y2: 0.78 },
          jerseyCropBox: null,
          eyeFocusBox: { x1: 0.45, y1: 0.34, x2: 0.55, y2: 0.42 },
          primaryKeypoints: [],
          otherPlayerBoxes: [],
          faceEyeScore: 80,
          eyesVisible: true,
          faceOrientation: "frontal",
          poseMovementScore: 70,
          framingType: "whole_body",
          framingScore: 75,
          poseArchetype: "skating_stride",
          playerSharpnessScore: 82,
        },
        autoCrop: {
          applied: true,
          reason: "applied",
          profile: "full_body",
          rect: { x1: 0.2, y1: 0.2, x2: 0.8, y2: 0.8 },
          leadDirection: 0,
          zoomFactor: 1.67,
          aspectRatio: 1.5,
          mode: "original",
          aggressiveness: "balanced",
        },
      }),
    ];
    let history = EMPTY_OPERATOR_HISTORY;
    const findById = (id: string) => photos.find((p) => p.id === id);
    const keepPlayers = (p: PhotoRecord) => p.matchedPlayers;

    // Adjusting tightness re-enables auto-crop on a previously disabled photo.
    const step1 = recordEdits(history, findById, "Cropped tighter (+40%) on a.JPG", [
      cropAdjustmentEdit(photos[0]!, 40),
    ])!;
    history = step1.history;
    photos = applyEdits(photos, step1.edits, keepPlayers);
    expect(photos[0]!.cropAdjustment).toBe(40);
    expect(photos[0]!.disableAutoCrop).toBeUndefined();

    // Ratio override persists across livePhotoFields and clears on reset.
    const step2 = recordEdits(history, findById, "Allowed 4:5 portrait crop on a.JPG", [
      cropModeOverrideEdit(photos[0]!, "adaptive"),
    ])!;
    history = step2.history;
    photos = applyEdits(photos, step2.edits, keepPlayers);
    expect(photos[0]!.cropModeOverride).toBe("adaptive");
    expect(livePhotoFields(photo("a"), photos[0]!)).toMatchObject({
      cropAdjustment: 40,
      cropModeOverride: "adaptive",
    });
    expect(clearAnalysis(photos[0]!)).toMatchObject({
      cropAdjustment: undefined,
      cropModeOverride: undefined,
    });

    // Undo restores previous state step-by-step.
    const undo2 = undoEdits(history)!;
    history = undo2.history;
    photos = applyEdits(photos, undo2.edits, keepPlayers);
    expect(photos[0]!.cropModeOverride).toBeUndefined();

    const undo1 = undoEdits(history)!;
    photos = applyEdits(photos, undo1.edits, keepPlayers);
    expect(photos[0]!.cropAdjustment).toBeUndefined();
    expect(photos[0]!.disableAutoCrop).toBe(true);

    // LoupeModal renders per-photo crop controls and general aggressiveness selector.
    const loupeHtml = renderToStaticMarkup(
      createElement(LoupeModal, {
        photos,
        allPhotos: photos,
        photoId: "a",
        roster: [],
        coverage: [],
        history: { undoLabel: null, redoLabel: null, onUndo: () => {}, onRedo: () => {} },
        enhanceCropMode: "original",
        cropAggressiveness: "aggressive",
        onCropAggressiveness: () => {},
        loadImage: async () => null,
        loadOriginal: async () => null,
        onNavigate: () => {},
        onReview: () => {},
        isSaving: false,
        onSave: () => {},
        onClose: () => {},
        onEdit: () => {},
      }),
    );
    expect(loupeHtml).toContain("Crop less");
    expect(loupeHtml).toContain("Crop more");
    expect(loupeHtml).toContain("Crop tightness");
    expect(loupeHtml).toContain("Framing ratio (this photo)");
    expect(loupeHtml).toContain("General aggressiveness");

    // WeightControls renders global crop aggressiveness slider.
    const controlsHtml = renderToStaticMarkup(
      createElement(WeightControls, {
        weights: DEFAULT_SCORING_WEIGHTS,
        portfolio: DEFAULT_PORTFOLIO_CONFIG,
        enhanceCropMode: "original",
        cropAggressiveness: "very_aggressive",
        onWeightsChange: () => {},
        onPortfolioChange: () => {},
        onCropAggressivenessChange: () => {},
      }),
    );
    expect(controlsHtml).toContain("Crop aggressiveness");
    expect(controlsHtml).toContain("Very aggressive");
  });
});

describe("preview pane main player ID assignment", () => {
  const roster: RosterPlayer[] = [
    { team: "Sno-King 14UAA", jerseyNumber: "00", playerName: "Alex Mercer", position: "G" },
    { team: "Sno-King 14UAA", jerseyNumber: "7", playerName: "Ava Kowalski", position: "F" },
    { team: "Sno-King 14UAA", jerseyNumber: "14", playerName: "Claire Tremblay", position: "F" },
    { team: "Sno-King 14UAA", jerseyNumber: "21", playerName: "Clara Vance", position: "D" },
  ];

  it("resolves roster labels, normalized jersey numbers, custom player IDs, names, and clears", () => {
    expect(resolvePlayerIdInput("  ", roster)).toEqual({ kind: "clear" });
    expect(resolvePlayerIdInput("#14 Claire Tremblay", roster)).toEqual({
      kind: "assign",
      jerseyNumber: "14",
      playerName: "Claire Tremblay",
      onRoster: true,
    });
    expect(resolvePlayerIdInput("#07", roster)).toEqual({
      kind: "assign",
      jerseyNumber: "7",
      playerName: "Ava Kowalski",
      onRoster: true,
    });
    expect(resolvePlayerIdInput("00", roster)).toEqual({
      kind: "assign",
      jerseyNumber: "00",
      playerName: "Alex Mercer",
      onRoster: true,
    });
    expect(resolvePlayerIdInput("99", roster)).toEqual({
      kind: "assign",
      jerseyNumber: "99",
      playerName: null,
      onRoster: false,
    });
    expect(resolvePlayerIdInput("Kowalski", roster)).toEqual({
      kind: "assign",
      jerseyNumber: "7",
      playerName: "Ava Kowalski",
      onRoster: true,
    });
    expect(resolvePlayerIdInput("Cla", roster)).toMatchObject({ kind: "invalid" });
    expect(resolvePlayerIdInput("???", roster)).toMatchObject({ kind: "invalid" });
  });

  it("assigns roster and custom player IDs with full undo/redo and clean formatting", () => {
    let photos = [photo("a")];
    let history = EMPTY_OPERATOR_HISTORY;
    const find = (id: string) => photos.find((p) => p.id === id);
    const resolve = (p: PhotoRecord) =>
      resolvePhotoPlayers([], roster, "Sno-King 14UAA", p.manualJerseyNumber, p.manualPlayerName);

    // Assign roster player using leading-zero input "#07".
    const step1 = recordEdits(history, find, "Assigned a.JPG to #7 Ava Kowalski", [
      playerAssignmentEdit(photos[0]!, "#07", roster),
    ])!;
    history = step1.history;
    photos = applyEdits(photos, step1.edits, resolve);
    expect(photos[0]).toMatchObject({ manualJerseyNumber: "7", manualPlayerName: "Ava Kowalski" });
    expect(formatPlayer(resolvePhotoPlayer(photos[0]!))).toBe("#7 Ava Kowalski");
    expect(photos[0]!.matchedPlayers[0]).toMatchObject({
      jerseyNumber: "7",
      playerName: "Ava Kowalski",
      isPrimary: true,
      isTargetTeam: true,
    });

    // Reassign to custom unlisted player ID "#99".
    const step2 = recordEdits(history, find, "Assigned a.JPG to #99", [
      playerAssignmentEdit(photos[0]!, "#99", roster),
    ])!;
    history = step2.history;
    photos = applyEdits(photos, step2.edits, resolve);
    expect(photos[0]).toMatchObject({ manualJerseyNumber: "99", manualPlayerName: null });
    expect(formatPlayer(resolvePhotoPlayer(photos[0]!))).toBe("#99");
    expect(photos[0]!.matchedPlayers[0]).toMatchObject({
      jerseyNumber: "99",
      playerName: null,
      isPrimary: true,
      isTargetTeam: true,
    });

    // Clear back to automatic detection, then undo restores "#99".
    const step3 = recordEdits(history, find, "Reset the player on a.JPG", [
      playerAssignmentEdit(photos[0]!, null, roster),
    ])!;
    history = step3.history;
    photos = applyEdits(photos, step3.edits, resolve);
    expect(photos[0]).toMatchObject({ manualJerseyNumber: null, manualPlayerName: null });
    expect(resolvePhotoPlayer(photos[0]!)).toBeNull();

    const undone = undoEdits(history)!;
    photos = applyEdits(photos, undone.edits, resolve);
    expect(photos[0]).toMatchObject({ manualJerseyNumber: "99", manualPlayerName: null });
  });

  it("renders the main player ID assignment form, datalist, and manual badge in the Loupe preview pane", () => {
    const sample = photo("p1", {
      manualJerseyNumber: "99",
      manualPlayerName: null,
      finalScore: 84,
      faceEyeSubScore: 80,
      movementSubScore: 78,
      framingSubScore: 82,
      editorialSubScore: 85,
      layer1: {
        ...sharp,
        exposureScore: 80,
        opticalMotionScore: 75,
      } as PhotoRecord["layer1"],
    });
    const html = renderToStaticMarkup(
      createElement(LoupeModal, {
        photos: [sample],
        allPhotos: [sample],
        backgroundBlur: "on",
        onBackgroundBlur: () => {},
        photoId: "p1",
        roster,
        coverage: [],
        history: {
          undoLabel: null,
          redoLabel: null,
          onUndo: () => {},
          onRedo: () => {},
        },
        loadImage: async () => null,
        loadOriginal: async () => null,
        onNavigate: () => {},
        onReview: () => {},
        isSaving: false,
        onSave: () => {},
        onClose: () => {},
        onEdit: () => {},
      }),
    );

    expect(html).toContain('aria-label="Assign player ID to main player"');
    expect(html).toContain('aria-keyshortcuts="J #"');
    expect(html).toContain('value="#99"');
    expect(html).toContain("#14 Claire Tremblay");
    expect(html).toContain("Main player · #99");
    expect(html).toContain('aria-label="Reset main player to automatic detection"');
    expect(html).toMatch(/aria-keyshortcuts="E"[^>]*aria-pressed="true"[^>]*>.*Enhance preview/);
    expect(html).toMatch(/aria-pressed="true"[^>]*>.*Blur: On/);
    expect(html).toContain("Color balance preview");
    expect(html).toContain("Enhancement preview");
    expect(html).toMatch(/<input type="checkbox" checked=""\/>Preview export enhancements/);
    expect(html).toContain('value="on" selected="">On (portrait face closeups)');
    expect(html).toContain("Only single-player portrait face closeups support background blur.");
    expect(html).toContain('aria-label="Before and after view"');
    expect(html).toMatch(/aria-pressed="true">Split<\/button>/);
  });

  it("maps before/after split percentages accurately in unzoomed and Zoom-to-Eyes coordinates", () => {
    const eyeBox = { x1: 0.2, y1: 0.2, x2: 0.3, y2: 0.3 }; // cx = 0.25

    expect(
      computeEnhanceClipPercent({
        splitPercent: 35,
        zoomed: false,
        eyeBox,
        natural: { width: 1500, height: 1000 },
        stageSize: { width: 1000, height: 800 },
      }),
    ).toBe(35);

    expect(
      computeEnhanceClipPercent({
        splitPercent: -10,
        zoomed: false,
        eyeBox: null,
        natural: null,
        stageSize: null,
      }),
    ).toBe(0);

    // At 50% stage split while zoomed on eyes (cx = 0.25), the seam passes right through cx.
    expect(
      computeEnhanceClipPercent({
        splitPercent: 50,
        zoomed: true,
        eyeBox,
        natural: { width: 1500, height: 1000 },
        stageSize: { width: 1000, height: 800 },
      }),
    ).toBeCloseTo(25, 5);

    // Portrait photo (ratio 2/3) inside 1000x750 stage has canvasWidth = 500 (stageToCanvasWidth = 2).
    // At 25% stage split with cx = 0.5 and EYE_ZOOM = 4: u = 0.5 + (-0.25 * 2) / 4 = 0.375 -> 37.5%.
    expect(
      computeEnhanceClipPercent({
        splitPercent: 25,
        zoomed: true,
        eyeBox: { x1: 0.45, y1: 0.2, x2: 0.55, y2: 0.3 },
        natural: { width: 1000, height: 1500 },
        stageSize: { width: 1000, height: 750 },
      }),
    ).toBeCloseTo(37.5, 5);
  });

  it("keeps the split aligned with the visible photo during scroll zoom", () => {
    const options = {
      splitPercent: 25,
      zoomed: false,
      eyeBox: null,
      natural: { width: 1000, height: 1500 },
      stageSize: { width: 1000, height: 750 },
    };
    // The fitted image is 500px wide. At 1.5× it remains entirely visible.
    expect(computeEnhanceClipPercent({ ...options, scrollZoom: 1.5 })).toBe(25);
    // At 4× only the middle half is visible; 25% of that area is at 37.5%.
    expect(computeEnhanceClipPercent({ ...options, scrollZoom: 4 })).toBe(37.5);
    expect(computeEnhanceClipPercent({ ...options, scrollZoom: 4, splitPercent: 100 })).toBe(75);
  });
});
