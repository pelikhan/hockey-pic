import { describe, expect, it } from "vitest";
import {
  allocateProportionalQuotas,
  CAPTURE_CHUNK_SIZE,
  CaptureOutputChunker,
  ChunkChannel,
  computeFocusChunkSize,
  FocusOutputChunker,
  groupActionOutputsForJersey,
  groupDistinctOutputsForAction,
  groupRecoveryOutputsForJersey,
  JERSEY_CHUNK_SIZE,
  PoseOutputChunker,
} from "../src/pipeline/stageChunks";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  type PhotoRecord,
  type RosterCoverageSummary,
  type RosterPlayer,
} from "../src/types";

function makePhoto(id: string, overrides: Partial<PhotoRecord> = {}): PhotoRecord {
  const index = Number(id.replace(/\D/g, "")) || 1;
  const stem = `IMG_${String(index).padStart(4, "0")}`;
  return {
    id,
    sessionId: "s1",
    stemKey: stem,
    fileName: `${stem}.JPG`,
    rawFileName: null,
    relativePath: `DCIM/${stem}.JPG`,
    fileSize: 1024,
    lastModified: 1_700_000_000_000 + index * 1000,
    fingerprint: `fp_${id}`,
    exif: {
      captureTimeMs: 1_700_000_000_000 + index * 1000,
      exposureTimeSec: 1 / 1000,
      shutterLabel: "1/1000",
      iso: 800,
      fNumber: 2.8,
      focalLengthMm: 200,
      cameraModel: "Canon EOS R6",
      width: 2400,
      height: 1600,
      orientation: 1,
    },
    layer1: {
      width: 2400,
      height: 1600,
      exposureScore: 80,
      opticalMotionScore: 50,
      dHashHex: "0123456789abcdef",
      dominantSwatchHex: "#1d4ed8",
      technicalQuality: 60 + (index % 30),
    },
    layer2: null,
    layer3: null,
    burstId: `b_${id}`,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    stageStatus: "layer1_passed",
    matchedPlayers: [],
    starRating: 0,
    sharpnessSubScore: 0,
    faceEyeSubScore: 0,
    movementSubScore: 0,
    framingSubScore: 0,
    editorialSubScore: 0,
    finalScore: 70 + (index % 20),
    globalRank: index,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
    operatorDecision: "auto",
    manualJerseyNumber: null,
    manualPlayerName: null,
    ...overrides,
  };
}

function makeLayer2(checked = false, sharpness = 82): NonNullable<PhotoRecord["layer2"]> {
  return {
    playerCount: 1,
    primarySubjectBox: { x1: 0.2, y1: 0.1, x2: 0.7, y2: 0.9 },
    jerseyCropBox: { x1: 0.25, y1: 0.2, x2: 0.65, y2: 0.6 },
    eyeFocusBox: { x1: 0.38, y1: 0.12, x2: 0.52, y2: 0.24 },
    primaryKeypoints: [{ x: 0.45, y: 0.18, score: 0.9 }],
    faceEyeScore: 85,
    eyesVisible: true,
    faceOrientation: "frontal",
    poseMovementScore: 78,
    framingType: "whole_body",
    framingScore: 88,
    playerSharpnessScore: sharpness,
    playerSharpnessChecked: checked,
  };
}

describe("ChunkChannel", () => {
  it("enforces bounded backpressure and preserves FIFO ordering", async () => {
    const channel = new ChunkChannel<number>(1);
    await channel.push(1);
    expect(channel.bufferedCount).toBe(1);

    let secondPushed = false;
    const push2 = channel.push(2).then(() => {
      secondPushed = true;
    });
    await Promise.resolve();
    expect(secondPushed).toBe(false);

    expect(await channel.pull()).toBe(1);
    await push2;
    expect(secondPushed).toBe(true);
    expect(await channel.pull()).toBe(2);

    channel.close();
    expect(await channel.pull()).toBeNull();
  });

  it("supports zero-buffer rendezvous handoff and consumer demand detection", async () => {
    const channel = new ChunkChannel<string>(0);
    expect(channel.hasWaitingConsumer).toBe(false);

    const pullPromise = channel.pull();
    expect(channel.hasWaitingConsumer).toBe(true);

    await channel.push("chunk-a");
    expect(channel.hasWaitingConsumer).toBe(false);
    expect(await pullPromise).toBe("chunk-a");
  });

  it("propagates errors and aborts cleanly to waiting callers", async () => {
    const abort = new AbortController();
    const abortChannel = new ChunkChannel<string>(0);
    const waitingPull = abortChannel.pull(abort.signal);
    abort.abort();
    await expect(waitingPull).rejects.toMatchObject({ name: "AbortError" });

    const failChannel = new ChunkChannel<string>(0);
    const blockedPush = failChannel.push("x");
    failChannel.fail(new Error("boom"));
    await expect(blockedPush).rejects.toThrow("boom");
    await expect(failChannel.pull()).rejects.toThrow("boom");
  });
});

describe("allocateProportionalQuotas", () => {
  it("sums exactly to the clamped budget across uniform and uneven windows", () => {
    expect(allocateProportionalQuotas([12, 12, 12, 12], 24)).toEqual([6, 6, 6, 6]);
    const uneven = allocateProportionalQuotas([12, 12, 5], 10);
    expect(uneven.reduce((a, b) => a + b, 0)).toBe(10);
    expect(allocateProportionalQuotas([12, 5], 100)).toEqual([12, 5]);
    expect(allocateProportionalQuotas([12, 12], 0)).toEqual([0, 0]);
  });
});

describe("CaptureOutputChunker", () => {
  it("finalizes windows strictly in ascending game order even when later windows finish first", () => {
    const photos = Array.from({ length: 24 }, (_, i) =>
      makePhoto(`p${i + 1}`, { layer1: null, stageStatus: "discovered" }),
    );
    const chunker = new CaptureOutputChunker(photos, 12, CAPTURE_CHUNK_SIZE);
    expect(chunker.windows).toHaveLength(2);
    expect(chunker.expectedPoseTotal).toBe(12);

    // Complete window 1 before window 0 finishes: window 1 waits for window 0 so carry-over
    // and selection order stay deterministic regardless of Capture lane timing.
    for (let i = 12; i < 24; i += 1) {
      photos[i]!.layer1 = makePhoto(`p${i + 1}`).layer1;
      photos[i]!.stageStatus = "layer1_passed";
      expect(chunker.recordPhoto(1, photos[i]!, new Blob([`b${i}`]))).toEqual([]);
    }

    // Complete window 0 with 8 Capture failures -> only 4 eligible, so 2 carry-over slots
    // must roll deterministically into window 1 when both windows flush in order [0, 1].
    let flushed: ReturnType<CaptureOutputChunker["recordPhoto"]> = [];
    for (let i = 0; i < 12; i += 1) {
      if (i < 8) {
        photos[i]!.stageStatus = "error";
        photos[i]!.layer1 = null;
        flushed = chunker.recordPhoto(0, photos[i]!, null);
      } else {
        photos[i]!.layer1 = makePhoto(`p${i + 1}`).layer1;
        photos[i]!.stageStatus = "layer1_passed";
        flushed = chunker.recordPhoto(0, photos[i]!, new Blob([`b${i}`]));
      }
      if (i < 11) expect(flushed).toEqual([]);
    }

    expect(flushed.map((r) => r.windowIndex)).toEqual([0, 1]);
    expect(flushed[0]!.selected).toHaveLength(4);
    expect(flushed[1]!.selected).toHaveLength(8);
    expect(flushed[1]!.selected.every((item) => item.previewBlob !== null)).toBe(true);
    expect(flushed[1]!.expectedPoseTotal).toBe(12);
  });

  it("preserves operator picks, excludes pre-existing rejects from quotas, and rolls unused quota forward", () => {
    const photos = Array.from({ length: 8 }, (_, i) =>
      makePhoto(`p${i + 1}`, { layer1: null, stageStatus: "discovered" }),
    );
    photos[5]!.operatorDecision = "pick";
    // 2 windows of 4, total pose budget 4 (1 pick + 3 non-picks -> base quotas [2, 1]).
    const chunker = new CaptureOutputChunker(photos, 4, 4);

    // Window 0: 3 photos fail Capture (stageStatus = "error", layer1 = null), only 1 survives.
    for (let i = 0; i < 3; i += 1) {
      photos[i]!.stageStatus = "error";
      photos[i]!.layer1 = null;
      chunker.recordPhoto(0, photos[i]!, null);
    }
    photos[3]!.layer1 = makePhoto("p4").layer1;
    photos[3]!.stageStatus = "layer1_passed";
    const [res0] = chunker.recordPhoto(0, photos[3]!, new Blob(["ok"]));
    expect(res0!.selected.map((s) => s.photo.id)).toEqual(["p4"]);
    // Unused slot from window 0 stays available for window 1.
    expect(res0!.expectedPoseTotal).toBe(4);

    // Window 1: 1 pick (p6) + 2 non-picks (1 base + 1 rollover) = 3 photos!
    let flushed1: ReturnType<CaptureOutputChunker["recordPhoto"]> = [];
    for (let i = 4; i < 8; i += 1) {
      photos[i]!.layer1 = makePhoto(`p${i + 1}`).layer1;
      photos[i]!.stageStatus = "layer1_passed";
      flushed1 = chunker.recordPhoto(1, photos[i]!, new Blob([`ok${i}`]));
    }
    expect(flushed1).toHaveLength(1);
    expect(flushed1[0]!.selected).toHaveLength(3);
    expect(flushed1[0]!.selected.map((s) => s.photo.id)).toContain("p6");
    expect(flushed1[0]!.expectedPoseTotal).toBe(4);

    // Pre-existing operator "reject" photos must not absorb window quotas.
    const withRejects = Array.from({ length: 8 }, (_, i) =>
      makePhoto(`r${i + 1}`, {
        layer1: null,
        stageStatus: "discovered",
        operatorDecision: i >= 4 ? "reject" : "auto",
      }),
    );
    const rejectChunker = new CaptureOutputChunker(withRejects, 4, 4);
    expect(rejectChunker.windows.map((w) => w.baseNonPickQuota)).toEqual([4, 0]);
    expect(rejectChunker.expectedPoseTotal).toBe(4);
  });

  it("preserves uncaptured window Pose quotas on resume without re-posing already-rejected Capture losers", () => {
    // 24 photos in 2 windows of 12, totalPoseBudget = 12 (base quotas [6, 6]).
    // Window 0 already completed Capture + Pose (6 posed, 6 unposed losers); Window 1 is uncaptured.
    const photos = Array.from({ length: 24 }, (_, i) => {
      if (i < 6) {
        return makePhoto(`p${i + 1}`, { layer2: makeLayer2(true), stageStatus: "layer2_scored" });
      }
      if (i < 12) {
        return makePhoto(`p${i + 1}`, { layer2: null, stageStatus: "layer1_passed" });
      }
      return makePhoto(`p${i + 1}`, { layer1: null, layer2: null, stageStatus: "discovered" });
    });

    const chunker = new CaptureOutputChunker(photos, 12, CAPTURE_CHUNK_SIZE);
    expect(chunker.expectedPoseTotal).toBe(6);

    // Leading already-captured Window 0 drains with 0 new non-pick poses.
    const resumedLeading = chunker.drainReadyWindows();
    expect(resumedLeading).toHaveLength(1);
    expect(resumedLeading[0]!.windowIndex).toBe(0);
    expect(resumedLeading[0]!.selected).toEqual([]);

    // Window 1 keeps its full 6-photo Pose budget instead of losing slots to Window 0 losers.
    let flushed: ReturnType<CaptureOutputChunker["recordPhoto"]> = [];
    for (let i = 12; i < 24; i += 1) {
      photos[i]!.layer1 = makePhoto(`p${i + 1}`).layer1;
      photos[i]!.stageStatus = "layer1_passed";
      flushed = chunker.recordPhoto(1, photos[i]!, new Blob([`w1_${i}`]));
    }
    expect(flushed).toHaveLength(1);
    expect(flushed[0]!.windowIndex).toBe(1);
    expect(flushed[0]!.selected).toHaveLength(6);

    // Rejecting previously-posed photos before resuming must free their slots rather than
    // double-penalizing the window via both nonPickSizes and alreadyPosedNonPicks.
    const rejectedPreviouslyPosed = Array.from({ length: 12 }, (_, i) =>
      i < 6
        ? makePhoto(`rp${i + 1}`, {
            layer2: makeLayer2(true),
            stageStatus: "layer2_scored",
            operatorDecision: "reject",
          })
        : makePhoto(`rp${i + 1}`, {
            layer2: null,
            stageStatus: "layer1_passed",
            operatorDecision: "auto",
          }),
    );
    const rejectedResumeChunker = new CaptureOutputChunker(
      rejectedPreviouslyPosed,
      6,
      CAPTURE_CHUNK_SIZE,
    );
    expect(rejectedResumeChunker.expectedPoseTotal).toBe(6);
    const [replacementWindow] = rejectedResumeChunker.drainReadyWindows();
    expect(replacementWindow!.selected).toHaveLength(6);
  });
});

describe("PoseOutputChunker", () => {
  it("groups posed outputs by CPU pool width and flushes immediately when Player Sharp is waiting", () => {
    expect(computeFocusChunkSize(4)).toBe(2);
    expect(computeFocusChunkSize(2)).toBe(1);

    const chunker = new PoseOutputChunker(2);
    const p1 = makePhoto("p1", { layer2: makeLayer2(false) });
    const p2 = makePhoto("p2", { layer2: makeLayer2(false) });
    const p3 = makePhoto("p3", { layer2: makeLayer2(false) });
    const alreadyChecked = makePhoto("p4", { layer2: makeLayer2(true) });

    // Consumer waiting idle -> immediate flush of [p1].
    const first = chunker.add({ photo: p1, previewBlob: new Blob(["1"]) }, true);
    expect(first?.items.map((i) => i.photo.id)).toEqual(["p1"]);

    // Consumer busy -> accumulates until chunkSize (2).
    expect(chunker.add({ photo: alreadyChecked, previewBlob: null }, false)).toBeNull();
    expect(chunker.add({ photo: p2, previewBlob: new Blob(["2"]) }, false)).toBeNull();
    const second = chunker.add({ photo: p3, previewBlob: new Blob(["3"]) }, false);
    expect(second?.items.map((i) => i.photo.id)).toEqual(["p2", "p3"]);
    expect(chunker.flush()).toBeNull();
  });
});

describe("FocusOutputChunker", () => {
  it("waits for out-of-order completions and carries a burst across the ten-second edge", () => {
    const photos = [0, 100, 9_800, 10_000, 10_450, 20_000].map((time, i) => {
      const photo = makePhoto(`p${i}`);
      photo.exif.captureTimeMs = i === 5 ? null : time;
      photo.lastModified = i === 5 ? time : 0;
      return photo;
    });
    const chunks = new FocusOutputChunker([...photos].reverse(), 450);
    expect(chunks.add([photos[3]!, photos[0]!, photos[2]!])).toEqual([]);
    expect(chunks.add([photos[1]!])).toEqual([photos.slice(0, 2)]);
    expect(chunks.add([photos[4]!])).toEqual([]);
    expect(chunks.add([photos[5]!])).toEqual([photos.slice(2, 5)]);
    expect(chunks.flush()).toEqual([[photos[5]]]);
  });

  it("drains cached windows blocked by unread photos when Capture pauses", () => {
    const photos = [1, 2, 11, 21].map((i) => makePhoto(`p${i}`));
    const chunks = new FocusOutputChunker(photos, 450);
    expect(chunks.add([photos[0]!, photos[2]!, photos[3]!])).toEqual([]);
    chunks.excludeDeferred(new Set([photos[1]!.id]));
    expect(chunks.flush()).toEqual([[photos[0]], [photos[2]], [photos[3]]]);
  });
});

describe("Downstream stage chunk groupers (Distinct -> Action -> Jersey)", () => {
  it("groups Distinct survivors for Action Scoring and finalists/reserves for Jersey Reading", () => {
    const photos = Array.from({ length: 15 }, (_, i) =>
      makePhoto(`p${i + 1}`, {
        layer2: makeLayer2(true, 85),
        stageStatus: i === 14 ? "burst_duplicate" : "layer2_scored",
        selectedForGame: i < 6,
      }),
    );

    const actionChunks = groupDistinctOutputsForAction(
      photos,
      DEFAULT_PIPELINE_CONFIG,
      DEFAULT_PORTFOLIO_CONFIG,
      12,
    );
    expect(actionChunks.map((c) => c.items.length)).toEqual([12, 2]);
    expect(actionChunks.flatMap((c) => c.items.map((p) => p.id))).not.toContain("p15");

    const selected = photos.filter((p) => p.selectedForGame);
    const jerseyChunks = groupActionOutputsForJersey(
      selected,
      DEFAULT_PIPELINE_CONFIG,
      DEFAULT_PORTFOLIO_CONFIG,
      JERSEY_CHUNK_SIZE,
    );
    expect(jerseyChunks.map((c) => c.items.length)).toEqual([4, 2]);

    const roster: RosterPlayer[] = [{ team: "Kraken 14UAA", jerseyNumber: "19", playerName: "Alex" }];
    const missing: RosterCoverageSummary[] = [
      {
        player: roster[0]!,
        candidateCount: 0,
        selectedCount: 0,
        missingPortraits: 1,
        missingBody: 1,
        bestScore: null,
        bestPhotoId: null,
        status: "missing",
      },
    ];
    const recoveryChunks = groupRecoveryOutputsForJersey(
      photos,
      selected,
      missing,
      roster,
      DEFAULT_PIPELINE_CONFIG,
      DEFAULT_PORTFOLIO_CONFIG,
      6,
      JERSEY_CHUNK_SIZE,
    );
    expect(recoveryChunks.length).toBeGreaterThan(0);
    expect(recoveryChunks.every((c) => c.items.length <= JERSEY_CHUNK_SIZE)).toBe(true);
    expect(
      recoveryChunks.flatMap((c) => c.items.map((p) => p.id)).every((id) => !selected.some((s) => s.id === id)),
    ).toBe(true);
  });
});
