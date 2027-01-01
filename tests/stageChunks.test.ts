import { describe, expect, it, vi } from "vitest";
import { getSharedComputeWorkerClient } from "../src/lib/computeWorkerClient";
import {
  ACTION_CHUNK_SIZE,
  allocateProportionalQuotas,
  CAPTURE_CHUNK_SIZE,
  CaptureOutputChunker,
  ChunkChannel,
  computeFocusChunkSize,
  DistinctOutputChunker,
  FocusOutputChunker,
  groupDistinctOutputsForAction,
  isWideSceneTransition,
  PoseOutputChunker,
} from "../src/pipeline/stageChunks";
import {
  createPreviewPhaseQueue,
  createPreviewStageNode,
  MAX_INLINE_PREVIEW_CHUNKS,
  PhaseCoordinator,
  PhaseCounter,
  PhaseQueue,
  PreviewPipelineStore,
  runPhaseGraph,
} from "../src/pipeline/phasePipeline";
import { createPauseController } from "../src/pipeline/pipelineController";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  type PhotoRecord,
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

  it("drains waiting pushers before closing pullers so overlapping close never drops chunks", async () => {
    const channel = new ChunkChannel<string>(1);
    await channel.push("first");

    let secondResolved = false;
    const blockedPush = channel.push("second").then(() => {
      secondResolved = true;
    });
    await Promise.resolve();
    expect(secondResolved).toBe(false);

    channel.close();
    await blockedPush;
    expect(secondResolved).toBe(true);

    expect(await channel.pull()).toBe("first");
    expect(await channel.pull()).toBe("second");
    expect(await channel.pull()).toBeNull();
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

  it("bounds inline previews when the first Capture window stalls on a 15,000-photo card", () => {
    const photos = Array.from({ length: 15_000 }, (_, index) => makePhoto(`p${index}`, {
      layer1: null, stageStatus: "discovered",
    }));
    const chunker = new CaptureOutputChunker(photos, photos.length, CAPTURE_CHUNK_SIZE);
    const metrics = makePhoto("sample").layer1;
    const preview = new Blob(["preview"]);
    const record = (index: number) => {
      const photo = photos[index]!;
      photo.layer1 = metrics;
      photo.stageStatus = "layer1_passed";
      return chunker.recordPhoto(Math.floor(index / CAPTURE_CHUNK_SIZE), photo, preview);
    };
    for (let index = 1; index < photos.length; index++) record(index);
    const flushed = record(0);
    expect(flushed.map(window => window.windowIndex)).toEqual(chunker.windows.map(window => window.windowIndex));
    const selected = flushed.flatMap(window => window.selected);
    expect(selected).toHaveLength(15_000);
    expect(selected.filter(item => item.previewBlob !== null)).toHaveLength(2 * CAPTURE_CHUNK_SIZE);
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

  it("reclaims Pose quota from fully deferred windows on finishCapture without double-finalizing them", () => {
    // 3 windows of 12 (36 photos), total Pose budget 6 -> base quotas [2, 2, 2].
    // Capture reads 5 photos in window 0, then pauses (deferring photos 5..35).
    const photos = Array.from({ length: 36 }, (_, i) =>
      makePhoto(`p${i + 1}`, { layer1: null, stageStatus: "discovered" }),
    );
    const chunker = new CaptureOutputChunker(photos, 6, CAPTURE_CHUNK_SIZE);

    for (let i = 0; i < 5; i += 1) {
      photos[i]!.layer1 = makePhoto(`p${i + 1}`).layer1;
      photos[i]!.stageStatus = "layer1_passed";
      expect(chunker.recordPhoto(0, photos[i]!, new Blob([`b${i}`]))).toEqual([]);
    }

    const deferredIds = new Set(photos.slice(5).map((p) => p.id));
    const flushed = chunker.finishCapture(undefined, deferredIds);

    // Windows 1 and 2 were fully deferred and closed; their 4 quota slots reclaim into window 0,
    // so all 5 captured photos in window 0 advance to Pose instead of only 2.
    expect(flushed).toHaveLength(1);
    expect(flushed[0]!.windowIndex).toBe(0);
    expect(flushed[0]!.selected).toHaveLength(5);
    expect(flushed[0]!.skipped).toHaveLength(0);
    expect(chunker.expectedPoseTotal).toBe(5);
  });

  it("redistributes reclaimed Pose quota to already-finalized windows when Capture pauses later", () => {
    // 3 windows of 12 (36 photos), total Pose budget 6 -> base quotas [2, 2, 2].
    // Windows 0 and 1 finish Capture (2 posed + 10 skipped each), then Capture pauses before window 2.
    const photos = Array.from({ length: 36 }, (_, i) =>
      makePhoto(`p${i + 1}`, { layer1: null, stageStatus: "discovered" }),
    );
    const chunker = new CaptureOutputChunker(photos, 6, CAPTURE_CHUNK_SIZE);

    let initialSelected = 0;
    for (let w = 0; w < 2; w += 1) {
      for (let j = 0; j < CAPTURE_CHUNK_SIZE; j += 1) {
        const idx = w * CAPTURE_CHUNK_SIZE + j;
        photos[idx]!.layer1 = makePhoto(`p${idx + 1}`).layer1;
        photos[idx]!.stageStatus = "layer1_passed";
        const res = chunker.recordPhoto(w, photos[idx]!, new Blob([`b${idx}`]));
        for (const r of res) initialSelected += r.selected.length;
      }
    }
    expect(initialSelected).toBe(4);

    const deferredIds = new Set(photos.slice(24).map((p) => p.id));
    const backfilled = chunker.finishCapture(undefined, deferredIds);

    // Window 2's 2 unused Pose slots redistribute evenly across already-finalized windows 0 and 1.
    expect(backfilled.map((r) => r.windowIndex)).toEqual([0, 1]);
    expect(backfilled.map((r) => r.selected.length)).toEqual([1, 1]);
    expect(backfilled.map((r) => r.reclaimedFromSkipped)).toEqual([1, 1]);
    expect(backfilled.every((r) => r.skipped.length === 0)).toBe(true);
    expect(chunker.expectedPoseTotal).toBe(6);
  });
});

describe("FocusOutputChunker timestamp order resilience", () => {
  it("detects burst gaps and wide scene transitions even when late EXIF timestamps invert against lastModified order", () => {
    const a = makePhoto("p1", {
      lastModified: 100_000,
      exif: { ...makePhoto("p1").exif, captureTimeMs: null },
      layer1: { ...makePhoto("p1").layer1!, dHashHex: "0000000000000000", dominantSwatchHex: "#102448" },
      layer2: makeLayer2(true),
    });
    const b = makePhoto("p2", {
      lastModified: 100_500,
      exif: { ...makePhoto("p2").exif, captureTimeMs: null },
      layer1: { ...makePhoto("p2").layer1!, dHashHex: "00000000ffff0000", dominantSwatchHex: "#102448" },
      layer2: makeLayer2(true),
    });

    // Chunker orders [a, b] using initial lastModified before Capture extracts EXIF.
    const chunker = new FocusOutputChunker([a, b], 2_500, 18);
    // Capture later populates EXIF where b's captureTimeMs is 12s earlier than a's.
    a.exif = { ...a.exif, captureTimeMs: 100_000 };
    b.exif = { ...b.exif, captureTimeMs: 88_000 };

    expect(isWideSceneTransition(a, b, 18)).toBe(true);
    const chunks = chunker.addChunks([a, b]);
    expect(chunks).toHaveLength(1);
    expect(chunks[0]!.photos.map((p) => p.id)).toEqual(["p1"]);
    expect(chunks[0]!.sceneEnded).toBe(true);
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

  it("cuts early on a wide visual scene transition once a chunk window has accumulated", () => {
    const photos = Array.from({ length: CAPTURE_CHUNK_SIZE + 2 }, (_, i) => {
      const photo = makePhoto(`s${i}`);
      photo.exif.captureTimeMs = i * 100;
      photo.lastModified = i * 100;
      photo.layer1 = {
        ...photo.layer1!,
        dHashHex: i < CAPTURE_CHUNK_SIZE ? "0000000000000000" : "ffffffffffffffff",
      };
      return photo;
    });
    const chunks = new FocusOutputChunker(photos, 450, 28);
    expect(chunks.add(photos.slice(0, CAPTURE_CHUNK_SIZE))).toEqual([]);
    // Scene switch on photo 12 happens at 1.2s (well under 10s), yet cuts cleanly.
    const released = chunks.add([photos[CAPTURE_CHUNK_SIZE]!]);
    expect(released).toEqual([photos.slice(0, CAPTURE_CHUNK_SIZE)]);
    expect(chunks.add([photos[CAPTURE_CHUNK_SIZE + 1]!])).toEqual([]);
    expect(chunks.flush()).toEqual([photos.slice(CAPTURE_CHUNK_SIZE)]);
  });
});

describe("isWideSceneTransition & DistinctOutputChunker", () => {
  const scenePhoto = (
    id: string,
    opts: {
      timeMs: number;
      dHashHex: string;
      swatch?: string;
      burstId?: string;
      stageStatus?: PhotoRecord["stageStatus"];
      sharpness?: number;
      decision?: PhotoRecord["operatorDecision"];
    },
  ) => {
    const p = makePhoto(id, {
      burstId: opts.burstId ?? `b_${id}`,
      stageStatus: opts.stageStatus ?? "layer2_scored",
      operatorDecision: opts.decision ?? "auto",
      layer2: makeLayer2(true, opts.sharpness ?? 85),
    });
    p.exif.captureTimeMs = opts.timeMs;
    p.lastModified = opts.timeMs;
    p.layer1 = {
      ...p.layer1!,
      dHashHex: opts.dHashHex,
      dominantSwatchHex: opts.swatch ?? "#1c3d72",
    };
    return p;
  };

  it("detects wide scene transitions by dHash cut, color+hash shift, or time gap+hash shift", () => {
    const base = scenePhoto("a", { timeMs: 1_000, dHashHex: "0000000000000000", swatch: "#102040" });
    const sameScene = scenePhoto("b", { timeMs: 1_200, dHashHex: "00000000000000ff", swatch: "#142444" });
    const hardCut = scenePhoto("c", { timeMs: 1_300, dHashHex: "ffffffff00000000", swatch: "#102040" });
    const colorShift = scenePhoto("d", { timeMs: 1_300, dHashHex: "00000000000fffff", swatch: "#f0d0c0" });
    const gapShift = scenePhoto("e", { timeMs: 15_000, dHashHex: "000000000000ffff", swatch: "#102040" });
    const missingHash = makePhoto("f", { layer1: null });

    expect(isWideSceneTransition(base, sameScene, 28)).toBe(false);
    expect(isWideSceneTransition(base, hardCut, 28)).toBe(true);
    expect(isWideSceneTransition(base, colorShift, 28)).toBe(true);
    expect(isWideSceneTransition(base, gapShift, 28)).toBe(true);
    expect(isWideSceneTransition(base, missingHash, 28)).toBe(false);
  });

  it("holds same-scene bursts open and releases completed scenes with proportional Action budgets", () => {
    const pipelineConfig = { ...DEFAULT_PIPELINE_CONFIG, maxActionCandidates: 4, burstHashSplitDistance: 28 };
    const chunker = new DistinctOutputChunker({
      totalPhotos: 12,
      pipelineConfig,
      portfolioConfig: DEFAULT_PORTFOLIO_CONFIG,
      chunkSize: ACTION_CHUNK_SIZE,
    });

    // Scene 1: 6 photos (2 bursts, 1 duplicate, 1 blurry)
    const s1a = scenePhoto("s1a", { timeMs: 1_000, dHashHex: "0000000000000000", burstId: "b1", sharpness: 92 });
    const s1b = scenePhoto("s1b", { timeMs: 1_100, dHashHex: "0000000000000003", burstId: "b1", stageStatus: "burst_duplicate", sharpness: 70 });
    const s1c = scenePhoto("s1c", { timeMs: 2_000, dHashHex: "000000000000000f", burstId: "b2", sharpness: 88 });
    const s1d = scenePhoto("s1d", { timeMs: 2_100, dHashHex: "000000000000001f", burstId: "b2", sharpness: 25 });
    const s1e = scenePhoto("s1e", { timeMs: 3_000, dHashHex: "000000000000003f", burstId: "b3", sharpness: 86 });
    const s1f = scenePhoto("s1f", { timeMs: 3_100, dHashHex: "000000000000007f", burstId: "b3", decision: "pick", sharpness: 30 });

    // Adding bursts within the same scene releases nothing yet.
    expect(chunker.addBurstGroups([[s1a, s1b], [s1c, s1d], [s1e, s1f]])).toEqual([]);
    expect(chunker.bufferedPhotoCount).toBe(6);

    // Scene 2 arrives with opposite dHash -> Scene 1 is immediately released!
    // Proportional non-pick quota for 6/12 of budget 4 is 2, plus operator pick s1f = 3 photos.
    const s2a = scenePhoto("s2a", { timeMs: 4_000, dHashHex: "ffffffffffffffff", burstId: "b4", sharpness: 90 });
    const s2b = scenePhoto("s2b", { timeMs: 4_100, dHashHex: "fffffffffffffff0", burstId: "b4", sharpness: 84 });
    const released1 = chunker.addBurstGroups([[s2a, s2b]]);
    expect(chunker.scenesReleased).toBe(1);
    const releasedIds = released1.flatMap((c) => c.items.map((p) => p.id));
    expect(releasedIds).toHaveLength(3);
    expect(releasedIds).toContain("s1f");
    expect(releasedIds).not.toContain("s1b");
    expect(releasedIds).not.toContain("s1d");
    expect(chunker.releasedNonPickCount).toBe(2);

    // Gradual drift across Scene 2 eventually crosses threshold against sceneAnchor.
    const s3a = scenePhoto("s3a", { timeMs: 5_000, dHashHex: "00000000ffffffff", burstId: "b5", sharpness: 91 });
    const released2 = chunker.addBurstGroups([[s3a]]);
    expect(chunker.scenesReleased).toBe(2);
    expect(released2.flatMap((c) => c.items.map((p) => p.id))).toHaveLength(1);

    // Capture pause shrinks totalPhotos; flushing trailing Scene 3 respects remaining budget.
    chunker.setTotalPhotos(9);
    const trailing = chunker.flush();
    expect(trailing.flatMap((c) => c.items.map((p) => p.id))).toEqual(["s3a"]);
    expect(chunker.releasedNonPickCount).toBe(4);
  });
});

describe("Action chunk grouping", () => {
  it("respects already-scored streamed budget while still including reconciled priority survivors", () => {
    const photos = Array.from({ length: 8 }, (_, i) =>
      makePhoto(`p${i + 1}`, {
        layer2: makeLayer2(true, 90 - i),
        layer3:
          i < 3
            ? {
                siglipActionScore: 80,
                siglipPortraitScore: 70,
                siglipFramingScore: 75,
                vlmAnalyzed: false,
                detectedPlayers: [],
                actions: [],
                caption: "",
                vlmCoolnessScore: null,
                vlmFaceEyesVisible: null,
                needsJerseyReview: false,
                modelUsed: null,
              }
            : null,
      }),
    );
    const config = { ...DEFAULT_PIPELINE_CONFIG, maxActionCandidates: 4 };
    const chunks = groupDistinctOutputsForAction(
      photos,
      config,
      DEFAULT_PORTFOLIO_CONFIG,
      12,
      {
        alreadyScoredNonPicks: 3,
        priorityPhotoIds: new Set(["p8"]),
      },
    );
    const ids = chunks.flatMap((c) => c.items.map((p) => p.id));
    // 1 remaining non-pick slot (p4) + priority reconciled survivor (p8).
    expect(ids).toEqual(["p4", "p8"]);
  });
  it("groups Distinct survivors for Action scoring", () => {
    const photos = Array.from({ length: 15 }, (_, i) =>
      makePhoto(`p${i + 1}`, {
        layer2: makeLayer2(true, 85),
        stageStatus: i === 14 ? "burst_duplicate" : "layer2_scored",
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
  });
});

describe("phasePipeline shared construct", () => {
  it("enforces PhaseCounter conservation (completed = kept + workerDropped <= queued <= plannedTotal)", () => {
    const counter = new PhaseCounter({ plannedTotal: 10, queued: 9 });
    counter.recordKept(4);
    counter.recordWorkerDropped(3);
    counter.retractQueuedToGated(2);
    expect(counter.snapshot()).toEqual({
      queued: 7,
      completed: 7,
      kept: 4,
      dropped: 5,
      workerDropped: 3,
      gatedDropped: 2,
      plannedTotal: 10,
    });
  });

  it("evicts PreviewPipelineStore hot blobs past capacity and resolves chunks via createPreviewStageNode + runPhaseGraph", async ({ onTestFinished }) => {
    const render = vi.spyOn(getSharedComputeWorkerClient(), "renderPreview").mockImplementation(async (file) => file);
    onTestFinished(() => render.mockRestore());
    const photos = ["p1", "p2", "p3"].map((id) => makePhoto(id));
    const assetMap = new Map(
      photos.map((p) => [
        p.id,
        {
          id: p.id,
          stemKey: p.stemKey,
          fileName: p.fileName,
          relativePath: p.relativePath,
          primaryFile: new File([`asset_${p.id}`], p.fileName, { type: "image/jpeg" }),
          fileSize: 16,
          lastModified: p.lastModified,
        },
      ]),
    );
    const memoryBlobs = {
      thumbnails: new Map<string, Blob>(),
      previews: new Map<string, Blob>(),
    };
    const store = new PreviewPipelineStore({
      assetMap,
      memoryBlobs,
      persistToIdb: false,
      maxPreviews: 2,
    });
    await store.savePreview("p1", new Blob(["hot_p1"], { type: "image/jpeg" }));
    await store.savePreview("p2", new Blob(["hot_p2"], { type: "image/jpeg" }));
    await store.savePreview("p3", new Blob(["hot_p3"], { type: "image/jpeg" })); // evicts p1 from bounded memory map
    expect(memoryBlobs.previews.has("p1")).toBe(false);

    const channel = new ChunkChannel<PhotoRecord[]>(4);
    const seen: Array<{ id: string; text: string }> = [];
    const coordinator = new PhaseCoordinator({
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      waitToDispatch: async () => {},
    });

    await runPhaseGraph(
      [
        {
          id: "distinct",
          output: channel,
          run: async () => {
            await channel.push(photos);
            channel.close();
          },
        },
        createPreviewStageNode({
          id: "action",
          source: channel,
          previewStore: store,
          prefetchBufferSize: 1,
          processChunk: async (chunk) => {
            for (const item of chunk.items) {
              const blob = await store.acquireItemPreview(item);
              seen.push({ id: item.photo.id, text: blob ? await blob.text() : "" });
            }
          },
        }),
      ],
      coordinator,
    );

    expect(seen).toEqual([
      { id: "p1", text: "asset_p1" },
      { id: "p2", text: "hot_p2" },
      { id: "p3", text: "hot_p3" },
    ]);
    expect(render).toHaveBeenCalledOnce();
    expect(render).toHaveBeenCalledWith(
      assetMap.get("p1")!.primaryFile, photos[0]!.fileName, expect.any(String), 768, false,
    );
  });
});

describe("PhaseQueue & separate per-phase queues", () => {
  it("drains 100% of buffered items after producer closes without blocking upstream", async () => {
    const queue = new PhaseQueue<number[]>({ name: "pose" });
    const producer = queue.openProducer("capture");

    for (let i = 0; i < 6; i += 1) {
      producer.enqueue([i * 2, i * 2 + 1]);
    }
    producer.close();

    expect(queue.isClosed).toBe(true);
    expect(queue.isDrained).toBe(false);
    expect(queue.pendingCount).toBe(6);

    const drained: number[] = [];
    while (true) {
      const next = await queue.pull();
      if (next === null) break;
      drained.push(...next);
    }

    expect(drained).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
    expect(queue.isDrained).toBe(true);
    expect(queue.enqueuedCount).toBe(6);
    expect(queue.dequeuedCount).toBe(6);
  });

  it("keeps multi-producer queues open until every producer closes and throws on enqueue after close", async () => {
    const distinctQueue = new PhaseQueue<string[]>({ name: "distinct" });
    const captureProducer = distinctQueue.openProducer("capture");
    const poseProducer = distinctQueue.openProducer("pose");
    const focusProducer = distinctQueue.openProducer("player_sharp");

    captureProducer.enqueue(["c1"]);
    captureProducer.close();

    expect(distinctQueue.isClosed).toBe(false);
    expect(distinctQueue.openProducerCount).toBe(2);
    expect(() => captureProducer.enqueue(["c2"])).toThrow(/closed producer/);

    // Consumer pulls Capture's item, then waits for Pose & Player Sharp instead of seeing EOF.
    expect(await distinctQueue.pull()).toEqual(["c1"]);
    const waitingPull = distinctQueue.pull();
    expect(distinctQueue.hasWaitingConsumer).toBe(true);

    poseProducer.enqueue(["p1"]);
    poseProducer.close();
    expect(await waitingPull).toEqual(["p1"]);
    expect(distinctQueue.isClosed).toBe(false);

    focusProducer.enqueue(["f1"]);
    focusProducer.close();
    expect(distinctQueue.isClosed).toBe(true);
    expect(await distinctQueue.pull()).toEqual(["f1"]);
    expect(await distinctQueue.pull()).toBeNull();
  });

  it("bounds inline preview blobs in createPreviewPhaseQueue and releases blobs on failure", async () => {
    const queue = createPreviewPhaseQueue("pose", MAX_INLINE_PREVIEW_CHUNKS);
    const producer = queue.openProducer("capture");

    const chunks = Array.from({ length: MAX_INLINE_PREVIEW_CHUNKS + 2 }, (_, idx) => [
      {
        photo: makePhoto(`p${idx + 1}`),
        previewBlob: new Blob([`blob_${idx + 1}`], { type: "image/jpeg" }),
      },
    ]);
    for (const chunk of chunks) {
      producer.enqueue(chunk);
    }

    // Hot chunks retain inline blobs; deeper backlog chunks release them for lazy reload.
    for (let i = 0; i < MAX_INLINE_PREVIEW_CHUNKS; i += 1) {
      expect(chunks[i]![0]!.previewBlob).not.toBeNull();
    }
    for (let i = MAX_INLINE_PREVIEW_CHUNKS; i < chunks.length; i += 1) {
      expect(chunks[i]![0]!.previewBlob).toBeNull();
    }

    // Aborting a waiting pull rejects immediately without corrupting the queue.
    const abortController = new AbortController();
    const emptyQueue = createPreviewPhaseQueue("player_sharp");
    const emptyProducer = emptyQueue.openProducer("pose");
    const abortedPull = emptyQueue.pull(abortController.signal);
    abortController.abort();
    await expect(abortedPull).rejects.toMatchObject({ name: "AbortError" });
    emptyProducer.close();

    // Fatal failure discards remaining buffered inline blobs and rejects pulls immediately.
    const err = new Error("gpu crash");
    queue.fail(err);
    for (const chunk of chunks) {
      expect(chunk[0]!.previewBlob).toBeNull();
    }
    await expect(queue.pull()).rejects.toThrow("gpu crash");
  });

  it("finishes upstream Capture immediately while slower downstream stages drain separate PhaseQueues", async () => {
    const poseQueue = new PhaseQueue<number[]>({ name: "pose" });
    const focusQueue = new PhaseQueue<number[]>({ name: "player_sharp" });
    const distinctQueue = new PhaseQueue<string[]>({ name: "distinct" });

    const captureToPose = poseQueue.openProducer("capture");
    const captureToDistinct = distinctQueue.openProducer("capture");
    const poseToFocus = focusQueue.openProducer("pose");
    const focusToDistinct = distinctQueue.openProducer("player_sharp");

    const coordinator = new PhaseCoordinator({
      signal: new AbortController().signal,
      pauseController: createPauseController().controller,
      waitToDispatch: async () => {},
    });

    const events: string[] = [];
    const distinctReceived: string[] = [];
    let poseDoneAtCaptureEnd = -1;
    let poseProcessed = 0;

    const delay = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

    await runPhaseGraph(
      [
        {
          id: "capture",
          source: [
            { index: 0, items: [1, 2] },
            { index: 1, items: [3, 4] },
            { index: 2, items: [5, 6] },
          ],
          output: captureToPose,
          processChunk: async (chunk) => {
            captureToPose.enqueue([...chunk.items]);
            captureToDistinct.enqueue([`skip_${chunk.index}`]);
          },
          onAfterDrain: () => {
            poseDoneAtCaptureEnd = poseProcessed;
            events.push("capture:done");
            captureToDistinct.close();
            captureToPose.close();
          },
        },
        {
          id: "pose",
          source: poseQueue,
          output: poseToFocus,
          processChunk: async (chunk) => {
            await delay(8);
            poseProcessed += chunk.items.length;
            poseToFocus.enqueue([...chunk.items]);
          },
          onAfterDrain: () => {
            events.push("pose:done");
            poseToFocus.close();
          },
        },
        {
          id: "player_sharp",
          source: focusQueue,
          output: focusToDistinct,
          processChunk: async (chunk) => {
            await delay(6);
            focusToDistinct.enqueue(chunk.items.map((n) => `focus_${n}`));
          },
          onAfterDrain: () => {
            events.push("player_sharp:done");
            focusToDistinct.close();
          },
        },
        {
          id: "distinct",
          source: distinctQueue,
          processChunk: async (chunk) => {
            distinctReceived.push(...chunk.items);
          },
          onAfterDrain: () => {
            events.push("distinct:done");
          },
        },
      ],
      coordinator,
      { channels: [poseQueue, focusQueue, distinctQueue] },
    );

    // Capture finished completely before Pose finished even the first chunk.
    expect(poseDoneAtCaptureEnd).toBe(0);
    expect(events).toEqual([
      "capture:done",
      "pose:done",
      "player_sharp:done",
      "distinct:done",
    ]);
    expect(distinctReceived).toHaveLength(9);
    expect(distinctReceived.filter((item) => item.startsWith("skip_"))).toEqual([
      "skip_0",
      "skip_1",
      "skip_2",
    ]);
    expect(distinctReceived.filter((item) => item.startsWith("focus_"))).toEqual([
      "focus_1",
      "focus_2",
      "focus_3",
      "focus_4",
      "focus_5",
      "focus_6",
    ]);
  });
});


