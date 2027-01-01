import { describe, expect, it, vi } from "vitest";
import {
  DEFAULT_BURST_IDENTITY_LIMITS,
  classifyRead,
  runBurstIdentity,
  type BurstIdentityRecognizer,
} from "../src/lib/burstIdentity";
import { maxSoftmaxProbability, readJerseyTargets } from "../src/lib/jerseyReader";
import { JerseyReaderUnavailableError } from "../src/lib/jerseyReaderError";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import type {
  BoundingBoxNormalized,
  JerseyColor,
  JerseyReadTarget,
  Keypoint2D,
  PhotoRecord,
} from "../src/types";

const MODEL = "test/jersey-reader";
const T0 = 1_700_000_000_000;

/** Upright skater facing away from the camera inside `box`. */
function awayKeypoints(box: BoundingBoxNormalized): Keypoint2D[] {
  const w = box.x2 - box.x1;
  const h = box.y2 - box.y1;
  const at = (fx: number, fy: number, score: number) => ({ x: box.x1 + w * fx, y: box.y1 + h * fy, score });
  return [
    at(0.5, 0.08, 0.05), at(0.45, 0.06, 0.05), at(0.55, 0.06, 0.05), at(0.4, 0.08, 0.2), at(0.6, 0.08, 0.2),
    at(0.3, 0.22, 0.92), at(0.7, 0.22, 0.92), at(0.22, 0.4, 0.85), at(0.78, 0.4, 0.85),
    at(0.2, 0.55, 0.8), at(0.8, 0.55, 0.8), at(0.36, 0.58, 0.9), at(0.64, 0.58, 0.9),
    at(0.34, 0.78, 0.85), at(0.66, 0.78, 0.85), at(0.33, 0.97, 0.8), at(0.67, 0.97, 0.8),
  ];
}

interface Player {
  box: BoundingBoxNormalized;
  jersey: JerseyColor | null;
}

const LEFT = (dx = 0): BoundingBoxNormalized => ({ x1: 0.1 + dx, y1: 0.1, x2: 0.35 + dx, y2: 0.9 });
const RIGHT = (dx = 0): BoundingBoxNormalized => ({ x1: 0.6 + dx, y1: 0.1, x2: 0.85 + dx, y2: 0.9 });

function frame(
  id: string,
  ms: number,
  players: Player[],
  overrides: Partial<PhotoRecord> = {},
): PhotoRecord {
  const photo = buildInitialPhotoRecord(
    { id, fileName: `${id}.JPG`, stemKey: id, relativePath: `${id}.JPG`, lastModified: ms, fileSize: 1 },
    "card",
  );
  const [primary, ...others] = players;
  photo.learningGameId = "game-1";
  photo.exif = { ...photo.exif, captureTimeMs: ms };
  photo.layer2 = {
    playerCount: players.length,
    primarySubjectBox: primary?.box ?? null,
    jerseyCropBox: null,
    eyeFocusBox: null,
    primaryKeypoints: primary ? awayKeypoints(primary.box) : null,
    jerseyColor: primary?.jersey ?? null,
    playerSharpnessScore: 80,
    candidatePoses: others.map((p, i) => ({
      detectionIndex: i + 1,
      box: p.box,
      score: 0.9,
      keypoints: awayKeypoints(p.box),
      jerseyColor: p.jersey,
    })),
    faceEyeScore: 0,
    eyesVisible: false,
    faceOrientation: "away",
    poseMovementScore: 50,
    framingType: "whole_body",
    framingScore: 70,
  };
  return { ...photo, ...overrides };
}

/** Reads the number assigned to the left or right player of each photo. */
function recognizer(
  table: Record<string, { left?: [string, number]; right?: [string, number] }>,
): BurstIdentityRecognizer & ReturnType<typeof vi.fn> {
  return vi.fn(async (photo: PhotoRecord, targets: JerseyReadTarget[]) =>
    targets.map((target) => {
      const side = target.box.x1 < 0.5 ? "left" : "right";
      const entry = table[photo.id]?.[side];
      return {
        observationKey: target.observationKey,
        reads: entry
          ? [{ cacheKey: target.cacheKey, kind: "back_number" as const, text: entry[0], confidence: entry[1], roiConfidence: 0.9 }]
          : [],
      };
    }),
  ) as never;
}

function run(bursts: PhotoRecord[][], recognize: BurstIdentityRecognizer, limits = {}) {
  return runBurstIdentity({
    bursts,
    gameKeyOf: (p) => p.learningGameId ?? p.sessionId,
    modelId: MODEL,
    recognize,
    signal: new AbortController().signal,
    limits,
  });
}

function observationsOf(result: Awaited<ReturnType<typeof run>>, photoId: string) {
  return result.shadows.get(photoId)?.observations ?? [];
}

describe("Burst Player Identification", () => {
  it("learns a number from two confident reads and propagates it to every frame of the tracklet, including rejected ones", async () => {
    const burst = [
      frame("a0", T0, [{ box: LEFT(), jersey: "white" }]),
      frame("a1", T0 + 100, [{ box: LEFT(0.01), jersey: "white" }], { operatorDecision: "reject" }),
      frame("a2", T0 + 200, [{ box: LEFT(0.02), jersey: "white" }], { stageStatus: "rejected_blur" }),
    ];
    const recognize = recognizer({ a0: { left: ["17", 0.97] }, a1: { left: ["17", 0.93] } });

    const result = await run([burst], recognize);

    expect(result.summary.roster).toEqual([{ team: "white", jerseyNumbers: ["17"] }]);
    const byPhoto = Object.fromEntries(burst.map((p) => [p.id, observationsOf(result, p.id)[0]]));
    expect(Object.values(byPhoto).map((o) => o?.suggestedNumber)).toEqual(["17", "17", "17"]);
    expect(Object.values(byPhoto).map((o) => o?.state)).toEqual(["confirmed", "confirmed", "confirmed"]);
    expect(byPhoto.a0?.provenance).toBe("direct");
    expect(byPhoto.a2?.provenance).toBe("inferred");
    expect(new Set(Object.values(byPhoto).map((o) => o?.trackletKey)).size).toBe(1);
    // Bounded: only the most legible observations of the tracklet are read.
    const targets = recognize.mock.calls.flatMap((call) => call[1]);
    expect(targets).toHaveLength(DEFAULT_BURST_IDENTITY_LIMITS.readsPerTracklet);
    // Shadow only: identity and decision fields stay untouched.
    for (const photo of burst) {
      expect(photo.matchedPlayers).toEqual([]);
      expect(photo.manualJerseyNumber).toBeNull();
    }
  });

  it("keeps lone reads unconfirmed until enough tracklets of the same game and team corroborate them", async () => {
    const first = [
      frame("b0", T0, [{ box: LEFT(), jersey: "color" }]),
      frame("b1", T0 + 100, [{ box: LEFT(0.01), jersey: "color" }]),
    ];
    const single = await run([first], recognizer({ b0: { left: ["9", 0.95] } }));
    expect(single.summary.roster).toEqual([]);
    expect(observationsOf(single, "b0")[0]).toMatchObject({ state: "read", suggestedNumber: null, provenance: null });

    const later = [
      frame("c0", T0 + 60_000, [{ box: LEFT(), jersey: "color" }]),
      frame("c1", T0 + 60_100, [{ box: LEFT(0.01), jersey: "color" }]),
    ];
    const third = [frame("m0", T0 + 120_000, [{ box: LEFT(), jersey: "color" }])];
    const otherGame = [
      frame("d0", T0 + 9_000_000, [{ box: LEFT(), jersey: "color" }], { learningGameId: "game-2" }),
    ];
    const table = { b0: { left: ["9", 0.95] }, c1: { left: ["9", 0.9] }, d0: { left: ["9", 0.96] } } as const;
    const two = await run([first, later, otherGame], recognizer(table as never));
    expect(two.roster.get("game-1")).toEqual([]);

    const both = await run(
      [first, later, third, otherGame],
      recognizer({ ...table, m0: { left: ["9", 0.92] } } as never),
    );
    expect(both.roster.get("game-1")).toEqual([
      expect.objectContaining({ team: "color", jerseyNumber: "9", tracklets: 3 }),
    ]);
    expect(observationsOf(both, "b1")[0]?.suggestedNumber).toBe("9");
    expect(observationsOf(both, "c0")[0]?.suggestedNumber).toBe("9");
    // The list never crosses games: a lone read in game 2 stays unconfirmed.
    expect(both.roster.get("game-2")).toEqual([]);
    expect(observationsOf(both, "d0")[0]?.suggestedNumber).toBeNull();
  });

  it("abstains on contradictory, weak and partial reads and never learns them", async () => {
    const conflicted = [
      frame("e0", T0, [{ box: LEFT(), jersey: "white" }]),
      frame("e1", T0 + 100, [{ box: LEFT(0.01), jersey: "white" }]),
    ];
    const weak = [
      frame("f0", T0 + 30_000, [{ box: LEFT(), jersey: "white" }]),
      frame("f1", T0 + 30_100, [{ box: LEFT(0.01), jersey: "white" }]),
    ];
    const result = await run(
      [conflicted, weak],
      recognizer({
        e0: { left: ["17", 0.97] },
        e1: { left: ["11", 0.96] },
        f0: { left: ["4", 0.6] },
        f1: { left: ["4 7", 0.95] },
      }),
    );
    expect(result.summary.roster).toEqual([]);
    expect(observationsOf(result, "e0")[0]).toMatchObject({ state: "conflict", suggestedNumber: null, detail: "11/17" });
    expect(observationsOf(result, "f0")[0]).toMatchObject({ state: "partial", suggestedNumber: null });
    expect(result.summary.conflicts).toBe(1);
    expect(classifyRead({ text: "CCM", confidence: 0.99, roiConfidence: 0.9 })).toBeNull();
  });

  it("uses sleeve reads only to support an agreeing back-number read", async () => {
    const burst = [
      frame("n0", T0, [{ box: LEFT(), jersey: "white" }]),
      frame("n1", T0 + 100, [{ box: LEFT(0.01), jersey: "white" }]),
    ];
    const sleeve = (photoId: string, text: string) => ({ observationKey: "", photoId, text });
    const reads = [sleeve("n0", "2"), sleeve("n1", "2")];
    const sleeveOnly: BurstIdentityRecognizer = async (photo, targets) => targets.map((target) => ({
      observationKey: target.observationKey,
      reads: reads.filter((r) => r.photoId === photo.id).map((r) => ({
        cacheKey: target.cacheKey, kind: "left_sleeve" as const, text: r.text, confidence: 0.97, roiConfidence: 0.9,
      })),
    }));
    const alone = await run([burst], sleeveOnly);
    expect(alone.summary.roster).toEqual([]);
    expect(observationsOf(alone, "n0")[0]).toMatchObject({ state: "partial", suggestedNumber: null });

    const backAndSleeve: BurstIdentityRecognizer = async (photo, targets) => targets.map((target) => ({
      observationKey: target.observationKey,
      reads: [
        ...(photo.id === "n0"
          ? [{ cacheKey: target.cacheKey, kind: "back_number" as const, text: "2", confidence: 0.95, roiConfidence: 0.9 }]
          : []),
        { cacheKey: target.cacheKey, kind: "left_sleeve" as const, text: "2", confidence: 0.97, roiConfidence: 0.9 },
      ],
    }));
    const supported = await run([burst], backAndSleeve);
    expect(supported.summary.roster).toEqual([{ team: "white", jerseyNumbers: ["2"] }]);
    expect(observationsOf(supported, "n1")[0]).toMatchObject({ suggestedNumber: "2", provenance: "direct" });
  });

  it("blocks the same number for two teammates visible in one frame", async () => {
    const burst = [
      frame("g0", T0, [{ box: LEFT(), jersey: "white" }, { box: RIGHT(), jersey: "white" }]),
      frame("g1", T0 + 100, [{ box: LEFT(0.01), jersey: "white" }, { box: RIGHT(0.01), jersey: "white" }]),
    ];
    const result = await run(
      [burst],
      recognizer({ g0: { left: ["8", 0.97], right: ["8", 0.95] }, g1: { left: ["8", 0.96], right: ["8", 0.93] } }),
    );
    const observations = observationsOf(result, "g0");
    expect(observations).toHaveLength(2);
    expect(observations.every((o) => o.state === "conflict" && o.suggestedNumber === null)).toBe(true);
    expect(new Set(observations.map((o) => o.trackletKey)).size).toBe(2);
  });

  it("reuses cached reads on a rerun without decoding photos again", async () => {
    const burst = [
      frame("h0", T0, [{ box: LEFT(), jersey: "white" }]),
      frame("h1", T0 + 100, [{ box: LEFT(0.01), jersey: "white" }]),
    ];
    const first = await run([burst], recognizer({ h0: { left: ["22", 0.97] }, h1: { left: ["22", 0.9] } }));
    const rerun = burst.map((p) => ({ ...p, burstIdentity: first.shadows.get(p.id) }));
    const recognize = recognizer({});

    const second = await run([rerun], recognize);

    expect(recognize).not.toHaveBeenCalled();
    expect(second.summary).toMatchObject({ photosRead: 0, cachedPhotos: 2 });
    expect(observationsOf(second, "h1")[0]?.suggestedNumber).toBe("22");

    // A different model invalidates the cache.
    const otherModel = await runBurstIdentity({
      bursts: [rerun],
      gameKeyOf: () => "game-1",
      modelId: "other/model",
      recognize,
      signal: new AbortController().signal,
    });
    expect(recognize).toHaveBeenCalledTimes(2);
    expect(otherModel.summary.cachedPhotos).toBe(0);
  });

  it("skips fallback poses and unmeasured teams, bounds decoded photos and stops after repeated photo failures", async () => {
    const fallback = frame("i0", T0, [{ box: LEFT(), jersey: "white" }]);
    fallback.layer2 = { ...fallback.layer2!, fallbackReason: "pose model unavailable" };
    const mixed = [
      frame("j0", T0 + 10_000, [{ box: LEFT(), jersey: null }]),
      frame("j1", T0 + 10_100, [{ box: LEFT(0.01), jersey: null }]),
    ];
    const none = await run([[fallback], mixed], recognizer({}));
    expect(none.shadows.has("i0")).toBe(false);
    expect(observationsOf(none, "j0")[0]).toMatchObject({ team: null, state: "unknown" });
    expect(none.summary.photosRead).toBe(0);

    const many = Array.from({ length: 6 }, (_, i) => [frame(`k${i}`, T0 + i * 20_000, [{ box: LEFT(), jersey: "white" }])]);
    const bounded = await run(many, recognizer({}), { maxPhotosPerRun: 2 });
    expect(bounded.summary.photosRead).toBe(2);

    const failing = vi.fn(async () => {
      throw new Error("Could not decode the preview.");
    });
    const stopped = await run(many, failing);
    expect(failing).toHaveBeenCalledTimes(3);
    expect(stopped.summary.stoppedReason).toBe("Several photos could not be read.");
    expect(stopped.summary.failedPhotos).toBe(3);
  });

  it("stops on a reader timeout without losing completed reads or caching the failure", async () => {
    const bursts = Array.from({ length: 4 }, (_, i) => [
      frame(`timeout${i}`, T0 + i * 20_000, [{ box: LEFT(), jersey: "white" }]),
    ]);
    const recognize = recognizer({ timeout0: { left: ["22", 0.95] } });
    const result = await run(bursts, (photo, targets, signal) => {
      if (photo.id === "timeout1") {
        throw new JerseyReaderUnavailableError("timed_out", new Error("Worker request timed out"));
      }
      return recognize(photo, targets, signal);
    });
    expect(result.summary).toMatchObject({ photosRead: 1, failedPhotos: 1, stoppedReason: "The jersey reader timed out." });
    expect(result.shadows.get("timeout0")?.reads).toEqual([expect.objectContaining({ text: "22" })]);
    expect(result.shadows.get("timeout1")?.reads).toEqual([]);

    const rerun = bursts.map((burst) => burst.map((photo) => ({ ...photo, burstIdentity: result.shadows.get(photo.id) })));
    const readAgain = recognizer({});
    const recovered = await run(rerun, readAgain);
    expect(readAgain.mock.calls.map(([photo]) => photo.id)).toEqual(["timeout1", "timeout2", "timeout3"]);
    expect(recovered.summary).toMatchObject({ cachedPhotos: 1, photosRead: 3, failedPhotos: 0 });
  });

  it("rethrows cancellation", async () => {
    const controller = new AbortController();
    const burst = [frame("l0", T0, [{ box: LEFT(), jersey: "white" }])];
    const recognize = vi.fn(async () => {
      controller.abort();
      throw new DOMException("aborted", "AbortError");
    });
    await expect(runBurstIdentity({
      bursts: [burst],
      gameKeyOf: () => "g",
      modelId: MODEL,
      recognize,
      signal: controller.signal,
    })).rejects.toThrow(/aborted/);
  });
});

describe("jersey reader", () => {
  it("measures the greedy token probability from logits", () => {
    expect(maxSoftmaxProbability({ data: new Float32Array([0, 0, 0, 0]), dims: [1, 4] })).toBeCloseTo(0.25);
    expect(maxSoftmaxProbability({ data: new Float32Array([10, 0, 0]), dims: [1, 3] })).toBeGreaterThan(0.99);
  });

  it("reads rectified pose-guided digit crops for each target", async () => {
    const width = 600;
    const height = 400;
    const rgba = new Uint8ClampedArray(width * height * 4).fill(128);
    const box = LEFT();
    const decode = vi.fn(async () => ({ text: " 17 ", confidence: 0.9 }));
    const results = await readJerseyTargets(
      rgba,
      width,
      height,
      [{ observationKey: "o1", cacheKey: "c1", box, keypoints: awayKeypoints(box), maxCrops: 2 }],
      decode,
    );
    expect(results).toHaveLength(1);
    expect(results[0]!.reads.length).toBeGreaterThan(0);
    expect(results[0]!.reads.length).toBeLessThanOrEqual(2);
    expect(results[0]!.reads[0]).toMatchObject({ cacheKey: "c1", kind: "back_number", text: "17", confidence: 0.9 });
  });
});
