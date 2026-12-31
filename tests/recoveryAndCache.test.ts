import { describe, expect, it } from "vitest";
import { droppedAt, funnelDepth } from "../src/components/filterFunnel";
import { isRejected } from "../src/components/photoPresentation";
import {
  selectLayer2Candidates,
  selectLayer3VlmCandidates,
  selectUnderQuotaRecoveryCandidates,
} from "../src/pipeline/recoveryPlanner";
import { ThumbnailObjectUrlCache } from "../src/pipeline/thumbnailCache";
import type { FramingType, PhotoRecord, RosterPlayer } from "../src/types";

function makePhoto(
  id: string,
  opts: Partial<{
    sharpness: number;
    isBlurry: boolean;
    burstGroupId: string;
    captureTimeMs: number;
    eyesVisible: boolean;
    faceEyeScore: number;
    framingType: FramingType;
    jerseyNumber: string | null;
    hasLayer3: boolean;
  }> = {},
): PhotoRecord {
  const sharpness = opts.sharpness ?? 78;
  return {
    id,
    sessionId: "game_1",
    stemKey: `DCIM/101EOS7D/${id}`,
    fileName: `${id}.JPG`,
    rawFileName: null,
    relativePath: `DCIM/101EOS7D/${id}.JPG`,
    fileSize: 5_500_000,
    lastModified: opts.captureTimeMs ?? 1_700_000_000_000,
    fingerprint: `fp_${id}`,
    stageStatus: opts.hasLayer3 ? "layer3_scored" : "layer2_scored",
    burstId: opts.burstGroupId ?? id,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: opts.captureTimeMs ?? 1_700_000_000_000,
      exposureTimeSec: 0.001,
      shutterLabel: "1/1000",
      fNumber: 2.8,
      iso: 3200,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Canon EOS 7D Mark II",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 5472,
      height: 3648,
      sharpnessScore: sharpness,
      globalSharpnessScore: sharpness - 6,
      backgroundBlurRatio: 1.4,
      opticalMotionScore: 72,
      exposureScore: 84,
      technicalQuality: sharpness,
      dHashHex: "0123456789abcdef",
      dominantSwatchHex: "#1b365d",
      isBlurry: opts.isBlurry ?? false,
    },
    layer2: {
      playerCount: 2,
      primarySubjectBox: { x1: 0.25, y1: 0.1, x2: 0.65, y2: 0.92 },
      jerseyCropBox: { x1: 0.28, y1: 0.2, x2: 0.62, y2: 0.6 },
      eyeFocusBox: { x1: 0.38, y1: 0.12, x2: 0.5, y2: 0.22 },
      primaryKeypoints: [],
      faceEyeScore: opts.faceEyeScore ?? 82,
      eyesVisible: opts.eyesVisible ?? true,
      faceOrientation: "frontal",
      poseMovementScore: 80,
      framingType: opts.framingType ?? "whole_body",
      framingScore: 88,
    },
    layer3: opts.hasLayer3
      ? {
          siglipActionScore: 80,
          siglipPortraitScore: 75,
          siglipFramingScore: 85,
          vlmAnalyzed: true,
          detectedPlayers: opts.jerseyNumber
            ? [
                {
                  team: "Sno-King 14UAA",
                  jerseyNumber: opts.jerseyNumber,
                  confidence: 0.9,
                  isPrimary: true,
                },
              ]
            : [],
          actions: ["skating"],
          caption: "Skater driving puck with visible eyes behind cage",
          vlmCoolnessScore: 86,
          vlmFaceEyesVisible: true,
          needsJerseyReview: false,
          modelUsed: "onnx-community/Qwen2-VL-2B-Instruct",
        }
      : null,
    matchedPlayers: opts.jerseyNumber
      ? [
          {
            team: "Sno-King 14UAA",
            jerseyNumber: opts.jerseyNumber,
            playerName: null,
            confidence: 0.9,
            isTargetTeam: true,
            isPrimary: true,
          },
        ]
      : [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 0,
    sharpnessSubScore: sharpness,
    faceEyeSubScore: 82,
    movementSubScore: 80,
    framingSubScore: 88,
    editorialSubScore: 80,
    finalScore: 0,
    globalRank: 1,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  };
}

describe("ThumbnailObjectUrlCache & Funnel Recovery Planner", () => {
  it("evicts oldest non-protected object URLs when capacity is exceeded", () => {
    const revoked: string[] = [];
    let seq = 0;
    const cache = new ThumbnailObjectUrlCache(3, {
      createObjectURL: () => `blob:mock/${++seq}`,
      revokeObjectURL: (u) => revoked.push(u),
    });

    cache.getOrCreate("p1", new Blob(["1"]));
    cache.getOrCreate("p2", new Blob(["2"]));
    cache.getOrCreate("p3", new Blob(["3"]));
    // Protect p1 (e.g. pinned/loupe), so p2 should be evicted when p4 is added
    cache.getOrCreate("p4", new Blob(["4"]), new Set(["p1"]));

    expect(cache.size).toBe(3);
    expect(cache.get("p1")).toBe("blob:mock/1");
    expect(cache.get("p2")).toBeUndefined();
    expect(revoked).toEqual(["blob:mock/2"]);

    cache.clear();
    expect(cache.size).toBe(0);
    expect(revoked).toHaveLength(4);
  });

  it("caps per-burst duplicates in Layer 2/3 candidate selection and prioritizes eyes + framing", () => {
    const burstShots = [
      makePhoto("b1", { burstGroupId: "burst_A", sharpness: 92 }),
      makePhoto("b2", { burstGroupId: "burst_A", sharpness: 90 }),
      makePhoto("b3", { burstGroupId: "burst_A", sharpness: 89 }),
      makePhoto("c1", { burstGroupId: "burst_B", sharpness: 75 }),
      makePhoto("blurry1", { burstGroupId: "burst_C", sharpness: 14, isBlurry: true }),
    ];

    const l2 = selectLayer2Candidates(burstShots, 3, 2);
    expect(l2.map((p) => p.id)).toEqual(["b1", "b2", "c1"]);

    const eyeVsBack = [
      makePhoto("backShot", {
        eyesVisible: false,
        faceEyeScore: 20,
        framingType: "distant_wide",
      }),
      makePhoto("frontPortrait", {
        eyesVisible: true,
        faceEyeScore: 95,
        framingType: "portrait_closeup",
      }),
    ];
    const l3 = selectLayer3VlmCandidates(eyeVsBack, 1, 1);
    expect(l3[0].id).toBe("frontPortrait");

    // A frame that passed Layer 1 sharpness (sharp background) but failed Layer 2 player
    // sharpness (stageStatus = "rejected_blur") must be skipped by Layer 3 & funnel views.
    const backFocusedL2: PhotoRecord = {
      ...makePhoto("backFocused", { sharpness: 92, isBlurry: false }),
      stageStatus: "rejected_blur",
      layer2: {
        ...makePhoto("backFocused").layer2!,
        subjectSharpnessScore: 22,
        subjectBackgroundBlurRatio: 0.45,
      },
    };
    const l3Filtered = selectLayer3VlmCandidates([backFocusedL2, ...eyeVsBack], 3, 2);
    expect(l3Filtered.map((p) => p.id)).not.toContain("backFocused");
    expect(funnelDepth(backFocusedL2)).toBe(3);
    expect(droppedAt(backFocusedL2, "player_sharp")).toBe(true);
    expect(droppedAt(backFocusedL2, "sharp")).toBe(false);
    expect(isRejected(backFocusedL2)).toBe(true);
  });

  it("triggers temporally-spread VLM recovery when any 14UAA player has < 2 photos", () => {
    const roster: RosterPlayer[] = [
      { team: "Sno-King 14UAA", jerseyNumber: "14", playerName: "Maya Chen" },
      { team: "Sno-King 14UAA", jerseyNumber: "88", playerName: "Isla Pinkside" },
    ];
    const photos: PhotoRecord[] = [
      makePhoto("m1", { hasLayer3: true, jerseyNumber: "14", captureTimeMs: 1000 }),
      makePhoto("m2", { hasLayer3: true, jerseyNumber: "14", captureTimeMs: 2000 }),
      // #88 has 0 photos so far; 4 uninspected candidates across different shifts
      makePhoto("u1", { hasLayer3: false, captureTimeMs: 10_000 }),
      makePhoto("u2", { hasLayer3: false, captureTimeMs: 20_000 }),
      makePhoto("u3", { hasLayer3: false, captureTimeMs: 30_000 }),
      makePhoto("u4", { hasLayer3: false, captureTimeMs: 40_000 }),
    ];

    const plan = selectUnderQuotaRecoveryCandidates({
      photos,
      roster,
      idealPerPlayer: 2,
      minimums: { minPortraitsPerPlayer: 0, minBodyPerPlayer: 0 },
      maxRecoveryBatch: 3,
    });
    expect(plan.missingPlayers.map((p) => p.jerseyNumber)).toEqual(["88"]);
    expect(plan.underIdealPlayers.map((p) => p.jerseyNumber)).toEqual(["88"]);
    expect(plan.recoveryCandidates).toHaveLength(3);
  });

  it("looks for portraits when a player has enough photos but no portrait", () => {
    const params = {
      photos: [
        makePhoto("m1", { hasLayer3: true, jerseyNumber: "14" }),
        makePhoto("m2", { hasLayer3: true, jerseyNumber: "14" }),
        ...Array.from({ length: 16 }, (_, i) =>
          makePhoto(`u${i}`, {
            captureTimeMs: i * 1000,
            framingType: i % 2 ? "portrait_closeup" : "whole_body",
            faceEyeScore: i % 2 ? 40 : 82,
          }),
        ),
      ],
      roster: [{ team: "Sno-King 14UAA", jerseyNumber: "14", playerName: "Maya Chen" }],
      idealPerPlayer: 2,
      maxRecoveryBatch: 8,
    };
    const plan = selectUnderQuotaRecoveryCandidates({
      ...params,
      minimums: { minPortraitsPerPlayer: 1, minBodyPerPlayer: 1 },
    });
    expect(plan.missingPlayers).toEqual([]);
    expect(plan.recoveryCandidates.map((p) => p.layer2?.framingType)).toEqual(
      Array(8).fill("portrait_closeup"),
    );
    const withoutPortraits = selectUnderQuotaRecoveryCandidates({
      ...params,
      minimums: { minPortraitsPerPlayer: 0, minBodyPerPlayer: 1 },
    });
    expect(withoutPortraits.recoveryCandidates).toEqual([]);
  });
});
