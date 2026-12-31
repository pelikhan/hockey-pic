import { describe, expect, it } from "vitest";
import { droppedAt, funnelDepth } from "../src/components/filterFunnel";
import { isRejected } from "../src/components/photoPresentation";
import {
  computePreSemanticPriority,
  selectLayer2Candidates,
  selectLayer3VlmCandidates,
  selectPreSiglipCandidates,
  selectRecoveryCandidates,
} from "../src/pipeline/recoveryPlanner";
import { ThumbnailObjectUrlCache } from "../src/pipeline/thumbnailCache";
import type { FramingType, PhotoRecord, RosterCoverageSummary } from "../src/types";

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

  it("spreads bounded recovery across shifts and prioritizes requested framings only for gaps", () => {
    const photos = Array.from({ length: 16 }, (_, i) =>
      makePhoto(`u${i}`, {
        captureTimeMs: i * 1000,
        framingType: i % 2 ? "portrait_closeup" : "whole_body",
        faceEyeScore: i % 2 ? 40 : 82,
      }),
    );
    const missing: RosterCoverageSummary = {
      player: { team: "Sno-King 14UAA", jerseyNumber: "14", playerName: "Maya Chen" },
      selectedCount: 0, missingPortraits: 1, missingBody: 0, candidateCount: 0,
      bestScore: null, bestPhotoId: null, status: "missing",
    };
    expect(selectRecoveryCandidates(photos, [missing], 3).map((p) => p.id)).toEqual(["u1", "u3", "u5"]);
    const body = { ...missing, missingPortraits: 0, missingBody: 1 };
    expect(selectRecoveryCandidates(photos, [body], 8).map((p) => p.layer2?.framingType))
      .toEqual(Array(8).fill("whole_body"));
    expect(selectRecoveryCandidates(photos, [], 8)).toEqual([]);
  });

  it("spaces burst candidates temporally in Layer 2, prioritizes player sharpness, and reserves 10% action-cue slots for SigLIP", () => {
    // 1. Temporal burst spacing: frame 0 (92) and distant frame 5 (88, within 5 pts of frame 1's 91) beat adjacent frame 1
    const burst = Array.from({ length: 6 }, (_, i) => ({
      ...makePhoto(`t${i}`, {
        burstGroupId: "burst_spread",
        captureTimeMs: 1_700_000_000_000 + i * 100,
        sharpness: [92, 91, 84, 83, 82, 88][i],
      }),
      burstIndex: i,
      burstSize: 6,
      layer1: {
        ...makePhoto(`t${i}`).layer1!,
        technicalQuality: [92, 91, 84, 83, 82, 88][i],
      },
    }));
    expect(selectLayer2Candidates(burst, 2, 2).map((p) => p.id)).toEqual(["t0", "t5"]);

    // 2. Pre-semantic priority ranks a tack-sharp skater above a soft/blurry portrait
    const sharpSkater: PhotoRecord = {
      ...makePhoto("sharpSkater", { framingType: "whole_body", eyesVisible: false, faceEyeScore: 30 }),
      layer2: {
        ...makePhoto("sharpSkater").layer2!,
        framingType: "whole_body",
        eyesVisible: false,
        faceEyeScore: 30,
        playerSharpnessScore: 88,
      },
    };
    const softPortrait: PhotoRecord = {
      ...makePhoto("softPortrait", { framingType: "portrait_closeup", eyesVisible: true, faceEyeScore: 86 }),
      layer2: {
        ...makePhoto("softPortrait").layer2!,
        framingType: "portrait_closeup",
        eyesVisible: true,
        faceEyeScore: 86,
        playerSharpnessScore: 48,
      },
    };
    expect(computePreSemanticPriority(sharpSkater)).toBeGreaterThan(computePreSemanticPriority(softPortrait));

    // 3. selectPreSiglipCandidates reserves 10% for genuine-keypoint action cues, filters blurry players, and avoids duplicates
    const genuineKeypoints = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, score: 0.9 }));
    const pool: PhotoRecord[] = Array.from({ length: 18 }, (_, i) => ({
      ...makePhoto(`base${i}`, {
        burstGroupId: `bg_${i}`,
        framingType: "portrait_closeup",
        eyesVisible: true,
        faceEyeScore: 88,
      }),
      layer2: {
        ...makePhoto(`base${i}`).layer2!,
        framingType: "portrait_closeup",
        eyesVisible: true,
        faceEyeScore: 88,
        playerSharpnessScore: 85,
        primaryKeypoints: genuineKeypoints,
      },
    }));
    const shooter: PhotoRecord = {
      ...makePhoto("actionShooter", { burstGroupId: "bg_shoot", framingType: "whole_body", eyesVisible: false, faceEyeScore: 25 }),
      layer2: {
        ...makePhoto("actionShooter").layer2!,
        framingType: "whole_body",
        eyesVisible: false,
        faceEyeScore: 25,
        playerSharpnessScore: 76,
        primaryKeypoints: genuineKeypoints,
        poseScores: {
          onSkates: 80,
          skatingStride: 40,
          shootingReach: 68,
          collision: 15,
          falling: 0,
          flying: 0,
          goalieSave: 0,
          celebration: 10,
        },
      },
    };
    const fakeNoKeypointsCue: PhotoRecord = {
      ...makePhoto("noKpCue", { burstGroupId: "bg_nokp", framingType: "whole_body", eyesVisible: false, faceEyeScore: 20 }),
      layer2: {
        ...makePhoto("noKpCue").layer2!,
        framingType: "whole_body",
        eyesVisible: false,
        faceEyeScore: 20,
        playerSharpnessScore: 75,
        primaryKeypoints: null,
        poseScores: {
          onSkates: 80,
          skatingStride: 20,
          shootingReach: 90,
          collision: 0,
          falling: 0,
          flying: 0,
          goalieSave: 0,
          celebration: 0,
        },
      },
    };
    const blurryShooter: PhotoRecord = {
      ...shooter,
      id: "blurryShooter",
      burstId: "bg_blur",
      layer2: { ...shooter.layer2!, playerSharpnessScore: 32 },
    };

    const selected = selectPreSiglipCandidates(
      [...pool, shooter, fakeNoKeypointsCue, blurryShooter],
      10,
      2,
      { minSharpnessGate: 42 },
    );
    const ids = selected.map((p) => p.id);
    expect(ids).toHaveLength(10);
    expect(new Set(ids).size).toBe(10);
    expect(ids).toContain("actionShooter");
    expect(ids).not.toContain("noKpCue");
    expect(ids).not.toContain("blurryShooter");
  });
});
