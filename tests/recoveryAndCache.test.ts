import { describe, expect, it } from "vitest";
import { droppedAt, funnelDepth } from "../src/components/filterFunnel";
import {
  countByFilter, DEFAULT_GALLERY_VIEW, filterAndSortPhotos, isRejected,
} from "../src/components/photoPresentation";
import { generateXmpSidecar, selectPhotosForExportScope } from "../src/lib/exporter";
import { selectGamePortfolio } from "../src/lib/portfolioRanker";
import { assignBursts } from "../src/lib/sdScanner";
import {
  computePreSemanticPriority,
  selectLayer2Candidates,
  selectLayer3VlmCandidates,
  selectPreSiglipCandidates,
  selectRecoveryCandidates,
} from "../src/pipeline/recoveryPlanner";
import { ThumbnailObjectUrlCache } from "../src/pipeline/thumbnailCache";
import {
  DEFAULT_PORTFOLIO_CONFIG, type FramingType, type PhotoRecord, type RosterCoverageSummary,
} from "../src/types";

function makePhoto(
  id: string,
  opts: Partial<{
    sharpness: number;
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
      opticalMotionScore: 72,
      exposureScore: 84,
      technicalQuality: sharpness,
      dHashHex: "0123456789abcdef",
      dominantSwatchHex: "#1b365d",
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

describe("Assigned gallery filter", () => {
  it("counts and shows manual assignments and target-team matches, but not unassigned photos", () => {
    const manual = { ...makePhoto("manual"), manualJerseyNumber: "14" };
    const detected = makePhoto("detected", { jerseyNumber: "7" });
    const opponent = makePhoto("opponent", { jerseyNumber: "14" });
    opponent.matchedPlayers[0]!.isTargetTeam = false;
    const photos = [manual, detected, opponent, makePhoto("unassigned")];
    const view = { ...DEFAULT_GALLERY_VIEW, filter: "assigned" } as const;

    expect(filterAndSortPhotos(photos, view).map((p) => p.id)).toEqual(["manual", "detected"]);
    expect(countByFilter(photos).assigned).toBe(2);

    const player = "sno-king 14uaa::14";
    expect(filterAndSortPhotos(photos, { ...view, player }).map((p) => p.id)).toEqual(["manual"]);
    expect(countByFilter(photos, player).assigned).toBe(1);
    expect(countByFilter(photos, "unassigned").assigned).toBe(0);
  });
});

describe("Off balance", () => {
  function slip(id: string, injury = 5, foul = 5) {
    const photo = makePhoto(id, { hasLayer3: true, jerseyNumber: "9" });
    photo.layer2!.candidatePoses = [{
      detectionIndex: 1, score: 0.85, box: { x1: 0.1, x2: 0.5, y1: 0.5, y2: 0.7 },
      offBalance: { kind: "airborne", score: 85, possibleContact: false },
    }];
    photo.layer3!.siglipMoments = {
      effortScore: 20, goalieSaveScore: 10, netActionScore: 5, reactionScore: 5,
      offBalance: { lossOfControl: 81, injury, foul },
    };
    photo.finalScore = 95;
    return photo;
  }

  it("requires both pose and scene evidence, even for favorites and later jersey reads", () => {
    const controlled = slip("controlled");
    controlled.layer3!.siglipMoments!.offBalance!.lossOfControl = 21;
    const save = slip("save");
    save.layer3!.actions = ["goalie_save"];
    const contact = slip("contact");
    contact.layer2!.candidatePoses![0].offBalance!.possibleContact = true;
    const fallback = slip("fallback");
    fallback.layer3!.siglipFallbackReason = "pixel estimate";
    const rejected = slip("rejected");
    rejected.operatorDecision = "reject";
    const photos = [
      slip("clean"), controlled, save, contact, fallback, rejected, makePhoto("ordinary"),
      slip("injury", 78), slip("foul", 5, 85), slip("uncertain", 35),
    ];
    expect(countByFilter(photos).off_balance).toBe(1);
    const view = { ...DEFAULT_GALLERY_VIEW, filter: "off_balance", query: "airborne" } as const;
    expect(filterAndSortPhotos(photos, view).map((p) => p.id)).toEqual(["clean"]);
    expect(countByFilter([slip("foul-boundary-pass", 5, 80), slip("foul-boundary-block", 5, 81)]).off_balance).toBe(1);
    photos[0].operatorDecision = "pick";
    photos[0].layer3!.caption = "A player is tripped from behind.";
    expect(filterAndSortPhotos(photos, view)).toEqual([]);
  });

  it("withholds concerning or unassessed falls from roster picks and alternates without overriding a favorite", () => {
    const unscored = slip("unscored");
    unscored.layer3 = null;
    const favorite = slip("favorite", 5, 85);
    favorite.operatorDecision = "pick";
    const ranked = selectGamePortfolio(
      [slip("injury", 80), slip("foul", 5, 85), unscored],
      [{ jerseyNumber: "9", playerName: "Sample", team: "Sno-King 14UAA" }],
      DEFAULT_PORTFOLIO_CONFIG, "Sno-King 14UAA",
    );
    expect(ranked.selectedPhotos).toEqual([]);
    expect(ranked.rosterCoverage[0].candidateCount).toBe(0);
    expect(selectPhotosForExportScope(ranked.photos, "selected_plus_alternates")).toEqual([]);
    expect(generateXmpSidecar(ranked.photos[0])).toContain('xmp:Rating="1"');
    const manual = selectGamePortfolio([favorite, slip("clean")], [], DEFAULT_PORTFOLIO_CONFIG, "");
    expect(manual.selectedPhotos.map((p) => p.id)).toEqual(["favorite", "clean"]);
    expect(countByFilter(manual.photos).off_balance).toBe(1);
  });
});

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

  it("ignores prior burst groups for pose, then spreads semantic checks across bursts", () => {
    const burstShots = [
      makePhoto("b1", { burstGroupId: "burst_A", sharpness: 92 }),
      makePhoto("b2", { burstGroupId: "burst_A", sharpness: 90 }),
      makePhoto("b3", { burstGroupId: "burst_A", sharpness: 89 }),
      makePhoto("c1", { burstGroupId: "burst_B", sharpness: 75 }),
    ];

    const l2 = selectLayer2Candidates(burstShots, 3);
    expect(l2.map((p) => p.id)).toEqual(["b1", "b2", "b3"]);
    expect(selectLayer3VlmCandidates(burstShots, 3, 2).map((p) => p.id)).toEqual(["b1", "b2", "c1"]);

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

    // A back-focused player must be skipped by Layer 3 and dropped before Distinct.
    const backFocusedL2: PhotoRecord = {
      ...makePhoto("backFocused", { sharpness: 92 }),
      stageStatus: "rejected_blur",
      layer2: {
        ...makePhoto("backFocused").layer2!,
        subjectSharpnessScore: 22,
        subjectBackgroundBlurRatio: 0.45,
      },
    };
    const l3Filtered = selectLayer3VlmCandidates([backFocusedL2, ...eyeVsBack], 3, 2);
    expect(l3Filtered.map((p) => p.id)).not.toContain("backFocused");
    expect(funnelDepth(backFocusedL2)).toBe(1);
    expect(droppedAt(backFocusedL2, "player_sharp")).toBe(true);
    expect(droppedAt(backFocusedL2, "distinct")).toBe(false);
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

  it("spaces burst survivors temporally in assignBursts, prioritizes player sharpness, and reserves 10% action-cue slots for SigLIP", () => {
    // 1. Distinct burst selection: distant frame 5 (88, distinct portrait framing) survives as slot 2 over adjacent frame 1 (91)
    const focuses = [92, 91, 84, 83, 82, 88];
    const burst = focuses.map((focus, i) => ({
      ...makePhoto(`t${i}`, {
        captureTimeMs: 1_700_000_000_000 + i * 100,
        sharpness: focus,
        framingType: i === 5 ? "portrait_closeup" : "whole_body",
      }),
      layer2: {
        ...makePhoto(`t${i}`, { framingType: i === 5 ? "portrait_closeup" : "whole_body" }).layer2!,
        playerSharpnessScore: focus,
      },
    }));
    const bursted = assignBursts(burst, 450, 14, 2);
    expect(bursted.filter((p) => p.stageStatus !== "burst_duplicate").map((p) => p.id)).toEqual(["t0", "t5"]);
    expect(bursted.find((p) => p.id === "t0")?.isBurstLeader).toBe(true);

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

    const fall = makePhoto("fall", { eyesVisible: false, faceEyeScore: 10 });
    fall.layer2 = {
      ...fall.layer2!, primaryKeypoints: genuineKeypoints, playerSharpnessScore: 70,
      poseScores: { ...shooter.layer2!.poseScores!, shootingReach: 0, falling: 80 },
      candidatePoses: [{
        detectionIndex: 0, score: 0.92, box: fall.layer2!.primarySubjectBox!,
        offBalance: { kind: "fall", score: 80, possibleContact: false },
      }],
    };
    const reserved = selectPreSiglipCandidates([...pool, fall], 10);
    expect(reserved).toHaveLength(10);
    expect(reserved).toContain(fall);
    fall.layer2.candidatePoses![0].offBalance!.possibleContact = true;
    expect(selectPreSiglipCandidates([...pool, fall], 10)).not.toContain(fall);
  });
});
