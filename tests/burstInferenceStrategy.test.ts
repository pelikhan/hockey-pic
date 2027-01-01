import { describe, expect, it } from "vitest";
import {
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type PhotoRecord,
} from "../src/types";
import { reconstructBursts } from "../src/lib/burstReconstruction";
import {
  composeMosaicRgb,
  extractBoundedCropRgb,
  MAX_MOSAIC_CANVAS_PX,
  planBurstWindows,
  planSubjectNormalizedCrop,
  type RgbImageBuffer,
} from "../src/lib/burstMosaic";
import {
  applyStrategyOutcomesToPhotos,
  DEFAULT_EVALUATION_STRATEGIES,
  executeBurstInferenceStrategy,
  scoreAdaptiveRefinementTriggers,
  type ActionInferenceBackend,
  type BurstInferenceStrategyConfig,
} from "../src/lib/burstInferenceStrategy";
import {
  evaluateBurstInferenceStrategies,
  formatBurstInferenceMarkdownReport,
  type GameEvaluationDataset,
} from "../src/lib/burstInferenceEval";
import type { SiglipZeroShotScores } from "../src/lib/inferenceStack";
import { evaluateOffBalance } from "../src/lib/offBalance";
import { runBurstAwareActionPass } from "../src/pipeline/burstActionRunner";

function makeSolidRgb(width: number, height: number, r: number, g: number, b: number): RgbImageBuffer {
  const data = new Uint8ClampedArray(width * height * 3);
  for (let i = 0; i < data.length; i += 3) {
    data[i] = r;
    data[i + 1] = g;
    data[i + 2] = b;
  }
  return { width, height, data };
}

interface SyntheticFrameSpec {
  id: string;
  captureTimeMs: number;
  burstId: string;
  burstIndex: number;
  burstSize: number;
  archetype:
    | "shooting_reach"
    | "goalie_save"
    | "celebration"
    | "collision"
    | "falling"
    | "skating_stride"
    | "gliding_upright"
    | "portrait_upper";
  framing: PhotoRecord["layer2"] extends infer L
    ? L extends { framingType: infer F }
      ? F
      : never
    : never;
  playerCount: number;
  subjectBox: { x1: number; y1: number; x2: number; y2: number } | null;
  actionScore: number;
  effortScore: number;
  goalieScore?: number;
  reactionScore?: number;
  injuryScore?: number;
  foulScore?: number;
  hasOffBalanceCue?: boolean;
  operatorPick?: boolean;
  isGroup?: boolean;
  isPanoramic?: boolean;
  color: [number, number, number];
}

function buildSyntheticPhoto(spec: SyntheticFrameSpec): PhotoRecord {
  return {
    id: spec.id,
    sessionId: "synthetic-game",
    stemKey: spec.id,
    fileName: `${spec.id}.jpg`,
    rawFileName: null,
    relativePath: `synthetic/${spec.id}.jpg`,
    fingerprint: `fp-${spec.id}`,
    fileSize: 2_000_000,
    lastModified: spec.captureTimeMs,
    stageStatus: "layer2_scored",
    burstId: spec.burstId,
    burstIndex: spec.burstIndex,
    burstSize: spec.burstSize,
    isBurstLeader: spec.burstIndex === 0,
    exif: {
      captureTimeMs: spec.captureTimeMs,
      captureTime: {
        timestampMs: spec.captureTimeMs,
        source: "exif_original",
        precisionMs: 10,
        confidence: "high",
      },
      exposureTimeSec: 1 / 1000,
      shutterLabel: "1/1000s",
      fNumber: 2.8,
      iso: 1600,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Synthetic",
      width: 1920,
      height: 1280,
    },
    layer1: {
      width: 640,
      height: 426,
      opticalMotionScore: 62,
      exposureScore: 80,
      technicalQuality: 82,
      dHashHex: "0000000000000000",
      dominantSwatchHex: "#1c4a8a",
    },
    layer2: {
      playerCount: spec.playerCount,
      framingType: spec.framing,
      eyesVisible: true,
      faceEyeScore: 82,
      faceOrientation: "frontal",
      poseMovementScore: spec.actionScore,
      framingScore: 84,
      poseArchetype: spec.archetype,
      poseScores: {
        onSkates: spec.archetype === "falling" ? 18 : 82,
        flying: spec.archetype === "falling" ? 72 : 12,
        falling: spec.archetype === "falling" ? 82 : 10,
        celebration: spec.archetype === "celebration" ? 86 : 10,
        goalieSave: spec.archetype === "goalie_save" ? 88 : 10,
        collision: spec.archetype === "collision" ? 78 : 12,
        shootingReach: spec.archetype === "shooting_reach" ? 85 : 15,
        skatingStride: spec.archetype === "skating_stride" ? 74 : 25,
      },
      primarySubjectBox: spec.subjectBox,
      eyeFocusBox: spec.subjectBox,
      primaryKeypoints: Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.45, score: 0.85 })),
      candidatePoses: spec.subjectBox
        ? [
            {
              detectionIndex: 0,
              box: spec.subjectBox,
              score: 0.92,
              ...(spec.hasOffBalanceCue
                ? {
                    offBalance: {
                      kind: "fall" as const,
                      score: 80,
                      possibleContact: false,
                    },
                  }
                : {}),
            },
          ]
        : [],
      jerseyCropBox: spec.subjectBox,
      subjectSharpnessScore: 80,
      playerSharpnessScore: 80,
      playerFocusQuality: "sharp",
      ...(spec.isGroup && spec.subjectBox
        ? {
            groupInteraction: {
              schemaVersion: 1 as const,
              confirmationState: "confirmed" as const,
              subjects: [
                {
                  subjectId: "p1",
                  role: "primary" as const,
                  detectionIndex: 0,
                  box: spec.subjectBox,
                  eyeFocusBox: null,
                  jerseyCropBox: null,
                  keypoints: Array.from({ length: 17 }, () => ({ x: 0.4, y: 0.45, score: 0.85 })),
                  refinedWithVitPose: false,
                  sharpness: {
                    headSharpness: 84,
                    torsoSharpness: 82,
                    playerSharpness: 84,
                    focusQuality: "sharp" as const,
                    blurRatio: 1.5,
                  },
                  visibility: {
                    visibleKeypoints: 17,
                    headVisible: true,
                    torsoVisible: true,
                    eyesVisible: true,
                    faceOrientation: "frontal" as const,
                    borderClipped: false,
                    edgeClippedSides: [],
                  },
                  prominence: {
                    heightRatio: 0.65,
                    areaRatio: 0.16,
                    centerDistance: 0.1,
                    poseScore: 0.9,
                  },
                  team: {
                    jerseyColor: "color" as const,
                    affiliation: "same_team" as const,
                    confidence: 0.85,
                  },
                  participation: {
                    score: 0.88,
                    facingPartner: true,
                    armsRaised: true,
                    leaningIn: true,
                  },
                },
                {
                  subjectId: "p2",
                  role: "secondary" as const,
                  detectionIndex: 1,
                  box: {
                    x1: Math.min(0.85, spec.subjectBox.x1 + 0.14),
                    y1: spec.subjectBox.y1,
                    x2: Math.min(0.98, spec.subjectBox.x2 + 0.14),
                    y2: spec.subjectBox.y2,
                  },
                  eyeFocusBox: null,
                  jerseyCropBox: null,
                  keypoints: Array.from({ length: 17 }, () => ({ x: 0.6, y: 0.45, score: 0.85 })),
                  refinedWithVitPose: false,
                  sharpness: {
                    headSharpness: 82,
                    torsoSharpness: 80,
                    playerSharpness: 82,
                    focusQuality: "sharp" as const,
                    blurRatio: 1.4,
                  },
                  visibility: {
                    visibleKeypoints: 17,
                    headVisible: true,
                    torsoVisible: true,
                    eyesVisible: true,
                    faceOrientation: "frontal" as const,
                    borderClipped: false,
                    edgeClippedSides: [],
                  },
                  prominence: {
                    heightRatio: 0.62,
                    areaRatio: 0.15,
                    centerDistance: 0.12,
                    poseScore: 0.85,
                  },
                  team: {
                    jerseyColor: "color" as const,
                    affiliation: "same_team" as const,
                    confidence: 0.85,
                  },
                  participation: {
                    score: 0.84,
                    facingPartner: true,
                    armsRaised: true,
                    leaningIn: true,
                  },
                },
              ] as unknown as NonNullable<NonNullable<PhotoRecord["layer2"]>["groupInteraction"]>["subjects"],
              candidateCount: 2,
              refereeCount: 0,
              primaryCategory: "group_celebration" as const,
              categories: [],
              interactionConfidence: 0.86,
              geometry: {
                centerDistance: 0.25,
                unionBox: spec.subjectBox,
                heightRatio: 0.95,
                overlapIoU: 0.08,
              },
              sharpness: {
                primarySharpness: 84,
                secondarySharpness: 82,
                minSharpness: 82,
                sharpnessSpread: 2,
              },
              sameTeamConfirmedCount: 2,
              opponentCount: 0,
              unknownTeamCount: 0,
              groupInteractionScore: 84,
              appliedRankingBonus: 4.5,
              explanationTags: ["celebration_cluster"],
            } as unknown as NonNullable<NonNullable<PhotoRecord["layer2"]>["groupInteraction"]>,
          }
        : {}),
      fallbackReason: undefined,
    },
    layer3: null,
    panoramicAction: spec.isPanoramic
      ? {
          version: 1,
          isCandidate: true,
          type: "shot_on_goal" as const,
          confidence: 0.85,
          phase: "release" as const,
          phaseConfidence: 0.82,
          perspective: "offensive" as const,
          shooter: {
            role: "shooter" as const,
            box: { x1: 0.08, y1: 0.28, x2: 0.26, y2: 0.8 },
            confidence: 0.9,
            source: "pose_geometry" as const,
          },
          goalie: {
            role: "goalie" as const,
            box: { x1: 0.72, y1: 0.3, x2: 0.9, y2: 0.78 },
            confidence: 0.88,
            source: "pose_geometry" as const,
          },
          goalStructure: {
            role: "goal_structure" as const,
            box: { x1: 0.78, y1: 0.3, x2: 0.94, y2: 0.78 },
            confidence: 0.86,
            source: "color_geometry" as const,
          },
          puck: null,
          corridor: {
            bounds: { x1: 0.08, y1: 0.25, x2: 0.92, y2: 0.82 },
            start: { x: 0.17, y: 0.54 },
            end: { x: 0.81, y: 0.54 },
            playDirection: 1 as const,
            horizontalSpan: 0.64,
            slopeRatio: 0,
            defenderIndices: [],
            openIceRatio: 0.72,
            corridorQualityScore: 84,
          },
          hiResVerified: false,
        }
      : null,
    matchedPlayers: [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: spec.operatorPick ? "pick" : "auto",
    starRating: 0,
    sharpnessSubScore: 80,
    faceEyeSubScore: 78,
    movementSubScore: spec.actionScore,
    framingSubScore: 82,
    editorialSubScore: 75,
    finalScore: 75,
    globalRank: 1,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  };
}

function buildSyntheticGames(): {
  datasets: GameEvaluationDataset[];
  backend: ActionInferenceBackend;
} {
  const frameSpecs = new Map<string, SyntheticFrameSpec>();
  const datasets: GameEvaluationDataset[] = [];

  for (let g = 1; g <= 3; g += 1) {
    const baseTime = 1_730_000_000_000 + g * 86_400_000;
    const photos: PhotoRecord[] = [];
    const keepers = new Set<string>();

    const burstsDef: Array<{
      burstId: string;
      startOffsetMs: number;
      frames: Array<Omit<SyntheticFrameSpec, "id" | "captureTimeMs" | "burstId" | "burstIndex" | "burstSize">>;
    }> = [
      // Burst 1: 4-frame shooting sequence with peak at frame 2
      {
        burstId: `g${g}_b1`,
        startOffsetMs: 0,
        frames: [
          { archetype: "skating_stride", framing: "whole_body", playerCount: 1, subjectBox: { x1: 0.2, y1: 0.25, x2: 0.45, y2: 0.8 }, actionScore: 58, effortScore: 55, color: [100, 120, 140] },
          { archetype: "skating_stride", framing: "whole_body", playerCount: 1, subjectBox: { x1: 0.25, y1: 0.25, x2: 0.5, y2: 0.8 }, actionScore: 66, effortScore: 62, color: [120, 130, 150] },
          { archetype: "shooting_reach", framing: "whole_body", playerCount: 2, subjectBox: { x1: 0.3, y1: 0.22, x2: 0.58, y2: 0.82 }, actionScore: 86, effortScore: 84, color: [220, 180, 160] },
          { archetype: "skating_stride", framing: "whole_body", playerCount: 1, subjectBox: { x1: 0.35, y1: 0.25, x2: 0.6, y2: 0.8 }, actionScore: 60, effortScore: 58, color: [110, 125, 145] },
        ],
      },
      // Burst 2: 3-frame incomplete grid with goalie save
      {
        burstId: `g${g}_b2`,
        startOffsetMs: 10_000,
        frames: [
          { archetype: "skating_stride", framing: "three_quarter", playerCount: 2, subjectBox: { x1: 0.35, y1: 0.3, x2: 0.6, y2: 0.82 }, actionScore: 52, effortScore: 50, color: [90, 110, 130] },
          { archetype: "goalie_save", framing: "whole_body", playerCount: 2, subjectBox: { x1: 0.38, y1: 0.28, x2: 0.65, y2: 0.84 }, actionScore: 84, effortScore: 76, goalieScore: 88, color: [240, 160, 140] },
          { archetype: "gliding_upright", framing: "distant_wide", playerCount: 2, subjectBox: { x1: 0.4, y1: 0.35, x2: 0.56, y2: 0.7 }, actionScore: 38, effortScore: 34, color: [80, 95, 110] },
        ],
      },
      // Burst 3: 4-frame routine glide burst (should not burn budget)
      {
        burstId: `g${g}_b3`,
        startOffsetMs: 25_000,
        frames: [
          { archetype: "gliding_upright", framing: "distant_wide", playerCount: 1, subjectBox: { x1: 0.4, y1: 0.35, x2: 0.54, y2: 0.68 }, actionScore: 34, effortScore: 30, color: [70, 80, 95] },
          { archetype: "gliding_upright", framing: "distant_wide", playerCount: 1, subjectBox: { x1: 0.41, y1: 0.35, x2: 0.55, y2: 0.68 }, actionScore: 36, effortScore: 32, color: [72, 82, 96] },
          { archetype: "gliding_upright", framing: "distant_wide", playerCount: 1, subjectBox: { x1: 0.42, y1: 0.35, x2: 0.56, y2: 0.68 }, actionScore: 35, effortScore: 31, color: [74, 84, 98] },
          { archetype: "gliding_upright", framing: "distant_wide", playerCount: 1, subjectBox: { x1: 0.43, y1: 0.35, x2: 0.57, y2: 0.68 }, actionScore: 33, effortScore: 29, color: [76, 86, 100] },
        ],
      },
      // Burst 4: 4-frame group celebration + operator pin + safety hazard frame
      {
        burstId: `g${g}_b4`,
        startOffsetMs: 45_000,
        frames: [
          { archetype: "celebration", framing: "whole_body", playerCount: 3, subjectBox: { x1: 0.28, y1: 0.24, x2: 0.52, y2: 0.82 }, actionScore: 82, effortScore: 68, reactionScore: 86, isGroup: true, operatorPick: true, color: [230, 210, 140] },
          { archetype: "falling", framing: "whole_body", playerCount: 2, subjectBox: { x1: 0.35, y1: 0.45, x2: 0.65, y2: 0.85 }, actionScore: 64, effortScore: 52, injuryScore: 76, foulScore: 22, hasOffBalanceCue: true, color: [200, 90, 90] },
          { archetype: "gliding_upright", framing: "three_quarter", playerCount: 1, subjectBox: { x1: 0.3, y1: 0.25, x2: 0.55, y2: 0.8 }, actionScore: 42, effortScore: 38, color: [85, 95, 110] },
          { archetype: "gliding_upright", framing: "three_quarter", playerCount: 1, subjectBox: { x1: 0.32, y1: 0.25, x2: 0.57, y2: 0.8 }, actionScore: 40, effortScore: 36, color: [88, 98, 112] },
        ],
      },
      // Burst 5: single-frame panoramic shot
      {
        burstId: `g${g}_b5`,
        startOffsetMs: 65_000,
        frames: [
          { archetype: "shooting_reach", framing: "distant_wide", playerCount: 3, subjectBox: { x1: 0.18, y1: 0.32, x2: 0.34, y2: 0.76 }, actionScore: 80, effortScore: 78, isPanoramic: true, color: [210, 190, 150] },
        ],
      },
    ];

    for (const b of burstsDef) {
      for (let i = 0; i < b.frames.length; i += 1) {
        const f = b.frames[i]!;
        const id = `${b.burstId}_f${i}`;
        const spec: SyntheticFrameSpec = {
          ...f,
          id,
          captureTimeMs: baseTime + b.startOffsetMs + i * 100,
          burstId: b.burstId,
          burstIndex: i,
          burstSize: b.frames.length,
        };
        frameSpecs.set(id, spec);
        photos.push(buildSyntheticPhoto(spec));
        if (spec.actionScore >= 80 || spec.operatorPick) {
          keepers.add(id);
        }
      }
    }

    datasets.push({
      gameId: `game_0${g}`,
      photos,
      keeperPhotoIds: keepers,
      keeperEvidenceMode: "labeled_keepers",
    });
  }

  const scoreFromSpecs = (specs: SyntheticFrameSpec[], kind: "full_frame" | "player_crop" | "mosaic"): SiglipZeroShotScores => {
    const isMosaic = kind === "mosaic" && specs.length > 1;
    // Mosaic slightly attenuates peak single-frame intensity due to multi-frame dilution.
    const dilution = isMosaic ? (specs.length >= 9 ? 0.76 : 0.88) : kind === "player_crop" ? 0.98 : 1.0;
    const maxAction = Math.max(...specs.map((s) => s.actionScore)) * dilution;
    const maxEffort = Math.max(...specs.map((s) => s.effortScore)) * dilution;
    const maxGoalie = Math.max(...specs.map((s) => s.goalieScore ?? 20)) * dilution;
    const maxReaction = Math.max(...specs.map((s) => s.reactionScore ?? 20)) * dilution;
    const maxInjury = Math.max(...specs.map((s) => s.injuryScore ?? 8));
    const maxFoul = Math.max(...specs.map((s) => s.foulScore ?? 8));
    return {
      siglipActionScore: Math.round(maxAction * 10) / 10,
      siglipPortraitScore: 45,
      siglipFramingScore: 76,
      siglipMoments: {
        effortScore: Math.round(maxEffort * 10) / 10,
        goalieSaveScore: Math.round(maxGoalie * 10) / 10,
        netActionScore: Math.round(maxGoalie * 0.8 * 10) / 10,
        reactionScore: Math.round(maxReaction * 10) / 10,
        offBalance: {
          lossOfControl: specs.some((s) => s.hasOffBalanceCue) ? 72 : 12,
          injury: maxInjury,
          foul: maxFoul,
        },
      },
      siglipGroup: {
        celebrationGroupScore: Math.round(maxReaction * 10) / 10,
        sharedPortraitScore: 30,
        connectionGroupScore: 40,
        duelGroupScore: 45,
      },
      siglipPromptVersion: 5,
      siglipFallbackReason: null,
    };
  };

  const backend: ActionInferenceBackend = {
    async loadRgb(photoId) {
      const spec = frameSpecs.get(photoId)!;
      return {
        image: makeSolidRgb(96, 64, spec.color[0], spec.color[1], spec.color[2]),
        decodeMs: 0.4,
      };
    },
    async scoreSingle(input) {
      const specs = input.photoIds.map((id) => frameSpecs.get(id)!);
      return {
        scores: scoreFromSpecs(specs, input.kind),
        inferenceMs: 20,
        fallback: false,
      };
    },
    async scoreBatch(inputs) {
      const batchSize = inputs.length;
      // Simulated sublinear GPU batch latency (e.g. 2.5x faster at batch=4, 3.1x at batch=8).
      const perBatchMs = 10 + batchSize * 5;
      return {
        scores: inputs.map((inp) => scoreFromSpecs(inp.photoIds.map((id) => frameSpecs.get(id)!), inp.kind)),
        inferenceMs: perBatchMs,
        modelExecutions: 1,
        fallbackCount: 0,
      };
    },
  };

  return { datasets, backend };
}

describe("burstMosaic construction", () => {
  it("supports player, group, goalie, and panoramic subject-normalized crops without extra models", () => {
    const { datasets } = buildSyntheticGames();
    const photos = datasets[0]!.photos;
    const playerCrop = planSubjectNormalizedCrop(photos[0]!);
    const goalieCrop = planSubjectNormalizedCrop(photos.find((p) => p.layer2?.poseArchetype === "goalie_save")!);
    const groupCrop = planSubjectNormalizedCrop(
      photos.find((p) => (p.layer2?.groupInteraction?.subjects.length ?? 0) >= 2)!,
    );
    const panoCrop = planSubjectNormalizedCrop(photos.find((p) => Boolean(p.panoramicAction?.isCandidate))!);

    expect(playerCrop.kind).toBe("player");
    expect(goalieCrop.kind).toBe("goalie");
    expect(groupCrop.kind).toBe("group");
    expect(panoCrop.kind).toBe("panoramic");
    expect(playerCrop.subjectScaleInCrop).toBeGreaterThan(0.3);
    expect(panoCrop.box.x2 - panoCrop.box.x1).toBeGreaterThan(0.7);
  });

  it("preserves chronological order, isolates bursts, and handles incomplete grids & bounded canvas", () => {
    const { datasets } = buildSyntheticGames();
    const burst2 = datasets[0]!.photos.filter((p) => p.burstId === "g1_b2"); // 3 frames
    const plans = planBurstWindows(burst2, {
      burstId: "g1_b2",
      gridCols: 2,
      gridRows: 2,
      useSubjectCrops: true,
    });
    expect(plans).toHaveLength(1);
    expect(plans[0]!.incompleteGrid).toBe(true);
    expect(plans[0]!.filledSlots).toBe(3);
    expect(plans[0]!.emptySlots).toBe(1);
    expect(plans[0]!.frameIds).toEqual(["g1_b2_f0", "g1_b2_f1", "g1_b2_f2"]);

    const rgbMap = new Map<string, RgbImageBuffer>([
      ["g1_b2_f0", makeSolidRgb(80, 60, 200, 10, 10)],
      ["g1_b2_f1", makeSolidRgb(80, 60, 10, 200, 10)],
      ["g1_b2_f2", makeSolidRgb(80, 60, 10, 10, 200)],
    ]);
    const mosaic = composeMosaicRgb(plans[0]!, rgbMap, { canvasPx: 999 });
    expect(mosaic.image.width).toBeLessThanOrEqual(MAX_MOSAIC_CANVAS_PX);
    expect(mosaic.image.height).toBeLessThanOrEqual(MAX_MOSAIC_CANVAS_PX);
    expect(mosaic.incompleteGrid).toBe(true);
    expect(mosaic.cells[3]!.cropKind).toBe("empty");

    // Verify top-left cell is red-dominant and bottom-right cell is neutral padding (#141920).
    const tlIdx = (5 * mosaic.image.width + 5) * 3;
    expect(mosaic.image.data[tlIdx]).toBeGreaterThan(150);
    const brCell = mosaic.cells[3]!;
    const brIdx = ((brCell.destY + 5) * mosaic.image.width + (brCell.destX + 5)) * 3;
    expect(mosaic.image.data[brIdx]).toBe(20);
    expect(mosaic.image.data[brIdx + 1]).toBe(25);
    expect(mosaic.image.data[brIdx + 2]).toBe(32);

    const cropOut = extractBoundedCropRgb(rgbMap.get("g1_b2_f0")!, { x1: 0.1, y1: 0.1, x2: 0.9, y2: 0.9 });
    expect(cropOut.image.width).toBeLessThanOrEqual(MAX_MOSAIC_CANVAS_PX);
  });

  it("handles 50% overlapping chronological mosaics and single-frame bursts", () => {
    const { datasets } = buildSyntheticGames();
    const burst5 = datasets[0]!.photos.filter((p) => p.burstId === "g1_b5"); // 1 frame
    const soloPlans = planBurstWindows(burst5, {
      burstId: "g1_b5",
      gridCols: 2,
      gridRows: 2,
      useSubjectCrops: true,
    });
    expect(soloPlans).toHaveLength(1);
    expect(soloPlans[0]!.isSingleFrameBurst).toBe(true);
    expect(soloPlans[0]!.totalSlots).toBe(1);

    const burstLong = [...datasets[0]!.photos.slice(0, 6)];
    const overlapPlans = planBurstWindows(burstLong, {
      burstId: "long_b",
      gridCols: 2,
      gridRows: 2,
      stride: 2,
      useSubjectCrops: true,
    });
    expect(overlapPlans).toHaveLength(2);
    expect(overlapPlans[0]!.overlapRatio).toBe(0.5);
    expect(overlapPlans[0]!.frameIds.slice(2)).toEqual(overlapPlans[1]!.frameIds.slice(0, 2));
  });
});

describe("burstInferenceStrategy & evaluation invariants", () => {
  it("never assigns a global mosaic score directly to individual unrefined frames", async () => {
    const { datasets, backend } = buildSyntheticGames();
    const photos = datasets[0]!.photos;
    const bursts = reconstructBursts(photos);
    const mosaicResult = await executeBurstInferenceStrategy(
      bursts,
      { id: "mosaic-2x2", kind: "mosaic-2x2" },
      backend,
    );

    const applied = applyStrategyOutcomesToPhotos(photos, mosaicResult);
    for (const photo of applied) {
      const outcome = mosaicResult.outcomesByPhotoId.get(photo.id)!;
      if (outcome.source === "window_only") {
        expect(outcome.individualScores).toBeNull();
        expect(photo.layer3?.siglipActionScore).toBeNull();
        expect(outcome.windowEvidenceIds.length).toBeGreaterThan(0);
      }
    }

    // Safety hazard frame must remain withheld for review under mosaic-only too.
    const hazardPhoto = applied.find((p) => p.id === "g1_b4_f1")!;
    expect(evaluateOffBalance(hazardPhoto)).toBe("review");
  });

  it("prioritizes safety-protected and high-cue frames during adaptive refinement sweeps", async () => {
    const { datasets, backend } = buildSyntheticGames();
    const photos = datasets[0]!.photos;
    const bursts = reconstructBursts(photos);

    const adaptive20 = await executeBurstInferenceStrategy(
      bursts,
      { id: "mosaic-adaptive-20", kind: "mosaic-adaptive", refinementBudget: 0.2 },
      backend,
    );

    // Mandatory safety/operator frames (celebration pin + fall hazard) are refined.
    expect(adaptive20.outcomesByPhotoId.get("g1_b4_f0")?.source).toBe("adaptive_refined");
    expect(adaptive20.outcomesByPhotoId.get("g1_b4_f1")?.source).toBe("adaptive_refined");
    expect(adaptive20.performance.mandatorySafetyRefinements).toBeGreaterThanOrEqual(2);

    // Verify trigger breakdown populates all 6 trigger families.
    const burst1 = bursts[0]!;
    const plan1 = planBurstWindows(burst1, {
      burstId: burst1[0]!.burstId,
      gridCols: 2,
      gridRows: 2,
      useSubjectCrops: true,
    })[0]!;
    const winEv = adaptive20.windowsById.get(plan1.windowId)!;
    const triggers = scoreAdaptiveRefinementTriggers(burst1, plan1, winEv);
    expect(triggers).toHaveLength(burst1.length);
    for (const t of triggers) {
      expect(t.semanticActionIntensity).toBeGreaterThanOrEqual(0);
      expect(t.predictionUncertainty).toBeGreaterThanOrEqual(0);
      expect(t.poseMovementAndShooting).toBeGreaterThanOrEqual(0);
      expect(t.goalieCelebrationInteraction).toBeGreaterThanOrEqual(0);
      expect(t.subjectChanges).toBeGreaterThanOrEqual(0);
      expect(t.poseMosaicDisagreement).toBeGreaterThanOrEqual(0);
    }
  });

  it("evaluates all default strategies across held-out games, computes Pareto frontier & promotion gates", async () => {
    const { datasets, backend } = buildSyntheticGames();
    const resultsByStrategyId = new Map<string, Awaited<ReturnType<typeof executeBurstInferenceStrategy>>[]>();

    for (const strategy of DEFAULT_EVALUATION_STRATEGIES as readonly BurstInferenceStrategyConfig[]) {
      const perGame = [];
      for (const dataset of datasets) {
        const bursts = reconstructBursts(dataset.photos);
        perGame.push(await executeBurstInferenceStrategy(bursts, strategy, backend));
      }
      resultsByStrategyId.set(strategy.id, perGame);
    }

    const report = evaluateBurstInferenceStrategies({
      datasets,
      resultsByStrategyId,
      weights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG, targetCount: 10 },
      seed: 42,
    });

    expect(report.gameCount).toBe(3);
    expect(report.strategies).toHaveLength(DEFAULT_EVALUATION_STRATEGIES.length);
    expect(report.paretoFrontierStrategyIds.length).toBeGreaterThan(0);

    // Zero safety or operator regressions across every strategy.
    for (const s of report.strategies) {
      expect(s.quality.safetyExclusionRegressions).toBe(0);
      expect(s.quality.operatorProtectionRegressions).toBe(0);
      expect(s.strata.burstLength.length).toBeGreaterThan(0);
      expect(s.strata.framing.length).toBeGreaterThan(0);
      expect(s.strata.actionCategory.length).toBeGreaterThan(0);
    }

    // Batched-4 and Batched-8 should achieve >=2x speedup with 100% recall on synthetic data.
    const batched8 = report.strategies.find((s) => s.strategy.id === "batched-8")!;
    expect(batched8.performance.speedupVsIndividual).toBeGreaterThanOrEqual(2.0);
    expect(batched8.quality.exceptionalBurstRecall).toBe(1);
    expect(batched8.promotion.passed).toBe(true);

    // Markdown report renders cleanly without leaking local paths.
    const md = formatBurstInferenceMarkdownReport(report);
    expect(md).toContain("# SigLIP-2 Burst Inference Strategy Evaluation");
    expect(md).toContain("## Quality-vs-Latency Pareto Frontier");
    expect(md).toContain("## Paired Game-Level 95% Confidence Intervals");
    expect(md).toContain("## Promotion Criteria Check");
  });

  it("runs mosaic-adaptive burst screening in runBurstAwareActionPass without copying global scores", async () => {
    const { datasets } = buildSyntheticGames();
    // 4-frame intact burst from game 1, with frame 2 marked as operator pick.
    const burstPhotos = datasets[0]!.photos.slice(0, 4).map((p, idx) => ({
      ...p,
      burstId: "burst_test_1",
      operatorDecision: idx === 2 ? ("pick" as const) : ("auto" as const),
    }));
    const results = new Map<string, { scores: SiglipZeroShotScores | null; burstScreened: boolean }>();
    const requestedIds: string[] = [];
    const controller = new AbortController();

    const summary = await runBurstAwareActionPass({
      photos: burstPhotos,
      loadPreview: async () => new Blob(["fake-jpeg"], { type: "image/jpeg" }),
      decodeRgb: async () => makeSolidRgb(64, 48, 120, 140, 160),
      encodeJpeg: async () => new Blob(["fake-mosaic"], { type: "image/jpeg" }),
      runSiglipBlob: async (requestPhotoId) => {
        requestedIds.push(requestPhotoId);
        return {
          siglipActionScore: 76,
          siglipPortraitScore: 42,
          siglipFramingScore: 70,
          siglipGameState: "active_play",
          siglipGameStateConfidence: 0.85,
          siglipInPlayScore: 84,
          siglipModelId: "test-siglip",
          siglipFallbackReason: null,
        };
      },
      onPhotoResult: (photo, scores, burstScreened) => {
        results.set(photo.id, { scores, burstScreened });
      },
      refinementBudgetFraction: 0.1,
      signal: controller.signal,
    });

    expect(summary.processedCount).toBe(4);
    expect(summary.mosaicExecutions).toBe(1);
    // 10% budget of 4 = 1 top frame, plus operator pick protected (<= 2 individual calls, fewer than 4).
    expect(summary.individualExecutions).toBeGreaterThanOrEqual(1);
    expect(summary.individualExecutions).toBeLessThan(4);
    expect(requestedIds[0]).toContain("burst_test_1");

    // Operator pick was refined individually.
    const pickResult = results.get(burstPhotos[2]!.id)!;
    expect(pickResult.scores).not.toBeNull();
    expect(pickResult.burstScreened).toBe(false);

    // Unrefined frames never receive global mosaic scores directly.
    const screenedOnly = [...results.values()].filter((r) => r.burstScreened);
    expect(screenedOnly.length).toBeGreaterThan(0);
    for (const r of screenedOnly) {
      expect(r.scores).toBeNull();
    }
  });
});
