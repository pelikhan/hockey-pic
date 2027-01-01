import { describe, expect, it } from "vitest";
import type {
  Keypoint2D,
  PhotoRecord,
  PlayerAppearanceFeatures,
  RosterPlayer,
} from "../src/types";
import {
  appearanceConsistencyCompatible,
  classifyStickColorFromPixels,
  compactVisualEmbedding,
  cosineSimilarity,
  evaluatePlayerAppearanceMatch,
  extractHairAttributesFromMask,
  learnPlayerAppearancePrototype,
  mergePlayerAppearanceFeatures,
  scorePlayerAppearanceFromSiglip,
  SIGLIP_APPEARANCE_LABELS,
} from "../src/lib/playerAppearance";
import {
  inferPlayersFromPoseCorpus,
  learnPlayerPoseCorpus,
  poseConsistencyCompatible,
} from "../src/lib/poseIdentity";

const TEAM = "Sno-King Jr. Thunderbirds 14UAA";
const ROSTER: RosterPlayer[] = [
  { team: TEAM, jerseyNumber: "12", playerName: "Skater Blonde", position: "F" },
  { team: TEAM, jerseyNumber: "27", playerName: "Skater Dark", position: "F" },
];

function buildIdenticalPose(): {
  keypoints: Keypoint2D[];
  box: { x1: number; y1: number; x2: number; y2: number };
} {
  const cx = 0.5;
  const kp = (x: number, y: number, score = 0.92): Keypoint2D => ({ x, y, score });
  const keypoints: Keypoint2D[] = [
    kp(cx, 0.23), // 0 nose
    kp(cx - 0.01, 0.225), // 1 lEye
    kp(cx + 0.01, 0.225), // 2 rEye
    kp(cx - 0.018, 0.23), // 3 lEar
    kp(cx + 0.018, 0.23), // 4 rEar
    kp(cx - 0.045, 0.26), // 5 lShoulder
    kp(cx + 0.045, 0.26), // 6 rShoulder
    kp(cx - 0.07, 0.34), // 7 lElbow
    kp(cx + 0.07, 0.34), // 8 rElbow
    kp(cx - 0.03, 0.43), // 9 lWrist (left shot)
    kp(cx + 0.03, 0.35), // 10 rWrist
    kp(cx - 0.035, 0.42), // 11 lHip
    kp(cx + 0.035, 0.42), // 12 rHip
    kp(cx - 0.038, 0.53), // 13 lKnee
    kp(cx + 0.038, 0.53), // 14 rKnee
    kp(cx - 0.04, 0.63), // 15 lAnkle
    kp(cx + 0.04, 0.63), // 16 rAnkle
  ];
  return {
    keypoints,
    box: { x1: 0.4, y1: 0.2, x2: 0.6, y2: 0.66 },
  };
}

function makePhoto(
  id: string,
  opts: {
    jerseyNumber: string | null;
    appearance?: PlayerAppearanceFeatures | null;
    captureTimeMs?: number;
  },
): PhotoRecord {
  const { keypoints, box } = buildIdenticalPose();
  const ts = opts.captureTimeMs ?? 1_700_000_000_000;
  return {
    id,
    sessionId: "sess-app",
    stemKey: id,
    fileName: `${id}.JPG`,
    rawFileName: null,
    relativePath: `${id}.JPG`,
    fingerprint: id,
    fileSize: 100_000,
    lastModified: ts,
    stageStatus: "layer3_scored",
    burstId: `burst-${id}`,
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: ts,
      exposureTimeSec: 1 / 1000,
      shutterLabel: "1/1000s",
      fNumber: 2.8,
      iso: 1600,
      focalLengthMm: 135,
      orientation: 1,
      cameraModel: "Canon EOS R6",
      width: 1500,
      height: 1000,
    },
    layer1: {
      width: 1500,
      height: 1000,
      opticalMotionScore: 70,
      exposureScore: 80,
      technicalQuality: 84,
      dHashHex: "0011223344556677",
      dominantSwatchHex: "#162850",
    },
    layer2: {
      playerCount: 1,
      primarySubjectBox: box,
      eyeFocusBox: null,
      jerseyCropBox: box,
      primaryKeypoints: keypoints,
      faceEyeScore: 70,
      eyesVisible: true,
      faceOrientation: "frontal",
      framingType: "whole_body",
      framingScore: 80,
      poseArchetype: "skating_stride",
      poseMovementScore: 78,
      poseAestheticScore: 80,
      playerSharpnessChecked: true,
      playerSharpnessScore: 82,
      subjectSharpnessScore: 82,
      subjectBackgroundBlurRatio: 2.1,
      playerFocusQuality: "sharp",
    },
    layer3: {
      siglipActionScore: 76,
      siglipPortraitScore: 68,
      siglipFramingScore: 80,
      playerAppearance: opts.appearance ?? null,
      vlmAnalyzed: true,
      detectedPlayers: opts.jerseyNumber
        ? [{ team: TEAM, jerseyNumber: opts.jerseyNumber, confidence: 0.94, isPrimary: true }]
        : [],
      actions: ["skating"],
      caption: "Skater on ice",
      vlmCoolnessScore: 74,
      vlmFaceEyesVisible: true,
      needsJerseyReview: opts.jerseyNumber === null,
      modelUsed: "mock-vlm",
    },
    matchedPlayers: opts.jerseyNumber
      ? [
          {
            team: TEAM,
            jerseyNumber: opts.jerseyNumber,
            playerName:
              ROSTER.find((r) => r.jerseyNumber === opts.jerseyNumber)?.playerName ?? null,
            position: "F",
            confidence: 0.94,
            isTargetTeam: true,
            isPrimary: true,
            source: "vlm",
          },
        ]
      : [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 0,
    sharpnessSubScore: 82,
    faceEyeSubScore: 70,
    movementSubScore: 78,
    framingSubScore: 80,
    editorialSubScore: 74,
    finalScore: 78,
    globalRank: 1,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  };
}

describe("Player appearance feature extraction & differentiation", () => {
  it("scores hair length, hair color, stick color, and compacts embeddings from SigLIP 2", () => {
    const scores = new Map<string, number>([
      [SIGLIP_APPEARANCE_LABELS.hairLong1, 0.72],
      [SIGLIP_APPEARANCE_LABELS.hairShort, 0.08],
      [SIGLIP_APPEARANCE_LABELS.hairHidden, 0.05],
      [SIGLIP_APPEARANCE_LABELS.hairBlonde, 0.68],
      [SIGLIP_APPEARANCE_LABELS.hairBrown, 0.14],
      [SIGLIP_APPEARANCE_LABELS.hairBlack, 0.04],
      [SIGLIP_APPEARANCE_LABELS.hairRed, 0.03],
      [SIGLIP_APPEARANCE_LABELS.stickYellow, 0.64],
      [SIGLIP_APPEARANCE_LABELS.stickBlack, 0.12],
    ]);

    const rawEmbed = new Float32Array(256);
    for (let i = 0; i < rawEmbed.length; i += 1) {
      rawEmbed[i] = Math.sin(i * 0.25);
    }

    const result = scorePlayerAppearanceFromSiglip(scores, rawEmbed, "siglip2");
    expect(result.hairLength).toBe("long");
    expect(result.hairLengthConfidence).toBeGreaterThan(0.75);
    expect(result.hairColor).toBe("blonde");
    expect(result.hairColorConfidence).toBeGreaterThan(0.7);
    expect(result.stickColor).toBe("yellow");
    expect(result.stickColorConfidence).toBeGreaterThan(0.7);
    expect(result.visualEmbedding).toHaveLength(64);

    // Compact projection preserves self-similarity = 1
    expect(cosineSimilarity(result.visualEmbedding, result.visualEmbedding)).toBeCloseTo(1, 3);
  });

  it("abstains on ambiguous SigLIP scores and suppresses hair color when hair is hidden", () => {
    const hiddenScores = new Map<string, number>([
      [SIGLIP_APPEARANCE_LABELS.hairHidden, 0.8],
      [SIGLIP_APPEARANCE_LABELS.hairShort, 0.08],
      [SIGLIP_APPEARANCE_LABELS.hairLong1, 0.03],
      [SIGLIP_APPEARANCE_LABELS.hairBrown, 0.45],
      [SIGLIP_APPEARANCE_LABELS.hairBlack, 0.12],
      // Ambiguous stick tie
      [SIGLIP_APPEARANCE_LABELS.stickBlack, 0.3],
      [SIGLIP_APPEARANCE_LABELS.stickSilver, 0.29],
    ]);

    const result = scorePlayerAppearanceFromSiglip(hiddenScores);
    expect(result.hairLength).toBe("hidden");
    expect(result.hairColor).toBe("unknown");
    expect(result.stickColor).toBe("unknown");
  });

  it("extracts long blonde hair vs hidden hair from SegFormer hair masks", () => {
    const width = 40;
    const height = 60;
    const rgba = new Uint8ClampedArray(width * height * 4);
    const mask = new Uint8Array(width * height);

    // Paint blonde hair pixels extending well below headBox (y=8..36)
    for (let y = 8; y < 38; y += 1) {
      for (let x = 14; x < 26; x += 1) {
        const idx = y * width + x;
        mask[idx] = 1;
        rgba[idx * 4] = 215;
        rgba[idx * 4 + 1] = 185;
        rgba[idx * 4 + 2] = 105;
        rgba[idx * 4 + 3] = 255;
      }
    }

    const headBox = { x1: 0.25, y1: 0.1, x2: 0.75, y2: 0.35 };
    const blonde = extractHairAttributesFromMask(rgba, width, height, mask, headBox, 0.4);
    expect(blonde.hairLength).toBe("long");
    expect(blonde.hairColor).toBe("blonde");

    const emptyMask = new Uint8Array(width * height);
    const hidden = extractHairAttributesFromMask(rgba, width, height, emptyMask, headBox, 0.4);
    expect(hidden.hairLength).toBe("hidden");
    expect(hidden.hairColor).toBe("unknown");
  });

  it("classifies hockey stick color while ignoring bright ice background pixels", () => {
    const width = 30;
    const height = 30;
    const rgba = new Uint8ClampedArray(width * height * 4);
    // Fill with bright ice white
    for (let i = 0; i < width * height; i += 1) {
      rgba[i * 4] = 245;
      rgba[i * 4 + 1] = 248;
      rgba[i * 4 + 2] = 252;
      rgba[i * 4 + 3] = 255;
    }
    // Draw a bright yellow diagonal stick shaft across the box
    for (let t = 3; t < 26; t += 1) {
      for (let dx = -1; dx <= 1; dx += 1) {
        const x = Math.max(0, Math.min(width - 1, t + dx));
        const idx = (t * width + x) * 4;
        rgba[idx] = 240;
        rgba[idx + 1] = 225;
        rgba[idx + 2] = 25;
      }
    }

    const yellow = classifyStickColorFromPixels(rgba, width, height, {
      x1: 0,
      y1: 0,
      x2: 1,
      y2: 1,
    });
    expect(yellow.stickColor).toBe("yellow");
    expect(yellow.stickColorConfidence).toBeGreaterThan(0.7);
  });

  it("differentiates two players with identical pose using learned hair, stick, and Re-ID cues", () => {
    const embA = compactVisualEmbedding(
      Array.from({ length: 128 }, (_, i) => (i < 64 ? 1 : -0.2)),
    )!;
    const embB = compactVisualEmbedding(
      Array.from({ length: 128 }, (_, i) => (i >= 64 ? 1 : -0.2)),
    )!;

    const appA: PlayerAppearanceFeatures = {
      hairLength: "long",
      hairLengthConfidence: 0.88,
      hairColor: "blonde",
      hairColorConfidence: 0.86,
      stickColor: "yellow",
      stickColorConfidence: 0.84,
      visualEmbedding: embA,
      source: "siglip2",
    };

    const appB: PlayerAppearanceFeatures = {
      hairLength: "short",
      hairLengthConfidence: 0.86,
      hairColor: "black",
      hairColorConfidence: 0.85,
      stickColor: "black",
      stickColorConfidence: 0.83,
      visualEmbedding: embB,
      source: "siglip2",
    };

    const photos: PhotoRecord[] = [
      makePhoto("a1", { jerseyNumber: "12", appearance: appA, captureTimeMs: 1_000_000 }),
      makePhoto("a2", { jerseyNumber: "12", appearance: appA, captureTimeMs: 1_002_000 }),
      makePhoto("b1", { jerseyNumber: "27", appearance: appB, captureTimeMs: 2_000_000 }),
      makePhoto("b2", { jerseyNumber: "27", appearance: appB, captureTimeMs: 2_002_000 }),
      // Unnumbered query at a neutral timestamp with identical pose, matching Skater Blonde's appearance
      makePhoto("qA", { jerseyNumber: null, appearance: appA, captureTimeMs: 5_000_000 }),
    ];

    const corpus = learnPlayerPoseCorpus(photos, TEAM, ROSTER);
    expect(corpus.prototypes).toHaveLength(2);
    const proto12 = corpus.prototypes.find((p) => p.jerseyNumber === "12")!;
    expect(proto12.appearance?.hairLength).toBe("long");
    expect(proto12.appearance?.hairColor).toBe("blonde");
    expect(proto12.appearance?.stickColor).toBe("yellow");
    expect(proto12.appearance?.visualEmbedding).toHaveLength(64);

    const inferred = inferPlayersFromPoseCorpus(photos, corpus, TEAM, ROSTER);
    expect(inferred.inferredCount).toBe(1);
    const qA = inferred.photos.find((p) => p.id === "qA")!;
    expect(qA.poseInference?.jerseyNumber).toBe("12");
    expect(qA.poseInference?.appearanceMatch?.hairLengthMatch).toBe(true);
    expect(qA.poseInference?.appearanceMatch?.hairColorMatch).toBe(true);
    expect(qA.poseInference?.appearanceMatch?.stickColorMatch).toBe(true);
    expect(qA.poseInference?.appearanceMatch?.embeddingSimilarity).toBeGreaterThan(0.95);
  });

  it("vetoes cross-frame propagation when high-confidence hair length or hair color contradicts", () => {
    const longBlonde = makePhoto("p1", {
      jerseyNumber: "12",
      appearance: {
        hairLength: "long",
        hairLengthConfidence: 0.85,
        hairColor: "blonde",
        hairColorConfidence: 0.85,
        stickColor: "yellow",
        stickColorConfidence: 0.8,
      },
    });
    const shortBlack = makePhoto("p2", {
      jerseyNumber: null,
      appearance: {
        hairLength: "short",
        hairLengthConfidence: 0.85,
        hairColor: "black",
        hairColorConfidence: 0.85,
        stickColor: "black",
        stickColorConfidence: 0.8,
      },
    });
    const brownSameLength = makePhoto("p3", {
      jerseyNumber: null,
      appearance: {
        hairLength: "short",
        hairLengthConfidence: 0.85,
        hairColor: "brown",
        hairColorConfidence: 0.85,
        stickColor: "black",
        stickColorConfidence: 0.8,
      },
    });

    expect(poseConsistencyCompatible(longBlonde, shortBlack)).toBe(false);
    // Soft brown/black hair color difference with matching length is not hard-vetoed
    expect(poseConsistencyCompatible(shortBlack, brownSameLength)).toBe(true);
    expect(
      appearanceConsistencyCompatible(
        longBlonde.layer3?.playerAppearance,
        shortBlack.layer3?.playerAppearance,
      ),
    ).toBe(false);
  });

  it("merges multi-model appearance features preferring higher-confidence non-unknown reads", () => {
    const siglip: PlayerAppearanceFeatures = {
      hairLength: "short",
      hairLengthConfidence: 0.6,
      hairColor: "unknown",
      hairColorConfidence: 0,
      stickColor: "red",
      stickColorConfidence: 0.82,
      source: "siglip2",
    };
    const segformer: PlayerAppearanceFeatures = {
      hairLength: "long",
      hairLengthConfidence: 0.88,
      hairColor: "red",
      hairColorConfidence: 0.84,
      stickColor: "unknown",
      stickColorConfidence: 0,
      source: "segformer_clothes",
    };

    const merged = mergePlayerAppearanceFeatures(siglip, segformer)!;
    expect(merged.hairLength).toBe("long");
    expect(merged.hairColor).toBe("red");
    expect(merged.stickColor).toBe("red");
    expect(merged.source).toBe("siglip2+segformer_clothes");

    const proto = learnPlayerAppearancePrototype([merged, merged]);
    const evalRes = evaluatePlayerAppearanceMatch(merged, proto);
    expect(evalRes.distanceDelta).toBeLessThan(0);
    expect(evalRes.matchSummary.hairLengthMatch).toBe(true);
    expect(evalRes.matchSummary.hairColorMatch).toBe(true);
    expect(evalRes.matchSummary.stickColorMatch).toBe(true);
  });
});
