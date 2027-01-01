import { describe, expect, it } from "vitest";
import {
  normalizeNameplateString,
  parseRosterCsv,
  resolveRosterNameplate,
  serializeRosterCsv,
  isConfirmedMatch,
} from "../src/lib/roster";
import {
  buildRectifiedJerseyDetailStripRgba,
  extractJerseyScanRois,
  scoreRosterCtcLogits,
  scoreRosterDigitSlots,
  warpRectifiedCropRgba,
} from "../src/lib/jerseyRoi";
import {
  buildBurstTracklets,
  buildSlotFromObservations,
  computePrimaryBoxOcclusion,
  learnShiftCooccurrence,
  parsePartialDigitPattern,
  scoreNameplateCandidates,
  scoreNameplatePatternMatch,
  scorePartialDigitCandidates,
  solveAllDifferentAssignment,
} from "../src/lib/partialIdentity";
import {
  applyHockeyIdentityHeuristics,
  buildHockeyVlmPrompt,
  parseVlmJsonResponse,
} from "../src/lib/vlmPrompt";
import {
  propagateCrossFrameHockeyIdentities,
  selectBurstIdentityAnchorCandidates,
} from "../src/pipeline/identityPropagation";
import {
  DEFAULT_PIPELINE_CONFIG,
  type BoundingBoxNormalized,
  type Keypoint2D,
  type Layer2PoseAnalysis,
  type Layer3SemanticAnalysis,
  type PhotoRecord,
  type PipelineConfig,
  type RosterPlayer,
} from "../src/types";

const SAMPLE_ROSTER: RosterPlayer[] = [
  { team: "Wildcats", jerseyNumber: "3", playerName: "Maya Chen", position: "F" },
  { team: "Wildcats", jerseyNumber: "8", playerName: "Sloane Miller", position: "D" },
  { team: "Wildcats", jerseyNumber: "14", playerName: "Claire Desjardins", position: "F", captaincy: "C" },
  { team: "Wildcats", jerseyNumber: "16", playerName: "Elena Rossi", position: "D" },
  { team: "Wildcats", jerseyNumber: "17", playerName: "Zoe Callahan", position: "D", captaincy: "A" },
  { team: "Wildcats", jerseyNumber: "19", playerName: "Nora Kowalski", position: "F" },
  { team: "Wildcats", jerseyNumber: "30", playerName: "Hannah Park", position: "G" },
  { team: "Wildcats", jerseyNumber: "87", playerName: "Riley MacDonald", position: "F", nameplate: "MACDONALD" },
  { team: "Wildcats", jerseyNumber: "88", playerName: "Tessa O'Connor", position: "F", captaincy: "A" },
  { team: "Rivals", jerseyNumber: "14", playerName: "Opponent Fourteen", position: "F" },
];

const TEST_CONFIG: PipelineConfig = {
  ...DEFAULT_PIPELINE_CONFIG,
  targetTeamName: "Wildcats",
  teamDescriptions: [
    "Wildcats: green and white jerseys",
    "Rivals: black and gold jerseys",
  ],
};

function makeEmptyLayer3(overrides: Partial<Layer3SemanticAnalysis> = {}): Layer3SemanticAnalysis {
  return {
    siglipActionScore: 70,
    siglipPortraitScore: 65,
    siglipFramingScore: 72,
    vlmAnalyzed: true,
    detectedPlayers: [],
    actions: ["skating"],
    caption: "Wildcats skater driving up ice.",
    vlmCoolnessScore: 72,
    vlmFaceEyesVisible: true,
    needsJerseyReview: false,
    modelUsed: "qwen3-vl",
    ...overrides,
  };
}

function makeLayer2(overrides: Partial<Layer2PoseAnalysis> = {}): Layer2PoseAnalysis {
  return {
    playerCount: 1,
    primarySubjectBox: { x1: 0.3, y1: 0.2, x2: 0.6, y2: 0.8 },
    jerseyCropBox: null,
    eyeFocusBox: null,
    primaryKeypoints: null,
    faceEyeScore: 70,
    eyesVisible: true,
    faceOrientation: "frontal",
    poseMovementScore: 75,
    framingType: "whole_body",
    framingScore: 80,
    playerSharpnessScore: 80,
    ...overrides,
  };
}

function makePhoto(
  id: string,
  overrides: Partial<PhotoRecord> = {},
): PhotoRecord {
  const ts = overrides.lastModified ?? 1_700_000_000_000;
  return {
    id,
    sessionId: "game-1",
    stemKey: id,
    fileName: `${id}.JPG`,
    rawFileName: null,
    relativePath: `${id}.JPG`,
    fingerprint: `fp-${id}`,
    fileSize: 1_000_000,
    lastModified: ts,
    stageStatus: "layer3_scored",
    burstId: "burst-1",
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs: ts,
      exposureTimeSec: 1 / 1000,
      shutterLabel: "1/1000",
      fNumber: 2.8,
      iso: 1600,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Canon EOS R6",
      width: 1500,
      height: 1000,
    },
    layer1: {
      width: 1500,
      height: 1000,
      opticalMotionScore: 80,
      exposureScore: 80,
      technicalQuality: 80,
      dHashHex: "0000000000000000",
      dominantSwatchHex: "#1b5e20",
    },
    layer2: null,
    layer3: makeEmptyLayer3(),
    matchedPlayers: [],
    manualJerseyNumber: null,
    manualPlayerName: null,
    operatorDecision: "auto",
    starRating: 0,
    sharpnessSubScore: 80,
    faceEyeSubScore: 70,
    movementSubScore: 75,
    framingSubScore: 80,
    editorialSubScore: 70,
    finalScore: 75,
    globalRank: 1,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
    ...overrides,
  };
}

function makeStandingKeypoints(cx: number, cy: number, tiltX = 0): Keypoint2D[] {
  const pts: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: cx, y: cy, score: 0.1 }));
  // COCO-17 indices: 0 nose, 5 lShoulder, 6 rShoulder, 7 lElbow, 8 rElbow, 11 lHip, 12 rHip
  pts[0] = { x: cx - tiltX * 0.4, y: cy - 0.19, score: 0.9 };
  pts[5] = { x: cx - 0.06 - tiltX * 0.2, y: cy - 0.11, score: 0.95 };
  pts[6] = { x: cx + 0.06 - tiltX * 0.2, y: cy - 0.11, score: 0.95 };
  pts[7] = { x: cx - 0.10 - tiltX * 0.1, y: cy - 0.02, score: 0.9 };
  pts[8] = { x: cx + 0.10 - tiltX * 0.1, y: cy - 0.02, score: 0.9 };
  pts[11] = { x: cx - 0.05 + tiltX * 0.2, y: cy + 0.09, score: 0.95 };
  pts[12] = { x: cx + 0.05 + tiltX * 0.2, y: cy + 0.09, score: 0.95 };
  return pts;
}

describe("Roster nameplate & captaincy metadata", () => {
  it("parses and round-trips optional nameplate and captaincy CSV columns", () => {
    const csv = [
      "team,jersey_number,player_name,position,nameplate,captaincy",
      "Wildcats,14,Claire Desjardins,F,DESJARDINS,C",
      "Wildcats,17,Zoe Callahan,D,,A",
      "Wildcats,8,Sloane Miller,D,,",
    ].join("\n");

    const parsed = parseRosterCsv(csv);
    expect(parsed).toHaveLength(3);
    expect(parsed[0]).toMatchObject({
      jerseyNumber: "14",
      nameplate: "DESJARDINS",
      captaincy: "C",
    });
    expect(parsed[1]?.captaincy).toBe("A");
    expect(parsed[1]?.nameplate).toBeUndefined();
    expect(parsed[2]?.captaincy).toBeUndefined();

    const serialized = serializeRosterCsv(parsed);
    expect(serialized).toContain("nameplate,captaincy");
    expect(parseRosterCsv(serialized)).toEqual(parsed);
  });

  it("derives uppercase ASCII nameplates for full surnames, multi-part particles, and privacy initials", () => {
    expect(normalizeNameplateString("Desjardins-Côté")).toBe("DESJARDINSCOTE");
    expect(resolveRosterNameplate({ playerName: "Marie Van Der Berg" })).toEqual({
      text: "VANDERBERG",
      isInitialOnly: false,
    });
    expect(resolveRosterNameplate({ playerName: "Tessa O'Connor" })).toEqual({
      text: "OCONNOR",
      isInitialOnly: false,
    });
    expect(resolveRosterNameplate({ playerName: "Marin W" })).toEqual({
      text: "W",
      isInitialOnly: true,
    });
    expect(
      resolveRosterNameplate({ playerName: "Marin W", nameplate: "WALKER" }),
    ).toEqual({
      text: "WALKER",
      isInitialOnly: false,
    });
  });
});

describe("Partial jersey digit parsing and roster narrowing", () => {
  const wildcats = SAMPLE_ROSTER.filter((r) => r.team === "Wildcats");

  it("parses prefix, suffix, contains, alternatives, and occlusion-side patterns", () => {
    expect(parsePartialDigitPattern("8_")).toEqual({
      kind: "prefix",
      digit: "8",
      requireTwoDigits: false,
    });
    expect(parsePartialDigitPattern("_6")).toEqual({
      kind: "suffix",
      digit: "6",
      requireTwoDigits: false,
    });
    expect(parsePartialDigitPattern("8", "right", 2)).toEqual({
      kind: "prefix",
      digit: "8",
      requireTwoDigits: true,
    });
    expect(parsePartialDigitPattern("14 or 19")).toEqual({
      kind: "alternatives",
      numbers: ["14", "19"],
    });
  });

  it("narrows '3_' skater vs goalie cleanly (excludes #30 goalie for a skater)", () => {
    const skaterRes = scorePartialDigitCandidates(
      { partialDigits: "3_", isGoalie: false, confidence: 0.85 },
      wildcats,
    );
    expect([...skaterRes.hardMatches]).toEqual(["3"]);

    const goalieRes = scorePartialDigitCandidates(
      { partialDigits: "3_", isGoalie: true, confidence: 0.85 },
      wildcats,
    );
    expect([...goalieRes.hardMatches]).toEqual(["30"]);
  });

  it("uses digitCountHint=2 to eliminate single-digit #8 when reading '8_'", () => {
    const res = scorePartialDigitCandidates(
      { partialDigits: "8_", digitCountHint: 2, isGoalie: false, confidence: 0.85 },
      wildcats,
    );
    expect([...res.hardMatches].sort()).toEqual(["87", "88"]);
  });

  it("combines two partial digits from the same player (e.g. '1_ + _6', '1 and 6', '1_, _6') into the valid 2-digit roster number instead of #1", () => {
    const rosterWith1And16: RosterPlayer[] = [
      { team: "Wildcats", jerseyNumber: "1", playerName: "Player One", position: "F" },
      { team: "Wildcats", jerseyNumber: "13", playerName: "Player Thirteen", position: "F" },
      { team: "Wildcats", jerseyNumber: "16", playerName: "Player Sixteen", position: "C" },
      { team: "Wildcats", jerseyNumber: "86", playerName: "Player EightySix", position: "D" },
    ];

    for (const raw of ["1_ + _6", "1 and 6", "1_, _6", "6_, 1_"]) {
      const parsed = parsePartialDigitPattern(raw);
      expect(parsed.kind).toBe("combo");
      const scored = scorePartialDigitCandidates(
        { partialDigits: raw, isGoalie: false, confidence: 0.85 },
        rosterWith1And16,
      );
      expect([...scored.hardMatches]).toEqual(["16"]);
    }

    // VLM round-trip: even if VLM emits jerseyNumber="1" alongside partialDigits="_6" on the same player,
    // demote the single digit and deduce #16 instead of mislabeling as #1.
    const vlmJson = JSON.stringify({
      detectedPlayers: [
        {
          team: "Wildcats",
          jerseyNumber: "1",
          partialDigits: "_6",
          numberComplete: true,
          confidence: 0.9,
          isPrimary: true,
        },
      ],
      actions: ["skating"],
      caption: "Skater turning with 6 on back and 1 on sleeve.",
      vlmCoolnessScore: 76,
      vlmFaceEyesVisible: true,
      needsJerseyReview: false,
    });
    const parsedVlm = parseVlmJsonResponse(vlmJson, "qwen3-vl", "Wildcats");
    expect(parsedVlm.detectedPlayers[0]?.jerseyNumber).toBeNull();
    const enriched = applyHockeyIdentityHeuristics(parsedVlm, TEST_CONFIG, rosterWith1And16);
    expect(enriched.detectedPlayers[0]?.jerseyNumber).toBe("16");
    expect(enriched.detectedPlayers[0]?.source).toBe("partial_deduction");
  });
});

describe("Back shoulder-yoke nameplate matching", () => {
  const wildcats = SAMPLE_ROSTER.filter((r) => r.team === "Wildcats");

  it("matches exact, OCR-confused, prefix/suffix, and ponytail center-gapped nameplates", () => {
    expect(scoreNameplatePatternMatch("R055I", "ROSSI")).toBeGreaterThan(0.95);
    expect(scoreNameplatePatternMatch("DESJ_", "DESJARDINS")).toBeGreaterThan(0.95);
    expect(scoreNameplatePatternMatch("_ARDINS", "DESJARDINS")).toBeGreaterThan(0.95);
    // Ponytail hides middle letters of CALLAHAN -> CA___HAN
    expect(scoreNameplatePatternMatch("CA___HAN", "CALLAHAN")).toBeGreaterThan(0.95);
    expect(scoreNameplatePatternMatch("CA___HAN", "DESJARDINS")).toBe(0);
    // Privacy 1-letter initial only matches first letter when no leading gap
    expect(scoreNameplatePatternMatch("W___", "W", true)).toBe(1);
    expect(scoreNameplatePatternMatch("_W", "W", true)).toBe(0);
  });

  it("uniquely resolves #87 from a ponytail-occluded nameplate MA___NALD", () => {
    const res = scoreNameplateCandidates(
      { nameplateText: "MA___NALD", nameplateEstimatedLength: 9, isGoalie: false, confidence: 0.85 },
      wildcats,
    );
    expect([...res.hardMatches]).toEqual(["87"]);
    expect(res.logScores.get("87")!).toBeGreaterThan(
      (res.logScores.get("8") ?? -999) + 2,
    );
  });
});

describe("AllDifferent multi-player combinatorial mutual-exclusion solver", () => {
  const wildcats = SAMPLE_ROSTER.filter((r) => r.team === "Wildcats");

  it("resolves an occluded teammate directly when the confirmed teammate eliminates the other candidate", () => {
    // Roster has 87 and 88 starting with 8 (2-digit). Player A is confirmed #88; Player B sees "8_" (2 digits) -> must be #87!
    const slotA = buildSlotFromObservations("A", [], wildcats, "88");
    const slotB = buildSlotFromObservations(
      "B",
      [{ playerIndex: 1, isPrimary: true, partialDigits: "8_", digitCountHint: 2, isGoalie: false, confidence: 0.85 }],
      wildcats,
      null,
    );

    const solved = solveAllDifferentAssignment([slotA, slotB], wildcats);
    expect(solved[0]?.bestJerseyNumber).toBe("88");
    expect(solved[1]?.resolved).toBe(true);
    expect(solved[1]?.bestJerseyNumber).toBe("87");
    expect(solved[1]?.bestMarginalProb).toBeGreaterThan(0.95);
  });

  it("applies Hall naked-pair propagation: {16, 17} + {16, 17} forces a 3rd player with {16, 17, 19} to #19", () => {
    const s1 = buildSlotFromObservations(
      "p1",
      [{ playerIndex: 0, isPrimary: false, partialDigits: "16 or 17", isGoalie: false, confidence: 0.85 }],
      wildcats,
      null,
    );
    const s2 = buildSlotFromObservations(
      "p2",
      [{ playerIndex: 1, isPrimary: false, partialDigits: "16 or 17", isGoalie: false, confidence: 0.85 }],
      wildcats,
      null,
    );
    const s3 = buildSlotFromObservations(
      "p3",
      [{ playerIndex: 2, isPrimary: true, partialDigits: "16, 17, 19", isGoalie: false, confidence: 0.85 }],
      wildcats,
      null,
    );

    const solved = solveAllDifferentAssignment([s1, s2, s3], wildcats);
    expect(solved[0]?.resolved).toBe(false);
    expect(solved[1]?.resolved).toBe(false);
    expect(solved[2]?.resolved).toBe(true);
    expect(solved[2]?.bestJerseyNumber).toBe("19");
    expect(solved[2]?.bestMarginalProb).toBeGreaterThan(0.99);
  });

  it("combines partial digits with nameplate and captaincy letter into a unique identity", () => {
    // Roster has 14 (C, Desjardins), 16 (Rossi), 17 (A, Callahan), 19 (Kowalski) starting with 1
    const slot = buildSlotFromObservations(
      "p0",
      [
        {
          playerIndex: 0,
          isPrimary: true,
          partialDigits: "1_",
          captainLetter: "A",
          isGoalie: false,
          confidence: 0.85,
        },
      ],
      wildcats,
      null,
    );
    const solved = solveAllDifferentAssignment([slot], wildcats);
    expect(solved[0]?.resolved).toBe(true);
    expect(solved[0]?.bestJerseyNumber).toBe("17");
  });

  it("uses game-learned shift co-occurrence as a soft prior when two candidates remain", () => {
    // Build confirmed game history showing #19 always skates with #14 (never #16 with #14)
    const history: PhotoRecord[] = Array.from({ length: 6 }, (_, idx) =>
      makePhoto(`hist-${idx}`, {
        burstId: `hist-burst-${idx}`,
        layer3: makeEmptyLayer3({
          detectedPlayers: [
            { team: "Wildcats", jerseyNumber: "14", confidence: 0.95, isPrimary: true },
            { team: "Wildcats", jerseyNumber: "19", confidence: 0.92, isPrimary: false },
          ],
        }),
        matchedPlayers: [
          { team: "Wildcats", jerseyNumber: "14", playerName: "Claire Desjardins", confidence: 0.95, isPrimary: true, isTargetTeam: true, source: "vlm" },
          { team: "Wildcats", jerseyNumber: "19", playerName: "Nora Kowalski", confidence: 0.92, isPrimary: false, isTargetTeam: true, source: "vlm" },
        ],
      }),
    );

    const shiftModel = learnShiftCooccurrence(history, "Wildcats");
    expect(shiftModel.confirmedPhotoCount).toBe(6);

    const slotA = buildSlotFromObservations("A", [], wildcats, "14");
    const slotB = buildSlotFromObservations(
      "B",
      [{ playerIndex: 1, isPrimary: true, partialDigits: "16 or 19", isGoalie: false, confidence: 0.85 }],
      wildcats,
      null,
    );

    const solved = solveAllDifferentAssignment([slotA, slotB], wildcats, {
      shiftCooccurrence: shiftModel,
    });
    expect(solved[1]?.bestJerseyNumber).toBe("19");
    expect(solved[1]?.bestMarginalProb).toBeGreaterThan(0.55);
  });
});

describe("Keypoint multi-ROI extraction, upright warp, and STR closed-roster decoders", () => {
  it("extracts back_number, nameplate, sleeves, and helmet ROIs with tilt angle from COCO-17 keypoints", () => {
    const kps = makeStandingKeypoints(0.5, 0.5, 0.08);
    const rois = extractJerseyScanRois(kps, { x1: 0.35, y1: 0.2, x2: 0.65, y2: 0.8 }, 1.5);
    const kinds = new Set(rois.map((r) => r.kind));
    expect(kinds.has("back_number")).toBe(true);
    expect(kinds.has("nameplate")).toBe(true);
    expect(kinds.has("left_sleeve")).toBe(true);
    expect(kinds.has("right_sleeve")).toBe(true);
    expect(kinds.has("helmet")).toBe(true);

    const backRoi = rois.find((r) => r.kind === "back_number")!;
    const nameRoi = rois.find((r) => r.kind === "nameplate")!;
    // Nameplate sits above back number along torso axis
    expect((nameRoi.box.y1 + nameRoi.box.y2) / 2).toBeLessThan(
      (backRoi.box.y1 + backRoi.box.y2) / 2,
    );
    expect(Math.abs(backRoi.angleRad)).toBeGreaterThan(0.05);
  });

  it("warps an RGBA crop cleanly into fixed output dimensions", () => {
    const w = 40;
    const h = 40;
    const rgba = new Uint8ClampedArray(w * h * 4);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const idx = (y * w + x) * 4;
        rgba[idx] = x >= 10 && x <= 30 ? 255 : 0;
        rgba[idx + 1] = y >= 10 && y <= 30 ? 200 : 0;
        rgba[idx + 2] = 50;
        rgba[idx + 3] = 255;
      }
    }
    const warped = warpRectifiedCropRgba(
      rgba,
      w,
      h,
      { box: { x1: 0.25, y1: 0.25, x2: 0.75, y2: 0.75 }, angleRad: 0 },
      16,
      8,
    );
    expect(warped.length).toBe(16 * 8 * 4);
    // Center pixel lies inside the bright 255/200/50 square
    const mid = (4 * 16 + 8) * 4;
    expect(warped[mid]).toBeGreaterThan(240);
    expect(warped[mid + 1]).toBeGreaterThan(190);
  });

  it("computes exact closed-vocabulary CTC forward posteriors (preferring '87' over '88' and '14')", () => {
    const alphabet = ["", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
    const makeRow = (probs: Record<string, number>) => {
      const row = new Array<number>(alphabet.length).fill(0.001);
      for (const [ch, p] of Object.entries(probs)) {
        const idx = alphabet.indexOf(ch);
        if (idx >= 0) row[idx] = p;
      }
      return row;
    };
    const frames = [
      makeRow({ "": 0.9 }),
      makeRow({ "8": 0.9 }),
      makeRow({ "8": 0.85, "": 0.1 }),
      makeRow({ "": 0.8 }),
      makeRow({ "7": 0.88, "1": 0.08 }),
      makeRow({ "": 0.92 }),
    ];

    const scores = scoreRosterCtcLogits(frames, alphabet, ["87", "88", "8", "14"]);
    expect(scores[0]?.text).toBe("87");
    expect(scores[0]?.probability).toBeGreaterThan(0.95);
  });

  it("scores 2-slot digit posteriors and emits '8_' partial cue when slot 1 is occluded", () => {
    // Slot 0 crisp '8' (0.94); Slot 1 flat uniform (occluded by stick)
    const slot0 = [0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.005, 0.94, 0.005, 0.015];
    const slot1 = [0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.10, 0.09, 0.09, 0.09];

    const decoded = scoreRosterDigitSlots([slot0, slot1], ["8", "14", "87", "88"]);
    expect(decoded.partialCue).not.toBeNull();
    expect(decoded.partialCue?.partialDigits).toBe("8_");
    expect(decoded.partialCue?.occludedSide).toBe("right");
    expect(decoded.candidates.slice(0, 3).map((c) => c.jerseyNumber).sort()).toEqual([
      "8",
      "87",
      "88",
    ]);
  });
});

describe("VLM prompt & parser partial-observation integration", () => {
  it("parses partialDigits, occludedSide, nameplate, and captainLetter into partialObservations without changing detectedPlayers shape", () => {
    const raw = JSON.stringify({
      detectedPlayers: [
        {
          team: "Wildcats",
          jerseyNumber: null,
          partialDigits: "8_",
          occludedSide: "right",
          digitCountHint: 2,
          nameplate: "MA___NALD",
          captainLetter: null,
          confidence: 0.78,
          isPrimary: true,
        },
        {
          team: "Wildcats",
          jerseyNumber: "88",
          confidence: 0.93,
          isPrimary: false,
        },
      ],
      sceneSummary: "Two Wildcats skaters breaking out.",
      actionMoment: "skating",
      cameraPerspective: "action",
      goaliePresent: false,
      puckVisible: true,
      compositionScore: 78,
      emotionScore: 72,
      storytellingScore: 74,
      semanticQualityScore: 76,
      narrativeCaption: "Breakout.",
      tags: ["hockey"],
    });

    const parsed = parseVlmJsonResponse(raw);
    // Strict backward compatibility on detectedPlayers entries
    expect(parsed.detectedPlayers[0]).toEqual({
      team: "Wildcats",
      jerseyNumber: null,
      confidence: 0.78,
      isPrimary: true,
      jerseyColor: null,
    });
    expect(parsed.partialObservations).toHaveLength(1);
    expect(parsed.partialObservations?.[0]).toMatchObject({
      playerIndex: 0,
      isPrimary: true,
      partialDigits: "8_",
      occludedSide: "right",
      digitCountHint: 2,
      nameplateText: "MA___NALD",
    });

    const enriched = applyHockeyIdentityHeuristics(parsed, TEST_CONFIG, SAMPLE_ROSTER);
    expect(enriched.detectedPlayers[0]?.jerseyNumber).toBe("87");
    expect(enriched.detectedPlayers[0]?.source).toBe("partial_deduction");
  });

  it("includes partialDigits, occludedSide, nameplate, and captainLetter schema in buildHockeyVlmPrompt without leaking player names", () => {
    const prompt = buildHockeyVlmPrompt(TEST_CONFIG, SAMPLE_ROSTER, false);
    expect(prompt).toContain("partialDigits");
    expect(prompt).toContain("occludedSide");
    expect(prompt).toContain("nameplate");
    expect(prompt).toContain("captainLetter");
    expect(prompt).not.toContain("MACDONALD");
    expect(prompt).not.toContain("Desjardins");
  });
});

describe("Pan-compensated multi-player burst tracklets & cross-frame partial fusion", () => {
  const box = (x1: number, y1: number, x2: number, y2: number): BoundingBoxNormalized => ({
    x1,
    y1,
    x2,
    y2,
  });

  it("links two skaters across a panning burst, fuses '8_' + '_7' -> #87, and excludes #88 on the second tracklet", () => {
    // Camera pans right by +0.06 normalized per frame across 3 burst frames.
    // Skater 1 (primary across all 3 frames): frame 0 sees "8_" (2 digits), frame 1 sees nothing, frame 2 sees "_7" (2 digits).
    // Skater 2 (secondary skater in the same burst): confirmed #14 on frame 1.
    const f0 = makePhoto("b-0", {
      burstId: "burst-pan",
      burstIndex: 0,
      burstSize: 3,
      lastModified: 1_700_000_000_000,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: box(0.20, 0.25, 0.36, 0.78),
        otherPlayerBoxes: [{ box: box(0.60, 0.28, 0.74, 0.76), score: 0.9, isReferee: false }],
        faceOrientation: "away",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true },
        ],
        partialObservations: [
          {
            playerIndex: 0,
            isPrimary: true,
            team: "Wildcats",
            partialDigits: "8_",
            occludedSide: "right",
            digitCountHint: 2,
            isGoalie: false,
            confidence: 0.85,
          },
        ],
      }),
    });

    const f1 = makePhoto("b-1", {
      burstId: "burst-pan",
      burstIndex: 1,
      burstSize: 3,
      lastModified: 1_700_000_000_120,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: box(0.26, 0.25, 0.42, 0.78),
        otherPlayerBoxes: [{ box: box(0.66, 0.28, 0.80, 0.76), score: 0.9, isReferee: false }],
        faceOrientation: "frontal",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.65, isPrimary: true },
          { team: "Wildcats", jerseyNumber: "14", confidence: 0.94, isPrimary: false },
        ],
      }),
    });

    const f2 = makePhoto("b-2", {
      burstId: "burst-pan",
      burstIndex: 2,
      burstSize: 3,
      lastModified: 1_700_000_000_240,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: box(0.32, 0.25, 0.48, 0.78),
        otherPlayerBoxes: [{ box: box(0.72, 0.28, 0.86, 0.76), score: 0.9, isReferee: false }],
        faceOrientation: "away",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true },
        ],
        partialObservations: [
          {
            playerIndex: 0,
            isPrimary: true,
            team: "Wildcats",
            partialDigits: "_7",
            occludedSide: "left",
            digitCountHint: 2,
            isGoalie: false,
            confidence: 0.85,
          },
        ],
      }),
    });

    const tracklets = buildBurstTracklets([f0, f1, f2]);
    expect(tracklets).toHaveLength(2);
    const primaryTracklet = tracklets.find((t) => t.primaryPhotoIds.size === 3);
    expect(primaryTracklet).toBeDefined();

    const updated = propagateCrossFrameHockeyIdentities([f0, f1, f2], TEST_CONFIG, SAMPLE_ROSTER);
    expect(updated.length).toBe(3);

    for (const frame of [f0, f1, f2]) {
      const primary = frame.matchedPlayers.find((mp) => mp.isPrimary);
      expect(primary?.jerseyNumber).toBe("87");
      expect(primary?.playerName).toBe("Riley MacDonald");
      expect(primary?.source).toBe("partial_deduction");
      // Deduced matches intentionally remain non-confirmed so coverage quotas are never inflated
      expect(isConfirmedMatch(frame, primary!)).toBe(false);
    }
  });

  it("does not join player tracklets when a crossing makes the geometric association ambiguous", () => {
    const f0 = makePhoto("cross-0", {
      burstId: "burst-cross",
      burstIndex: 0,
      burstSize: 2,
      lastModified: 1_700_000_000_000,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: box(0.31, 0.2, 0.49, 0.73),
        otherPlayerBoxes: [{ box: box(0.51, 0.2, 0.69, 0.73), score: 0.9, isReferee: false }],
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: "14", confidence: 0.94, isPrimary: true },
        ],
      }),
    });
    const f1 = makePhoto("cross-1", {
      burstId: "burst-cross",
      burstIndex: 1,
      burstSize: 2,
      lastModified: 1_700_000_000_100,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: box(0.39, 0.2, 0.57, 0.73),
        otherPlayerBoxes: [{ box: box(0.43, 0.2, 0.61, 0.73), score: 0.9, isReferee: false }],
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true },
        ],
      }),
    });

    const tracklets = buildBurstTracklets([f0, f1]);

    expect(tracklets).toHaveLength(4);
    expect(tracklets.every((tracklet) => tracklet.detections.length === 1)).toBe(true);

    propagateCrossFrameHockeyIdentities([f0, f1], TEST_CONFIG, SAMPLE_ROSTER);
    expect(f1.matchedPlayers.some((player) => player.isPrimary && player.jerseyNumber === "14")).toBe(false);
  });

  it("handles two distinct primary skaters in the same burst via separate tracklets instead of bailing out", () => {
    // Frame 0 & 1 focus on Skater A (left side, #14 confirmed on frame 0, occluded on frame 1).
    // Frame 2 & 3 focus on Skater B (right side, #88 confirmed on frame 2, occluded on frame 3).
    const makeMultiFrame = (
      id: string,
      idx: number,
      primaryBox: BoundingBoxNormalized,
      allBoxes: BoundingBoxNormalized[],
      confirmedNumber: string | null,
    ) =>
      makePhoto(id, {
        burstId: "burst-two-primaries",
        burstIndex: idx,
        burstSize: 4,
        lastModified: 1_700_000_000_000 + idx * 100,
        layer2: makeLayer2({
          playerCount: allBoxes.length,
          primarySubjectBox: primaryBox,
          otherPlayerBoxes: allBoxes
            .filter((b) => b !== primaryBox)
            .map((b) => ({ box: b, score: 0.9, isReferee: false })),
          faceOrientation: confirmedNumber ? "away" : "frontal",
        }),
        layer3: makeEmptyLayer3({
          detectedPlayers: [
            {
              team: "Wildcats",
              jerseyNumber: confirmedNumber,
              confidence: confirmedNumber ? 0.92 : 0.65,
              isPrimary: true,
            },
          ],
        }),
      });

    const leftBox = box(0.15, 0.25, 0.31, 0.78);
    const rightBox = box(0.62, 0.25, 0.78, 0.78);
    const frames = [
      makeMultiFrame("m0", 0, leftBox, [leftBox, rightBox], "14"),
      makeMultiFrame("m1", 1, leftBox, [leftBox, rightBox], null),
      makeMultiFrame("m2", 2, rightBox, [leftBox, rightBox], "88"),
      makeMultiFrame("m3", 3, rightBox, [leftBox, rightBox], null),
    ];

    propagateCrossFrameHockeyIdentities(frames, TEST_CONFIG, SAMPLE_ROSTER);
    expect(frames[1]!.matchedPlayers.find((p) => p.isPrimary)?.jerseyNumber).toBe("14");
    expect(frames[1]!.matchedPlayers.find((p) => p.isPrimary)?.source).toBe("burst_propagation");
    expect(frames[3]!.matchedPlayers.find((p) => p.isPrimary)?.jerseyNumber).toBe("88");
    expect(frames[3]!.matchedPlayers.find((p) => p.isPrimary)?.source).toBe("burst_propagation");
  });

  it("prefers unoccluded burst siblings when selecting burst identity anchors", () => {
    const primaryBox = box(0.35, 0.2, 0.55, 0.8);
    const overlappingBox = box(0.40, 0.25, 0.62, 0.8);
    const distantBox = box(0.75, 0.25, 0.90, 0.75);

    const occluded = makePhoto("anc-occluded", {
      burstId: "burst-anc",
      burstIndex: 0,
      burstSize: 2,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: primaryBox,
        otherPlayerBoxes: [{ box: overlappingBox, score: 0.9, isReferee: false }],
        faceOrientation: "away",
      }),
      layer3: null,
    });
    const clean = makePhoto("anc-clean", {
      burstId: "burst-anc",
      burstIndex: 1,
      burstSize: 2,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: primaryBox,
        otherPlayerBoxes: [{ box: distantBox, score: 0.9, isReferee: false }],
        faceOrientation: "away",
      }),
      layer3: null,
    });
    const unresolvedFront = makePhoto("anc-front", {
      burstId: "burst-anc",
      burstIndex: 0,
      burstSize: 3,
      layer2: makeLayer2({
        playerCount: 1,
        primarySubjectBox: primaryBox,
        faceOrientation: "frontal",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true },
        ],
      }),
    });

    expect(computePrimaryBoxOcclusion(occluded)).toBeGreaterThan(0.5);
    expect(computePrimaryBoxOcclusion(clean)).toBe(0);

    const anchors = selectBurstIdentityAnchorCandidates(
      [unresolvedFront, occluded, clean],
      "Wildcats",
      SAMPLE_ROSTER,
      1,
    );
    expect(anchors.map((a) => a.id)).toEqual(["anc-clean"]);
  });

  it("never hard-locks a player from a 1-letter privacy-roster initial alone", () => {
    const privacyRoster: RosterPlayer[] = [
      { jerseyNumber: "14", playerName: "Alex S", team: "Wildcats", position: "F" },
      { jerseyNumber: "24", playerName: "Jamie R", team: "Wildcats", position: "D" },
    ];
    const scored = scoreNameplateCandidates(
      { nameplateText: "S", confidence: 0.9, isGoalie: false },
      privacyRoster,
    );
    expect(scored.hardMatches.size).toBe(0);
    expect(scored.logScores.get("14")!).toBeGreaterThan(scored.logScores.get("24")!);

    // A noisy 1-letter nameplate observation must not silently resolve #14 without corroborating evidence.
    const photo = makePhoto("priv-1", {
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.75, isPrimary: true },
        ],
        partialObservations: [
          {
            playerIndex: 0,
            isPrimary: true,
            team: "Wildcats",
            nameplateText: "S",
            confidence: 0.9,
          },
        ],
      }),
    });
    const enriched = applyHockeyIdentityHeuristics(photo.layer3!, TEST_CONFIG, privacyRoster);
    expect(enriched.detectedPlayers[0]?.jerseyNumber).toBeNull();
  });

  it("never leaks a secondary teammate jersey onto an unresolved primary skater in Pass 2 fallback or contradicts primary partial digits", () => {
    // Frame 0 has NO primary bounding box (so Pass 1 tracklets cannot link it and Pass 2 runs),
    // and shows secondary teammate #88 while the primary skater has partial digits "1_" (compatible with #14, not #88).
    const f0 = makePhoto("leak-0", {
      burstId: "burst-leak",
      burstIndex: 0,
      burstSize: 2,
      lastModified: 1_700_000_000_000,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: undefined,
        faceOrientation: "away",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true },
          { team: "Wildcats", jerseyNumber: "88", confidence: 0.95, isPrimary: false },
        ],
        partialObservations: [
          {
            playerIndex: 0,
            isPrimary: true,
            team: "Wildcats",
            partialDigits: "1_",
            occludedSide: "right",
            digitCountHint: 2,
            isGoalie: false,
            confidence: 0.9,
          },
        ],
      }),
    });
    const f1 = makePhoto("leak-1", {
      burstId: "burst-leak",
      burstIndex: 1,
      burstSize: 2,
      lastModified: 1_700_000_000_120,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: undefined,
        faceOrientation: "away",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true },
          { team: "Wildcats", jerseyNumber: "88", confidence: 0.95, isPrimary: false },
        ],
      }),
    });

    propagateCrossFrameHockeyIdentities([f0, f1], TEST_CONFIG, SAMPLE_ROSTER);
    expect(f0.layer3?.detectedPlayers.find((p) => p.isPrimary)?.jerseyNumber).toBeNull();
    expect(f1.layer3?.detectedPlayers.find((p) => p.isPrimary)?.jerseyNumber).toBeNull();
  });

  it("solves crowded 12-player scrums fast without exponential dead-end backtracking", () => {
    const wildcats = SAMPLE_ROSTER.filter((r) => r.team === "Wildcats");
    const slots = [
      buildSlotFromObservations("confirmed_88", [], wildcats, "88"),
      buildSlotFromObservations("confirmed_14", [], wildcats, "14"),
      buildSlotFromObservations(
        "partial_8x",
        [
          {
            playerIndex: 2,
            isPrimary: true,
            partialDigits: "8_",
            digitCountHint: 2,
            isGoalie: false,
            confidence: 0.9,
          },
        ],
        wildcats,
        null,
      ),
      ...Array.from({ length: 9 }, (_, i) =>
        buildSlotFromObservations(`uninformative_${i}`, [], wildcats, null),
      ),
    ];

    const t0 = performance.now();
    const solved = solveAllDifferentAssignment(slots, wildcats);
    const elapsedMs = performance.now() - t0;

    expect(elapsedMs).toBeLessThan(100);
    expect(solved[2]?.resolved).toBe(true);
    expect(solved[2]?.bestJerseyNumber).toBe("87");
    for (let i = 3; i < slots.length; i += 1) {
      expect(solved[i]?.resolved).toBe(false);
    }
  });

  it("does not let Pass 2 copy Skater A onto a geometrically distinct unresolved Skater B in the same burst", () => {
    const leftBox = box(0.10, 0.25, 0.26, 0.78);
    const rightBox = box(0.70, 0.25, 0.86, 0.78);

    const f0 = makePhoto("sep-0", {
      burstId: "burst-sep",
      burstIndex: 0,
      burstSize: 2,
      lastModified: 1_700_000_000_000,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: leftBox,
        otherPlayerBoxes: [{ box: rightBox, score: 0.9, isReferee: false }],
        faceOrientation: "away",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: "14", confidence: 0.94, isPrimary: true },
          { team: "Wildcats", jerseyNumber: null, confidence: 0.6, isPrimary: false },
        ],
      }),
    });

    // Frame 1 switches primary focus to the right-side skater (unresolved) while left-side skater
    // is still visible as a secondary box without a confirmed jersey read on frame 1.
    const f1 = makePhoto("sep-1", {
      burstId: "burst-sep",
      burstIndex: 1,
      burstSize: 2,
      lastModified: 1_700_000_000_120,
      layer2: makeLayer2({
        playerCount: 2,
        primarySubjectBox: rightBox,
        otherPlayerBoxes: [{ box: leftBox, score: 0.9, isReferee: false }],
        faceOrientation: "frontal",
      }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [
          { team: "Wildcats", jerseyNumber: null, confidence: 0.65, isPrimary: true },
          { team: "Wildcats", jerseyNumber: null, confidence: 0.6, isPrimary: false },
        ],
      }),
    });

    propagateCrossFrameHockeyIdentities([f0, f1], TEST_CONFIG, SAMPLE_ROSTER);
    // Right-side primary skater must NOT inherit left-side #14
    expect(f1.layer3?.detectedPlayers.find((p) => p.isPrimary)?.jerseyNumber).toBeNull();
  });

  it("builds rectified jersey detail strips only for tilted skaters and stays silent when upright", () => {
    const width = 128;
    const height = 128;
    const rgba = new Uint8ClampedArray(width * height * 4);
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = 40;
      rgba[i + 1] = 110;
      rgba[i + 2] = 70;
      rgba[i + 3] = 255;
    }

    const makeKps = (tiltDx: number): Keypoint2D[] => {
      const kps: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, score: 0.9 }));
      kps[5] = { x: 0.36, y: 0.28, score: 0.92 }; // left_shoulder
      kps[6] = { x: 0.64, y: 0.28 + tiltDx * 0.4, score: 0.92 }; // right_shoulder
      kps[7] = { x: 0.28, y: 0.46, score: 0.85 }; // left_elbow
      kps[8] = { x: 0.72, y: 0.46 + tiltDx * 0.4, score: 0.85 }; // right_elbow
      kps[11] = { x: 0.36 + tiltDx, y: 0.68, score: 0.9 }; // left_hip
      kps[12] = { x: 0.64 + tiltDx, y: 0.68 + tiltDx * 0.4, score: 0.9 }; // right_hip
      return kps;
    };

    // Upright skater (< 8 deg lean) -> null strip so normal crops incur zero token overhead.
    expect(buildRectifiedJerseyDetailStripRgba(rgba, width, height, makeKps(0))).toBeNull();

    // Leaning skater (~28 deg torso lean) -> rectified detail strip matching crop width.
    const tilted = buildRectifiedJerseyDetailStripRgba(
      rgba,
      width,
      height,
      makeKps(0.22),
      { x1: 0.2, y1: 0.15, x2: 0.85, y2: 0.88 },
    );
    expect(tilted).not.toBeNull();
    expect(tilted!.width).toBe(384);
    expect(tilted!.height).toBeGreaterThan(32);
    expect(tilted!.includedKinds).toContain("back_number");
  });

  it("is idempotent across incremental runs and lets later direct VLM reads override earlier partial deductions", () => {
    const sharedBox = box(0.32, 0.22, 0.64, 0.86);
    // Chunk 1: frame 0 has partial read ("8_" + "MA___NALD" -> #87 via Pass 0), frame 1 is unnumbered frontal.
    const f0 = makePhoto("inc-0", {
      burstId: "burst-inc",
      burstIndex: 0,
      burstSize: 3,
      lastModified: 1_700_000_000_000,
      layer2: makeLayer2({ primarySubjectBox: sharedBox, faceOrientation: "away" }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [{ team: "Wildcats", jerseyNumber: null, confidence: 0.7, isPrimary: true }],
        partialObservations: [
          {
            playerIndex: 0,
            isPrimary: true,
            team: "Wildcats",
            partialDigits: "8_",
            digitCountHint: 2,
            nameplateText: "MA___NALD",
            isGoalie: false,
            confidence: 0.86,
          },
        ],
      }),
    });
    const f1 = makePhoto("inc-1", {
      burstId: "burst-inc",
      burstIndex: 1,
      burstSize: 3,
      lastModified: 1_700_000_000_090,
      layer2: makeLayer2({ primarySubjectBox: sharedBox, faceOrientation: "frontal" }),
      layer3: makeEmptyLayer3({
        detectedPlayers: [{ team: "Wildcats", jerseyNumber: null, confidence: 0.72, isPrimary: true }],
      }),
    });
    const f2 = makePhoto("inc-2", {
      burstId: "burst-inc",
      burstIndex: 2,
      burstSize: 3,
      lastModified: 1_700_000_000_180,
      layer2: makeLayer2({ primarySubjectBox: sharedBox, faceOrientation: "away" }),
      layer3: null,
    });

    // Incremental run 1: f0 resolves to #87 (partial_deduction), f1 inherits #87 via Pass 1 tracklet.
    const changed1 = propagateCrossFrameHockeyIdentities([f0, f1, f2], TEST_CONFIG, SAMPLE_ROSTER);
    expect(changed1.map((p) => p.id).sort()).toEqual(["inc-0", "inc-1"]);
    expect(f0.matchedPlayers[0]).toMatchObject({ jerseyNumber: "87", source: "partial_deduction" });
    expect(f1.matchedPlayers[0]).toMatchObject({ jerseyNumber: "87", source: "partial_deduction" });

    // Re-running with no changes is strictly idempotent (0 updates).
    expect(propagateCrossFrameHockeyIdentities([f0, f1, f2], TEST_CONFIG, SAMPLE_ROSTER)).toEqual([]);

    // Burst anchor selection: if #87 still lacks a confirmed read, f2 IS selected as an anchor;
    // if #87 is already confirmed elsewhere, f2 is skipped.
    expect(
      selectBurstIdentityAnchorCandidates(
        [f0, f1, f2],
        TEST_CONFIG.targetTeamName,
        SAMPLE_ROSTER,
        4,
        new Set(["87"]),
      ).map((p) => p.id),
    ).toEqual(["inc-2"]);
    expect(
      selectBurstIdentityAnchorCandidates(
        [f0, f1, f2],
        TEST_CONFIG.targetTeamName,
        SAMPLE_ROSTER,
        4,
        new Set(["14"]),
      ).map((p) => p.id),
    ).toEqual([]);

    // Chunk 2: f2 gets VLM-analyzed with a direct clean read of #88 (e.g. captaincy A + clean back number).
    // Because f0/f1 were derived partial_deductions rather than direct reads, direct read #88 wins on f1!
    f2.layer3 = makeEmptyLayer3({
      detectedPlayers: [{ team: "Wildcats", jerseyNumber: "88", confidence: 0.96, isPrimary: true }],
    });
    propagateCrossFrameHockeyIdentities([f0, f1, f2], TEST_CONFIG, SAMPLE_ROSTER);
    expect(f1.matchedPlayers[0]?.jerseyNumber).toBe("88");
    expect(f1.matchedPlayers[0]?.source).toBe("burst_propagation");
  });

});
