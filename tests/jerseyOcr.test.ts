import { describe, expect, it } from "vitest";
import {
  DEFAULT_JERSEY_OCR_MODEL_ID,
  computePrimaryPlayerOcrCropBox,
  interpretJerseyOcrReads,
  mapFlorenceOcrRegionsToReads,
  parseOcrJerseyDigits,
  parseOcrNameplate,
  planJerseyOcrRois,
} from "../src/lib/jerseyOcr";
import { parseVlmJsonResponse } from "../src/lib/vlmPrompt";
import { isConfirmedMatch } from "../src/lib/roster";
import { propagateCrossFrameHockeyIdentities } from "../src/pipeline/identityPropagation";
import {
  DEFAULT_PIPELINE_CONFIG,
  type Keypoint2D,
  type PhotoRecord,
  type PipelineConfig,
  type RosterPlayer,
} from "../src/types";

const SAMPLE_ROSTER: RosterPlayer[] = [
  { team: "Wildcats", jerseyNumber: "4", playerName: "Maya Chen", position: "D" },
  { team: "Wildcats", jerseyNumber: "7", playerName: "Ava Kowalski", position: "F" },
  { team: "Wildcats", jerseyNumber: "14", playerName: "Claire Desjardins", position: "F" },
  { team: "Wildcats", jerseyNumber: "27", playerName: "Sadie Pelletier", position: "F" },
  { team: "Wildcats", jerseyNumber: "88", playerName: "Keira MacDonald", position: "F", nameplate: "MACDONALD" },
  { team: "Rivals", jerseyNumber: "14", playerName: "Opponent Fourteen", position: "F" },
];

function makeUprightKeypoints(): Keypoint2D[] {
  const kps: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: 0.5, y: 0.5, score: 0.1 }));
  kps[0] = { x: 0.5, y: 0.22, score: 0.9 }; // nose
  kps[5] = { x: 0.43, y: 0.32, score: 0.95 }; // left shoulder
  kps[6] = { x: 0.57, y: 0.32, score: 0.95 }; // right shoulder
  kps[7] = { x: 0.39, y: 0.46, score: 0.9 }; // left elbow
  kps[8] = { x: 0.61, y: 0.46, score: 0.9 }; // right elbow
  kps[11] = { x: 0.45, y: 0.56, score: 0.95 }; // left hip
  kps[12] = { x: 0.55, y: 0.56, score: 0.95 }; // right hip
  return kps;
}

describe("Lightweight jersey OCR front-end", () => {
  it("parses clean jersey numbers and rejects non-jersey noise", () => {
    expect(parseOcrJerseyDigits("14")).toEqual({ jerseyNumber: "14", cleanStandalone: true });
    expect(parseOcrJerseyDigits(" #88 ")).toEqual({ jerseyNumber: "88", cleanStandalone: true });
    expect(parseOcrJerseyDigits("07")).toEqual({ jerseyNumber: "7", cleanStandalone: true });
    expect(parseOcrJerseyDigits("00")).toEqual({ jerseyNumber: "00", cleanStandalone: true });
    expect(parseOcrJerseyDigits("14.")).toEqual({ jerseyNumber: "14", cleanStandalone: false });

    expect(parseOcrJerseyDigits("2026")).toBeNull();
    expect(parseOcrJerseyDigits("144")).toBeNull();
    expect(parseOcrJerseyDigits("CCM 14")).toBeNull();
    expect(parseOcrJerseyDigits("BAUER")).toBeNull();
    expect(parseOcrJerseyDigits("")).toBeNull();
  });

  it("extracts uppercase ASCII nameplates", () => {
    expect(parseOcrNameplate("MacDonald")).toBe("MACDONALD");
    expect(parseOcrNameplate("DES-JARDINS")).toBe("DESJARDINS");
    expect(parseOcrNameplate("AB")).toBeNull();
  });

  it("plans prioritized rectified ROIs from keypoints and falls back to jerseyCropBox", () => {
    const plans = planJerseyOcrRois(
      makeUprightKeypoints(),
      { x1: 0.35, y1: 0.15, x2: 0.65, y2: 0.85 },
      { x1: 0.38, y1: 0.25, x2: 0.62, y2: 0.6 },
      1200,
      800,
    );
    expect(plans.length).toBeGreaterThanOrEqual(1);
    expect(plans[0]!.kind).toBe("back_number");
    expect(plans[0]!.outWidth).toBe(192);
    expect(plans[0]!.outHeight).toBe(128);

    // Fallback when keypoints are missing
    const fallbackPlans = planJerseyOcrRois(
      null,
      null,
      { x1: 0.35, y1: 0.2, x2: 0.65, y2: 0.6 },
      1200,
      800,
    );
    expect(fallbackPlans).toHaveLength(1);
    expect(fallbackPlans[0]!.kind).toBe("back_number");

    // Filters out tiny crops (< 16px)
    const tinyPlans = planJerseyOcrRois(
      null,
      null,
      { x1: 0.5, y1: 0.5, x2: 0.51, y2: 0.51 },
      400,
      400,
    );
    expect(tinyPlans).toHaveLength(0);
  });

  it("fast-resolves unambiguous 2-digit back numbers without escalating to VLM", () => {
    const res = interpretJerseyOcrReads({
      reads: [{ kind: "back_number", text: "14", roiConfidence: 0.9 }],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: { team: "color", mainPlayer: "color" },
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });

    expect(res.resolved).toBe(true);
    expect(res.semantic.vlmAnalyzed).toBe(true);
    expect(res.semantic.needsJerseyReview).toBe(false);
    expect(res.semantic.modelUsed).toBe(DEFAULT_JERSEY_OCR_MODEL_ID);
    expect(res.semantic.detectedPlayers).toEqual([
      {
        team: "Wildcats",
        jerseyNumber: "14",
        confidence: 0.86,
        isPrimary: true,
        jerseyColor: "color",
        source: "jersey_ocr",
      },
    ]);
  });

  it("escalates single-digit reads that could be occluded 2-digit roster numbers unless corroborated or high-confidence standalone", () => {
    // Roster has both #7 and #27; a noisy "7." with low ROI confidence must escalate to VLM
    const ambiguous = interpretJerseyOcrReads({
      reads: [{ kind: "back_number", text: "7.", roiConfidence: 0.7 }],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(ambiguous.resolved).toBe(false);
    expect(ambiguous.escalationReason).toBe("ambiguous_single_digit");
    expect(ambiguous.semantic.vlmAnalyzed).toBe(false);
    expect(ambiguous.semantic.partialObservations?.[0]?.partialDigits).toBe("_7_");

    // Corroborated by sleeve -> resolves cleanly
    const corroborated = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "7.", roiConfidence: 0.7 },
        { kind: "left_sleeve", text: "7", roiConfidence: 0.75 },
      ],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(corroborated.resolved).toBe(true);
    expect(corroborated.semantic.detectedPlayers[0]?.jerseyNumber).toBe("7");
    expect(corroborated.semantic.detectedPlayers[0]?.confidence).toBe(0.92);
  });

  it("resolves unique nameplate matches and agreed sleeve reads when back number is unreadable", () => {
    const nameplateRes = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "", roiConfidence: 0.8 },
        { kind: "nameplate", text: "MACDONALD", roiConfidence: 0.82 },
      ],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(nameplateRes.resolved).toBe(true);
    expect(nameplateRes.semantic.detectedPlayers[0]?.jerseyNumber).toBe("88");

    const sleeveRes = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "???", roiConfidence: 0.8 },
        { kind: "left_sleeve", text: "14", roiConfidence: 0.78 },
      ],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(sleeveRes.resolved).toBe(true);
    expect(sleeveRes.semantic.detectedPlayers[0]?.jerseyNumber).toBe("14");
  });

  it("escalates conflicting ROIs, opponent jerseys, and empty rosters to VLM", () => {
    const conflict = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "14", roiConfidence: 0.9 },
        { kind: "left_sleeve", text: "88", roiConfidence: 0.85 },
      ],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(conflict.resolved).toBe(false);
    expect(conflict.escalationReason).toBe("ambiguous_conflict");

    const opponentTorso = interpretJerseyOcrReads({
      reads: [{ kind: "back_number", text: "14", roiConfidence: 0.9 }],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      isOpponentTorso: true,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(opponentTorso.resolved).toBe(false);
    expect(opponentTorso.escalationReason).toBe("opponent_jersey");

    const wrongColor = interpretJerseyOcrReads({
      reads: [{ kind: "back_number", text: "14", roiConfidence: 0.9 }],
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: { team: "color", mainPlayer: "white" },
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(wrongColor.resolved).toBe(false);
    expect(wrongColor.escalationReason).toBe("opponent_jersey");

    const emptyRoster = interpretJerseyOcrReads({
      reads: [{ kind: "back_number", text: "14", roiConfidence: 0.9 }],
      roster: [],
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(emptyRoster.resolved).toBe(false);
    expect(emptyRoster.escalationReason).toBe("empty_target_roster");
  });

  it("combines two partial single-digit reads on the same player into a unique 2-digit roster match instead of mislabeling as a 1-digit player", () => {
    const rosterWith1And16: RosterPlayer[] = [
      { team: "Thunderbirds", jerseyNumber: "1", playerName: "Player One", position: "RW" },
      { team: "Thunderbirds", jerseyNumber: "4", playerName: "Player Four", position: "LW" },
      { team: "Thunderbirds", jerseyNumber: "16", playerName: "Player Sixteen", position: "C" },
      { team: "Thunderbirds", jerseyNumber: "86", playerName: "Player EightySix", position: "D" },
    ];

    // Back shows "6" (partially occluded #16) and sleeve shows "1" (partially occluded #16)
    const backAndSleeve = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "6", roiConfidence: 0.88 },
        { kind: "right_sleeve", text: "1", roiConfidence: 0.8 },
      ],
      roster: rosterWith1And16,
      targetTeamName: "Thunderbirds",
      gameJersey: { team: "white", mainPlayer: "white" },
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(backAndSleeve.resolved).toBe(true);
    expect(backAndSleeve.semantic.detectedPlayers[0]?.jerseyNumber).toBe("16");

    // Both digits mapped into back_number region by Florence-2 -> still resolves #16, never #1
    const bothTorso = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "6", roiConfidence: 0.88 },
        { kind: "back_number", text: "1", roiConfidence: 0.88 },
      ],
      roster: rosterWith1And16,
      targetTeamName: "Thunderbirds",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(bothTorso.resolved).toBe(true);
    expect(bothTorso.semantic.detectedPlayers[0]?.jerseyNumber).toBe("16");

    // Full 2-digit back "16" + partial sleeve "1" (also on roster as #1) -> consistent, resolves #16
    const fullPlusPartial = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "16", roiConfidence: 0.88 },
        { kind: "right_sleeve", text: "1", roiConfidence: 0.8 },
      ],
      roster: rosterWith1And16,
      targetTeamName: "Thunderbirds",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(fullPlusPartial.resolved).toBe(true);
    expect(fullPlusPartial.semantic.detectedPlayers[0]?.jerseyNumber).toBe("16");
    expect(fullPlusPartial.semantic.detectedPlayers[0]?.confidence).toBe(0.92);

    // Ambiguous combo when both digit orders exist on roster (#12 and #21) -> never mislabels as #1
    const ambiguousRoster: RosterPlayer[] = [
      { team: "Thunderbirds", jerseyNumber: "1", playerName: "Player One", position: "RW" },
      { team: "Thunderbirds", jerseyNumber: "12", playerName: "Player Twelve", position: "C" },
      { team: "Thunderbirds", jerseyNumber: "21", playerName: "Player TwentyOne", position: "LW" },
    ];
    const ambiguousCombo = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "1", roiConfidence: 0.88 },
        { kind: "right_sleeve", text: "2", roiConfidence: 0.8 },
      ],
      roster: ambiguousRoster,
      targetTeamName: "Thunderbirds",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(ambiguousCombo.resolved).toBe(false);
    expect(ambiguousCombo.escalationReason).toBe("ambiguous_partial_combo");
    expect(
      ambiguousCombo.semantic.partialObservations?.map((o) => o.partialDigits).sort(),
    ).toEqual(["_1_", "_2_"]);

    // Non-combinable single digits (#1 and #4 when neither #14 nor #41 is on roster) -> conflict
    const nonCombinable = interpretJerseyOcrReads({
      reads: [
        { kind: "back_number", text: "1", roiConfidence: 0.88 },
        { kind: "right_sleeve", text: "4", roiConfidence: 0.8 },
      ],
      roster: rosterWith1And16,
      targetTeamName: "Thunderbirds",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(nonCombinable.resolved).toBe(false);
    expect(nonCombinable.escalationReason).toBe("ambiguous_conflict");
  });

  it("treats jersey_ocr matches as confirmed direct reads and burst propagation anchors", () => {
    const config: PipelineConfig = {
      ...DEFAULT_PIPELINE_CONFIG,
      targetTeamName: "Wildcats",
    };
    const makePhoto = (id: string, ts: number, hasOcr: boolean): PhotoRecord => ({
      id,
      sessionId: "s1",
      stemKey: id,
      fileName: `${id}.JPG`,
      rawFileName: null,
      relativePath: `${id}.JPG`,
      fingerprint: `fp-${id}`,
      fileSize: 1000,
      lastModified: ts,
      stageStatus: "layer3_scored",
      burstId: "b1",
      burstIndex: hasOcr ? 0 : 1,
      burstSize: 2,
      isBurstLeader: hasOcr,
      exif: {
        captureTimeMs: ts,
        exposureTimeSec: 0.001,
        shutterLabel: "1/1000",
        fNumber: 2.8,
        iso: 1600,
        focalLengthMm: 200,
        orientation: 1,
        cameraModel: "Canon",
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
      layer2: {
        playerCount: 1,
        primarySubjectBox: { x1: 0.3, y1: 0.2, x2: 0.6, y2: 0.8 },
        jerseyCropBox: { x1: 0.35, y1: 0.25, x2: 0.55, y2: 0.55 },
        eyeFocusBox: null,
        primaryKeypoints: null,
        faceEyeScore: 75,
        eyesVisible: true,
        faceOrientation: "frontal",
        poseMovementScore: 75,
        framingType: "whole_body",
        framingScore: 80,
        playerSharpnessScore: 80,
      },
      layer3: {
        siglipActionScore: 80,
        siglipPortraitScore: 75,
        siglipFramingScore: 80,
        vlmAnalyzed: true,
        detectedPlayers: hasOcr
          ? [
              {
                team: "Wildcats",
                jerseyNumber: "88",
                confidence: 0.86,
                isPrimary: true,
                source: "jersey_ocr",
              },
            ]
          : [
              {
                team: "Wildcats",
                jerseyNumber: null,
                confidence: 0.7,
                isPrimary: true,
              },
            ],
        actions: [],
        caption: "",
        vlmCoolnessScore: null,
        vlmFaceEyesVisible: null,
        needsJerseyReview: !hasOcr,
        modelUsed: hasOcr ? DEFAULT_JERSEY_OCR_MODEL_ID : "mock-vlm",
      },
      matchedPlayers: hasOcr
        ? [
            {
              team: "Wildcats",
              jerseyNumber: "88",
              playerName: "Keira MacDonald",
              position: "F",
              confidence: 0.86,
              isTargetTeam: true,
              isPrimary: true,
              source: "jersey_ocr",
            },
          ]
        : [],
      manualJerseyNumber: null,
      manualPlayerName: null,
      operatorDecision: "auto",
      starRating: 0,
      sharpnessSubScore: 80,
      faceEyeSubScore: 75,
      movementSubScore: 75,
      framingSubScore: 80,
      editorialSubScore: 75,
      finalScore: 78,
      globalRank: 1,
      selectedForGame: true,
      selectionRank: 1,
      selectionReason: "top_ranked",
    });

    const anchor = makePhoto("p1", 1_700_000_000_000, true);
    const sibling = makePhoto("p2", 1_700_000_000_120, false);

    expect(isConfirmedMatch(anchor, anchor.matchedPlayers[0]!)).toBe(true);

    const updated = propagateCrossFrameHockeyIdentities([anchor, sibling], config, SAMPLE_ROSTER);
    expect(updated.some((p) => p.id === "p2")).toBe(true);
    expect(sibling.matchedPlayers[0]?.jerseyNumber).toBe("88");
    expect(sibling.matchedPlayers[0]?.source).toBe("burst_propagation");
  });

  it("maps Florence-2 <OCR_WITH_REGION> boxes while filtering dasher-board ads and brand words", () => {
    const crop = computePrimaryPlayerOcrCropBox({ x1: 0.3, y1: 0.2, x2: 0.6, y2: 0.8 });
    expect(crop).not.toBeNull();
    const reads = mapFlorenceOcrRegionsToReads(
      ["</s>logix", "</s>SEATTLE", "</s>CCM", "</s>J.R. THUNDERBIRD", "</s>88", "</s>-0-0-1-0"],
      [
        [140, 2, 180, 2, 180, 12, 140, 12], // cy=0.035 -> top border dasher ad
        [182, 40, 198, 40, 198, 56, 182, 56], // cx=0.95 -> right border ad
        [30, 80, 60, 80, 60, 95, 30, 95], // CCM brand word
        [70, 100, 130, 100, 130, 118, 70, 118], // crest text without digits
        [75, 70, 125, 70, 125, 110, 75, 110], // center torso #88
        [40, 192, 90, 192, 90, 200, 40, 200], // cy=0.98 -> bottom border artifact
      ],
      200,
      200,
    );

    expect(reads.map((r) => r.text)).toContain("88");
    expect(reads.map((r) => r.text)).not.toContain("logix");
    expect(reads.map((r) => r.text)).not.toContain("SEATTLE");
    expect(reads.map((r) => r.text)).not.toContain("CCM");
    expect(reads.map((r) => r.text)).not.toContain("-0-0-1-0");

    const decision = interpretJerseyOcrReads({
      reads,
      roster: SAMPLE_ROSTER,
      targetTeamName: "Wildcats",
      gameJersey: null,
      modelId: DEFAULT_JERSEY_OCR_MODEL_ID,
    });
    expect(decision.resolved).toBe(true);
    expect(decision.semantic.detectedPlayers[0]?.jerseyNumber).toBe("88");
  });

  it("does not mark needsJerseyReview when primary target player is clear and a secondary player is unnumbered", () => {
    const raw = JSON.stringify({
      detectedPlayers: [
        {
          team: "target",
          jerseyNumber: "14",
          numberComplete: true,
          confidence: 0.92,
          isPrimary: true,
          isGoalie: false,
        },
        {
          team: "opponent",
          jerseyNumber: null,
          confidence: 0.4,
          isPrimary: false,
          isGoalie: false,
        },
      ],
      actions: ["skating"],
      caption: "Skater driving up ice past defender",
      vlmCoolnessScore: 86,
      vlmFaceEyesVisible: true,
      needsJerseyReview: false,
    });

    const parsed = parseVlmJsonResponse(raw, "mock-vlm", "Wildcats");
    expect(parsed.needsJerseyReview).toBe(false);
    expect(parsed.detectedPlayers[0]).toMatchObject({
      jerseyNumber: "14",
      isPrimary: true,
    });
  });
});
