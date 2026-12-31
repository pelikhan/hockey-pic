import { describe, expect, it } from "vitest";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type ComputeWorkerRequest,
  type ComputeWorkerResponse,
  type Keypoint2D,
  type PhotoRecord,
  type RosterPlayer,
} from "../src/types";
import {
  extractPoseFeatureVector,
  inferPlayersFromPoseCorpus,
  learnPlayerPoseCorpus,
  needsPoseLearningAndInference,
  POSE_IDENTITY_VERSION,
  poseConsistencyCompatible,
  runPoseLearningAndInference,
} from "../src/lib/poseIdentity";
import { scoreAndRankAllPhotos, withTeamJersey } from "../src/lib/portfolioRanker";
import { ComputeWorkerClient } from "../src/lib/computeWorkerClient";
import { handleComputeWorkerRequest } from "../src/workers/computeWorker";
import { propagateCrossFrameHockeyIdentities } from "../src/pipeline/identityPropagation";
import { resolvePhotoPlayer } from "../src/components/photoPresentation";
import type { WorkerLike } from "../src/pipeline/workerClient";

const TEAM = "Sno-King Jr. Thunderbirds 14UAA";

const ROSTER: RosterPlayer[] = [
  { team: TEAM, jerseyNumber: "10", playerName: "Tall Lefty", position: "F" },
  { team: TEAM, jerseyNumber: "24", playerName: "Short Righty", position: "D" },
  { team: TEAM, jerseyNumber: "31", playerName: "Net Minder", position: "G" },
];

interface SkaterGeometry {
  cx: number;
  headY: number;
  /** Scale factor (zoom distance in frame) */
  scale: number;
  /** Relative stature vs helmet crown height */
  statureFactor: number;
  /** Relative leg-to-torso ratio */
  legFactor: number;
  /** Relative arm-to-torso ratio */
  armFactor: number;
  /** Shooting handedness: "L" puts left wrist lower than right wrist */
  handedness: "L" | "R";
}

function buildSkaterPose(geom: SkaterGeometry): {
  keypoints: Keypoint2D[];
  box: { x1: number; y1: number; x2: number; y2: number };
} {
  const s = geom.scale;
  const cx = geom.cx;
  const helmetH = 0.06 * s;
  const torsoH = 0.16 * s * geom.statureFactor;
  const thighH = 0.11 * s * geom.statureFactor * geom.legFactor;
  const shinH = 0.1 * s * geom.statureFactor * geom.legFactor;
  const armLen = 0.08 * s * geom.statureFactor * geom.armFactor;

  const boxTopY = geom.headY;
  const shoulderY = boxTopY + helmetH;
  const headMidY = boxTopY + helmetH * 0.55;
  const hipY = shoulderY + torsoH;
  const kneeY = hipY + thighH;
  const ankleY = kneeY + shinH;

  const shHalf = 0.045 * s;
  const hipHalf = 0.035 * s;

  // Left-shot: left wrist lower (larger y) than right wrist; Right-shot: inverse
  const lWristY = shoulderY + (geom.handedness === "L" ? torsoH * 1.05 : torsoH * 0.55);
  const rWristY = shoulderY + (geom.handedness === "L" ? torsoH * 0.55 : torsoH * 1.05);

  const kp = (x: number, y: number, score = 0.92): Keypoint2D => ({
    x,
    y,
    score,
  });

  const keypoints: Keypoint2D[] = [
    kp(cx, headMidY), // 0 nose
    kp(cx - 0.01 * s, headMidY - 0.005 * s), // 1 lEye
    kp(cx + 0.01 * s, headMidY - 0.005 * s), // 2 rEye
    kp(cx - 0.018 * s, headMidY), // 3 lEar
    kp(cx + 0.018 * s, headMidY), // 4 rEar
    kp(cx - shHalf, shoulderY), // 5 lShoulder
    kp(cx + shHalf, shoulderY), // 6 rShoulder
    kp(cx - shHalf - armLen * 0.3, shoulderY + armLen * 0.9), // 7 lElbow
    kp(cx + shHalf + armLen * 0.3, shoulderY + armLen * 0.9), // 8 rElbow
    kp(cx - shHalf * 0.6, lWristY), // 9 lWrist
    kp(cx + shHalf * 0.6, rWristY), // 10 rWrist
    kp(cx - hipHalf, hipY), // 11 lHip
    kp(cx + hipHalf, hipY), // 12 rHip
    kp(cx - hipHalf * 1.1, kneeY), // 13 lKnee
    kp(cx + hipHalf * 1.1, kneeY), // 14 rKnee
    kp(cx - hipHalf * 1.15, ankleY), // 15 lAnkle
    kp(cx + hipHalf * 1.15, ankleY), // 16 rAnkle
  ];

  const box = {
    x1: Math.max(0.01, cx - shHalf * 2.2),
    y1: Math.max(0.01, boxTopY),
    x2: Math.min(0.99, cx + shHalf * 2.2),
    y2: Math.min(0.99, ankleY + 0.03 * s),
  };

  return { keypoints, box };
}

function makePosePhoto(
  id: string,
  geom: SkaterGeometry,
  opts: Partial<{
    captureTimeMs: number;
    burstId: string;
    burstIndex: number;
    jerseyNumber: string | null;
    jerseyColor: "white" | "color";
    team: string;
    confidence: number;
    manualJerseyNumber: string | null;
    isBlurry: boolean;
    vlmAnalyzed: boolean;
    caption: string;
    actions: PhotoRecord["layer3"] extends infer L ? (L extends { actions: infer A } ? A : never) : never;
  }> = {},
): PhotoRecord {
  const { keypoints, box } = buildSkaterPose(geom);
  const captureTimeMs = opts.captureTimeMs ?? 1_700_000_000_000;
  const sharp = opts.isBlurry ? 22 : 82;
  const jersey = opts.jerseyNumber ?? null;
  const team = opts.team ?? TEAM;
  const conf = opts.confidence ?? 0.9;
  const isTarget = team === TEAM;
  const rosterHit = jersey ? ROSTER.find((r) => r.jerseyNumber === jersey) : undefined;

  return {
    id,
    sessionId: "sess-pose",
    stemKey: id,
    fileName: `${id}.JPG`,
    rawFileName: null,
    relativePath: `DCIM/${id}.JPG`,
    fingerprint: `fp-${id}`,
    fileSize: 500_000,
    lastModified: captureTimeMs,
    stageStatus: opts.isBlurry ? "rejected_blur" : "layer3_scored",
    burstId: opts.burstId ?? id,
    burstIndex: opts.burstIndex ?? 0,
    burstSize: 1,
    isBurstLeader: true,
    exif: {
      captureTimeMs,
      exposureTimeSec: 0.001,
      shutterLabel: "1/1000s",
      fNumber: 2.8,
      iso: 2000,
      focalLengthMm: 200,
      orientation: 1,
      cameraModel: "Canon EOS R6",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 5472,
      height: 3648,
      sharpnessScore: sharp,
      globalSharpnessScore: sharp - 5,
      backgroundBlurRatio: 2.2,
      opticalMotionScore: 68,
      exposureScore: 90,
      technicalQuality: sharp,
      dHashHex: "0011223344556677",
      dominantSwatchHex: "#162850",
      isBlurry: Boolean(opts.isBlurry),
    },
    layer2: {
      playerCount: 1,
      jerseyColor: opts.jerseyColor,
      primarySubjectBox: box,
      jerseyCropBox: box,
      eyeFocusBox: null,
      primaryKeypoints: keypoints,
      subjectSharpnessScore: sharp,
      subjectBackgroundBlurRatio: 2.1,
      faceEyeScore: 84,
      eyesVisible: true,
      faceOrientation: "frontal",
      poseMovementScore: 80,
      framingType: "whole_body",
      framingScore: 90,
    },
    layer3:
      opts.vlmAnalyzed === false
        ? null
        : {
            siglipActionScore: 78,
            siglipPortraitScore: 70,
            siglipFramingScore: 86,
            vlmAnalyzed: true,
            detectedPlayers: jersey
              ? [{ team, jerseyNumber: jersey, confidence: conf, isPrimary: true }]
              : isTarget
                ? [{ team, jerseyNumber: null, confidence: 0.4, isPrimary: true }]
                : [{ team, jerseyNumber: null, confidence: 0.85, isPrimary: true }],
            actions: opts.actions ?? ["skating"],
            caption: opts.caption ?? "Skater accelerating up ice",
            vlmCoolnessScore: 82,
            vlmFaceEyesVisible: true,
            needsJerseyReview: !jersey,
            modelUsed: "test-vlm",
          },
    matchedPlayers: jersey
      ? [
          {
            team,
            jerseyNumber: jersey,
            playerName: rosterHit?.playerName ?? null,
            position: rosterHit?.position,
            confidence: conf,
            isTargetTeam: isTarget,
            isPrimary: true,
            source: "vlm",
          },
        ]
      : [],
    manualJerseyNumber: opts.manualJerseyNumber ?? null,
    manualPlayerName: opts.manualJerseyNumber
      ? (ROSTER.find((r) => r.jerseyNumber === opts.manualJerseyNumber)?.playerName ?? null)
      : null,
    operatorDecision: "auto",
    starRating: 0,
    sharpnessSubScore: sharp,
    faceEyeSubScore: 84,
    movementSubScore: 80,
    framingSubScore: 90,
    editorialSubScore: 82,
    finalScore: opts.isBlurry ? 18 : 82,
    globalRank: 1,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
  };
}

const TALL_LEFTY: SkaterGeometry = {
  cx: 0.5,
  headY: 0.08,
  scale: 1.0,
  statureFactor: 1.25,
  legFactor: 1.18,
  armFactor: 1.15,
  handedness: "L",
};

const SHORT_RIGHTY: SkaterGeometry = {
  cx: 0.5,
  headY: 0.18,
  scale: 1.0,
  statureFactor: 0.82,
  legFactor: 0.85,
  armFactor: 0.88,
  handedness: "R",
};

describe("Non-face pose player learning and inference", () => {
  it("extracts scale-invariant anthropometric ratios and opposite-sign shooting handedness", () => {
    const close = makePosePhoto("p1", { ...TALL_LEFTY, scale: 1.1 });
    const distant = makePosePhoto("p2", { ...TALL_LEFTY, scale: 0.65 });
    const righty = makePosePhoto("p3", SHORT_RIGHTY);

    const fClose = extractPoseFeatureVector(close)!;
    const fDistant = extractPoseFeatureVector(distant)!;
    const fRighty = extractPoseFeatureVector(righty)!;

    expect(fClose).not.toBeNull();
    expect(fDistant).not.toBeNull();
    expect(Math.abs(fClose.statureHelmetUnits! - fDistant.statureHelmetUnits!)).toBeLessThan(0.03);
    expect(Math.abs(fClose.legToTorso! - fDistant.legToTorso!)).toBeLessThan(0.03);
    expect(fClose.wristDyNorm!).toBeGreaterThan(0.3);
    expect(fRighty.wristDyNorm!).toBeLessThan(-0.3);
  });

  it("learns from repeated reads of one number but abstains on both jersey colors", () => {
    const reads = Array.from({ length: 4 }, (_, i) =>
      makePosePhoto(`read-${i}`, TALL_LEFTY, { jerseyNumber: "10", jerseyColor: "white" }),
    );
    const unread = Array.from({ length: 34 }, (_, i) =>
      makePosePhoto(`q-${i}`, TALL_LEFTY, { jerseyColor: i % 2 ? "white" : "color" }),
    );
    const result = runPoseLearningAndInference([...reads, ...unread], TEAM, ROSTER);

    expect(result.corpus.prototypes).toMatchObject([{ jerseyNumber: "10", sampleCount: 4 }]);
    expect(result.inferredCount).toBe(0);
    expect(result.photos.slice(0, reads.length).map((p) => p.matchedPlayers)).toEqual(
      reads.map((p) => p.matchedPlayers),
    );
    for (const photo of result.photos.slice(reads.length)) {
      expect(photo.poseInference).toBeNull();
      expect(photo.matchedPlayers).toEqual([]);
    }
  });

  it("requires a distinct comparable runner-up even with a zero minimum gap", () => {
    const corpus = learnPlayerPoseCorpus([
      makePosePhoto("a", TALL_LEFTY, { jerseyNumber: "10" }),
      makePosePhoto("b", SHORT_RIGHTY, { jerseyNumber: "24" }),
    ], TEAM, ROSTER, { minSamplesPerPlayer: 1 });
    const query = makePosePhoto("q", TALL_LEFTY);
    // Without ankles the query has thigh, arm and neck measurements only.
    for (const ankle of query.layer2!.primaryKeypoints!.slice(15)) ankle.score = 0;
    expect(inferPlayersFromPoseCorpus([query], corpus, TEAM, ROSTER).inferredCount).toBe(1);
    const [best, other] = corpus.prototypes;
    for (const runnerUp of [
      { ...other, jerseyNumber: best.jerseyNumber },
      { ...other, medians: { ...other.medians, neckToTorso: null } },
    ]) {
      const result = inferPlayersFromPoseCorpus(
        [query], { ...corpus, prototypes: [best, runnerUp] }, TEAM, ROSTER, { minRunnerUpGap: 0 },
      );
      expect(result.inferredCount).toBe(0);
    }
  });

  it("learns player pose prototypes and infers unnumbered skaters without overwriting confirmed IDs", () => {
    const photos: PhotoRecord[] = [
      // Confirmed samples for #10 (tall left-shot)
      makePosePhoto("p10-a", { ...TALL_LEFTY, scale: 0.95 }, { jerseyNumber: "10", captureTimeMs: 1000 }),
      makePosePhoto("p10-b", { ...TALL_LEFTY, scale: 0.8, cx: 0.44 }, { jerseyNumber: "10", captureTimeMs: 4000 }),
      makePosePhoto("p10-c", { ...TALL_LEFTY, scale: 1.05, cx: 0.56 }, { jerseyNumber: "10", captureTimeMs: 8000 }),
      // Confirmed samples for #24 (short right-shot)
      makePosePhoto("p24-a", { ...SHORT_RIGHTY, scale: 0.95 }, { jerseyNumber: "24", captureTimeMs: 2000 }),
      makePosePhoto("p24-b", { ...SHORT_RIGHTY, scale: 0.75, cx: 0.6 }, { jerseyNumber: "24", captureTimeMs: 5000 }),
      makePosePhoto("p24-c", { ...SHORT_RIGHTY, scale: 1.05, cx: 0.35 }, { jerseyNumber: "24", captureTimeMs: 9000 }),
      // Unnumbered frontal target-team shots to infer
      makePosePhoto("q-10", { ...TALL_LEFTY, scale: 0.72, cx: 0.48 }, { jerseyNumber: null, captureTimeMs: 12_000 }),
      makePosePhoto("q-24", { ...SHORT_RIGHTY, scale: 0.85, cx: 0.52 }, { jerseyNumber: null, captureTimeMs: 15_000 }),
      makePosePhoto("manual", TALL_LEFTY, { manualJerseyNumber: "24" }),
      // Blurry, goalie, and opponent unnumbered shots that must NOT be inferred
      makePosePhoto("q-blur", TALL_LEFTY, { jerseyNumber: null, isBlurry: true, captureTimeMs: 18_000 }),
      makePosePhoto("q-goalie", TALL_LEFTY, {
        jerseyNumber: null,
        actions: ["goalie_save"],
        caption: "Goalie making pad save",
        captureTimeMs: 20_000,
      }),
      makePosePhoto("q-opp", SHORT_RIGHTY, {
        jerseyNumber: null,
        team: "Seattle Junior Admirals",
        captureTimeMs: 22_000,
      }),
    ];

    const corpus = learnPlayerPoseCorpus(photos, TEAM, ROSTER);
    expect(corpus.prototypes).toHaveLength(2);
    expect(corpus.prototypes.find((p) => p.jerseyNumber === "10")?.handedness).toBe("L");
    expect(corpus.prototypes.find((p) => p.jerseyNumber === "24")?.handedness).toBe("R");

    const result = inferPlayersFromPoseCorpus(photos, corpus, TEAM, ROSTER);
    const byId = new Map(result.photos.map((p) => [p.id, p]));

    expect(result.inferredCount).toBe(2);

    const inferred10 = byId.get("q-10")!;
    expect(inferred10.poseInference?.jerseyNumber).toBe("10");
    expect(inferred10.poseInference?.handednessMatch).toBe(true);
    expect(inferred10.poseInference!.confidence).toBeLessThan(0.7);
    expect(inferred10.matchedPlayers[0]).toMatchObject({
      jerseyNumber: "10",
      playerName: "Tall Lefty",
      source: "pose_inference",
      isTargetTeam: true,
    });
    expect(resolvePhotoPlayer(inferred10)?.isPoseInferred).toBe(true);

    const inferred24 = byId.get("q-24")!;
    expect(inferred24.poseInference?.jerseyNumber).toBe("24");
    expect(inferred24.matchedPlayers[0]?.source).toBe("pose_inference");
    const onlyGuesses = scoreAndRankAllPhotos(
      [inferred10, inferred24], DEFAULT_SCORING_WEIGHTS, ROSTER, DEFAULT_PORTFOLIO_CONFIG, TEAM,
    );
    expect(onlyGuesses.selectedPhotos).toHaveLength(2);
    expect(onlyGuesses.rosterCoverage.every((c) => c.status === "missing")).toBe(true);

    // Non-eligible shots stay unassigned
    expect(byId.get("q-blur")!.matchedPlayers).toHaveLength(0);
    expect(byId.get("q-goalie")!.matchedPlayers).toHaveLength(0);
    expect(byId.get("q-opp")!.matchedPlayers).toHaveLength(0);

    // Confirmed photos keep their original source untouched
    expect(byId.get("p10-a")!.matchedPlayers[0]?.source).toBe("vlm");
    expect(byId.get("p10-a")!.poseInference).toBeNull();
    expect(byId.get("manual")).toMatchObject({ manualJerseyNumber: "24", poseInference: null });
  });

  it("vetoes temporal burst propagation when shooting handedness flips or non-adjacent subject jumps", () => {
    const anchor = makePosePhoto("anchor", TALL_LEFTY, {
      jerseyNumber: "10",
      burstId: "b1",
      burstIndex: 0,
      captureTimeMs: 1_000_000,
    });
    const oppositeHand = makePosePhoto("opp-hand", SHORT_RIGHTY, {
      jerseyNumber: null,
      burstId: "b1",
      burstIndex: 1,
      captureTimeMs: 1_000_200,
    });
    const sameHandPannedFar = makePosePhoto(
      "pan-jump",
      { ...TALL_LEFTY, scale: 0.5, cx: 0.9 },
      {
        jerseyNumber: null,
        burstId: "b2",
        burstIndex: 0,
        captureTimeMs: 1_000_800,
      },
    );
    const samePlayerSameBurst = makePosePhoto(
      "same-player",
      { ...TALL_LEFTY, scale: 0.96, cx: 0.52 },
      {
        jerseyNumber: null,
        burstId: "b1",
        burstIndex: 1,
        captureTimeMs: 1_000_150,
      },
    );

    expect(poseConsistencyCompatible(anchor, oppositeHand)).toBe(false);
    expect(poseConsistencyCompatible(anchor, sameHandPannedFar)).toBe(false);
    expect(poseConsistencyCompatible(anchor, samePlayerSameBurst)).toBe(true);

    const updated = propagateCrossFrameHockeyIdentities(
      [anchor, oppositeHand, sameHandPannedFar, samePlayerSameBurst],
      { ...DEFAULT_PIPELINE_CONFIG, targetTeamName: TEAM },
      ROSTER,
    );
    expect(updated.map((p) => p.id)).toEqual(["same-player"]);
    expect(samePlayerSameBurst.matchedPlayers[0]).toMatchObject({
      jerseyNumber: "10",
      source: "burst_propagation",
    });
    expect(oppositeHand.matchedPlayers).toHaveLength(0);
    expect(sameHandPannedFar.matchedPlayers).toHaveLength(0);
  });

  it("refreshes old single-player guesses and stops re-running once evaluated", () => {
    const photos: PhotoRecord[] = [
      makePosePhoto("p10-1", TALL_LEFTY, { jerseyNumber: "10" }),
      makePosePhoto("p10-2", { ...TALL_LEFTY, scale: 0.85 }, { jerseyNumber: "10" }),
      makePosePhoto("q-1", { ...TALL_LEFTY, scale: 0.9 }, { jerseyNumber: null }),
    ];

    // Cached session from before pose learning existed -> must trigger automatic re-filter
    expect(needsPoseLearningAndInference(photos, null, TEAM, ROSTER)).toBe(true);
    expect(
      needsPoseLearningAndInference(
        photos,
        { poseCorpusVersion: POSE_IDENTITY_VERSION, learnedPosePlayers: 0 },
        TEAM,
        ROSTER,
      ),
    ).toBe(true);

    // Seed a cached guess, then re-evaluate with only the #10 reads available.
    const cached = runPoseLearningAndInference([
      ...photos,
      makePosePhoto("p24-1", SHORT_RIGHTY, { jerseyNumber: "24" }),
      makePosePhoto("p24-2", SHORT_RIGHTY, { jerseyNumber: "24" }),
    ], TEAM, ROSTER).photos.slice(0, photos.length);
    expect(cached[2].poseInference?.jerseyNumber).toBe("10");
    expect(
      needsPoseLearningAndInference(cached, { poseCorpusVersion: 1, learnedPosePlayers: 1 }, TEAM, ROSTER),
    ).toBe(true);

    const after = runPoseLearningAndInference(cached, TEAM, ROSTER);
    expect(after.updatedPhotoIds).toEqual(["q-1"]);
    expect(after.photos[2]).toMatchObject({ poseInference: null, matchedPlayers: [] });
    expect(
      needsPoseLearningAndInference(
        after.photos,
        {
          poseCorpusVersion: POSE_IDENTITY_VERSION,
          learnedPosePlayers: after.corpus.prototypes.length,
        },
        TEAM,
        ROSTER,
      ),
    ).toBe(false);
  });

  it("runs learnAndInferPoses in ComputeWorker and prefers confirmed jersey reads over pose estimates in quotas", async () => {
    const receivedTypes: string[] = [];
    const mockWorker: WorkerLike = {
      onmessage: null,
      onerror: null,
      postMessage(msg: unknown) {
        const req = msg as ComputeWorkerRequest;
        receivedTypes.push(req.type);
        queueMicrotask(() => {
          void handleComputeWorkerRequest(req, (response: ComputeWorkerResponse) => {
            mockWorker.onmessage?.({ data: response });
          });
        });
      },
      terminate() {},
    };

    const client = new ComputeWorkerClient(() => mockWorker);

    // Confirmed #10 photo has slightly lower score than unnumbered pose-inferred #10 photo
    const confirmedA = makePosePhoto("conf-10-a", TALL_LEFTY, {
      jerseyNumber: "10",
      burstId: "b-conf-a",
      captureTimeMs: 1000,
    });
    confirmedA.layer1!.sharpnessScore = 70;
    confirmedA.layer2!.subjectSharpnessScore = 70;

    const confirmedB = makePosePhoto("conf-10-b", { ...TALL_LEFTY, scale: 0.9 }, {
      jerseyNumber: "10",
      burstId: "b-conf-b",
      captureTimeMs: 3000,
    });
    confirmedB.layer1!.sharpnessScore = 68;
    confirmedB.layer2!.subjectSharpnessScore = 68;

    const inferredHigherScore = makePosePhoto("inf-10", { ...TALL_LEFTY, scale: 0.92 }, {
      jerseyNumber: null,
      burstId: "b-inf",
      captureTimeMs: 5000,
    });
    inferredHigherScore.layer1!.sharpnessScore = 96;
    inferredHigherScore.layer2!.subjectSharpnessScore = 96;

    const poseRes = await client.learnAndInferPoses({
      photos: [
        confirmedA, confirmedB, inferredHigherScore,
        makePosePhoto("conf-24-a", SHORT_RIGHTY, { jerseyNumber: "24" }),
        makePosePhoto("conf-24-b", SHORT_RIGHTY, { jerseyNumber: "24" }),
      ],
      targetTeamName: TEAM,
      roster: ROSTER,
    });

    expect(receivedTypes).toContain("learn_and_infer_poses");
    expect(poseRes.corpus.prototypes).toHaveLength(2);
    expect(poseRes.inferredCount).toBe(1);

    // One slot per skater: the quota for #10 must pick a confirmed photo.
    const ranked = scoreAndRankAllPhotos(
      poseRes.photos,
      DEFAULT_SCORING_WEIGHTS,
      ROSTER,
      {
        ...DEFAULT_PORTFOLIO_CONFIG,
        targetCount: 2,
        minPortraitsPerPlayer: 0,
        minBodyPerPlayer: 1,
        preferredMinPerPlayer: 1,
      },
      TEAM,
    );

    expect(ranked.selectedPhotos).toHaveLength(2);
    expect(ranked.selectedPhotos.map((p) => p.id)).toContain("conf-10-a");
    // Pose-inferred photo still retains its pose_inference source after ranking
    const rankedInferred = ranked.photos.find((p) => p.id === "inf-10")!;
    expect(rankedInferred.matchedPlayers[0]?.source).toBe("pose_inference");
    expect(rankedInferred.selectedForGame).toBe(false);
  });

  it("neither learns from nor guesses a player whose jersey is the other team's color", () => {
    const known = [1000, 4000, 8000].flatMap((captureTimeMs) => [
      makePosePhoto(`a-${captureTimeMs}`, TALL_LEFTY, { jerseyNumber: "10", jerseyColor: "white", captureTimeMs }),
      makePosePhoto(`b-${captureTimeMs}`, SHORT_RIGHTY, { jerseyNumber: "24", jerseyColor: "white", captureTimeMs }),
    ]);
    const unread = makePosePhoto("q", TALL_LEFTY, { jerseyColor: "color", captureTimeMs: 12_000 });
    const guessed = runPoseLearningAndInference([...known, unread], TEAM, ROSTER).photos;
    expect(guessed.find((p) => p.id === "q")!.poseInference?.jerseyNumber).toBe("10");

    const set = (jersey: "white" | "color" | null) =>
      guessed.map((p) => withTeamJersey(p, jersey, ROSTER, TEAM));

    const white = runPoseLearningAndInference(set("white"), TEAM, ROSTER);
    expect(white.corpus.prototypes).toHaveLength(2);
    expect(white.corpus.prototypes[0]?.sampleCount).toBe(3);
    expect(white.inferredCount).toBe(0);
    const ranked = scoreAndRankAllPhotos(
      white.photos,
      DEFAULT_SCORING_WEIGHTS,
      ROSTER,
      DEFAULT_PORTFOLIO_CONFIG,
      TEAM,
    );
    expect(
      ranked.photos.find((p) => p.id === "q")!.matchedPlayers.some((mp) => mp.isTargetTeam),
    ).toBe(false);

    // The numbers on the other team's jerseys teach nothing about our players.
    expect(runPoseLearningAndInference(set("color"), TEAM, ROSTER).corpus.prototypes).toEqual([]);

    // Without the setting, the guess is made again.
    const cleared = set(null);
    expect(needsPoseLearningAndInference(cleared, { poseCorpusVersion: POSE_IDENTITY_VERSION, learnedPosePlayers: 2 }, TEAM, ROSTER)).toBe(true);
  });
});
