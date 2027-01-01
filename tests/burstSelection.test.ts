import { describe, expect, it } from "vitest";
import {
  compareBurstPoses,
  evaluateBurstCandidateQuality,
  getControlEligibleIndices,
  selectBurstSurvivors,
} from "../src/lib/burstSelection";
import { ComputeWorkerClient } from "../src/lib/computeWorkerClient";
import { applyBurstSelectionToGroup, assignBursts } from "../src/lib/sdScanner";
import { handleComputeWorkerRequest } from "../src/workers/computeWorker";
import type { WorkerLike } from "../src/pipeline/workerClient";
import {
  DEFAULT_PIPELINE_CONFIG,
  type BoundingBoxNormalized,
  type ComputeWorkerRequest,
  type ComputeWorkerResponse,
  type FramingType,
  type HockeyPoseArchetype,
  type JerseyColor,
  type Keypoint2D,
  type Layer2PoseAnalysis,
  type OperatorDecision,
  type PhotoRecord,
} from "../src/types";

function makeKeypoints(opts?: {
  cx?: number;
  cy?: number;
  scale?: number;
  leftWrist?: [number, number];
  rightWrist?: [number, number];
  leftAnkle?: [number, number];
  rightAnkle?: [number, number];
  leftElbow?: [number, number];
  rightElbow?: [number, number];
  leftKnee?: [number, number];
  rightKnee?: [number, number];
}): Keypoint2D[] {
  const cx = opts?.cx ?? 0.5;
  const cy = opts?.cy ?? 0.5;
  const s = opts?.scale ?? 1.0;
  const p = (dx: number, dy: number, score = 0.9): Keypoint2D => ({
    x: cx + dx * s,
    y: cy + dy * s,
    score,
  });

  const lw = opts?.leftWrist ?? [-0.08, 0.02];
  const rw = opts?.rightWrist ?? [0.08, 0.02];
  const le = opts?.leftElbow ?? [-0.06, -0.02];
  const re = opts?.rightElbow ?? [0.06, -0.02];
  const lk = opts?.leftKnee ?? [-0.04, 0.14];
  const rk = opts?.rightKnee ?? [0.04, 0.14];
  const la = opts?.leftAnkle ?? [-0.05, 0.24];
  const ra = opts?.rightAnkle ?? [0.05, 0.24];

  // COCO-17 order: 0..4 head, 5..6 shoulders, 7..8 elbows, 9..10 wrists,
  // 11..12 hips, 13..14 knees, 15..16 ankles.
  return [
    p(0, -0.18),      // 0 nose
    p(-0.01, -0.19),  // 1 left eye
    p(0.01, -0.19),   // 2 right eye
    p(-0.02, -0.18),  // 3 left ear
    p(0.02, -0.18),   // 4 right ear
    p(-0.04, -0.10),  // 5 left shoulder
    p(0.04, -0.10),   // 6 right shoulder
    p(le[0], le[1]),  // 7 left elbow
    p(re[0], re[1]),  // 8 right elbow
    p(lw[0], lw[1]),  // 9 left wrist
    p(rw[0], rw[1]),  // 10 right wrist
    p(-0.035, 0.04),  // 11 left hip
    p(0.035, 0.04),   // 12 right hip
    p(lk[0], lk[1]),  // 13 left knee
    p(rk[0], rk[1]),  // 14 right knee
    p(la[0], la[1]),  // 15 left ankle
    p(ra[0], ra[1]),  // 16 right ankle
  ];
}

interface BurstFrameOpts {
  id: string;
  captureTimeMs: number;
  focus: number;
  poseArchetype?: HockeyPoseArchetype;
  poseAestheticScore?: number;
  poseMovementScore?: number;
  opticalMotionScore?: number;
  faceOrientation?: Layer2PoseAnalysis["faceOrientation"];
  eyesVisible?: boolean;
  faceEyeScore?: number;
  framingType?: FramingType;
  framingScore?: number;
  exposureScore?: number;
  playerFocusQuality?: Layer2PoseAnalysis["playerFocusQuality"];
  foregroundObstructionRatio?: number;
  teamJersey?: JerseyColor;
  jerseyColor?: JerseyColor | null;
  playerCount?: number;
  primarySubjectBox?: BoundingBoxNormalized | null;
  keypoints?: Keypoint2D[];
  operatorDecision?: OperatorDecision;
  starRating?: number;
  manualJerseyNumber?: string | null;
  manualPlayerName?: string | null;
}

function makeBurstFrame(opts: BurstFrameOpts): PhotoRecord {
  const focus = opts.focus;
  const poseArchetype = opts.poseArchetype ?? "skating_stride";
  const framingType = opts.framingType ?? "whole_body";
  const faceOrientation = opts.faceOrientation ?? "three_quarter";
  const eyesVisible = opts.eyesVisible ?? false;

  return {
    id: opts.id,
    sessionId: "game_1",
    stemKey: `DCIM/${opts.id}`,
    fileName: `${opts.id}.JPG`,
    rawFileName: null,
    relativePath: `DCIM/${opts.id}.JPG`,
    fileSize: 4_000_000,
    lastModified: opts.captureTimeMs,
    fingerprint: `fp_${opts.id}`,
    stageStatus: "layer2_scored",
    burstId: "",
    burstIndex: 0,
    burstSize: 1,
    isBurstLeader: false,
    exif: {
      captureTimeMs: opts.captureTimeMs,
      exposureTimeSec: 1 / 1250,
      shutterLabel: "1/1250",
      fNumber: 2.8,
      iso: 2500,
      focalLengthMm: 165,
      orientation: 1,
      cameraModel: "Canon EOS 7D Mark II",
      width: 5472,
      height: 3648,
    },
    layer1: {
      width: 5472,
      height: 3648,
      opticalMotionScore: opts.opticalMotionScore ?? 50,
      exposureScore: opts.exposureScore ?? 82,
      technicalQuality: focus,
      dHashHex: "aaaaaaaaaaaaaaaa",
      dominantSwatchHex: "#1c2d4a",
      foregroundObstructionRatio: opts.foregroundObstructionRatio ?? 0.04,
    },
    layer2: {
      playerCount: opts.playerCount ?? 3,
      primarySubjectBox:
        opts.primarySubjectBox === undefined
          ? {
              x1: 0.35,
              y1: 0.25,
              x2: 0.65,
              y2: 0.80,
            }
          : opts.primarySubjectBox,
      jerseyCropBox: { x1: 0.38, y1: 0.32, x2: 0.62, y2: 0.62 },
      eyeFocusBox: { x1: 0.44, y1: 0.26, x2: 0.56, y2: 0.34 },
      primaryKeypoints: opts.keypoints ?? makeKeypoints(),
      faceEyeScore: opts.faceEyeScore ?? (eyesVisible ? 78 : 35),
      eyesVisible,
      faceOrientation,
      poseMovementScore: opts.poseMovementScore ?? 65,
      poseArchetype,
      poseAestheticScore: opts.poseAestheticScore ?? 72,
      framingType,
      framingScore: opts.framingScore ?? 80,
      jerseyColor: opts.jerseyColor ?? "color",
      playerSharpnessScore: focus,
      playerFocusQuality: opts.playerFocusQuality ?? "sharp",
    },
    layer3: null,
    teamJersey: opts.teamJersey,
    matchedPlayers: [],
    sharpnessSubScore: focus,
    faceEyeSubScore: opts.faceEyeScore ?? (eyesVisible ? 78 : 35),
    movementSubScore: opts.poseMovementScore ?? 65,
    framingSubScore: opts.framingScore ?? 80,
    editorialSubScore: 70,
    finalScore: 0,
    globalRank: 0,
    selectedForGame: false,
    selectionRank: null,
    selectionReason: "not_selected",
    operatorDecision: opts.operatorDecision ?? "auto",
    starRating: opts.starRating ?? 0,
    manualJerseyNumber: opts.manualJerseyNumber ?? null,
    manualPlayerName: opts.manualPlayerName ?? null,
  };
}

describe("burstSelection — pose geometry & multi-player comparison", () => {
  it("is invariant to translation and uniform scale within the same-subject envelope and rejects extreme scale jumps", () => {
    const a = makeBurstFrame({
      id: "A",
      captureTimeMs: 1_000,
      focus: 94,
      keypoints: makeKeypoints({ cx: 0.36, cy: 0.46, scale: 0.95 }),
    });
    const b = makeBurstFrame({
      id: "B",
      captureTimeMs: 1_100,
      focus: 93,
      keypoints: makeKeypoints({ cx: 0.54, cy: 0.52, scale: 1.2 }),
    });
    const farScale = makeBurstFrame({
      id: "FAR",
      captureTimeMs: 1_200,
      focus: 93,
      keypoints: makeKeypoints({ cx: 0.50, cy: 0.50, scale: 1.6 }),
    });

    const cmp = compareBurstPoses(a, b);
    expect(cmp.relation).toBe("repeat");
    expect(cmp.sharedJointCount).toBe(8);
    expect(cmp.distance).not.toBeNull();
    expect(cmp.distance!).toBeLessThan(0.01);

    const cmpFar = compareBurstPoses(a, farScale);
    expect(cmpFar.relation).toBe("unknown");
    expect(cmpFar.abstainReason).toBe("torso_scale_mismatch");
  });

  it("ignores a single noisy wrist keypoint via the 2nd-largest limb displacement", () => {
    const a = makeBurstFrame({
      id: "A",
      captureTimeMs: 1_000,
      focus: 94,
      keypoints: makeKeypoints(),
    });
    const b = makeBurstFrame({
      id: "B",
      captureTimeMs: 1_100,
      focus: 93,
      // Only left wrist jumps wildly; all other 7 limb joints stay identical.
      keypoints: makeKeypoints({ leftWrist: [-0.30, -0.25] }),
    });

    const cmp = compareBurstPoses(a, b);
    expect(cmp.relation).toBe("repeat");
    expect(cmp.distance!).toBeLessThan(0.02);
  });

  it("treats low bounding-box IoU in multi-player traffic as a subject shift rather than a jersey-noise abstention", () => {
    const skaterLeft = makeBurstFrame({
      id: "L",
      captureTimeMs: 1_000,
      focus: 92,
      playerCount: 4,
      jerseyColor: "color",
      primarySubjectBox: { x1: 0.10, y1: 0.25, x2: 0.32, y2: 0.75 },
      keypoints: makeKeypoints({ cx: 0.21, cy: 0.50 }),
    });
    const skaterRight = makeBurstFrame({
      id: "R",
      captureTimeMs: 1_100,
      focus: 91,
      playerCount: 4,
      jerseyColor: "white",
      primarySubjectBox: { x1: 0.65, y1: 0.25, x2: 0.87, y2: 0.75 },
      keypoints: makeKeypoints({ cx: 0.76, cy: 0.50 }),
    });

    const cmp = compareBurstPoses(skaterLeft, skaterRight);
    expect(cmp.subjectShift).toBe(true);
    expect(cmp.relation).toBe("subject_shift");
  });

  it("does not misclassify same-skater high-IoU jersey color flips as subject shifts", () => {
    const f1 = makeBurstFrame({
      id: "F1",
      captureTimeMs: 1_000,
      focus: 95,
      playerCount: 3,
      jerseyColor: "color",
      primarySubjectBox: { x1: 0.35, y1: 0.25, x2: 0.63, y2: 0.77 },
      keypoints: makeKeypoints(),
    });
    const f2 = makeBurstFrame({
      id: "F2",
      captureTimeMs: 1_100,
      focus: 94,
      playerCount: 3,
      jerseyColor: "white",
      primarySubjectBox: { x1: 0.36, y1: 0.25, x2: 0.64, y2: 0.77 },
      keypoints: makeKeypoints(),
    });

    const cmp = compareBurstPoses(f1, f2);
    expect(cmp.subjectShift).toBe(false);
    expect(cmp.boxIoU).toBeGreaterThan(0.8);
    expect(cmp.relation).toBe("repeat");
  });
});

describe("burstSelection — worked fixture & hockey-aesthetic ranking", () => {
  it("keeps leader A and replaces pose-repeat B with distinct extension C while rejecting soft D", () => {
    const windupA = makeBurstFrame({
      id: "A",
      captureTimeMs: 10_000,
      focus: 94,
      poseArchetype: "skating_stride",
      poseAestheticScore: 70,
      poseMovementScore: 55,
      keypoints: makeKeypoints({
        leftElbow: [-0.05, -0.02],
        rightElbow: [0.05, -0.02],
        leftWrist: [-0.06, 0.02],
        rightWrist: [0.06, 0.02],
      }),
    });
    const repeatB = makeBurstFrame({
      id: "B",
      captureTimeMs: 10_100,
      focus: 93,
      poseArchetype: "skating_stride",
      poseAestheticScore: 70,
      poseMovementScore: 56,
      keypoints: makeKeypoints({
        leftElbow: [-0.052, -0.02],
        rightElbow: [0.051, -0.019],
        leftWrist: [-0.062, 0.021],
        rightWrist: [0.061, 0.02],
      }),
    });
    const extensionC = makeBurstFrame({
      id: "C",
      captureTimeMs: 10_200,
      focus: 89,
      poseArchetype: "shooting_reach",
      poseAestheticScore: 88,
      poseMovementScore: 84,
      keypoints: makeKeypoints({
        leftElbow: [-0.14, -0.08],
        rightElbow: [0.15, -0.09],
        leftWrist: [-0.22, -0.10],
        rightWrist: [0.24, -0.12],
        leftAnkle: [-0.12, 0.22],
        rightAnkle: [0.13, 0.20],
      }),
    });
    const softD = makeBurstFrame({
      id: "D",
      captureTimeMs: 10_300,
      focus: 68,
      poseArchetype: "shooting_reach",
      poseAestheticScore: 92,
      poseMovementScore: 94,
      keypoints: makeKeypoints({
        leftElbow: [-0.18, -0.10],
        rightElbow: [0.18, -0.12],
        leftWrist: [-0.26, -0.14],
        rightWrist: [0.26, -0.16],
      }),
    });

    const group = [windupA, repeatB, extensionC, softD];
    const eligible = getControlEligibleIndices(group);
    const decision = selectBurstSurvivors(group, eligible, 2, "distinct-v1");

    expect(decision.leaderIndex).toBe(0);
    expect(decision.keptIndices).toEqual([0, 2]);
    expect(decision.runnerUpSwap).toEqual({ outIndex: 1, inIndex: 2 });
  });

  it("promotes a tack-sharp high-drama eyes-visible whole-body frame over a focus-100 awkward_crop gliding leader", () => {
    const awkwardGlide0 = makeBurstFrame({
      id: "G0",
      captureTimeMs: 20_000,
      focus: 100,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 30,
      poseMovementScore: 22,
      faceOrientation: "away",
      eyesVisible: false,
      faceEyeScore: 15,
      framingType: "awkward_crop",
      framingScore: 38,
    });
    const awkwardGlide1 = makeBurstFrame({
      id: "G1",
      captureTimeMs: 20_100,
      focus: 100,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 34,
      poseMovementScore: 25,
      faceOrientation: "away",
      eyesVisible: false,
      faceEyeScore: 15,
      framingType: "awkward_crop",
      framingScore: 40,
    });
    const dramaticHit = makeBurstFrame({
      id: "HIT",
      captureTimeMs: 20_200,
      focus: 93,
      poseArchetype: "collision",
      poseAestheticScore: 90,
      poseMovementScore: 86,
      faceOrientation: "three_quarter",
      eyesVisible: true,
      faceEyeScore: 82,
      framingType: "whole_body",
      framingScore: 84,
      keypoints: makeKeypoints({
        leftElbow: [-0.14, -0.06],
        rightElbow: [0.14, -0.07],
        leftWrist: [-0.20, -0.09],
        rightWrist: [0.21, -0.10],
      }),
    });
    const cleanStride = makeBurstFrame({
      id: "STR",
      captureTimeMs: 20_300,
      focus: 97,
      poseArchetype: "skating_stride",
      poseAestheticScore: 74,
      poseMovementScore: 70,
      faceOrientation: "profile",
      eyesVisible: false,
      faceEyeScore: 42,
      framingType: "whole_body",
      framingScore: 82,
    });

    const out = assignBursts([awkwardGlide0, awkwardGlide1, dramaticHit, cleanStride], 450, 28, 2);
    expect(out.find((p) => p.id === "HIT")?.isBurstLeader).toBe(true);
    // HIT dominates the burst in quality; STR (no eyes, lower aesthetic quality) is collapsed rather than keeping a weaker 2nd frame.
    expect(out.filter((p) => p.stageStatus !== "burst_duplicate").map((p) => p.id)).toEqual([
      "HIT",
    ]);
  });

  it("refuses to promote a dramatic but soft challenger over a sharp leader", () => {
    const sharpLeader = makeBurstFrame({
      id: "SHARP",
      captureTimeMs: 30_000,
      focus: 94,
      poseArchetype: "skating_stride",
      poseAestheticScore: 68,
      faceOrientation: "profile",
      eyesVisible: false,
      faceEyeScore: 40,
      framingType: "whole_body",
    });
    const softDrama = makeBurstFrame({
      id: "SOFT",
      captureTimeMs: 30_100,
      focus: 58,
      poseArchetype: "goalie_save",
      poseAestheticScore: 95,
      poseMovementScore: 90,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 92,
      framingType: "whole_body",
    });
    const sharpAlt = makeBurstFrame({
      id: "ALT",
      captureTimeMs: 30_200,
      focus: 90,
      poseArchetype: "skating_stride",
      poseAestheticScore: 70,
      faceOrientation: "three_quarter",
      eyesVisible: true,
      faceEyeScore: 74,
      framingType: "whole_body",
    });

    const group = [sharpLeader, softDrama, sharpAlt];
    const eligible = getControlEligibleIndices(group);
    const decision = selectBurstSurvivors(group, eligible, 2, "distinct-v1", {
      minSharpnessGate: 60,
    });

    // SOFT fails sharpness gate for both leader promotion and runner-up;
    // sharpAlt (eyes visible, sharp 90) wins leader and weaker no-eyes sharpLeader is collapsed.
    expect(decision.keptIndices).not.toContain(1);
    expect(decision.leaderIndex).toBe(2);
    expect(decision.keptIndices).toEqual([2]);
  });

  it("penalizes opponent-jersey frames relative to equally sharp home-team skaters", () => {
    const opponent = makeBurstFrame({
      id: "OPP",
      captureTimeMs: 40_000,
      focus: 96,
      teamJersey: "color",
      jerseyColor: "white",
      poseArchetype: "collision",
      poseAestheticScore: 86,
      faceOrientation: "three_quarter",
      eyesVisible: true,
      faceEyeScore: 76,
    });
    const home = makeBurstFrame({
      id: "HOME",
      captureTimeMs: 40_100,
      focus: 95,
      teamJersey: "color",
      jerseyColor: "color",
      poseArchetype: "collision",
      poseAestheticScore: 86,
      faceOrientation: "three_quarter",
      eyesVisible: true,
      faceEyeScore: 76,
    });

    expect(evaluateBurstCandidateQuality(home).quality!).toBeGreaterThan(
      evaluateBurstCandidateQuality(opponent).quality! + 10,
    );
  });
});

describe("burstSelection — operator pins, policies, shadow parity & immutability", () => {
  it("never displaces an operator-pinned leader and never marks picked frames burst_duplicate", () => {
    const pinnedLeader = makeBurstFrame({
      id: "PIN",
      captureTimeMs: 50_000,
      focus: 98,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 32,
      faceOrientation: "away",
      eyesVisible: false,
      framingType: "awkward_crop",
      starRating: 4,
    });
    const dramatic = makeBurstFrame({
      id: "DRAMA",
      captureTimeMs: 50_100,
      focus: 96,
      poseArchetype: "goalie_save",
      poseAestheticScore: 92,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 90,
      framingType: "whole_body",
    });
    const pickedThird = makeBurstFrame({
      id: "PICK3",
      captureTimeMs: 50_200,
      focus: 75,
      operatorDecision: "pick",
    });

    const out = assignBursts([pinnedLeader, dramatic, pickedThird], 450, 28, 2);
    expect(out.find((p) => p.id === "PIN")?.isBurstLeader).toBe(true);
    expect(out.find((p) => p.id === "PICK3")?.stageStatus).not.toBe("burst_duplicate");
  });

  it("enforces exact shadow/control parity while preserving distinct-v1 diagnostic reason", () => {
    const f0 = makeBurstFrame({
      id: "F0",
      captureTimeMs: 60_000,
      focus: 99,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 35,
      faceOrientation: "away",
      eyesVisible: false,
      framingType: "awkward_crop",
    });
    const f1 = makeBurstFrame({
      id: "F1",
      captureTimeMs: 60_100,
      focus: 98,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 36,
      faceOrientation: "away",
      eyesVisible: false,
      framingType: "awkward_crop",
    });
    const f2 = makeBurstFrame({
      id: "F2",
      captureTimeMs: 60_200,
      focus: 95,
      poseArchetype: "goalie_save",
      poseAestheticScore: 92,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 88,
      framingType: "whole_body",
    });

    const group = [f0, f1, f2];
    const eligible = getControlEligibleIndices(group);
    const control = selectBurstSurvivors(group, eligible, 2, "control");
    const shadow = selectBurstSurvivors(group, eligible, 2, "shadow");
    const distinct = selectBurstSurvivors(group, eligible, 2, "distinct-v1");

    expect(shadow.leaderIndex).toBe(control.leaderIndex);
    expect(shadow.keptIndices).toEqual(control.keptIndices);
    expect(shadow.reason).toBe(distinct.reason);
    expect(distinct.leaderIndex).toBe(2);
    expect(distinct.leaderIndex).not.toBe(control.leaderIndex);
  });

  it("supports k=1 and k=3 and never mutates input PhotoRecords", () => {
    const frames = [0, 1, 2, 3].map((i) =>
      makeBurstFrame({
        id: `K${i}`,
        captureTimeMs: 70_000 + i * 100,
        focus: 95 - i,
        poseArchetype: i === 2 ? "collision" : "skating_stride",
        poseAestheticScore: i === 2 ? 90 : 68,
        eyesVisible: i === 2,
        faceOrientation: i === 2 ? "frontal" : "profile",
        faceEyeScore: i === 2 ? 86 : 40,
        keypoints: makeKeypoints({
          leftWrist: [-0.08 - i * 0.05, 0.02 - i * 0.04],
          rightWrist: [0.08 + i * 0.05, 0.02 - i * 0.04],
        }),
      }),
    );

    const snapshot = JSON.stringify(frames);
    const k1 = assignBursts(frames, 450, 28, 1);
    const k3 = assignBursts(frames, 450, 28, 3);

    expect(JSON.stringify(frames)).toBe(snapshot);
    expect(k1.filter((p) => p.stageStatus !== "burst_duplicate")).toHaveLength(1);
    expect(k1.find((p) => p.isBurstLeader)?.id).toBe("K2");
    expect(k3.filter((p) => p.stageStatus !== "burst_duplicate")).toHaveLength(3);
  });
});

describe("burstSelection — worker transport & late operator-edit re-evaluation", () => {
  it("threads burstSelectionPolicy and minSharpnessGate through ComputeWorkerClient.assignBursts", async () => {
    const mockWorker: WorkerLike = {
      onmessage: null,
      onerror: null,
      postMessage(msg: unknown) {
        const req = msg as ComputeWorkerRequest;
        queueMicrotask(() => {
          void handleComputeWorkerRequest(req, (response: ComputeWorkerResponse) => {
            mockWorker.onmessage?.({ data: response });
          });
        });
      },
      terminate() {},
    };
    const client = new ComputeWorkerClient(() => mockWorker);
    const photos = [
      makeBurstFrame({
        id: "W0",
        captureTimeMs: 80_000,
        focus: 99,
        poseArchetype: "gliding_upright",
        poseAestheticScore: 30,
        faceOrientation: "away",
        eyesVisible: false,
        framingType: "awkward_crop",
      }),
      makeBurstFrame({
        id: "W1",
        captureTimeMs: 80_100,
        focus: 94,
        poseArchetype: "collision",
        poseAestheticScore: 90,
        faceOrientation: "frontal",
        eyesVisible: true,
        faceEyeScore: 86,
        framingType: "whole_body",
      }),
      makeBurstFrame({
        id: "W2",
        captureTimeMs: 80_200,
        focus: 90,
        poseArchetype: "skating_stride",
        poseAestheticScore: 72,
      }),
    ];

    const controlRes = await client.assignBursts({
      photos,
      burstGapMs: DEFAULT_PIPELINE_CONFIG.burstGapMs,
      burstHashSplitDistance: DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
      maxSurvivorsPerSubBurst: 2,
      burstSelectionPolicy: "control",
      minSharpnessGate: 60,
    });
    const distinctRes = await client.assignBursts({
      photos,
      burstGapMs: DEFAULT_PIPELINE_CONFIG.burstGapMs,
      burstHashSplitDistance: DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
      maxSurvivorsPerSubBurst: 2,
      burstSelectionPolicy: "distinct-v1",
      minSharpnessGate: 60,
    });

    expect(controlRes.find((p) => p.isBurstLeader)?.id).toBe("W0");
    expect(distinctRes.find((p) => p.isBurstLeader)?.id).toBe("W1");
    client.terminate();
  });

  it("recomputes burst leader and restores previously duplicate frame after a late operator reject", () => {
    const f0 = makeBurstFrame({ id: "E0", captureTimeMs: 90_000, focus: 96 });
    const f1 = makeBurstFrame({ id: "E1", captureTimeMs: 90_100, focus: 94 });
    const f2 = makeBurstFrame({ id: "E2", captureTimeMs: 90_200, focus: 90 });

    const bursted = assignBursts([f0, f1, f2], 450, 28, 2);
    const leader = bursted.find((p) => p.isBurstLeader)!;
    const duplicate = bursted.find((p) => p.stageStatus === "burst_duplicate")!;
    expect(duplicate).toBeDefined();

    // Simulate a late operator reject on the leader after worker assignment.
    leader.operatorDecision = "reject";
    applyBurstSelectionToGroup(bursted, leader.burstId!, 2, "distinct-v1");

    expect(leader.isBurstLeader).toBe(false);
    expect(duplicate.stageStatus).toBe("layer2_scored");
    expect(bursted.filter((p) => p.isBurstLeader)).toHaveLength(1);
  });
});

describe("burstSelection — review regression cases", () => {
  it("preserves an operator-pinned control runner-up after a leader swap instead of marking it burst_duplicate", () => {
    const f0 = makeBurstFrame({
      id: "F0_AWK",
      captureTimeMs: 100_000,
      focus: 98,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 30,
      faceOrientation: "away",
      eyesVisible: false,
      framingType: "awkward_crop",
    });
    const f1Pinned = makeBurstFrame({
      id: "F1_PINNED",
      captureTimeMs: 100_100,
      focus: 95,
      starRating: 5,
      manualJerseyNumber: "14",
    });
    const f2Drama = makeBurstFrame({
      id: "F2_DRAMA",
      captureTimeMs: 100_200,
      focus: 93,
      poseArchetype: "shooting_reach",
      poseAestheticScore: 92,
      poseMovementScore: 88,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 88,
      framingType: "whole_body",
    });

    const out = assignBursts([f0, f1Pinned, f2Drama], 450, 28, 2);
    expect(out.find((p) => p.id === "F2_DRAMA")?.isBurstLeader).toBe(true);
    expect(out.find((p) => p.id === "F1_PINNED")?.stageStatus).toBe("layer2_scored");
    expect(out.find((p) => p.id === "F0_AWK")?.stageStatus).toBe("burst_duplicate");
  });

  it("compares defects individually so a back_focused challenger cannot replace a sharp opponent_jersey baseline", () => {
    const leader = makeBurstFrame({
      id: "L",
      captureTimeMs: 110_000,
      focus: 96,
      teamJersey: "color",
      jerseyColor: "color",
    });
    const oppBaseline = makeBurstFrame({
      id: "OPP_SHARP",
      captureTimeMs: 110_100,
      focus: 90,
      teamJersey: "color",
      jerseyColor: "white",
      playerFocusQuality: "sharp",
      framingType: "whole_body",
    });
    const backFocusedChallenger = makeBurstFrame({
      id: "BACK_FOCUSED",
      captureTimeMs: 110_200,
      focus: 78,
      teamJersey: "color",
      jerseyColor: "color",
      playerFocusQuality: "back_focused",
      poseArchetype: "collision",
      poseAestheticScore: 92,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 90,
      keypoints: makeKeypoints({
        leftWrist: [-0.22, -0.10],
        rightWrist: [0.22, -0.10],
      }),
    });

    const group = [leader, oppBaseline, backFocusedChallenger];
    const eligible = getControlEligibleIndices(group);
    const decision = selectBurstSurvivors(group, eligible, 2, "distinct-v1");

    expect(decision.keptIndices).toEqual([0]);
    expect(decision.keptIndices).not.toContain(2);
  });

  it("reports runnerUpSwap as null and reason as hockey_aesthetic when control runner-up swaps into Slot 1 and collapses weak Slot 2", () => {
    const f0 = makeBurstFrame({
      id: "A",
      captureTimeMs: 120_000,
      focus: 99,
      poseArchetype: "gliding_upright",
      poseAestheticScore: 34,
      faceOrientation: "away",
      eyesVisible: false,
      framingType: "awkward_crop",
    });
    const f1 = makeBurstFrame({
      id: "B",
      captureTimeMs: 120_100,
      focus: 96,
      poseArchetype: "goalie_save",
      poseAestheticScore: 92,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 90,
      framingType: "whole_body",
    });

    const group = [f0, f1];
    const eligible = getControlEligibleIndices(group);
    const decision = selectBurstSurvivors(group, eligible, 2, "distinct-v1");

    expect(decision.leaderSwap).toEqual({ outIndex: 0, inIndex: 1 });
    expect(decision.runnerUpSwap).toBeNull();
    expect(decision.keptIndices).toEqual([1]);
    expect(decision.reason).toBe("hockey_aesthetic");
  });

  it("abstains in compareBurstPoses when primarySubjectBox is missing instead of matching skaters across the rink", () => {
    const leftSkater = makeBurstFrame({
      id: "LEFT",
      captureTimeMs: 130_000,
      focus: 94,
      primarySubjectBox: null,
      keypoints: makeKeypoints({ cx: 0.15, cy: 0.50 }),
    });
    const rightSkater = makeBurstFrame({
      id: "RIGHT",
      captureTimeMs: 130_100,
      focus: 93,
      primarySubjectBox: null,
      keypoints: makeKeypoints({ cx: 0.85, cy: 0.50 }),
    });

    const cmp = compareBurstPoses(leftSkater, rightSkater);
    expect(cmp.relation).toBe("unknown");
    expect(cmp.abstainReason).toBe("missing_subject_box");
    expect(cmp.sameSubject).toBe(false);
  });

  it("enforces minSharpnessGate in getControlEligibleIndices so sub-gate frames cannot occupy survivor slots", () => {
    const sharp1 = makeBurstFrame({ id: "S1", captureTimeMs: 140_000, focus: 90 });
    const soft = makeBurstFrame({ id: "S2_SOFT", captureTimeMs: 140_100, focus: 50 });
    const sharp2 = makeBurstFrame({ id: "S3", captureTimeMs: 140_200, focus: 82 });

    expect(getControlEligibleIndices([sharp1, soft, sharp2], 60)).toEqual([0, 2]);
    expect(getControlEligibleIndices([sharp1, soft, sharp2], 44)).toEqual([0, 2, 1]);

    const out = assignBursts([sharp1, soft, sharp2], 450, 28, 1, "distinct-v1", {
      minSharpnessGate: 60,
    });
    expect(out.find((p) => p.id === "S1")?.isBurstLeader).toBe(true);
    expect(out.find((p) => p.id === "S3")?.stageStatus).toBe("burst_duplicate");
    expect(out.find((p) => p.id === "S2_SOFT")?.isBurstLeader).toBe(false);
    expect(out.find((p) => p.id === "S2_SOFT")?.stageStatus).toBe("rejected_blur");
  });

  it("does not grant repeat-swap focus/margin relaxation or different_pose reason to a challenger that is still a repeat", () => {
    const identicalKps = makeKeypoints({ cx: 0.5, cy: 0.52 });
    const f0 = makeBurstFrame({
      id: "R0",
      captureTimeMs: 150_000,
      focus: 96,
      poseArchetype: "skating_stride",
      poseAestheticScore: 99,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 99,
      keypoints: identicalKps,
    });
    // Control runner-up: sharper than R2, repeat of R0.
    const f1 = makeBurstFrame({
      id: "R1",
      captureTimeMs: 150_100,
      focus: 90,
      poseArchetype: "skating_stride",
      poseAestheticScore: 76,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 75,
      keypoints: identicalKps,
    });
    // Challenger: 10 points softer (exceeds non-repeat maxDrop=8 when focus < 82) AND still an identical repeat pose.
    const f2 = makeBurstFrame({
      id: "R2",
      captureTimeMs: 150_200,
      focus: 80,
      poseArchetype: "skating_stride",
      poseAestheticScore: 95,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 95,
      keypoints: identicalKps,
    });

    const group = [f0, f1, f2];
    const eligible = getControlEligibleIndices(group);
    const decision = selectBurstSurvivors(group, eligible, 2, "distinct-v1");

    // Both f1 and f2 are identical repeats of f0; distinct-v1 collapses to 1 survivor.
    expect(decision.keptIndices).toEqual([0]);
    expect(decision.runnerUpSwap).toBeNull();
    expect(decision.reason).toBe("no_safe_alternative");
    expect(decision.trace.candidates[0]?.isRepeat).toBe(true);
    expect(decision.trace.candidates[0]?.rejectionReason).toBe("below_focus_margin");

    // Marginal repeat challenger within focus margin (< +1.5 aesthetic gain) must also be rejected.
    const f2Marginal = makeBurstFrame({
      id: "R2_MARGINAL",
      captureTimeMs: 150_200,
      focus: 88,
      poseArchetype: "skating_stride",
      poseAestheticScore: 81,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 79,
      keypoints: identicalKps,
    });
    const marginalGroup = [f0, f1, f2Marginal];
    const marginalDecision = selectBurstSurvivors(
      marginalGroup,
      getControlEligibleIndices(marginalGroup),
      2,
      "distinct-v1",
    );
    expect(marginalDecision.keptIndices).toEqual([0]);
    expect(marginalDecision.reason).toBe("no_safe_alternative");
    expect(marginalDecision.trace.candidates[0]?.isRepeat).toBe(true);

    // Even when a repeat challenger beats the baseline aesthetically, distinct-v1 still collapses
    // repeat-only bursts to 1 survivor and never reports different_pose.
    const f2SharpAesthetic = makeBurstFrame({
      id: "R2_SHARP",
      captureTimeMs: 150_200,
      focus: 86,
      poseArchetype: "skating_stride",
      poseAestheticScore: 98,
      faceOrientation: "frontal",
      eyesVisible: true,
      faceEyeScore: 98,
      keypoints: identicalKps,
    });
    const aestheticGroup = [f0, f1, f2SharpAesthetic];
    const aestheticDecision = selectBurstSurvivors(
      aestheticGroup,
      getControlEligibleIndices(aestheticGroup),
      2,
      "distinct-v1",
    );
    expect(aestheticDecision.keptIndices).toEqual([0]);
    expect(aestheticDecision.reason).not.toBe("different_pose");
    expect(aestheticDecision.trace.candidates[0]?.isRepeat).toBe(true);
  });

  it("caps panoramic phase rescue at 2 non-pinned survivors by swapping instead of adding a 3rd frame", () => {
    const frames = [0, 1, 2, 3].map((i) =>
      makeBurstFrame({
        id: `PANO_${i}`,
        captureTimeMs: 170_000 + i * 100,
        focus: 95 - i,
        poseArchetype: i === 1 ? "shooting_reach" : "skating_stride",
        poseAestheticScore: i === 1 ? 90 : 88,
        eyesVisible: true,
        faceOrientation: "frontal",
        faceEyeScore: 84,
        keypoints: makeKeypoints({
          leftWrist: [-0.08 - i * 0.14, 0.02 - i * 0.08],
          rightWrist: [0.08 + i * 0.14, 0.02 - i * 0.08],
        }),
      }),
    );
    frames[2]!.panoramicAction = {
      isCandidate: true,
      phase: "release",
      perspective: "target_team",
      geomScore: 0.86,
      scoreBreakdown: { panoramicScore: 88 },
    } as unknown as NonNullable<PhotoRecord["panoramicAction"]>;
    frames[3]!.panoramicAction = {
      isCandidate: true,
      phase: "save",
      perspective: "target_team",
      geomScore: 0.85,
      scoreBreakdown: { panoramicScore: 87 },
    } as unknown as NonNullable<PhotoRecord["panoramicAction"]>;

    const out = assignBursts(frames, 450, 28, 2, "distinct-v1");
    const survivors = out.filter((p) => p.stageStatus !== "burst_duplicate");
    expect(survivors.length).toBeLessThanOrEqual(2);
    expect(survivors.some((p) => p.isBurstLeader)).toBe(true);
  });

  it("reconciles rejected_blur stageStatus when assignBursts runs with a changed minSharpnessGate", () => {
    const prevBlurry1 = makeBurstFrame({ id: "PB1", captureTimeMs: 160_000, focus: 52 });
    prevBlurry1.stageStatus = "rejected_blur";
    const prevBlurry2 = makeBurstFrame({ id: "PB2", captureTimeMs: 160_100, focus: 48 });
    prevBlurry2.stageStatus = "rejected_blur";
    const loweredGate = assignBursts([prevBlurry1, prevBlurry2], 450, 28, 1, "distinct-v1", {
      minSharpnessGate: 44,
    });
    expect(loweredGate.find((p) => p.id === "PB1")?.isBurstLeader).toBe(true);
    expect(loweredGate.find((p) => p.id === "PB1")?.stageStatus).toBe("layer2_scored");
    expect(loweredGate.find((p) => p.id === "PB2")?.stageStatus).toBe("burst_duplicate");

    const sharp = makeBurstFrame({ id: "RG1", captureTimeMs: 161_000, focus: 80 });
    sharp.stageStatus = "layer2_scored";
    const newlyBlurry = makeBurstFrame({ id: "RG2", captureTimeMs: 161_100, focus: 52 });
    newlyBlurry.stageStatus = "burst_duplicate";
    const raisedGate = assignBursts([sharp, newlyBlurry], 450, 28, 1, "distinct-v1", {
      minSharpnessGate: 60,
    });
    expect(raisedGate.find((p) => p.id === "RG1")?.isBurstLeader).toBe(true);
    expect(raisedGate.find((p) => p.id === "RG2")?.stageStatus).toBe("rejected_blur");
  });
});
