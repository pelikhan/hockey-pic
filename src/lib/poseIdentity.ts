import type {
  BoundingBoxNormalized,
  Keypoint2D,
  MatchedPlayer,
  PhotoRecord,
  PlayerAppearanceFeatures,
  PlayerAppearanceMatchSummary,
  PlayerPoseCorpus,
  PlayerPosePrototype,
  PoseFeatureVector,
  PosePlayerInference,
  RosterPlayer,
} from "../types";
import { isPhotoBlurry } from "./photoAnalysis";
import {
  appearanceConsistencyCompatible,
  evaluatePlayerAppearanceMatch,
  learnPlayerAppearancePrototype,
} from "./playerAppearance";
import {
  findRosterPlayer,
  isConfirmedMatch,
  normalizeJerseyNumber,
  teamsFuzzyMatch,
} from "./roster";
import type { SessionMeta } from "./storage";
import { isMainPlayerOpponentByJersey } from "./teamJersey";

/**
 * Increment whenever the pose/appearance feature representation or inference rules change
 * so previously processed sessions without learned player models automatically re-run.
 */
export const POSE_IDENTITY_VERSION = 3;

// COCO-17 keypoint indices
const KP_NOSE = 0;
const KP_LEFT_EYE = 1;
const KP_RIGHT_EYE = 2;
const KP_LEFT_EAR = 3;
const KP_RIGHT_EAR = 4;
const KP_LEFT_SHOULDER = 5;
const KP_RIGHT_SHOULDER = 6;
const KP_LEFT_ELBOW = 7;
const KP_RIGHT_ELBOW = 8;
const KP_LEFT_WRIST = 9;
const KP_RIGHT_WRIST = 10;
const KP_LEFT_HIP = 11;
const KP_RIGHT_HIP = 12;
const KP_LEFT_KNEE = 13;
const KP_RIGHT_KNEE = 14;
const KP_LEFT_ANKLE = 15;
const KP_RIGHT_ANKLE = 16;

const KP_MIN_SCORE = 0.3;
const WRIST_GRIP_MIN_SCORE = 0.4;
const WRIST_GRIP_DY_THRESHOLD = 0.25;
const VETO_WRIST_GRIP_MIN_SCORE = 0.45;
const VETO_WRIST_GRIP_DY_THRESHOLD = 0.3;

const DEFAULT_ASPECT_RATIO = 1.5; // Canon 3:2 landscape fallback

const ANTHRO_DIMS = [
  "statureHelmetUnits",
  "legToTorso",
  "thighToTorso",
  "armToTorso",
  "neckToTorso",
] as const;

type AnthroDim = (typeof ANTHRO_DIMS)[number];

/** Empirically calibrated prior variances (log-ratio scale) for shrinkage stability. */
const PRIOR_VARIANCE: Record<AnthroDim, number> = {
  statureHelmetUnits: 0.045,
  legToTorso: 0.04,
  thighToTorso: 0.055,
  armToTorso: 0.06,
  neckToTorso: 0.085,
};

const DIMENSION_WEIGHTS: Record<AnthroDim, number> = {
  statureHelmetUnits: 1.35,
  legToTorso: 1.1,
  thighToTorso: 1.0,
  armToTorso: 0.9,
  neckToTorso: 0.75,
};

export interface LearnPoseCorpusOptions {
  minSamplesPerPlayer?: number;
  minConfirmedConfidence?: number;
}

export interface InferPoseOptions {
  maxDistance?: number;
  minRunnerUpGap?: number;
}

export interface PoseLearningAndInferenceResult {
  photos: PhotoRecord[];
  updatedPhotoIds: string[];
  corpus: PlayerPoseCorpus;
  inferredCount: number;
}

interface Pt {
  x: number;
  y: number;
  score: number;
}

function getAspectRatio(photo: PhotoRecord): number {
  const w = photo.layer1?.width ?? 0;
  const h = photo.layer1?.height ?? 0;
  if (w > 0 && h > 0) {
    return w / h;
  }
  return DEFAULT_ASPECT_RATIO;
}

function toAspectPt(
  keypoints: readonly Keypoint2D[],
  index: number,
  aspectRatio: number,
  minScore: number = KP_MIN_SCORE,
): Pt | null {
  const kp = keypoints[index];
  if (!kp || kp.score < minScore || !Number.isFinite(kp.x) || !Number.isFinite(kp.y)) {
    return null;
  }
  return { x: kp.x * aspectRatio, y: kp.y, score: kp.score };
}

function dist(a: Pt | null, b: Pt | null): number | null {
  if (!a || !b) {
    return null;
  }
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const d = Math.hypot(dx, dy);
  return Number.isFinite(d) && d > 1e-4 ? d : null;
}

function midpoint(a: Pt | null, b: Pt | null): Pt | null {
  if (a && b) {
    return {
      x: (a.x + b.x) * 0.5,
      y: (a.y + b.y) * 0.5,
      score: Math.min(a.score, b.score),
    };
  }
  return a ?? b ?? null;
}

function maxValid(a: number | null, b: number | null): number | null {
  if (a !== null && b !== null) {
    return Math.max(a, b);
  }
  return a ?? b ?? null;
}

function safeLogRatio(num: number | null, den: number): number | null {
  if (num === null || !Number.isFinite(num) || num <= 1e-4 || den <= 1e-4) {
    return null;
  }
  const val = Math.log(num / den);
  return Number.isFinite(val) ? val : null;
}

function median(values: readonly number[]): number | null {
  if (values.length === 0) {
    return null;
  }
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) {
    return sorted[mid];
  }
  return (sorted[mid - 1] + sorted[mid]) * 0.5;
}

function robustMedianAndResiduals(values: readonly number[]): {
  med: number | null;
  inliers: number[];
} {
  const med = median(values);
  if (med === null) {
    return { med: null, inliers: [] };
  }
  if (values.length < 4) {
    return { med, inliers: [...values] };
  }
  const absDevs = values.map((v) => Math.abs(v - med));
  const mad = median(absDevs) ?? 0;
  const sigma = 1.4826 * mad;
  if (sigma <= 1e-5) {
    return { med, inliers: [...values] };
  }
  const inliers = values.filter((v) => Math.abs(v - med) / sigma <= 2.5);
  if (inliers.length === 0) {
    return { med, inliers: [...values] };
  }
  return {
    med: median(inliers),
    inliers,
  };
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function boxArea(box: BoundingBoxNormalized): number {
  return Math.max(0, box.x2 - box.x1) * Math.max(0, box.y2 - box.y1);
}

function captureTimeMs(photo: PhotoRecord): number | null {
  if (
    typeof photo.exif.captureTimeMs === "number" &&
    Number.isFinite(photo.exif.captureTimeMs)
  ) {
    return photo.exif.captureTimeMs;
  }
  if (
    typeof photo.cameraLastModified === "number" &&
    Number.isFinite(photo.cameraLastModified)
  ) {
    return photo.cameraLastModified;
  }
  if (Number.isFinite(photo.lastModified) && photo.lastModified > 0) {
    return photo.lastModified;
  }
  return null;
}

function isGoalieRosterPosition(position?: string | null): boolean {
  if (!position) {
    return false;
  }
  const norm = position.trim().toLowerCase();
  return norm === "g" || norm === "gk" || norm.includes("goalie") || norm.includes("goaltender");
}

function isGoaliePhoto(photo: PhotoRecord, roster: readonly RosterPlayer[]): boolean {
  const actions = photo.layer3?.actions ?? [];
  if (actions.includes("goalie_save")) {
    return true;
  }
  const caption = (photo.layer3?.caption ?? "").toLowerCase();
  if (/\b(goalie|goaltender|netminder|blocker|catcher|goalie pads?)\b/.test(caption)) {
    return true;
  }
  for (const mp of photo.matchedPlayers) {
    if (mp.isPrimary && isGoalieRosterPosition(mp.position)) {
      return true;
    }
    if (mp.isPrimary && mp.jerseyNumber) {
      const hit = findRosterPlayer(
        roster as RosterPlayer[],
        mp.team,
        mp.jerseyNumber,
      );
      if (hit && isGoalieRosterPosition(hit.position)) {
        return true;
      }
    }
  }
  return false;
}

function isOpponentOnlyPhoto(
  photo: PhotoRecord,
  targetTeamName: string,
): boolean {
  if (photo.manualJerseyNumber || photo.manualPlayerName) {
    return false;
  }
  if (isMainPlayerOpponentByJersey(photo)) {
    return true;
  }
  const confirmedMatches = photo.matchedPlayers.filter(
    (mp) => mp.source !== "pose_inference",
  );
  if (confirmedMatches.some((mp) => mp.isTargetTeam)) {
    return false;
  }
  if (confirmedMatches.length > 0 && confirmedMatches.every((mp) => !mp.isTargetTeam)) {
    return true;
  }
  const detected = photo.layer3?.detectedPlayers ?? [];
  if (
    detected.length > 0 &&
    detected.every((dp) => dp.team && !teamsFuzzyMatch(dp.team, targetTeamName))
  ) {
    return true;
  }
  return false;
}

/**
 * Extracts strictly non-face, aspect-ratio-corrected, scale-free pose cues
 * from Layer 2 COCO-17 keypoints and subject bounding box.
 */
export function extractPoseFeatureVector(
  photo: PhotoRecord,
): PoseFeatureVector | null {
  const layer2 = photo.layer2;
  const keypoints = layer2?.primaryKeypoints;
  if (!layer2 || !keypoints || keypoints.length < 17) {
    return null;
  }

  const aspect = getAspectRatio(photo);

  const lShoulder = toAspectPt(keypoints, KP_LEFT_SHOULDER, aspect);
  const rShoulder = toAspectPt(keypoints, KP_RIGHT_SHOULDER, aspect);
  const lElbow = toAspectPt(keypoints, KP_LEFT_ELBOW, aspect);
  const rElbow = toAspectPt(keypoints, KP_RIGHT_ELBOW, aspect);
  const lWrist = toAspectPt(keypoints, KP_LEFT_WRIST, aspect);
  const rWrist = toAspectPt(keypoints, KP_RIGHT_WRIST, aspect);
  const lHip = toAspectPt(keypoints, KP_LEFT_HIP, aspect);
  const rHip = toAspectPt(keypoints, KP_RIGHT_HIP, aspect);
  const lKnee = toAspectPt(keypoints, KP_LEFT_KNEE, aspect);
  const rKnee = toAspectPt(keypoints, KP_RIGHT_KNEE, aspect);
  const lAnkle = toAspectPt(keypoints, KP_LEFT_ANKLE, aspect);
  const rAnkle = toAspectPt(keypoints, KP_RIGHT_ANKLE, aspect);

  let visibleBodyCount = 0;
  for (let i = KP_LEFT_SHOULDER; i <= KP_RIGHT_ANKLE; i += 1) {
    const kp = keypoints[i];
    if (kp && kp.score >= KP_MIN_SCORE) {
      visibleBodyCount += 1;
    }
  }

  const shoulderMid = midpoint(lShoulder, rShoulder);
  const hipMid = midpoint(lHip, rHip);
  const torsoLen = dist(shoulderMid, hipMid);
  if (!shoulderMid || !hipMid || torsoLen === null || torsoLen < 0.03) {
    return null;
  }

  // Use head landmark centroid (pure geometry, never facial pixels/features)
  const headPts = [
    toAspectPt(keypoints, KP_NOSE, aspect),
    toAspectPt(keypoints, KP_LEFT_EYE, aspect),
    toAspectPt(keypoints, KP_RIGHT_EYE, aspect),
    toAspectPt(keypoints, KP_LEFT_EAR, aspect),
    toAspectPt(keypoints, KP_RIGHT_EAR, aspect),
  ].filter((p): p is Pt => p !== null);

  const headMid: Pt | null =
    headPts.length > 0
      ? {
          x: headPts.reduce((s, p) => s + p.x, 0) / headPts.length,
          y: headPts.reduce((s, p) => s + p.y, 0) / headPts.length,
          score: headPts.reduce((s, p) => s + p.score, 0) / headPts.length,
        }
      : null;

  // Symmetric bone lengths: take max(left, right) to reduce 2D yaw foreshortening
  const thighLen = maxValid(dist(lHip, lKnee), dist(rHip, rKnee));
  const shinLen = maxValid(dist(lKnee, lAnkle), dist(rKnee, rAnkle));
  const legLen =
    thighLen !== null && shinLen !== null ? thighLen + shinLen : null;

  const upperArmLen = maxValid(dist(lShoulder, lElbow), dist(rShoulder, rElbow));
  const forearmLen = maxValid(dist(lElbow, lWrist), dist(rElbow, rWrist));
  const armLen =
    upperArmLen !== null && forearmLen !== null ? upperArmLen + forearmLen : null;

  const neckLen = dist(headMid, shoulderMid);

  // Stature in helmet units: helmet crown height is ~constant across 14U/18U players
  let statureHelmetUnits: number | null = null;
  const box = layer2.primarySubjectBox;
  if (box && legLen !== null) {
    const helmetCrownHeight = shoulderMid.y - box.y1;
    if (helmetCrownHeight > 0.025 && helmetCrownHeight < 0.45) {
      statureHelmetUnits = safeLogRatio(torsoLen + legLen, helmetCrownHeight);
    }
  }

  const legToTorso = safeLogRatio(legLen, torsoLen);
  const thighToTorso = safeLogRatio(thighLen, torsoLen);
  const armToTorso = safeLogRatio(armLen, torsoLen);
  const neckToTorso = safeLogRatio(neckLen, torsoLen);

  // Shooting handedness proxy from two-hand wrist vertical separation
  let wristDyNorm: number | null = null;
  let handednessConfidence = 0;
  if (lWrist && rWrist && lShoulder && rShoulder) {
    const dy = (lWrist.y - rWrist.y) / torsoLen;
    if (Number.isFinite(dy)) {
      wristDyNorm = clamp(dy, -2.5, 2.5);
      handednessConfidence = Math.min(
        lWrist.score,
        rWrist.score,
        lShoulder.score,
        rShoulder.score,
      );
    }
  }

  const shoulderWidth = dist(lShoulder, rShoulder);
  const yawProxy = shoulderWidth !== null ? clamp(shoulderWidth / torsoLen, 0, 2) : 0.5;
  const verticalTorso = Math.abs(hipMid.y - shoulderMid.y);
  const crouchProxy = clamp(1 - verticalTorso / torsoLen, 0, 1);
  const torsoLean = Math.atan2(
    Math.abs(shoulderMid.x - hipMid.x),
    Math.max(1e-4, verticalTorso),
  );

  let observedDims = 0;
  if (statureHelmetUnits !== null) observedDims += 1;
  if (legToTorso !== null) observedDims += 1;
  if (thighToTorso !== null) observedDims += 1;
  if (armToTorso !== null) observedDims += 1;
  if (neckToTorso !== null) observedDims += 1;

  return {
    statureHelmetUnits,
    legToTorso,
    thighToTorso,
    armToTorso,
    neckToTorso,
    wristDyNorm,
    handednessConfidence,
    yawProxy,
    crouchProxy,
    torsoLean,
    visibleBodyCount,
    observedDims,
  };
}

/**
 * Lightweight, zero-false-positive consistency check for temporal / burst propagation:
 * vetoes propagation across frames when shooting handedness clearly flips or when
 * non-adjacent shots jump dramatically in both scale and horizontal position.
 */
export function poseConsistencyCompatible(
  anchorPhoto: PhotoRecord,
  candidatePhoto: PhotoRecord,
): boolean {
  const boxA = anchorPhoto.layer2?.primarySubjectBox;
  const boxB = candidatePhoto.layer2?.primarySubjectBox;
  if (boxA && boxB) {
    const adjacentInSameBurst =
      Boolean(anchorPhoto.burstId) &&
      anchorPhoto.burstId === candidatePhoto.burstId &&
      Math.abs(anchorPhoto.burstIndex - candidatePhoto.burstIndex) <= 1;

    if (!adjacentInSameBurst) {
      const areaA = boxArea(boxA);
      const areaB = boxArea(boxB);
      if (areaA > 1e-4 && areaB > 1e-4) {
        const areaRatio = Math.max(areaA, areaB) / Math.min(areaA, areaB);
        const cxA = (boxA.x1 + boxA.x2) * 0.5;
        const cxB = (boxB.x1 + boxB.x2) * 0.5;
        if (areaRatio > 1.8 && Math.abs(cxA - cxB) > 0.35) {
          return false;
        }
      }
    }
  }

  const featA = extractPoseFeatureVector(anchorPhoto);
  const featB = extractPoseFeatureVector(candidatePhoto);
  if (
    featA &&
    featB &&
    featA.wristDyNorm !== null &&
    featB.wristDyNorm !== null &&
    featA.handednessConfidence >= VETO_WRIST_GRIP_MIN_SCORE &&
    featB.handednessConfidence >= VETO_WRIST_GRIP_MIN_SCORE &&
    Math.abs(featA.wristDyNorm) > VETO_WRIST_GRIP_DY_THRESHOLD &&
    Math.abs(featB.wristDyNorm) > VETO_WRIST_GRIP_DY_THRESHOLD &&
    featA.wristDyNorm * featB.wristDyNorm < 0
  ) {
    return false;
  }

  if (
    !appearanceConsistencyCompatible(
      anchorPhoto.layer3?.playerAppearance,
      candidatePhoto.layer3?.playerAppearance,
    )
  ) {
    return false;
  }

  return true;
}

/**
 * Resolves a confirmed (non-pose-inferred) target-team player identity for a photo.
 */
export function getConfirmedTargetPlayer(
  photo: PhotoRecord,
  targetTeamName: string,
  roster: readonly RosterPlayer[],
  minConfidence: number = 0.7,
): { jerseyNumber: string; playerName: string | null; team: string } | null {
  const canonicalTeam = targetTeamName.trim() || "Target Team";

  if (photo.manualJerseyNumber) {
    const norm = normalizeJerseyNumber(photo.manualJerseyNumber);
    if (norm) {
      const rosterHit = findRosterPlayer(
        roster as RosterPlayer[],
        canonicalTeam,
        norm,
      );
      if (rosterHit && isGoalieRosterPosition(rosterHit.position)) {
        return null;
      }
      return {
        jerseyNumber: norm,
        playerName: photo.manualPlayerName ?? rosterHit?.playerName ?? null,
        team: rosterHit?.team ?? canonicalTeam,
      };
    }
  }

  if (isMainPlayerOpponentByJersey(photo)) {
    return null;
  }

  const confirmedTarget = photo.matchedPlayers.find(
    (mp) =>
      mp.isPrimary && isConfirmedMatch(photo, mp) && mp.confidence >= minConfidence,
  );
  if (!confirmedTarget) {
    return null;
  }

  const norm = normalizeJerseyNumber(confirmedTarget.jerseyNumber);
  if (!norm) {
    return null;
  }
  if (isGoalieRosterPosition(confirmedTarget.position)) {
    return null;
  }
  const rosterHit = findRosterPlayer(
    roster as RosterPlayer[],
    confirmedTarget.team || canonicalTeam,
    norm,
  );
  if (rosterHit && isGoalieRosterPosition(rosterHit.position)) {
    return null;
  }

  return {
    jerseyNumber: norm,
    playerName: confirmedTarget.playerName ?? rosterHit?.playerName ?? null,
    team: confirmedTarget.team || rosterHit?.team || canonicalTeam,
  };
}

/**
 * Learns per-player anthropometric & shooting-handedness pose prototypes from
 * confirmed, sharp, non-goalie target-team skater photos in the game.
 */
export function learnPlayerPoseCorpus(
  photos: readonly PhotoRecord[],
  targetTeamName: string,
  roster: readonly RosterPlayer[],
  options: LearnPoseCorpusOptions = {},
): PlayerPoseCorpus {
  const minSamplesPerPlayer = Math.max(1, options.minSamplesPerPlayer ?? 2);
  const minConfirmedConfidence = options.minConfirmedConfidence ?? 0.7;
  const canonicalTeam = targetTeamName.trim() || "Target Team";

  interface SampleBucket {
    jerseyNumber: string;
    playerName: string | null;
    team: string;
    features: PoseFeatureVector[];
    appearances: PlayerAppearanceFeatures[];
    timestamps: number[];
  }

  const buckets = new Map<string, SampleBucket>();

  for (const photo of photos) {
    if (
      photo.operatorDecision === "reject" ||
      isPhotoBlurry(photo) ||
      isGoaliePhoto(photo, roster)
    ) {
      continue;
    }

    const confirmed = getConfirmedTargetPlayer(
      photo,
      canonicalTeam,
      roster,
      minConfirmedConfidence,
    );
    if (!confirmed) {
      continue;
    }

    const feat = extractPoseFeatureVector(photo);
    if (
      !feat ||
      feat.visibleBodyCount < 6 ||
      feat.crouchProxy > 0.85 ||
      feat.observedDims < 3
    ) {
      continue;
    }

    const key = confirmed.jerseyNumber;
    let bucket = buckets.get(key);
    if (!bucket) {
      bucket = {
        jerseyNumber: confirmed.jerseyNumber,
        playerName: confirmed.playerName,
        team: confirmed.team,
        features: [],
        appearances: [],
        timestamps: [],
      };
      buckets.set(key, bucket);
    } else if (!bucket.playerName && confirmed.playerName) {
      bucket.playerName = confirmed.playerName;
    }

    bucket.features.push(feat);
    if (photo.layer3?.playerAppearance) {
      bucket.appearances.push(photo.layer3.playerAppearance);
    }
    const ts = captureTimeMs(photo);
    if (ts !== null) {
      bucket.timestamps.push(ts);
    }
  }

  const prototypes: PlayerPosePrototype[] = [];
  const pooledSqSum: Record<AnthroDim, number> = {
    statureHelmetUnits: 0,
    legToTorso: 0,
    thighToTorso: 0,
    armToTorso: 0,
    neckToTorso: 0,
  };
  const pooledDf: Record<AnthroDim, number> = {
    statureHelmetUnits: 0,
    legToTorso: 0,
    thighToTorso: 0,
    armToTorso: 0,
    neckToTorso: 0,
  };

  let totalSamplesUsed = 0;

  for (const bucket of buckets.values()) {
    if (bucket.features.length < minSamplesPerPlayer) {
      continue;
    }

    const medians: PlayerPosePrototype["medians"] = {
      statureHelmetUnits: null,
      legToTorso: null,
      thighToTorso: null,
      armToTorso: null,
      neckToTorso: null,
    };

    for (const dim of ANTHRO_DIMS) {
      const vals = bucket.features
        .map((f) => f[dim])
        .filter((v): v is number => v !== null && Number.isFinite(v));
      if (vals.length === 0) {
        continue;
      }
      const { med, inliers } = robustMedianAndResiduals(vals);
      medians[dim] = med !== null ? round3(med) : null;
      if (med !== null && inliers.length >= 2) {
        for (const v of inliers) {
          const diff = v - med;
          pooledSqSum[dim] += diff * diff;
        }
        pooledDf[dim] += inliers.length - 1;
      }
    }

    const observedPrototypeDims = ANTHRO_DIMS.filter((d) => medians[d] !== null).length;
    if (observedPrototypeDims < 3) {
      continue;
    }

    let leftGripVotes = 0;
    let rightGripVotes = 0;
    for (const feat of bucket.features) {
      if (
        feat.wristDyNorm !== null &&
        feat.handednessConfidence >= WRIST_GRIP_MIN_SCORE
      ) {
        if (feat.wristDyNorm > WRIST_GRIP_DY_THRESHOLD) {
          leftGripVotes += 1;
        } else if (feat.wristDyNorm < -WRIST_GRIP_DY_THRESHOLD) {
          rightGripVotes += 1;
        }
      }
    }

    const totalGripVotes = leftGripVotes + rightGripVotes;
    let handedness: "L" | "R" | "unknown" = "unknown";
    let handednessConfidence = 0;
    if (totalGripVotes >= 2) {
      const majority = Math.max(leftGripVotes, rightGripVotes);
      const ratio = majority / totalGripVotes;
      // Beta(1, 1) Laplace-smoothed posterior probability
      const posterior = (majority + 1) / (totalGripVotes + 2);
      if ((totalGripVotes >= 3 && ratio >= 0.72) || (totalGripVotes === 2 && majority === 2)) {
        handedness = leftGripVotes > rightGripVotes ? "L" : "R";
        handednessConfidence = round3(posterior);
      }
    }

    bucket.timestamps.sort((a, b) => a - b);
    const appearance = learnPlayerAppearancePrototype(bucket.appearances);

    prototypes.push({
      jerseyNumber: bucket.jerseyNumber,
      playerName: bucket.playerName,
      team: bucket.team,
      sampleCount: bucket.features.length,
      medians,
      handedness,
      handednessConfidence,
      leftGripVotes,
      rightGripVotes,
      ...(appearance ? { appearance } : {}),
      seenTimestampsMs: bucket.timestamps,
    });
    totalSamplesUsed += bucket.features.length;
  }

  prototypes.sort((a, b) =>
    a.jerseyNumber.localeCompare(b.jerseyNumber, undefined, { numeric: true }),
  );

  // Shrink pooled within-player variance toward empirical prior for small-sample stability
  const PRIOR_PSEUDO_DF = 6;
  const pooledVariance: PlayerPoseCorpus["pooledVariance"] = {
    statureHelmetUnits: PRIOR_VARIANCE.statureHelmetUnits,
    legToTorso: PRIOR_VARIANCE.legToTorso,
    thighToTorso: PRIOR_VARIANCE.thighToTorso,
    armToTorso: PRIOR_VARIANCE.armToTorso,
    neckToTorso: PRIOR_VARIANCE.neckToTorso,
  };
  for (const dim of ANTHRO_DIMS) {
    const empiricalSum = pooledSqSum[dim];
    const df = pooledDf[dim];
    const shrunk =
      (empiricalSum + PRIOR_PSEUDO_DF * PRIOR_VARIANCE[dim]) /
      (df + PRIOR_PSEUDO_DF);
    pooledVariance[dim] = round3(Math.max(PRIOR_VARIANCE[dim] * 0.35, shrunk));
  }

  return {
    version: POSE_IDENTITY_VERSION,
    targetTeamName: canonicalTeam,
    prototypes,
    pooledVariance,
    totalSamplesUsed,
  };
}

function minTimeGapMs(
  queryTs: number | null,
  sortedTimestamps: readonly number[],
): number {
  if (queryTs === null || sortedTimestamps.length === 0) {
    return Number.POSITIVE_INFINITY;
  }
  let lo = 0;
  let hi = sortedTimestamps.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedTimestamps[mid] < queryTs) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  let best = Math.abs(sortedTimestamps[lo] - queryTs);
  if (lo > 0) {
    best = Math.min(best, Math.abs(sortedTimestamps[lo - 1] - queryTs));
  }
  return best;
}

function isEligibleForPoseInference(
  photo: PhotoRecord,
  targetTeamName: string,
  roster: readonly RosterPlayer[],
): boolean {
  if (
    photo.operatorDecision === "reject" ||
    isPhotoBlurry(photo) ||
    isGoaliePhoto(photo, roster) ||
    isOpponentOnlyPhoto(photo, targetTeamName)
  ) {
    return false;
  }

  // Never override manual tags or confirmed non-pose target-team matches
  if (photo.manualJerseyNumber || photo.manualPlayerName) {
    return false;
  }
  const hasConfirmedTarget = photo.matchedPlayers.some(
    (mp) =>
      mp.isTargetTeam &&
      mp.source !== "pose_inference" &&
      Boolean(normalizeJerseyNumber(mp.jerseyNumber)),
  );
  if (hasConfirmedTarget) {
    return false;
  }

  const feat = extractPoseFeatureVector(photo);
  return Boolean(feat && feat.observedDims >= 3 && feat.visibleBodyCount >= 6);
}

function appearanceMatchEquals(
  a: PlayerAppearanceMatchSummary | undefined,
  b: PlayerAppearanceMatchSummary | undefined,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.hairLengthMatch === b.hairLengthMatch &&
    a.hairColorMatch === b.hairColorMatch &&
    a.stickColorMatch === b.stickColorMatch &&
    a.embeddingSimilarity === b.embeddingSimilarity
  );
}

function poseInferenceEquals(
  a: PosePlayerInference | null | undefined,
  b: PosePlayerInference | null | undefined,
): boolean {
  if (a === b) {
    return true;
  }
  if (!a || !b) {
    return false;
  }
  return (
    a.jerseyNumber === b.jerseyNumber &&
    a.playerName === b.playerName &&
    a.team === b.team &&
    a.confidence === b.confidence &&
    a.distance === b.distance &&
    a.runnerUpGap === b.runnerUpGap &&
    a.handednessMatch === b.handednessMatch &&
    appearanceMatchEquals(a.appearanceMatch, b.appearanceMatch) &&
    a.sampleCount === b.sampleCount
  );
}

function matchedPlayersEqual(
  a: readonly MatchedPlayer[],
  b: readonly MatchedPlayer[],
): boolean {
  if (a.length !== b.length) {
    return false;
  }
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i];
    const y = b[i];
    if (
      x.team !== y.team ||
      x.jerseyNumber !== y.jerseyNumber ||
      x.playerName !== y.playerName ||
      x.position !== y.position ||
      x.confidence !== y.confidence ||
      x.isTargetTeam !== y.isTargetTeam ||
      x.isPrimary !== y.isPrimary ||
      x.source !== y.source
    ) {
      return false;
    }
  }
  return true;
}

/**
 * Infers target-team players for unnumbered sharp skater photos using the learned
 * non-face pose corpus. Never overwrites manual tags or confirmed jersey reads.
 */
export function inferPlayersFromPoseCorpus(
  photos: readonly PhotoRecord[],
  corpus: PlayerPoseCorpus,
  targetTeamName: string,
  roster: readonly RosterPlayer[],
  options: InferPoseOptions = {},
): PoseLearningAndInferenceResult {
  const maxDistance = options.maxDistance ?? 1.45;
  const minRunnerUpGap = options.minRunnerUpGap ?? 0.08;
  const canonicalTeam = targetTeamName.trim() || corpus.targetTeamName || "Target Team";

  const nextPhotos: PhotoRecord[] = [];
  const updatedPhotoIds: string[] = [];
  let inferredCount = 0;

  for (const photo of photos) {
    const nonPoseMatches = photo.matchedPlayers.filter(
      (mp) => mp.source !== "pose_inference",
    );

    if (
      corpus.prototypes.length < 2 ||
      !isEligibleForPoseInference(photo, canonicalTeam, roster)
    ) {
      const nextPoseInference = null;
      const changed =
        photo.poseInference !== nextPoseInference ||
        !matchedPlayersEqual(photo.matchedPlayers, nonPoseMatches);
      if (changed) {
        updatedPhotoIds.push(photo.id);
        nextPhotos.push({
          ...photo,
          matchedPlayers: nonPoseMatches,
          poseInference: nextPoseInference,
        });
      } else {
        nextPhotos.push(photo);
      }
      continue;
    }

    const feat = extractPoseFeatureVector(photo)!;
    const queryTs = captureTimeMs(photo);
    const queryHasConfidentGrip =
      feat.wristDyNorm !== null &&
      feat.handednessConfidence >= VETO_WRIST_GRIP_MIN_SCORE &&
      Math.abs(feat.wristDyNorm) > VETO_WRIST_GRIP_DY_THRESHOLD;
    const queryHand: "L" | "R" | null = queryHasConfidentGrip
      ? feat.wristDyNorm! > 0
        ? "L"
        : "R"
      : null;

    interface CandidateScore {
      prototype: PlayerPosePrototype;
      rawDistance: number;
      effectiveDistance: number;
      handednessMatch: boolean | null;
      appearanceMatch?: PlayerAppearanceMatchSummary;
    }

    const scores: CandidateScore[] = [];

    for (const proto of corpus.prototypes) {
      let weightedSqSum = 0;
      let weightTotal = 0;
      let sharedDims = 0;

      for (const dim of ANTHRO_DIMS) {
        const qVal = feat[dim];
        const pVal = proto.medians[dim];
        if (qVal === null || pVal === null) {
          continue;
        }
        const variance = Math.max(1e-4, corpus.pooledVariance[dim]);
        const w = DIMENSION_WEIGHTS[dim];
        const diff = qVal - pVal;
        weightedSqSum += w * ((diff * diff) / variance);
        weightTotal += w;
        sharedDims += 1;
      }

      if (sharedDims < 3 || weightTotal <= 0) {
        continue;
      }

      const rawDistance = Math.sqrt(weightedSqSum / weightTotal);
      let effectiveDistance = rawDistance;

      // Shooting handedness agreement / contradiction
      let handednessMatch: boolean | null = null;
      if (queryHand && proto.handedness !== "unknown") {
        if (queryHand === proto.handedness) {
          handednessMatch = true;
          effectiveDistance = Math.max(0, effectiveDistance - 0.12);
        } else {
          handednessMatch = false;
          effectiveDistance += 1.25;
        }
      }

      // Learned appearance cues (hair length, hair color, stick color, Re-ID embedding)
      const { distanceDelta, matchSummary } = evaluatePlayerAppearanceMatch(
        photo.layer3?.playerAppearance,
        proto.appearance,
      );
      effectiveDistance = Math.max(0, effectiveDistance + distanceDelta);
      const hasAppearanceMatch =
        matchSummary.hairLengthMatch !== null ||
        matchSummary.hairColorMatch !== null ||
        matchSummary.stickColorMatch !== null ||
        matchSummary.embeddingSimilarity !== null;

      // Mild shift-proximity prior (same on-ice shift within ~60s)
      const dtMs = minTimeGapMs(queryTs, proto.seenTimestampsMs);
      if (dtMs <= 60_000) {
        effectiveDistance = Math.max(
          0,
          effectiveDistance - 0.18 * Math.exp(-dtMs / 30_000),
        );
      }

      scores.push({
        prototype: proto,
        rawDistance,
        effectiveDistance,
        handednessMatch,
        ...(hasAppearanceMatch ? { appearanceMatch: matchSummary } : {}),
      });
    }

    scores.sort((a, b) => a.effectiveDistance - b.effectiveDistance);

    const best = scores[0];
    // A close pose alone is not identifying: another player must share enough dimensions.
    const second = scores.find((s) => s.prototype.jerseyNumber !== best.prototype.jerseyNumber);
    const runnerUpGap = second
      ? Math.max(0, second.effectiveDistance - best.effectiveDistance)
      : 0;

    const accepted =
      second &&
      best.effectiveDistance <= maxDistance &&
      runnerUpGap >= minRunnerUpGap;

    if (!accepted) {
      const nextPoseInference = null;
      const changed =
        photo.poseInference !== nextPoseInference ||
        !matchedPlayersEqual(photo.matchedPlayers, nonPoseMatches);
      if (changed) {
        updatedPhotoIds.push(photo.id);
        nextPhotos.push({
          ...photo,
          matchedPlayers: nonPoseMatches,
          poseInference: nextPoseInference,
        });
      } else {
        nextPhotos.push(photo);
      }
      continue;
    }

    // Calibrated confidence strictly below VLM confirmed threshold (>= 0.75) and manual (1.0)
    const closeness = clamp(1 - best.effectiveDistance / (maxDistance * 1.15), 0, 1);
    const marginBonus = clamp(runnerUpGap * 0.18, 0, 0.08);
    const sampleBonus = clamp((best.prototype.sampleCount - 2) * 0.01, 0, 0.05);
    const confidence = round3(clamp(0.38 + closeness * 0.2 + marginBonus + sampleBonus, 0.38, 0.66));

    const rosterHit = findRosterPlayer(
      roster as RosterPlayer[],
      best.prototype.team,
      best.prototype.jerseyNumber,
    );

    const inference: PosePlayerInference = {
      jerseyNumber: best.prototype.jerseyNumber,
      playerName: best.prototype.playerName ?? rosterHit?.playerName ?? null,
      team: rosterHit?.team ?? best.prototype.team,
      confidence,
      distance: round3(best.effectiveDistance),
      runnerUpGap: round3(runnerUpGap),
      handednessMatch: best.handednessMatch,
      ...(best.appearanceMatch ? { appearanceMatch: best.appearanceMatch } : {}),
      sampleCount: best.prototype.sampleCount,
    };

    const inferredMatch: MatchedPlayer = {
      team: inference.team,
      jerseyNumber: inference.jerseyNumber,
      playerName: inference.playerName,
      position: rosterHit?.position,
      confidence: inference.confidence,
      isTargetTeam: true,
      isPrimary: true,
      source: "pose_inference",
    };

    const nextMatches: MatchedPlayer[] = [
      inferredMatch,
      ...nonPoseMatches.map((mp) => ({ ...mp, isPrimary: false })),
    ];

    const nextLayer3 = photo.layer3
      ? { ...photo.layer3, needsJerseyReview: true }
      : photo.layer3;

    const changed =
      !poseInferenceEquals(photo.poseInference, inference) ||
      !matchedPlayersEqual(photo.matchedPlayers, nextMatches) ||
      (photo.layer3 && !photo.layer3.needsJerseyReview);

    inferredCount += 1;
    if (changed) {
      updatedPhotoIds.push(photo.id);
      nextPhotos.push({
        ...photo,
        matchedPlayers: nextMatches,
        poseInference: inference,
        layer3: nextLayer3,
      });
    } else {
      nextPhotos.push(photo);
    }
  }

  return {
    photos: nextPhotos,
    updatedPhotoIds,
    corpus,
    inferredCount,
  };
}

/**
 * Convenience single-call entrypoint (invoked inside ComputeWorker) that learns
 * player pose prototypes from confirmed photos and infers unnumbered skaters.
 */
export function runPoseLearningAndInference(
  photos: readonly PhotoRecord[],
  targetTeamName: string,
  roster: readonly RosterPlayer[],
  learnOptions?: LearnPoseCorpusOptions,
  inferOptions?: InferPoseOptions,
): PoseLearningAndInferenceResult {
  const corpus = learnPlayerPoseCorpus(photos, targetTeamName, roster, learnOptions);
  return inferPlayersFromPoseCorpus(
    photos,
    corpus,
    targetTeamName,
    roster,
    inferOptions,
  );
}

/**
 * Returns true when a session ran without learned player poses (or still has
 * un-evaluated sharp unnumbered skater photos) AND has enough confirmed poses
 * + unnumbered candidates to benefit from running the pose filter pass now.
 */
export function needsPoseLearningAndInference(
  photos: readonly PhotoRecord[],
  meta: Pick<SessionMeta, "poseCorpusVersion" | "learnedPosePlayers"> | null | undefined,
  targetTeamName: string,
  roster: readonly RosterPlayer[],
): boolean {
  if (photos.length === 0) {
    return false;
  }

  const missingVersion = meta?.poseCorpusVersion !== POSE_IDENTITY_VERSION;
  const noLearnedPlayersYet = (meta?.learnedPosePlayers ?? 0) === 0;
  const hasUnevaluatedUnnumbered = photos.some(
    (photo) =>
      photo.poseInference === undefined &&
      isEligibleForPoseInference(photo, targetTeamName, roster),
  );

  if (!missingVersion && !noLearnedPlayersYet && !hasUnevaluatedUnnumbered) {
    return false;
  }

  const hasUnnumberedCandidate = photos.some((photo) =>
    isEligibleForPoseInference(photo, targetTeamName, roster),
  );
  if (!hasUnnumberedCandidate) {
    return false;
  }

  const corpus = learnPlayerPoseCorpus(photos, targetTeamName, roster);
  return corpus.prototypes.length > 0;
}
