import type { PhotoRecord, RosterCoverageSummary } from "../types";
import { effectiveExposureScore, effectivePlayerSharpness, isPhotoBlurry } from "../lib/photoAnalysis";
import { isConfirmedMatch } from "../lib/roster";
import { isMainPlayerOpponentByJersey } from "../lib/teamJersey";

/** Larger than any quality difference, so the slow model checks our own team first. */
const OPPONENT_JERSEY_PENALTY = 200;

/**
 * Stage 1 -> Stage 2 funnel selector:
 * Excludes blurry frames and operator-excluded frames, picks up to `maxPerBurst`
 * highest-technical-quality frames from each burst cluster first for full-game
 * temporal coverage, then fills remaining capacity up to `candidateCap`.
 */
export function selectLayer2Candidates(
  photos: readonly PhotoRecord[],
  candidateCap: number,
  maxPerBurst = 2,
): PhotoRecord[] {
  const sharp = photos.filter(
    (p) =>
      p.operatorDecision !== "reject" &&
      p.layer1 != null &&
      (!p.layer1.isBlurry || p.operatorDecision === "pick"),
  );

  const sorted = [...sharp].sort((a, b) => {
    const pinDiff =
      (b.operatorDecision === "pick" ? 1 : 0) -
      (a.operatorDecision === "pick" ? 1 : 0);
    if (pinDiff !== 0) return pinDiff;
    const scoreA =
      (a.layer1?.technicalQuality ?? 0) * 0.75 +
      (a.layer1?.opticalMotionScore ?? 0) * 0.25;
    const scoreB =
      (b.layer1?.technicalQuality ?? 0) * 0.75 +
      (b.layer1?.opticalMotionScore ?? 0) * 0.25;
    return scoreB - scoreA;
  });

  const burstCounts = new Map<string, number>();
  const primaryPass: PhotoRecord[] = [];
  const overflowPass: PhotoRecord[] = [];

  for (const photo of sorted) {
    if (photo.operatorDecision === "pick") {
      primaryPass.push(photo);
      continue;
    }
    const key = photo.burstId || photo.id;
    const used = burstCounts.get(key) ?? 0;
    if (used < maxPerBurst) {
      burstCounts.set(key, used + 1);
      primaryPass.push(photo);
    } else {
      overflowPass.push(photo);
    }
  }

  const combined = [...primaryPass, ...overflowPass];
  return combined.slice(0, Math.max(0, candidateCap));
}

/**
 * Stage 2 -> Stage 3 funnel selector:
 * Prioritizes frontal face + visible eyes (including behind wire hockey cages),
 * dynamic skating posture, and whole-body / cinematographic portrait framing.
 */
export function computePreSemanticPriority(photo: PhotoRecord): number {
  const l1 = photo.layer1;
  const l2 = photo.layer2;
  if (!l1) return 0;
  if (!l2) return l1.technicalQuality * 0.5;

  const eyeBonus = l2.eyesVisible ? 10 : 0;
  const framingBonus =
    l2.framingType === "whole_body" ||
    l2.framingType === "portrait_closeup" ||
    l2.framingType === "three_quarter"
      ? 6
      : 0;

  const playerSharpness = effectivePlayerSharpness(photo) ?? l1.sharpnessScore;
  const effectiveTechQuality =
    0.65 * playerSharpness +
    0.25 * (effectiveExposureScore(photo) ?? l1.exposureScore) +
    0.1 * l1.opticalMotionScore;

  return (
    l2.faceEyeScore * 0.38 +
    l2.poseMovementScore * 0.22 +
    l2.framingScore * 0.2 +
    effectiveTechQuality * 0.2 +
    eyeBonus +
    framingBonus -
    (isMainPlayerOpponentByJersey(photo) ? OPPONENT_JERSEY_PENALTY : 0)
  );
}

export function selectLayer3VlmCandidates(
  photos: readonly PhotoRecord[],
  vlmCandidateCap: number,
  maxPerBurst = 2,
): PhotoRecord[] {
  const eligible = photos.filter(
    (p) =>
      p.operatorDecision !== "reject" &&
      p.layer1 != null &&
      (!isPhotoBlurry(p) || p.operatorDecision === "pick") &&
      (p.layer2 == null || p.layer2.playerCount > 0 || p.operatorDecision === "pick"),
  );

  const sorted = [...eligible].sort((a, b) => {
    const pinDiff =
      (b.operatorDecision === "pick" ? 1 : 0) -
      (a.operatorDecision === "pick" ? 1 : 0);
    if (pinDiff !== 0) return pinDiff;
    return computePreSemanticPriority(b) - computePreSemanticPriority(a);
  });

  const burstCounts = new Map<string, number>();
  const picked: PhotoRecord[] = [];
  const deferred: PhotoRecord[] = [];

  for (const photo of sorted) {
    if (photo.operatorDecision === "pick") {
      picked.push(photo);
      continue;
    }
    const key = photo.burstId || photo.id;
    const count = burstCounts.get(key) ?? 0;
    if (count < maxPerBurst) {
      burstCounts.set(key, count + 1);
      picked.push(photo);
    } else {
      deferred.push(photo);
    }
  }

  return [...picked, ...deferred].slice(0, Math.max(0, vlmCandidateCap));
}

export function needsJerseyRead(photo: PhotoRecord, minSharpnessGate: number): boolean {
  return (
    photo.operatorDecision !== "reject" &&
    !photo.manualJerseyNumber?.trim() &&
    !photo.manualPlayerName?.trim() &&
    !photo.layer3?.vlmAnalyzed &&
    !photo.matchedPlayers.some((player) => isConfirmedMatch(photo, player)) &&
    photo.layer1 !== null &&
    (photo.operatorDecision === "pick" || !isPhotoBlurry(photo, minSharpnessGate)) &&
    photo.layer2 !== null &&
    photo.layer2.playerCount > 0 &&
    (photo.layer2.playerCount > 1 || !isMainPlayerOpponentByJersey(photo))
  );
}

/** Spread eligible reserves across different shifts, preferring the requested framings. */
export function selectRecoveryCandidates(
  uninspected: readonly PhotoRecord[],
  missing: readonly RosterCoverageSummary[],
  maxRecoveryBatch: number,
): PhotoRecord[] {
  if (!missing.length || !uninspected.length || maxRecoveryBatch <= 0) return [];
  const lackingFramings = new Set<string>();
  if (missing.some((c) => c.missingPortraits)) lackingFramings.add("portrait_closeup");
  if (missing.some((c) => c.missingBody)) lackingFramings.add("whole_body");

  // Spread recovery across 8 temporal game buckets (warmups + 3 periods) so different line shifts are sampled
  const chronological = [...uninspected].sort((a, b) => {
    const ta = a.exif.captureTimeMs ?? a.lastModified;
    const tb = b.exif.captureTimeMs ?? b.lastModified;
    return ta - tb;
  });

  const bucketCount = Math.min(8, chronological.length);
  const buckets: PhotoRecord[][] = Array.from({ length: bucketCount }, () => []);
  chronological.forEach((photo, idx) => {
    const bIdx = Math.min(
      bucketCount - 1,
      Math.floor((idx / chronological.length) * bucketCount),
    );
    buckets[bIdx].push(photo);
  });

  const isLackingFraming = (photo: PhotoRecord) =>
    lackingFramings.has(photo.layer2?.framingType ?? "") ? 1 : 0;
  for (const bucket of buckets) {
    bucket.sort(
      (a, b) =>
        Number(isMainPlayerOpponentByJersey(a)) -
          Number(isMainPlayerOpponentByJersey(b)) ||
        isLackingFraming(b) - isLackingFraming(a) ||
        computePreSemanticPriority(b) - computePreSemanticPriority(a),
    );
  }

  const recoveryCandidates: PhotoRecord[] = [];
  let cursor = 0;
  while (recoveryCandidates.length < maxRecoveryBatch) {
    let addedInRound = false;
    for (const bucket of buckets) {
      if (cursor < bucket.length && recoveryCandidates.length < maxRecoveryBatch) {
        recoveryCandidates.push(bucket[cursor]);
        addedInRound = true;
      }
    }
    if (!addedInRound) break;
    cursor += 1;
  }

  return recoveryCandidates;
}
