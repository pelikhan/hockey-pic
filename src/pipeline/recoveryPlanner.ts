import type { PhotoRecord, RosterCoverageSummary } from "../types";
import { effectiveExposureScore, effectivePlayerSharpness, isPhotoBlurry } from "../lib/photoAnalysis";
import { isConfirmedMatch } from "../lib/roster";
import { isMainPlayerOpponentByJersey } from "../lib/teamJersey";

/** Larger than any quality difference, so the slow model checks our own team first. */
const OPPONENT_JERSEY_PENALTY = 200;

/** Max Layer 1 technical-quality trade-off when spacing burst slot 2 away from slot 1. */
const BURST_TEMPORAL_SPACING_MAX_TECH_DELTA = 5;

/** Minimum pose archetype cue score (0..100) to qualify for the pre-SigLIP action reserve. */
const ACTION_CUE_RESERVE_MIN_SCORE = 45;

/** Default share of non-pinned pre-SigLIP capacity reserved for rare action-cue poses. */
const DEFAULT_ACTION_CUE_RESERVE_RATIO = 0.1;

function layer2PriorityScore(photo: PhotoRecord): number {
  return (
    (photo.layer1?.technicalQuality ?? 0) * 0.75 +
    (photo.layer1?.opticalMotionScore ?? 0) * 0.25
  );
}

/**
 * Stage 1 -> Stage 2 funnel selector:
 * Excludes blurry frames and operator-excluded frames, picks up to `maxPerBurst`
 * highest-technical-quality frames from each burst cluster first for full-game
 * temporal coverage (preferring a non-adjacent second frame within 5 tech points
 * when a burst has >= 3 sharp frames), then fills remaining capacity up to `candidateCap`.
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
    return layer2PriorityScore(b) - layer2PriorityScore(a);
  });

  // Group non-pinned frames by burst while preserving sorted priority order
  const burstBuckets = new Map<string, PhotoRecord[]>();
  const burstFirstPos = new Map<string, number>();
  const pinned: PhotoRecord[] = [];

  for (const photo of sorted) {
    if (photo.operatorDecision === "pick") {
      pinned.push(photo);
      continue;
    }
    const key = photo.burstId || photo.id;
    let bucket = burstBuckets.get(key);
    if (!bucket) {
      bucket = [];
      burstBuckets.set(key, bucket);
      burstFirstPos.set(key, sorted.indexOf(photo));
    }
    bucket.push(photo);
  }

  // Within each burst, keep slot 1 as the top priority frame; if slot 2 is adjacent
  // (|burstIndex2 - burstIndex1| <= 1), promote the best non-adjacent sharp frame
  // within BURST_TEMPORAL_SPACING_MAX_TECH_DELTA technical-quality points.
  const promotedSlot2 = new Set<string>();
  const demotedSlot2 = new Set<string>();
  if (maxPerBurst >= 2) {
    for (const bucket of burstBuckets.values()) {
      if (bucket.length < 3) continue;
      const slot1 = bucket[0];
      const slot2 = bucket[1];
      if (
        slot1.burstIndex === undefined ||
        slot2.burstIndex === undefined ||
        Math.abs(slot2.burstIndex - slot1.burstIndex) > 1
      ) {
        continue;
      }
      const slot2Tech = slot2.layer1?.technicalQuality ?? 0;
      const minTech = slot2Tech - BURST_TEMPORAL_SPACING_MAX_TECH_DELTA;
      const alt = bucket.slice(2).find(
        (cand) =>
          cand.burstIndex !== undefined &&
          Math.abs(cand.burstIndex - slot1.burstIndex!) >= 2 &&
          (cand.layer1?.technicalQuality ?? 0) >= minTech,
      );
      if (alt) {
        promotedSlot2.add(alt.id);
        demotedSlot2.add(slot2.id);
      }
    }
  }

  const burstCounts = new Map<string, number>();
  const primaryPass: PhotoRecord[] = [...pinned];
  const overflowPass: PhotoRecord[] = [];
  const handled = new Set<string>(pinned.map((p) => p.id));

  for (const photo of sorted) {
    if (handled.has(photo.id)) continue;
    const key = photo.burstId || photo.id;
    const used = burstCounts.get(key) ?? 0;

    if (demotedSlot2.has(photo.id)) {
      // Substitute the promoted non-adjacent frame in this exact priority slot
      const bucket = burstBuckets.get(key);
      const promoted = bucket?.find((cand) => promotedSlot2.has(cand.id));
      if (promoted && !handled.has(promoted.id) && used < maxPerBurst) {
        burstCounts.set(key, used + 1);
        primaryPass.push(promoted);
        handled.add(promoted.id);
      }
      overflowPass.push(photo);
      handled.add(photo.id);
      continue;
    }

    if (used < maxPerBurst) {
      burstCounts.set(key, used + 1);
      primaryPass.push(photo);
    } else {
      overflowPass.push(photo);
    }
    handled.add(photo.id);
  }

  const combined = [...primaryPass, ...overflowPass];
  return combined.slice(0, Math.max(0, candidateCap));
}

/**
 * Stage 2 -> Stage 3 funnel selector:
 * Prioritizes framed player sharpness first, alongside frontal face + visible eyes
 * (including behind wire hockey cages), dynamic skating posture, and clean framing.
 */
export function computePreSemanticPriority(photo: PhotoRecord): number {
  const l1 = photo.layer1;
  const l2 = photo.layer2;
  if (!l1) return 0;
  if (!l2) return l1.technicalQuality * 0.5;

  const eyeBonus = l2.eyesVisible ? 6 : 0;
  const framingBonus =
    l2.framingType === "whole_body" ||
    l2.framingType === "portrait_closeup" ||
    l2.framingType === "three_quarter"
      ? 4
      : 0;

  const playerSharpness = effectivePlayerSharpness(photo) ?? l1.sharpnessScore;
  const exposure = effectiveExposureScore(photo) ?? l1.exposureScore;
  const softPlayerPenalty =
    playerSharpness < 64
      ? Math.pow((64 - playerSharpness) / 20, 1.5) * 12
      : 0;

  return (
    playerSharpness * 0.36 +
    l2.faceEyeScore * 0.26 +
    l2.poseMovementScore * 0.16 +
    l2.framingScore * 0.14 +
    (0.7 * exposure + 0.3 * l1.opticalMotionScore) * 0.08 +
    eyeBonus +
    framingBonus -
    softPlayerPenalty -
    (isMainPlayerOpponentByJersey(photo) ? OPPONENT_JERSEY_PENALTY : 0)
  );
}

export function selectLayer3VlmCandidates(
  photos: readonly PhotoRecord[],
  vlmCandidateCap: number,
  maxPerBurst = 2,
  minSharpnessGate?: number,
): PhotoRecord[] {
  const eligible = photos.filter(
    (p) =>
      p.operatorDecision !== "reject" &&
      p.layer1 != null &&
      (!isPhotoBlurry(p, minSharpnessGate) || p.operatorDecision === "pick") &&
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

function hasGenuinePoseCueEvidence(photo: PhotoRecord): boolean {
  const l2 = photo.layer2;
  return (
    l2 != null &&
    l2.playerCount > 0 &&
    !l2.fallbackReason &&
    Array.isArray(l2.primaryKeypoints) &&
    l2.primaryKeypoints.length > 0 &&
    l2.poseScores != null &&
    !isMainPlayerOpponentByJersey(photo)
  );
}

/**
 * Stage 2 -> Stage 3A (SigLIP) funnel selector:
 * Keeps the same priority ordering as `selectLayer3VlmCandidates` for the control
 * majority, while reserving a small quota (default 10% of non-pinned slots)
 * round-robin across rare high-drama pose cues (`shootingReach`, `goalieSave`,
 * `celebration` >= 45 with real pose keypoints) so sideways shots, goalie saves,
 * and goal celebrations are not starved out before SigLIP sees them.
 */
export function selectPreSiglipCandidates(
  photos: readonly PhotoRecord[],
  candidateCap: number,
  maxPerBurst = 2,
  options?: { actionCueReserveRatio?: number; minSharpnessGate?: number },
): PhotoRecord[] {
  const cap = Math.max(0, Math.floor(candidateCap));
  if (cap === 0) return [];

  const eligible = photos.filter(
    (p) =>
      p.operatorDecision !== "reject" &&
      p.layer1 != null &&
      (!isPhotoBlurry(p, options?.minSharpnessGate) || p.operatorDecision === "pick") &&
      (p.layer2 == null || p.layer2.playerCount > 0 || p.operatorDecision === "pick"),
  );

  const sorted = [...eligible].sort((a, b) => {
    const pinDiff =
      (b.operatorDecision === "pick" ? 1 : 0) -
      (a.operatorDecision === "pick" ? 1 : 0);
    if (pinDiff !== 0) return pinDiff;
    return computePreSemanticPriority(b) - computePreSemanticPriority(a);
  });

  const pinned: PhotoRecord[] = [];
  const nonPinned: PhotoRecord[] = [];
  for (const photo of sorted) {
    if (photo.operatorDecision === "pick") {
      pinned.push(photo);
    } else {
      nonPinned.push(photo);
    }
  }

  if (pinned.length >= cap) {
    return pinned.slice(0, cap);
  }

  const nonPinnedCap = cap - pinned.length;
  const rawRatio = options?.actionCueReserveRatio ?? DEFAULT_ACTION_CUE_RESERVE_RATIO;
  const reserveRatio = Number.isFinite(rawRatio) ? Math.min(0.5, Math.max(0, rawRatio)) : 0;
  const reserveTarget = Math.min(nonPinnedCap, Math.floor(nonPinnedCap * reserveRatio));
  const controlTarget = nonPinnedCap - reserveTarget;

  // Build standard burst-capped control order
  const controlBurstCounts = new Map<string, number>();
  const controlPicked: PhotoRecord[] = [];
  const controlDeferred: PhotoRecord[] = [];
  for (const photo of nonPinned) {
    const key = photo.burstId || photo.id;
    const count = controlBurstCounts.get(key) ?? 0;
    if (count < maxPerBurst) {
      controlBurstCounts.set(key, count + 1);
      controlPicked.push(photo);
    } else {
      controlDeferred.push(photo);
    }
  }
  const controlOrder = [...controlPicked, ...controlDeferred];

  if (reserveTarget === 0) {
    return [...pinned, ...controlOrder.slice(0, nonPinnedCap)];
  }

  const selected: PhotoRecord[] = [...pinned];
  const selectedIds = new Set<string>(pinned.map((p) => p.id));
  const usedBurstCounts = new Map<string, number>();

  for (const photo of controlOrder) {
    if (selected.length >= pinned.length + controlTarget) break;
    selected.push(photo);
    selectedIds.add(photo.id);
    const key = photo.burstId || photo.id;
    usedBurstCounts.set(key, (usedBurstCounts.get(key) ?? 0) + 1);
  }

  // Round-robin action-cue reserve across shootingReach, goalieSave, and celebration
  const cueKeys = ["shootingReach", "goalieSave", "celebration"] as const;
  const cueQueues = cueKeys.map((cueKey) =>
    nonPinned
      .filter(
        (p) =>
          !selectedIds.has(p.id) &&
          hasGenuinePoseCueEvidence(p) &&
          (p.layer2!.poseScores![cueKey] ?? 0) >= ACTION_CUE_RESERVE_MIN_SCORE,
      )
      .sort((a, b) => {
        const diff = (b.layer2!.poseScores![cueKey] ?? 0) - (a.layer2!.poseScores![cueKey] ?? 0);
        if (diff !== 0) return diff;
        return computePreSemanticPriority(b) - computePreSemanticPriority(a);
      }),
  );
  const queueOffsets = cueQueues.map(() => 0);

  let reserveAdded = 0;
  let progress = true;
  while (reserveAdded < reserveTarget && selected.length < cap && progress) {
    progress = false;
    for (let q = 0; q < cueQueues.length && reserveAdded < reserveTarget && selected.length < cap; q++) {
      const queue = cueQueues[q];
      while (queueOffsets[q] < queue.length) {
        const cand = queue[queueOffsets[q]++];
        if (selectedIds.has(cand.id)) continue;
        const burstKey = cand.burstId || cand.id;
        if ((usedBurstCounts.get(burstKey) ?? 0) >= maxPerBurst) continue;
        selected.push(cand);
        selectedIds.add(cand.id);
        usedBurstCounts.set(burstKey, (usedBurstCounts.get(burstKey) ?? 0) + 1);
        reserveAdded++;
        progress = true;
        break;
      }
    }
  }

  // Backfill any unused reserve slots from remaining control order
  if (selected.length < cap) {
    for (const photo of controlOrder) {
      if (selected.length >= cap) break;
      if (selectedIds.has(photo.id)) continue;
      selected.push(photo);
      selectedIds.add(photo.id);
    }
  }

  return selected.slice(0, cap);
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
