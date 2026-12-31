import {
  applyHockeyIdentityHeuristics,
  isGoaliePosition,
  isGoalieVisualCue,
  type BurstSiblingJerseyRead,
} from "../lib/vlmPrompt";
import {
  getTargetTeamRoster,
  normalizeJerseyNumber,
  teamsFuzzyMatch,
} from "../lib/roster";
import { isPhotoBlurry } from "../lib/photoAnalysis";
import { poseConsistencyCompatible } from "../lib/poseIdentity";
import { matchPhotoPlayers, playersByJersey } from "../lib/teamJersey";
import type { PhotoRecord, PipelineConfig, RosterPlayer } from "../types";
import { computePreSemanticPriority } from "./recoveryPlanner";

const TEMPORAL_SIBLING_WINDOW_MS = 2_500;
const GOALIE_SPLIT_WINDOW_MS = 15 * 60 * 1_000;

function photoTimestampMs(photo: PhotoRecord): number {
  return photo.exif.captureTimeMs ?? photo.lastModified;
}

function getPrimaryDetected(photo: PhotoRecord, targetTeamName: string) {
  const players = playersByJersey(photo, targetTeamName);
  return players.find((p) => p.isPrimary) ?? players[0] ?? null;
}

function isPrimaryOpponent(photo: PhotoRecord, targetTeamName: string): boolean {
  const primary = getPrimaryDetected(photo, targetTeamName);
  if (!primary?.team || !targetTeamName.trim()) {
    return false;
  }
  return !teamsFuzzyMatch(primary.team, targetTeamName);
}

function isUnresolvedTargetSkater(
  photo: PhotoRecord,
  targetTeamName: string,
): boolean {
  if (photo.operatorDecision === "reject" || isPhotoBlurry(photo)) {
    return false;
  }
  if (photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim()) {
    return false;
  }
  const l3 = photo.layer3;
  if (!l3?.vlmAnalyzed) {
    return false;
  }
  if (isGoalieVisualCue(l3)) {
    return false;
  }
  if (isPrimaryOpponent(photo, targetTeamName)) {
    return false;
  }
  const primary = getPrimaryDetected(photo, targetTeamName);
  return !primary || primary.jerseyNumber === null;
}

function isUnresolvedTargetGoalie(
  photo: PhotoRecord,
  targetTeamName: string,
): boolean {
  if (photo.operatorDecision === "reject" || isPhotoBlurry(photo)) {
    return false;
  }
  if (photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim()) {
    return false;
  }
  const l3 = photo.layer3;
  if (!l3?.vlmAnalyzed) {
    return false;
  }
  if (!isGoalieVisualCue(l3)) {
    return false;
  }
  if (isPrimaryOpponent(photo, targetTeamName)) {
    return false;
  }
  const primary = getPrimaryDetected(photo, targetTeamName);
  return !primary || primary.jerseyNumber === null;
}

function extractSkaterReadsFromPhoto(
  photo: PhotoRecord,
  targetTeamName: string,
  targetGoalieNumbers: Set<string>,
): BurstSiblingJerseyRead[] {
  if (photo.operatorDecision === "reject") {
    return [];
  }

  const reads: BurstSiblingJerseyRead[] = [];
  const manual = photo.manualJerseyNumber
    ? normalizeJerseyNumber(photo.manualJerseyNumber)
    : "";
  if (manual && !targetGoalieNumbers.has(manual)) {
    reads.push({
      jerseyNumber: manual,
      team: targetTeamName || null,
      confidence: 1,
      isGoalie: false,
    });
    return reads;
  }

  const l3 = photo.layer3;
  if (!l3?.vlmAnalyzed) {
    return reads;
  }

  for (const player of playersByJersey(photo, targetTeamName)) {
    if (!player.jerseyNumber || player.confidence < 0.65) {
      continue;
    }
    const normNum = normalizeJerseyNumber(player.jerseyNumber);
    if (!normNum || targetGoalieNumbers.has(normNum)) {
      continue;
    }
    if (
      player.team &&
      targetTeamName.trim() &&
      !teamsFuzzyMatch(player.team, targetTeamName)
    ) {
      continue;
    }
    reads.push({
      jerseyNumber: normNum,
      team: player.team ?? (targetTeamName || null),
      confidence: player.confidence,
      isGoalie: false,
    });
  }

  return reads;
}

function anchorOrientationRank(photo: PhotoRecord): number {
  const orientation = photo.layer2?.faceOrientation;
  if (orientation === "three_quarter") return 3;
  if (orientation === "away") return 2.8;
  if (orientation === "profile") return 2.4;
  if (!orientation) return 1.5;
  return 0.5;
}

/**
 * Selects sharp, unanalyzed turned/away sibling frames from the same Canon burst
 * (or ±2.5s temporal window) to act as jersey-number anchors for high-priority
 * forward-facing skater frames whose front chest only shows the team crest.
 */
export function selectBurstIdentityAnchorCandidates(
  photos: readonly PhotoRecord[],
  targetTeamName: string,
  roster: readonly RosterPlayer[],
  maxAnchors = 40,
): PhotoRecord[] {
  if (maxAnchors <= 0 || photos.length === 0) {
    return [];
  }

  const targetRoster = getTargetTeamRoster([...roster], targetTeamName);
  const targetGoalieNumbers = new Set(
    targetRoster
      .filter((r) => isGoaliePosition(r.position))
      .map((r) => normalizeJerseyNumber(r.jerseyNumber)),
  );

  const byBurst = new Map<string, PhotoRecord[]>();
  for (const photo of photos) {
    const key = photo.burstId || photo.id;
    const list = byBurst.get(key);
    if (list) {
      list.push(photo);
    } else {
      byBurst.set(key, [photo]);
    }
  }

  // Bursts that already contain at least one confident skater read do not need an extra anchor call
  const burstsWithSkaterRead = new Set<string>();
  for (const [burstId, group] of byBurst.entries()) {
    for (const p of group) {
      if (extractSkaterReadsFromPhoto(p, targetTeamName, targetGoalieNumbers).length > 0) {
        burstsWithSkaterRead.add(burstId);
        break;
      }
    }
  }

  const unresolved = photos
    .filter((p) => isUnresolvedTargetSkater(p, targetTeamName))
    .sort((a, b) => computePreSemanticPriority(b) - computePreSemanticPriority(a));

  const selected: PhotoRecord[] = [];
  const selectedIds = new Set<string>();

  for (const frontal of unresolved) {
    if (selected.length >= maxAnchors) {
      break;
    }
    const burstKey = frontal.burstId || frontal.id;
    if (burstsWithSkaterRead.has(burstKey)) {
      continue;
    }

    const burstSiblings = (byBurst.get(burstKey) ?? []).filter(
      (sib) =>
        sib.id !== frontal.id &&
        !selectedIds.has(sib.id) &&
        sib.operatorDecision !== "reject" &&
        sib.layer1 != null &&
        !isPhotoBlurry(sib) &&
        !sib.layer3?.vlmAnalyzed &&
        (sib.layer2 == null || sib.layer2.playerCount > 0),
    );

    const frontalTs = photoTimestampMs(frontal);
    const pool =
      burstSiblings.length > 0
        ? burstSiblings
        : photos.filter(
            (sib) =>
              sib.id !== frontal.id &&
              !selectedIds.has(sib.id) &&
              sib.operatorDecision !== "reject" &&
              sib.layer1 != null &&
              !isPhotoBlurry(sib) &&
              !sib.layer3?.vlmAnalyzed &&
              (sib.layer2 == null || sib.layer2.playerCount > 0) &&
              Math.abs(photoTimestampMs(sib) - frontalTs) <= TEMPORAL_SIBLING_WINDOW_MS,
          );

    if (pool.length === 0) {
      continue;
    }

    pool.sort((a, b) => {
      const oriDiff = anchorOrientationRank(b) - anchorOrientationRank(a);
      if (Math.abs(oriDiff) > 0.05) {
        return oriDiff;
      }
      return (b.layer1?.technicalQuality ?? 0) - (a.layer1?.technicalQuality ?? 0);
    });

    const bestAnchor = pool[0];
    selected.push(bestAnchor);
    selectedIds.add(bestAnchor.id);
    burstsWithSkaterRead.add(burstKey);
  }

  return selected;
}

interface GoalieObservation {
  jerseyNumber: string;
  timestampMs: number;
}

function collectConfirmedTargetGoalieObservations(
  photos: readonly PhotoRecord[],
  targetTeamName: string,
  targetGoalieNumbers: Set<string>,
): GoalieObservation[] {
  const observations: GoalieObservation[] = [];
  if (targetGoalieNumbers.size === 0) {
    return observations;
  }

  for (const photo of photos) {
    if (photo.operatorDecision === "reject") {
      continue;
    }
    const ts = photoTimestampMs(photo);
    const manual = photo.manualJerseyNumber
      ? normalizeJerseyNumber(photo.manualJerseyNumber)
      : "";
    if (manual && targetGoalieNumbers.has(manual)) {
      observations.push({ jerseyNumber: manual, timestampMs: ts });
      continue;
    }

    const l3 = photo.layer3;
    if (!l3?.vlmAnalyzed) {
      continue;
    }
    for (const player of playersByJersey(photo, targetTeamName)) {
      if (!player.jerseyNumber || player.confidence < 0.7) {
        continue;
      }
      const normNum = normalizeJerseyNumber(player.jerseyNumber);
      if (!targetGoalieNumbers.has(normNum)) {
        continue;
      }
      if (
        player.team &&
        targetTeamName.trim() &&
        !teamsFuzzyMatch(player.team, targetTeamName)
      ) {
        continue;
      }
      observations.push({ jerseyNumber: normNum, timestampMs: ts });
      break;
    }
  }

  return observations;
}

function resolveActiveGoalieForTimestamp(
  timestampMs: number,
  observations: readonly GoalieObservation[],
): string | null {
  if (observations.length === 0) {
    return null;
  }
  const uniqueGoalies = Array.from(new Set(observations.map((o) => o.jerseyNumber)));
  if (uniqueGoalies.length === 1) {
    return uniqueGoalies[0];
  }

  // Multi-goalie game (e.g., mid-game goalie swap): only attribute when all confirmed
  // observations within ±15 minutes unanimously agree on one goalie.
  const nearby = observations.filter(
    (o) => Math.abs(o.timestampMs - timestampMs) <= GOALIE_SPLIT_WINDOW_MS,
  );
  const nearbyUnique = Array.from(new Set(nearby.map((o) => o.jerseyNumber)));
  if (nearbyUnique.length === 1) {
    return nearbyUnique[0];
  }

  return null;
}

/**
 * Applies two game-wide hockey identity propagation passes after VLM inference:
 * 1. Forward-facing skaters (no front chest numbers): propagates unanimous confident
 *    skater reads from same-burst or ±2.5s sibling frames.
 * 2. Front-facing goalies (never photographed from the back): retroactively backfills
 *    earlier/later unresolved target-team goalie frames once an active goalie is confirmed
 *    anywhere in the game (or when the roster has a single goalie).
 *
 * Returns the list of mutated PhotoRecord objects so callers can checkpoint them.
 */
export function propagateCrossFrameHockeyIdentities(
  photos: PhotoRecord[],
  config: PipelineConfig,
  roster: RosterPlayer[],
): PhotoRecord[] {
  const targetTeam = config.targetTeamName.trim();
  const targetRoster = getTargetTeamRoster(roster, targetTeam);
  const targetGoalieNumbers = new Set(
    targetRoster
      .filter((r) => isGoaliePosition(r.position))
      .map((r) => normalizeJerseyNumber(r.jerseyNumber)),
  );

  const updated = new Map<string, PhotoRecord>();

  // Index skater reads by burst and chronologically for fast lookup
  const readsByBurst = new Map<
    string,
    Array<{ photoId: string; photo: PhotoRecord; read: BurstSiblingJerseyRead }>
  >();
  const timedSkaterReads: Array<{
    photoId: string;
    photo: PhotoRecord;
    timestampMs: number;
    read: BurstSiblingJerseyRead;
  }> = [];

  for (const photo of photos) {
    const reads = extractSkaterReadsFromPhoto(photo, targetTeam, targetGoalieNumbers);
    if (reads.length === 0) {
      continue;
    }
    const burstKey = photo.burstId || photo.id;
    const ts = photoTimestampMs(photo);
    let burstList = readsByBurst.get(burstKey);
    if (!burstList) {
      burstList = [];
      readsByBurst.set(burstKey, burstList);
    }
    for (const read of reads) {
      burstList.push({ photoId: photo.id, photo, read });
      timedSkaterReads.push({ photoId: photo.id, photo, timestampMs: ts, read });
    }
  }

  // Pass 1: Propagate unanimous burst/temporal skater reads to forward-facing frames
  // (with non-face pose consistency veto for opposite handedness or sudden scale+pan jumps)
  for (const photo of photos) {
    if (!isUnresolvedTargetSkater(photo, targetTeam) || !photo.layer3) {
      continue;
    }
    const burstKey = photo.burstId || photo.id;
    const sameBurstReads = (readsByBurst.get(burstKey) ?? [])
      .filter(
        (entry) =>
          entry.photoId !== photo.id &&
          poseConsistencyCompatible(entry.photo, photo),
      )
      .map((entry) => entry.read);

    let siblingReads = sameBurstReads;
    if (siblingReads.length === 0) {
      const ts = photoTimestampMs(photo);
      siblingReads = timedSkaterReads
        .filter(
          (entry) =>
            entry.photoId !== photo.id &&
            Math.abs(entry.timestampMs - ts) <= TEMPORAL_SIBLING_WINDOW_MS &&
            poseConsistencyCompatible(entry.photo, photo),
        )
        .map((entry) => entry.read);
    }

    if (siblingReads.length === 0) {
      continue;
    }

    const corrected = {
      ...photo.layer3,
      detectedPlayers: playersByJersey(photo, config.targetTeamName),
    };
    const enriched = applyHockeyIdentityHeuristics(corrected, config, roster, {
      primaryIsGoalie: false,
      burstSiblingNumbers: siblingReads,
    });
    const resolvedPrimary =
      enriched.detectedPlayers.find((p) => p.isPrimary) ??
      enriched.detectedPlayers[0] ??
      null;

    if (resolvedPrimary?.jerseyNumber) {
      photo.layer3 = {
        ...photo.layer3,
        ...enriched,
      };
      photo.matchedPlayers = matchPhotoPlayers(photo, roster, config.targetTeamName).map((mp) =>
        mp.isPrimary ? { ...mp, source: "burst_propagation" as const } : mp,
      );
      updated.set(photo.id, photo);
    }
  }

  // Pass 2: Retroactive game-level goalie backfill
  const goalieObservations = collectConfirmedTargetGoalieObservations(
    photos,
    targetTeam,
    targetGoalieNumbers,
  );

  for (const photo of photos) {
    if (!isUnresolvedTargetGoalie(photo, targetTeam) || !photo.layer3) {
      continue;
    }
    const activeGoalie = resolveActiveGoalieForTimestamp(
      photoTimestampMs(photo),
      goalieObservations,
    );
    const corrected = {
      ...photo.layer3,
      detectedPlayers: playersByJersey(photo, config.targetTeamName),
    };
    const enriched = applyHockeyIdentityHeuristics(corrected, config, roster, {
      primaryIsGoalie: true,
      knownActiveGoalieNumber: activeGoalie,
    });
    const resolvedPrimary =
      enriched.detectedPlayers.find((p) => p.isPrimary) ??
      enriched.detectedPlayers[0] ??
      null;

    if (resolvedPrimary?.jerseyNumber) {
      photo.layer3 = {
        ...photo.layer3,
        ...enriched,
      };
      photo.matchedPlayers = matchPhotoPlayers(photo, roster, config.targetTeamName).map((mp) =>
        mp.isPrimary ? { ...mp, source: "goalie_backfill" as const } : mp,
      );
      updated.set(photo.id, photo);
    }
  }

  return Array.from(updated.values());
}
