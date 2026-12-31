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
import {
  boxIoU,
  buildBurstTracklets,
  buildSlotFromObservations,
  computePrimaryBoxOcclusion,
  learnShiftCooccurrence,
  solveAllDifferentAssignment,
  type PlayerAssignmentSlot,
} from "../lib/partialIdentity";
import type {
  DetectedJerseyPlayer,
  PartialIdentityObservation,
  PhotoRecord,
  PipelineConfig,
  RosterPlayer,
} from "../types";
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
      // Prefer unoccluded sibling frames (lower overlap with neighboring players)
      const occDiff = computePrimaryBoxOcclusion(a) - computePrimaryBoxOcclusion(b);
      if (Math.abs(occDiff) > 0.08) {
        return occDiff;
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

function applyDeducedPrimaryToPhoto(
  photo: PhotoRecord,
  jerseyNumber: string,
  confidence: number,
  source: "burst_propagation" | "partial_deduction",
  config: PipelineConfig,
  roster: RosterPlayer[],
  targetRoster: readonly RosterPlayer[],
): boolean {
  if (!photo.layer3) return false;
  const targetTeam = config.targetTeamName.trim();
  const rosterHit = targetRoster.find(
    (r) => normalizeJerseyNumber(r.jerseyNumber) === jerseyNumber,
  );
  const corrected = playersByJersey(photo, config.targetTeamName).map((p) => ({ ...p }));
  let primaryIdx = corrected.findIndex((p) => p.isPrimary);
  if (primaryIdx === -1 && corrected.length > 0) {
    primaryIdx = 0;
  }
  const currentPrimary = primaryIdx >= 0 ? corrected[primaryIdx]! : null;
  if (currentPrimary?.jerseyNumber) {
    return false;
  }

  const resolvedEntry: DetectedJerseyPlayer = {
    team: rosterHit?.team ?? currentPrimary?.team ?? (targetTeam || null),
    jerseyNumber,
    source,
    confidence: Math.round(Math.max(currentPrimary?.confidence ?? 0, confidence) * 1000) / 1000,
    isPrimary: true,
    ...(currentPrimary?.jerseyColor ? { jerseyColor: currentPrimary.jerseyColor } : {}),
  };
  if (primaryIdx >= 0) {
    corrected[primaryIdx] = resolvedEntry;
  } else {
    corrected.unshift(resolvedEntry);
  }

  photo.layer3 = {
    ...photo.layer3,
    detectedPlayers: corrected,
  };
  photo.matchedPlayers = matchPhotoPlayers(photo, roster, config.targetTeamName);
  return true;
}

/**
 * Applies game-wide hockey identity inference and propagation passes after VLM inference:
 * 0. Same-frame partial-information & AllDifferent mutual-exclusion deduction (occluded
 *    digits, back nameplates, captaincy letters, and confirmed teammate exclusions).
 * 1. Multi-player pan-compensated burst tracklets: links individual player boxes across
 *    burst frames, fuses partial digits/nameplates along each tracklet, and solves
 *    per-burst AllDifferent exclusion (handling multi-skater bursts cleanly).
 * 2. Fallback unanimous burst / ±2.5s temporal sibling skater propagation.
 * 3. Retroactive game-level goalie backfill.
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
  const shiftCooccurrence = learnShiftCooccurrence(photos, targetTeam);

  // Pass 0: Same-frame partial-digit / nameplate / captaincy + AllDifferent exclusion
  if (targetRoster.length > 0) {
    for (const photo of photos) {
      if (photo.operatorDecision === "reject" || isPhotoBlurry(photo)) continue;
      if (photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim()) continue;
      const l3 = photo.layer3;
      if (!l3?.vlmAnalyzed) continue;
      const partialObs = l3.partialObservations ?? [];
      if (partialObs.length === 0) continue;

      const corrected = playersByJersey(photo, config.targetTeamName).map((p) => ({ ...p }));
      const slots: PlayerAssignmentSlot[] = [];
      const slotPlayerIndices: number[] = [];
      const frameIsGoalie = isGoalieVisualCue(l3);

      for (let i = 0; i < corrected.length; i += 1) {
        const p = corrected[i]!;
        const isOpp = Boolean(p.team && targetTeam && !teamsFuzzyMatch(p.team, targetTeam));
        if (isOpp) continue;

        const matchingObs = partialObs.filter((obs) => {
          if (obs.playerIndex === i) return true;
          if (obs.playerIndex < 0 && obs.isPrimary === p.isPrimary) return true;
          return false;
        });
        const normNum = p.jerseyNumber ? normalizeJerseyNumber(p.jerseyNumber) : "";
        if (normNum) {
          slots.push(buildSlotFromObservations(`f${i}`, matchingObs, targetRoster, normNum));
          slotPlayerIndices.push(i);
        } else if (matchingObs.length > 0) {
          const obsWithRole = matchingObs.map((obs) => ({
            ...obs,
            isGoalie: obs.isGoalie ?? (p.isPrimary ? frameIsGoalie : false),
          }));
          slots.push(buildSlotFromObservations(`f${i}`, obsWithRole, targetRoster, null));
          slotPlayerIndices.push(i);
        }
      }

      if (slots.length === 0) continue;
      const solved = solveAllDifferentAssignment(slots, targetRoster, { shiftCooccurrence });
      let changed = false;

      for (let s = 0; s < solved.length; s += 1) {
        const res = solved[s]!;
        const pIdx = slotPlayerIndices[s]!;
        if (!res.resolved || !res.bestJerseyNumber || corrected[pIdx]!.jerseyNumber !== null) {
          continue;
        }
        const rosterHit = targetRoster.find(
          (r) => normalizeJerseyNumber(r.jerseyNumber) === res.bestJerseyNumber,
        );
        const deducedConf =
          Math.round(Math.min(0.84, Math.max(0.68, res.bestMarginalProb * 0.88)) * 1000) / 1000;
        corrected[pIdx] = {
          ...corrected[pIdx]!,
          team: rosterHit?.team ?? corrected[pIdx]!.team ?? (targetTeam || null),
          jerseyNumber: res.bestJerseyNumber,
          source: "partial_deduction",
          confidence: Math.max(corrected[pIdx]!.confidence, deducedConf),
        };
        changed = true;
      }

      if (changed) {
        photo.layer3 = { ...l3, detectedPlayers: corrected };
        photo.matchedPlayers = matchPhotoPlayers(photo, roster, config.targetTeamName);
        updated.set(photo.id, photo);
      }
    }
  }

  // Pass 1: Multi-player pan-compensated burst tracklets + cross-frame partial fusion + burst AllDifferent
  if (targetRoster.length > 0) {
    const photosByBurst = new Map<string, PhotoRecord[]>();
    for (const photo of photos) {
      if (photo.operatorDecision === "reject" || isPhotoBlurry(photo)) continue;
      const burstKey = photo.burstId || photo.id;
      const list = photosByBurst.get(burstKey);
      if (list) list.push(photo);
      else photosByBurst.set(burstKey, [photo]);
    }

    for (const group of photosByBurst.values()) {
      if (group.length < 2) continue;
      const burstTeamJersey = group.find((p) => p.teamJersey)?.teamJersey ?? null;
      const tracklets = buildBurstTracklets(group, burstTeamJersey);
      if (tracklets.length === 0) continue;

      const photoById = new Map(group.map((p) => [p.id, p]));
      const trackletSlots: PlayerAssignmentSlot[] = [];
      const trackletMeta: Array<{
        tracklet: (typeof tracklets)[number];
        hasDirectConfirmed: boolean;
        confirmedMaxConf: number;
      }> = [];
      const lockedTrackletNums = new Set<string>();

      for (const tracklet of tracklets) {
        const confirmedNums = new Set<string>();
        let confirmedMaxConf = 0;
        const partialEvidence: PartialIdentityObservation[] = [];

        for (const det of tracklet.detections) {
          const p = photoById.get(det.photoId);
          if (!p) continue;

          // Collect confirmed primary read on photos where this tracklet is primary
          if (det.isPrimary) {
            const manual = p.manualJerseyNumber ? normalizeJerseyNumber(p.manualJerseyNumber) : "";
            if (manual && !targetGoalieNumbers.has(manual)) {
              confirmedNums.add(manual);
              confirmedMaxConf = Math.max(confirmedMaxConf, 1);
            } else if (p.layer3?.vlmAnalyzed && !isGoalieVisualCue(p.layer3)) {
              const primary = getPrimaryDetected(p, targetTeam);
              if (
                primary?.jerseyNumber &&
                primary.confidence >= 0.65 &&
                (!primary.team || !targetTeam || teamsFuzzyMatch(primary.team, targetTeam))
              ) {
                const normNum = normalizeJerseyNumber(primary.jerseyNumber);
                if (normNum && !targetGoalieNumbers.has(normNum)) {
                  confirmedNums.add(normNum);
                  confirmedMaxConf = Math.max(confirmedMaxConf, primary.confidence);
                }
              }
            }
          }

          // Collect partial observations aligned to this tracklet (primary or box-overlapped)
          const obsList = p.layer3?.partialObservations ?? [];
          for (const obs of obsList) {
            if (obs.team && targetTeam && !teamsFuzzyMatch(obs.team, targetTeam)) continue;
            const matchesBox = obs.box ? boxIoU(obs.box, det.box) >= 0.35 : false;
            const matchesPrimary = det.isPrimary && obs.isPrimary && !obs.box;
            if (matchesBox || matchesPrimary) {
              partialEvidence.push({
                ...obs,
                isGoalie: obs.isGoalie ?? false,
              });
            }
          }
        }

        // Skip tracklets with contradictory confirmed reads on the same trajectory
        if (confirmedNums.size > 1) continue;
        const singleConfirmed = confirmedNums.size === 1 ? [...confirmedNums][0]! : null;
        if (!singleConfirmed && partialEvidence.length === 0) continue;

        if (singleConfirmed) lockedTrackletNums.add(singleConfirmed);
        trackletSlots.push(
          buildSlotFromObservations(
            tracklet.trackletId,
            partialEvidence,
            targetRoster,
            singleConfirmed,
          ),
        );
        trackletMeta.push({
          tracklet,
          hasDirectConfirmed: Boolean(singleConfirmed),
          confirmedMaxConf,
        });
      }

      // Add secondary confirmed target teammates seen in burst frames as extra exclusion locks
      const extraExcludedNums = new Set<string>();
      for (const p of group) {
        for (const read of extractSkaterReadsFromPhoto(p, targetTeam, targetGoalieNumbers)) {
          if (!lockedTrackletNums.has(read.jerseyNumber)) {
            extraExcludedNums.add(read.jerseyNumber);
          }
        }
      }
      for (const exNum of extraExcludedNums) {
        trackletSlots.push(
          buildSlotFromObservations(`burst_excl_${exNum}`, [], targetRoster, exNum),
        );
      }

      if (trackletSlots.length === 0) continue;
      const solved = solveAllDifferentAssignment(trackletSlots, targetRoster, {
        shiftCooccurrence,
      });

      for (let i = 0; i < trackletMeta.length; i += 1) {
        const res = solved[i]!;
        const meta = trackletMeta[i]!;
        if (!res.resolved || !res.bestJerseyNumber) continue;

        const propSource: "burst_propagation" | "partial_deduction" = meta.hasDirectConfirmed
          ? "burst_propagation"
          : "partial_deduction";
        const propConf = meta.hasDirectConfirmed
          ? Math.min(0.82, Math.max(0.68, meta.confirmedMaxConf * 0.9))
          : Math.min(0.84, Math.max(0.68, res.bestMarginalProb * 0.88));

        for (const photoId of meta.tracklet.primaryPhotoIds) {
          const targetPhoto = photoById.get(photoId);
          if (!targetPhoto || !isUnresolvedTargetSkater(targetPhoto, targetTeam)) continue;
          if (
            applyDeducedPrimaryToPhoto(
              targetPhoto,
              res.bestJerseyNumber,
              propConf,
              propSource,
              config,
              roster,
              targetRoster,
            )
          ) {
            updated.set(targetPhoto.id, targetPhoto);
          }
        }
      }
    }
  }

  // Index skater reads by burst and chronologically for Pass 2 fallback lookup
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

  // Pass 2: Fallback propagate unanimous burst/temporal skater reads to forward-facing frames
  // (handles frames without layer2 boxes and cross-burst ±2.5s temporal siblings)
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
