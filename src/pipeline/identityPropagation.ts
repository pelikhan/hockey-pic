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
import { resolveCaptureTime } from "../lib/captureTime";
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
  return resolveCaptureTime(photo).timestampMs ?? 0;
}

/**
 * Only direct VLM reads (`source === undefined`) count as ground-truth confirmed reads.
 * Derived entries (`partial_deduction`, `burst_propagation`, `goalie_backfill`) must never
 * hard-lock `AllDifferent` exclusions or masquerade as confirmed VLM anchors.
 */
function isDirectVlmPlayerRead(player: Pick<DetectedJerseyPlayer, "source">): boolean {
  return !player.source || player.source === "jersey_ocr";
}

function computePhotoIdentitySignature(photo: PhotoRecord): string {
  const l3 = photo.layer3;
  const dpSig = l3
    ? l3.detectedPlayers
        .map(
          (p) =>
            `${p.team ?? ""}|${p.jerseyNumber ?? ""}|${p.source ?? ""}|${p.confidence}|${p.isPrimary ? 1 : 0}|${p.jerseyColor ?? ""}`,
        )
        .join(";")
    : "";
  const mpSig = photo.matchedPlayers
    .map(
      (m) =>
        `${m.team}|${m.jerseyNumber}|${m.playerName ?? ""}|${m.source ?? ""}|${m.confidence}|${m.isPrimary ? 1 : 0}|${m.isTargetTeam ? 1 : 0}`,
    )
    .join(";");
  return `${dpSig}::${l3?.needsJerseyReview ? 1 : 0}::${(l3?.actions ?? []).join(",")}::${mpSig}`;
}

function computeNeedsJerseyReview(
  players: readonly DetectedJerseyPlayer[],
  fallbackNeedsReview: boolean,
): boolean {
  let primaryIdx = players.findIndex((p) => p.isPrimary);
  if (primaryIdx === -1 && players.length > 0) {
    primaryIdx = 0;
  }
  if (primaryIdx < 0) {
    return true;
  }
  const primary = players[primaryIdx]!;
  if (!primary.jerseyNumber || !primary.team || primary.confidence < 0.65) {
    return true;
  }
  return fallbackNeedsReview && players.some((p) => !p.jerseyNumber || !p.team || p.confidence < 0.65);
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
  primaryOnly = false,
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

  const players = playersByJersey(photo, targetTeamName);
  for (const player of players) {
    if (!isDirectVlmPlayerRead(player)) {
      continue;
    }
    if (primaryOnly && !player.isPrimary && players.length > 1) {
      continue;
    }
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
 *
 * Prioritizes bursts with completely unresolved primaries ahead of bursts whose
 * primary was only deduced via `partial_deduction` and still lacks confirmed coverage.
 */
export function selectBurstIdentityAnchorCandidates(
  photos: readonly PhotoRecord[],
  targetTeamName: string,
  roster: readonly RosterPlayer[],
  maxAnchors = 40,
  missingConfirmedJerseys?: ReadonlySet<string>,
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

  // Bursts that already contain at least one confident direct skater read do not need an extra anchor call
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

  const deducedNeedingConfirmation =
    missingConfirmedJerseys && missingConfirmedJerseys.size > 0
      ? photos
          .filter((p) => {
            if (p.operatorDecision === "reject" || isPhotoBlurry(p)) return false;
            if (p.manualJerseyNumber?.trim() || p.manualPlayerName?.trim()) return false;
            const l3 = p.layer3;
            if (!l3?.vlmAnalyzed || isGoalieVisualCue(l3)) return false;
            if (isPrimaryOpponent(p, targetTeamName)) return false;
            const primary = getPrimaryDetected(p, targetTeamName);
            if (!primary?.jerseyNumber || isDirectVlmPlayerRead(primary)) return false;
            const norm = normalizeJerseyNumber(primary.jerseyNumber);
            return Boolean(norm && missingConfirmedJerseys.has(norm));
          })
          .sort((a, b) => computePreSemanticPriority(b) - computePreSemanticPriority(a))
      : [];

  const candidateFrontals = [...unresolved, ...deducedNeedingConfirmation];
  const selected: PhotoRecord[] = [];
  const selectedIds = new Set<string>();

  for (const frontal of candidateFrontals) {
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
      if (!isDirectVlmPlayerRead(player) || !player.jerseyNumber || player.confidence < 0.7) {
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
    needsJerseyReview: computeNeedsJerseyReview(corrected, false),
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
 * Idempotent across incremental VLM chunks and operator edits: resets previously derived
 * `source` entries (`partial_deduction`, `burst_propagation`, `goalie_backfill`) before
 * recomputing from direct VLM reads, partial cues, and manual assignments, and returns
 * only photos whose effective identity state changed.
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

  const beforeSignatures = new Map<string, string>();
  for (const photo of photos) {
    beforeSignatures.set(photo.id, computePhotoIdentitySignature(photo));
    const l3 = photo.layer3;
    if (l3?.vlmAnalyzed && l3.detectedPlayers.some((p) => !isDirectVlmPlayerRead(p))) {
      const resetPlayers: DetectedJerseyPlayer[] = l3.detectedPlayers.map((p) =>
        isDirectVlmPlayerRead(p)
          ? { ...p }
          : {
              team: p.team,
              jerseyNumber: null,
              confidence: Math.min(p.confidence, 0.5),
              isPrimary: p.isPrimary,
              ...(p.jerseyColor !== undefined ? { jerseyColor: p.jerseyColor } : {}),
            },
      );
      photo.layer3 = {
        ...l3,
        detectedPlayers: resetPlayers,
        needsJerseyReview: computeNeedsJerseyReview(resetPlayers, true),
      };
      photo.matchedPlayers = matchPhotoPlayers(photo, roster, config.targetTeamName);
    }
  }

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
        const normNum =
          isDirectVlmPlayerRead(p) && p.jerseyNumber
            ? normalizeJerseyNumber(p.jerseyNumber)
            : "";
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
        photo.layer3 = {
          ...l3,
          detectedPlayers: corrected,
          needsJerseyReview: computeNeedsJerseyReview(corrected, false),
        };
        photo.matchedPlayers = matchPhotoPlayers(photo, roster, config.targetTeamName);
      }
    }
  }

  // Pass 1: Multi-player pan-compensated burst tracklets + cross-frame partial fusion + burst AllDifferent
  const trackletEvaluatedBurstPrimaryIds = new Set<string>();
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

      for (const tr of tracklets) {
        for (const pid of tr.primaryPhotoIds) {
          trackletEvaluatedBurstPrimaryIds.add(pid);
        }
      }

      const photoById = new Map(group.map((p) => [p.id, p]));
      const trackletSlots: PlayerAssignmentSlot[] = [];
      const trackletMeta: Array<{
        tracklet: (typeof tracklets)[number];
        hasDirectConfirmed: boolean;
        confirmedMaxConf: number;
      }> = [];
      const lockedTrackletNums = new Set<string>();

      // Pre-assign each partial observation with a bounding box to its single highest-IoU
      // tracklet detection on that photo (preventing cross-player cue bleed in crowded scrums).
      const bestDetForObs = new Map<string, string>();
      for (const p of group) {
        const obsList = p.layer3?.partialObservations ?? [];
        if (obsList.length === 0) continue;
        const frameDets: Array<{
          trackletId: string;
          isPrimary: boolean;
          box: NonNullable<PartialIdentityObservation["box"]>;
        }> = [];
        for (const tr of tracklets) {
          for (const d of tr.detections) {
            if (d.photoId === p.id) {
              frameDets.push({ trackletId: tr.trackletId, isPrimary: d.isPrimary, box: d.box });
            }
          }
        }
        for (let oi = 0; oi < obsList.length; oi += 1) {
          const obs = obsList[oi]!;
          if (!obs.box) continue;
          let bestTid: string | null = null;
          let bestScore = 0.5;
          for (const fd of frameDets) {
            if (obs.isPrimary !== undefined && obs.isPrimary !== fd.isPrimary) continue;
            const iou = boxIoU(obs.box, fd.box);
            if (iou >= bestScore) {
              bestScore = iou;
              bestTid = fd.trackletId;
            }
          }
          if (bestTid) {
            bestDetForObs.set(`${p.id}:${oi}`, bestTid);
          }
        }
      }

      for (const tracklet of tracklets) {
        const confirmedNums = new Set<string>();
        let confirmedMaxConf = 0;
        const partialEvidence: PartialIdentityObservation[] = [];

        for (const det of tracklet.detections) {
          const p = photoById.get(det.photoId);
          if (!p) continue;

          // Collect confirmed read on photos for this tracklet (primary or aligned secondary box)
          if (det.isPrimary) {
            const manual = p.manualJerseyNumber ? normalizeJerseyNumber(p.manualJerseyNumber) : "";
            if (manual && !targetGoalieNumbers.has(manual)) {
              confirmedNums.add(manual);
              confirmedMaxConf = Math.max(confirmedMaxConf, 1);
            } else if (p.layer3?.vlmAnalyzed && !isGoalieVisualCue(p.layer3)) {
              const primary = getPrimaryDetected(p, targetTeam);
              if (
                primary &&
                isDirectVlmPlayerRead(primary) &&
                primary.jerseyNumber &&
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
          } else if (p.layer3?.vlmAnalyzed && det.otherBoxIndex !== undefined) {
            const players = playersByJersey(p, targetTeam);
            const alignedIdx = 1 + det.otherBoxIndex;
            const sec = players[alignedIdx];
            if (
              sec &&
              !sec.isPrimary &&
              isDirectVlmPlayerRead(sec) &&
              sec.jerseyNumber &&
              sec.confidence >= 0.65 &&
              (!sec.team || !targetTeam || teamsFuzzyMatch(sec.team, targetTeam))
            ) {
              const normNum = normalizeJerseyNumber(sec.jerseyNumber);
              if (normNum && !targetGoalieNumbers.has(normNum)) {
                confirmedNums.add(normNum);
                confirmedMaxConf = Math.max(confirmedMaxConf, sec.confidence);
              }
            }
          }

          // Collect partial observations uniquely matched to this tracklet
          const obsList = p.layer3?.partialObservations ?? [];
          for (let oi = 0; oi < obsList.length; oi += 1) {
            const obs = obsList[oi]!;
            if (obs.team && targetTeam && !teamsFuzzyMatch(obs.team, targetTeam)) continue;
            const matchesBox = obs.box
              ? bestDetForObs.get(`${p.id}:${oi}`) === tracklet.trackletId
              : false;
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
          if (!targetPhoto) continue;
          // If Pass 0 already assigned a single-frame partial_deduction on this primary,
          // allow Pass 1's full-burst tracklet solution (e.g. confirmed read or burst-wide AllDifferent)
          // to refine or replace it cleanly.
          const currentPrimary = getPrimaryDetected(targetPhoto, targetTeam);
          if (currentPrimary && !isDirectVlmPlayerRead(currentPrimary) && targetPhoto.layer3) {
            const cleared = targetPhoto.layer3.detectedPlayers.map((p) =>
              p.isPrimary && !isDirectVlmPlayerRead(p)
                ? {
                    team: p.team,
                    jerseyNumber: null,
                    confidence: Math.min(p.confidence, 0.5),
                    isPrimary: p.isPrimary,
                    ...(p.jerseyColor !== undefined ? { jerseyColor: p.jerseyColor } : {}),
                  }
                : p,
            );
            targetPhoto.layer3 = { ...targetPhoto.layer3, detectedPlayers: cleared };
          }
          if (!isUnresolvedTargetSkater(targetPhoto, targetTeam)) continue;
          applyDeducedPrimaryToPhoto(
            targetPhoto,
            res.bestJerseyNumber,
            propConf,
            propSource,
            config,
            roster,
            targetRoster,
          );
        }

        // Also propagate resolved secondary tracklets back onto their aligned unresolved secondary slots
        for (const det of meta.tracklet.detections) {
          if (det.isPrimary || det.otherBoxIndex === undefined) continue;
          const targetPhoto = photoById.get(det.photoId);
          if (!targetPhoto?.layer3?.vlmAnalyzed) continue;
          const detected = playersByJersey(targetPhoto, config.targetTeamName).map((p) => ({
            ...p,
          }));
          const alignedIdx = 1 + det.otherBoxIndex;
          const slotPlayer = detected[alignedIdx];
          if (!slotPlayer || slotPlayer.isPrimary) continue;
          if (slotPlayer.jerseyNumber && isDirectVlmPlayerRead(slotPlayer)) continue;
          if (slotPlayer.team && targetTeam && !teamsFuzzyMatch(slotPlayer.team, targetTeam)) {
            continue;
          }
          const alreadyOnPhoto = detected.some(
            (p, idx) =>
              idx !== alignedIdx &&
              p.jerseyNumber &&
              normalizeJerseyNumber(p.jerseyNumber) === res.bestJerseyNumber &&
              (!p.team || !targetTeam || teamsFuzzyMatch(p.team, targetTeam)),
          );
          if (alreadyOnPhoto) continue;

          detected[alignedIdx] = {
            ...slotPlayer,
            team: slotPlayer.team ?? (targetTeam || null),
            jerseyNumber: res.bestJerseyNumber,
            confidence: Math.max(slotPlayer.confidence, propConf),
            source: propSource,
          };
          targetPhoto.layer3 = {
            ...targetPhoto.layer3,
            detectedPlayers: detected,
          };
          targetPhoto.matchedPlayers = matchPhotoPlayers(
            targetPhoto,
            roster,
            config.targetTeamName,
          );
        }
      }
    }
  }

  // Index primary skater reads by burst and chronologically for Pass 2 fallback lookup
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
    const reads = extractSkaterReadsFromPhoto(photo, targetTeam, targetGoalieNumbers, true);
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

  // Pass 2: Fallback propagate unanimous burst/temporal primary skater reads to forward-facing frames
  // (handles frames without layer2 boxes and cross-burst ±2.5s temporal siblings)
  for (const photo of photos) {
    if (!isUnresolvedTargetSkater(photo, targetTeam) || !photo.layer3) {
      continue;
    }
    const burstKey = photo.burstId || photo.id;
    const burstAlreadyTracked = trackletEvaluatedBurstPrimaryIds.has(photo.id);
    const sameBurstReads = burstAlreadyTracked
      ? []
      : (readsByBurst.get(burstKey) ?? [])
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
            !(burstAlreadyTracked && (entry.photo.burstId || entry.photo.id) === burstKey) &&
            Math.abs(entry.timestampMs - ts) <= TEMPORAL_SIBLING_WINDOW_MS &&
            poseConsistencyCompatible(entry.photo, photo),
        )
        .map((entry) => entry.read);
    }

    // AllDifferent + partial-cue contradiction guard: never assign a sibling number that already
    // belongs to a confirmed teammate in this frame or contradicts this primary's partial cues.
    const samePhotoExcluded = new Set<string>();
    for (const p of playersByJersey(photo, targetTeam)) {
      if (
        !p.isPrimary &&
        isDirectVlmPlayerRead(p) &&
        p.jerseyNumber &&
        p.confidence >= 0.65 &&
        (!p.team || !targetTeam || teamsFuzzyMatch(p.team, targetTeam))
      ) {
        const n = normalizeJerseyNumber(p.jerseyNumber);
        if (n) samePhotoExcluded.add(n);
      }
    }
    const primaryPartialObs = (photo.layer3.partialObservations ?? []).filter((o) => o.isPrimary);
    const primarySlot =
      primaryPartialObs.length > 0 && targetRoster.length > 0
        ? buildSlotFromObservations("pass2_primary", primaryPartialObs, targetRoster)
        : null;
    siblingReads = siblingReads.filter((r) => {
      if (samePhotoExcluded.has(r.jerseyNumber)) return false;
      if (primarySlot?.hardDomain && primarySlot.hardDomain.size > 0) {
        return primarySlot.hardDomain.has(r.jerseyNumber);
      }
      return true;
    });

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
    }
  }

  // Pass 3: Retroactive game-level goalie backfill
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
    }
  }

  return photos.filter(
    (photo) => computePhotoIdentitySignature(photo) !== beforeSignatures.get(photo.id),
  );
}
