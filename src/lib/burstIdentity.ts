import type {
  BoundingBoxNormalized,
  BurstIdentityObservation,
  BurstIdentityRead,
  BurstIdentityShadow,
  BurstIdentityState,
  BurstIdentitySummary,
  JerseyColor,
  JerseyReadTarget,
  JerseyReadTargetResult,
  JerseyReaderFailure,
  Keypoint2D,
  PhotoRecord,
} from "../types";
import { parseOcrJerseyDigits } from "./jerseyOcr";
import { JerseyReaderUnavailableError } from "./jerseyReaderError";
import { buildBurstTracklets, type BurstTracklet, type TrackletFrameDetection } from "./partialIdentity";
import { normalizeJerseyNumber } from "./roster";

/**
 * Burst Player Identification.
 *
 * Learns a game-local, team-scoped list of observed jersey numbers from a few
 * confident local reads on legible pose-guided crops, then proposes shadow
 * suggestions for whole burst tracklets. It never writes `matchedPlayers`,
 * ranking inputs or export metadata, and abstains on conflict or weak evidence.
 */

export const BURST_IDENTITY_VERSION = 1;
export const DEFAULT_BURST_IDENTITY_MODEL_ID = "Xenova/trocr-small-printed";

export interface BurstIdentityLimits {
  /** Most legible observations read per tracklet. */
  readsPerTracklet: number;
  /** Rectified crops read per observation (back number first, then sleeves). */
  cropsPerObservation: number;
  /** Photos whose pixels may be decoded and read in one run; cached reads are free. */
  maxPhotosPerRun: number;
  /** Observations below this legibility are never read. */
  minLegibility: number;
  /** Minimum greedy per-token probability for a read to count as confident. */
  confidentRead: number;
  /** Minimum ROI geometry confidence for a confident read. */
  minRoiConfidence: number;
}

export const DEFAULT_BURST_IDENTITY_LIMITS: BurstIdentityLimits = {
  readsPerTracklet: 2,
  cropsPerObservation: 2,
  maxPhotosPerRun: 240,
  minLegibility: 0.3,
  confidentRead: 0.85,
  minRoiConfidence: 0.5,
};

const MAX_CONSECUTIVE_FAILURES = 3;
const STOPPED_MESSAGES: Record<JerseyReaderFailure, string> = {
  model_load_failed: "The WebGPU jersey model could not load.",
  timed_out: "The jersey reader timed out.",
  worker_failed: "The jersey reader became unavailable.",
};

const KP = {
  nose: 0,
  leftEye: 1,
  rightEye: 2,
  leftShoulder: 5,
  rightShoulder: 6,
  leftElbow: 7,
  rightElbow: 8,
  leftHip: 11,
  rightHip: 12,
} as const;

const VISIBLE = 0.3;

function score(keypoints: readonly Keypoint2D[] | null | undefined, index: number): number {
  return keypoints?.[index]?.score ?? 0;
}

function round3(value: number): number {
  return Math.round(value * 1000);
}

export function observationKey(photoId: string, box: BoundingBoxNormalized): string {
  return `${photoId}@${[box.x1, box.y1, box.x2, box.y2].map(round3).join(",")}`;
}

function poseSignature(keypoints: readonly Keypoint2D[]): string {
  const parts: string[] = [];
  for (const index of [KP.leftShoulder, KP.rightShoulder, KP.leftElbow, KP.rightElbow, KP.leftHip, KP.rightHip]) {
    const kp = keypoints[index];
    parts.push(kp ? `${Math.round(kp.x * 200)}:${Math.round(kp.y * 200)}:${Math.round(kp.score * 10)}` : "-");
  }
  return parts.join(";");
}

export function readCacheKey(modelId: string, obsKey: string, keypoints: readonly Keypoint2D[]): string {
  return `v${BURST_IDENTITY_VERSION}|${modelId}|${obsKey}|${poseSignature(keypoints)}`;
}

/**
 * 0..1 chance that a detection shows a readable number: a visible torso of useful
 * size, facing away (back numbers), on a sharp player. Detections without a pose
 * cannot be rectified and score 0.
 */
export function jerseyLegibility(det: TrackletFrameDetection, photo: PhotoRecord): number {
  const kps = det.keypoints;
  if (!kps || kps.length < 13) return 0;
  const ls = score(kps, KP.leftShoulder);
  const rs = score(kps, KP.rightShoulder);
  const lh = score(kps, KP.leftHip);
  const rh = score(kps, KP.rightHip);
  if (ls < VISIBLE || rs < VISIBLE || Math.max(lh, rh) < VISIBLE) return 0;

  const shoulderY = (kps[KP.leftShoulder]!.y + kps[KP.rightShoulder]!.y) / 2;
  const hipY = lh >= rh ? kps[KP.leftHip]!.y : kps[KP.rightHip]!.y;
  const torso = Math.max(0, hipY - shoulderY);
  const size = Math.min(1, torso / 0.12);

  const face = Math.max(score(kps, KP.nose), score(kps, KP.leftEye), score(kps, KP.rightEye));
  const away = face < 0.35 ? 1 : 0.55;

  const sharpness = det.isPrimary
    ? (photo.layer2?.playerSharpnessScore ?? photo.layer2?.torsoSharpnessScore ?? 60) / 100
    : 0.6;
  const poseConfidence = Math.min(1, (ls + rs) / 2 + 0.2);

  return Math.max(0, Math.min(1, size * away * (0.4 + 0.6 * Math.max(0, Math.min(1, sharpness))) * poseConfidence));
}

/** Confident full number, weak/partial digits, or nothing usable. */
export type ReadEvidence =
  | { kind: "number"; jerseyNumber: string }
  | { kind: "partial"; pattern: string }
  | null;

export function classifyRead(
  read: Pick<BurstIdentityRead, "text" | "confidence" | "roiConfidence">,
  limits: BurstIdentityLimits = DEFAULT_BURST_IDENTITY_LIMITS,
): ReadEvidence {
  const parsed = parseOcrJerseyDigits(read.text);
  if (
    parsed &&
    parsed.cleanStandalone &&
    read.confidence >= limits.confidentRead &&
    read.roiConfidence >= limits.minRoiConfidence
  ) {
    return { kind: "number", jerseyNumber: parsed.jerseyNumber };
  }
  const digits = read.text.replace(/\D/g, "");
  if (digits.length === 0) return null;
  return { kind: "partial", pattern: parsed ? `${parsed.jerseyNumber}?` : digits.slice(0, 3) };
}

export interface BurstObservationInput {
  key: string;
  photo: PhotoRecord;
  det: TrackletFrameDetection;
  legibility: number;
  cacheKey: string | null;
}

export interface BurstTrackletInput {
  key: string;
  team: JerseyColor | null;
  firstMs: number;
  observations: BurstObservationInput[];
}

function captureMs(photo: PhotoRecord): number {
  return photo.exif?.captureTimeMs ?? photo.lastModified;
}

/** One jersey group when at least two thirds of the colored detections agree. */
function trackletTeam(dets: readonly TrackletFrameDetection[]): JerseyColor | null {
  let white = 0;
  let color = 0;
  for (const det of dets) {
    if (det.jerseyColor === "white") white += 1;
    else if (det.jerseyColor === "color") color += 1;
  }
  const total = white + color;
  if (total === 0) return null;
  if (white / total >= 2 / 3) return "white";
  if (color / total >= 2 / 3) return "color";
  return null;
}

/** Posed frames only: fallback pose estimates never create observations. */
export function isPosedForIdentity(photo: PhotoRecord): boolean {
  return Boolean(photo.layer2 && !photo.layer2.fallbackReason);
}

/**
 * Builds tracklet-scoped observations for one chronological burst. Rejected and
 * out-of-focus frames stay in: rejecting a photo does not reject its evidence.
 */
export function collectBurstTracklets(
  burst: readonly PhotoRecord[],
  modelId: string,
): BurstTrackletInput[] {
  const posed = burst.filter(isPosedForIdentity);
  if (posed.length === 0) return [];
  const byId = new Map(posed.map((photo) => [photo.id, photo]));
  const tracklets: BurstTracklet[] = buildBurstTracklets(posed, null);
  const out: BurstTrackletInput[] = [];
  for (const tracklet of tracklets) {
    const observations: BurstObservationInput[] = [];
    for (const det of tracklet.detections) {
      const photo = byId.get(det.photoId);
      if (!photo) continue;
      const key = observationKey(photo.id, det.box);
      const legibility = jerseyLegibility(det, photo);
      observations.push({
        key,
        photo,
        det,
        legibility,
        cacheKey: det.keypoints && legibility > 0 ? readCacheKey(modelId, key, det.keypoints) : null,
      });
    }
    if (observations.length === 0) continue;
    out.push({
      key: observations[0]!.key,
      team: trackletTeam(tracklet.detections),
      firstMs: Math.min(...observations.map((o) => captureMs(o.photo))),
      observations,
    });
  }
  return out;
}

/** The few most legible observations of a tracklet with a known jersey group. */
export function selectReadCandidates(
  tracklet: BurstTrackletInput,
  limits: BurstIdentityLimits = DEFAULT_BURST_IDENTITY_LIMITS,
): BurstObservationInput[] {
  if (!tracklet.team) return [];
  return tracklet.observations
    .filter((o) => o.cacheKey && o.legibility >= limits.minLegibility)
    .sort((a, b) => b.legibility - a.legibility || a.key.localeCompare(b.key))
    .slice(0, limits.readsPerTracklet);
}

interface ResolvedTracklet {
  input: BurstTrackletInput;
  state: BurstIdentityState;
  number: string | null;
  /** Confident reads of `number`, from distinct photos. */
  support: number;
  manual: boolean;
  directKeys: Set<string>;
  manualKeys: Set<string>;
  detail?: string;
}

function manualAnchor(o: BurstObservationInput): string | null {
  if (!o.det.isPrimary || !o.photo.manualJerseyNumber) return null;
  return normalizeJerseyNumber(o.photo.manualJerseyNumber) || null;
}

export function resolveTracklet(
  tracklet: BurstTrackletInput,
  readsByObservation: ReadonlyMap<string, readonly BurstIdentityRead[]>,
  limits: BurstIdentityLimits = DEFAULT_BURST_IDENTITY_LIMITS,
): ResolvedTracklet {
  const numberPhotos = new Map<string, Set<string>>();
  const directKeys = new Map<string, Set<string>>();
  const manualKeys = new Set<string>();
  const manualNumbers = new Set<string>();
  const partials = new Set<string>();

  const sleeveNumbers: Array<{ jerseyNumber: string; photoId: string; key: string }> = [];

  for (const o of tracklet.observations) {
    const anchor = manualAnchor(o);
    if (anchor) {
      manualNumbers.add(anchor);
      manualKeys.add(o.key);
    }
    for (const read of readsByObservation.get(o.key) ?? []) {
      const evidence = classifyRead(read, limits);
      if (evidence?.kind === "number" && read.kind !== "back_number") {
        // Small sleeve crops only support a back-number read; alone they are not enough.
        sleeveNumbers.push({ jerseyNumber: evidence.jerseyNumber, photoId: o.photo.id, key: o.key });
      } else if (evidence?.kind === "number") {
        const photos = numberPhotos.get(evidence.jerseyNumber) ?? new Set<string>();
        photos.add(o.photo.id);
        numberPhotos.set(evidence.jerseyNumber, photos);
        const keys = directKeys.get(evidence.jerseyNumber) ?? new Set<string>();
        keys.add(o.key);
        directKeys.set(evidence.jerseyNumber, keys);
      } else if (evidence?.kind === "partial") {
        partials.add(evidence.pattern);
      }
    }
  }

  const candidates = new Set<string>([...manualNumbers, ...numberPhotos.keys()]);
  const single = candidates.size === 1 ? [...candidates][0]! : null;
  for (const sleeve of sleeveNumbers) {
    if (sleeve.jerseyNumber === single && numberPhotos.has(single)) {
      numberPhotos.get(single)!.add(sleeve.photoId);
      directKeys.get(single)!.add(sleeve.key);
    } else {
      partials.add(`${sleeve.jerseyNumber}?`);
    }
  }
  const base = { input: tracklet, manualKeys, support: 0, manual: false };
  if (candidates.size > 1) {
    return {
      ...base,
      state: "conflict",
      number: null,
      directKeys: new Set(),
      detail: [...candidates].sort((a, b) => Number(a) - Number(b)).join("/"),
    };
  }
  if (candidates.size === 1) {
    const number = [...candidates][0]!;
    return {
      ...base,
      state: "read",
      number,
      support: numberPhotos.get(number)?.size ?? 0,
      manual: manualNumbers.has(number),
      directKeys: directKeys.get(number) ?? new Set(),
    };
  }
  if (partials.size > 0) {
    return { ...base, state: "partial", number: null, directKeys: new Set(), detail: [...partials].sort().join(",") };
  }
  return { ...base, state: "unknown", number: null, directKeys: new Set() };
}

export interface LearnedRosterEntry {
  team: JerseyColor;
  jerseyNumber: string;
  tracklets: number;
  reads: number;
  manual: boolean;
}

/** Separate tracklets that must read a number when no tracklet read it twice. */
const MIN_CORROBORATING_TRACKLETS = 3;

/**
 * Learns the observed numbers of one game incrementally, in capture order. A number
 * joins a team's list once an operator labelled it, one tracklet read it confidently
 * on two different photos, or three different tracklets read it. Single, partial and
 * conflicting reads never join.
 */
export function learnGameRoster(resolved: readonly ResolvedTracklet[]): LearnedRosterEntry[] {
  const entries = new Map<string, LearnedRosterEntry & { admitted: boolean }>();
  const ordered = [...resolved].sort((a, b) => a.input.firstMs - b.input.firstMs || a.input.key.localeCompare(b.input.key));
  for (const tracklet of ordered) {
    if (tracklet.state !== "read" || !tracklet.number || !tracklet.input.team) continue;
    const id = `${tracklet.input.team}#${tracklet.number}`;
    const entry = entries.get(id) ?? {
      team: tracklet.input.team,
      jerseyNumber: tracklet.number,
      tracklets: 0,
      reads: 0,
      manual: false,
      admitted: false,
    };
    entry.tracklets += 1;
    entry.reads += tracklet.support;
    entry.manual ||= tracklet.manual;
    entry.admitted ||= tracklet.manual || tracklet.support >= 2 || entry.tracklets >= MIN_CORROBORATING_TRACKLETS;
    entries.set(id, entry);
  }
  return [...entries.values()]
    .filter((entry) => entry.admitted)
    .map(({ admitted: _admitted, ...entry }) => entry)
    .sort((a, b) => a.team.localeCompare(b.team) || Number(a.jerseyNumber) - Number(b.jerseyNumber));
}

/**
 * Promotes tracklets whose number is on the learned list, then abstains when two
 * same-group players visible in one frame would receive the same number.
 */
export function finalizeTracklets(
  resolved: ResolvedTracklet[],
  roster: readonly LearnedRosterEntry[],
): void {
  const learned = new Set(roster.map((entry) => `${entry.team}#${entry.jerseyNumber}`));
  for (const tracklet of resolved) {
    if (tracklet.state === "read" && tracklet.input.team && learned.has(`${tracklet.input.team}#${tracklet.number}`)) {
      tracklet.state = "confirmed";
    }
  }

  const claims = new Map<string, ResolvedTracklet[]>();
  for (const tracklet of resolved) {
    if (tracklet.state !== "confirmed") continue;
    for (const o of tracklet.input.observations) {
      const id = `${o.photo.id}|${tracklet.input.team}#${tracklet.number}`;
      const list = claims.get(id) ?? [];
      if (!list.includes(tracklet)) list.push(tracklet);
      claims.set(id, list);
    }
  }
  for (const list of claims.values()) {
    if (list.length < 2) continue;
    for (const tracklet of list) {
      tracklet.detail = `same-frame #${tracklet.number}`;
      tracklet.state = "conflict";
    }
  }
  for (const tracklet of resolved) {
    if (tracklet.state === "conflict") tracklet.number = null;
  }
}

function toObservations(tracklet: ResolvedTracklet): Array<[string, BurstIdentityObservation]> {
  const confirmed = tracklet.state === "confirmed" ? tracklet.number : null;
  return tracklet.input.observations.map((o) => [
    o.photo.id,
    {
      key: o.key,
      box: o.det.box,
      isPrimary: o.det.isPrimary,
      team: tracklet.input.team,
      trackletKey: tracklet.input.key,
      state: tracklet.state,
      suggestedNumber: confirmed,
      provenance: confirmed
        ? tracklet.manualKeys.has(o.key) ? "manual" : tracklet.directKeys.has(o.key) ? "direct" : "inferred"
        : null,
      ...(tracklet.detail ? { detail: tracklet.detail } : {}),
    },
  ]);
}

export type BurstIdentityRecognizer = (
  photo: PhotoRecord,
  targets: JerseyReadTarget[],
  signal: AbortSignal,
) => Promise<JerseyReadTargetResult[]>;

export interface RunBurstIdentityParams {
  /** Chronological bursts, already reconstructed on the whole game. */
  bursts: readonly (readonly PhotoRecord[])[];
  /** Game of each photo; the learned list never crosses games. */
  gameKeyOf: (photo: PhotoRecord) => string;
  modelId: string;
  recognize: BurstIdentityRecognizer;
  signal: AbortSignal;
  limits?: Partial<BurstIdentityLimits>;
  onProgress?: (done: number, total: number) => void;
  now?: () => number;
}

export interface BurstIdentityRunResult {
  shadows: Map<string, BurstIdentityShadow>;
  summary: BurstIdentitySummary;
  roster: Map<string, LearnedRosterEntry[]>;
}

function throwIfAborted(signal: AbortSignal): void {
  if (signal.aborted) throw new DOMException("Burst identification cancelled", "AbortError");
}

/**
 * Runs Burst Player Identification over intact bursts: bounded reads on the most
 * legible crops (reusing cached reads), tracklet resolution, incremental game roster
 * learning and shadow records keyed by observation.
 */
export async function runBurstIdentity(params: RunBurstIdentityParams): Promise<BurstIdentityRunResult> {
  const limits = { ...DEFAULT_BURST_IDENTITY_LIMITS, ...params.limits };
  const now = params.now ?? (() => Date.now());
  const started = now();
  const { modelId, signal } = params;

  const tracklets: Array<{ game: string; input: BurstTrackletInput }> = [];
  for (const burst of params.bursts) {
    if (burst.length === 0) continue;
    const game = params.gameKeyOf(burst[0]!);
    for (const input of collectBurstTracklets(burst, modelId)) tracklets.push({ game, input });
  }

  const readsByObservation = new Map<string, BurstIdentityRead[]>();
  const pending = new Map<string, { photo: PhotoRecord; targets: JerseyReadTarget[]; priority: number }>();
  const cachedPhotoIds = new Set<string>();

  for (const { input } of tracklets) {
    for (const o of selectReadCandidates(input, limits)) {
      const cacheKey = o.cacheKey!;
      const shadow = o.photo.burstIdentity;
      if (shadow?.version === BURST_IDENTITY_VERSION && shadow.modelId === modelId) {
        const hits = shadow.reads.filter((read) => read.cacheKey === cacheKey);
        if (hits.length > 0) {
          readsByObservation.set(o.key, hits);
          cachedPhotoIds.add(o.photo.id);
          continue;
        }
      }
      const entry = pending.get(o.photo.id) ?? { photo: o.photo, targets: [], priority: 0 };
      entry.targets.push({
        observationKey: o.key,
        cacheKey,
        box: o.det.box,
        keypoints: o.det.keypoints!,
        maxCrops: limits.cropsPerObservation,
      });
      entry.priority = Math.max(entry.priority, o.legibility);
      pending.set(o.photo.id, entry);
    }
  }
  const cachedPhotos = cachedPhotoIds.size;

  const queue = [...pending.values()]
    .sort((a, b) => b.priority - a.priority || a.photo.id.localeCompare(b.photo.id))
    .slice(0, Math.max(0, limits.maxPhotosPerRun));
  const attempted = new Map<string, Set<string>>();
  let photosRead = 0;
  let cropsRead = 0;
  let failedPhotos = 0;
  let consecutiveFailures = 0;
  let stoppedReason: string | undefined;
  params.onProgress?.(0, queue.length);
  for (const [index, job] of queue.entries()) {
    throwIfAborted(signal);
    try {
      const results = await params.recognize(job.photo, job.targets, signal);
      photosRead += 1;
      const keys = attempted.get(job.photo.id) ?? new Set<string>();
      for (const target of job.targets) keys.add(target.cacheKey);
      attempted.set(job.photo.id, keys);
      for (const result of results) {
        const reads = result.reads.filter((read) =>
          job.targets.some((t) => t.observationKey === result.observationKey && t.cacheKey === read.cacheKey));
        cropsRead += reads.length;
        readsByObservation.set(result.observationKey, reads);
      }
      consecutiveFailures = 0;
    } catch (err) {
      if (signal.aborted || (err instanceof DOMException && err.name === "AbortError")) throw err;
      failedPhotos += 1;
      consecutiveFailures += 1;
      console.warn("[hockey-pic] Jersey read failed", err);
      if (err instanceof JerseyReaderUnavailableError) stoppedReason = STOPPED_MESSAGES[err.kind];
      else if (consecutiveFailures >= MAX_CONSECUTIVE_FAILURES) stoppedReason = "Several photos could not be read.";
    }
    params.onProgress?.(index + 1, queue.length);
    if (stoppedReason) break;
  }
  throwIfAborted(signal);

  const resolvedByGame = new Map<string, ResolvedTracklet[]>();
  for (const { game, input } of tracklets) {
    const list = resolvedByGame.get(game) ?? [];
    list.push(resolveTracklet(input, readsByObservation, limits));
    resolvedByGame.set(game, list);
  }

  const roster = new Map<string, LearnedRosterEntry[]>();
  const shadows = new Map<string, BurstIdentityShadow>();
  let suggested = 0;
  let conflicts = 0;
  for (const [game, resolved] of resolvedByGame) {
    const learned = learnGameRoster(resolved);
    roster.set(game, learned);
    finalizeTracklets(resolved, learned);
    for (const tracklet of resolved) {
      if (tracklet.state === "confirmed") suggested += 1;
      if (tracklet.state === "conflict") conflicts += 1;
      for (const [photoId, observation] of toObservations(tracklet)) {
        const shadow = shadows.get(photoId) ?? { version: BURST_IDENTITY_VERSION, modelId, observations: [], reads: [] };
        shadow.observations.push(observation);
        shadows.set(photoId, shadow);
      }
    }
  }

  for (const { input } of tracklets) {
    for (const o of input.observations) {
      const shadow = shadows.get(o.photo.id);
      if (!shadow) continue;
      const reads = readsByObservation.get(o.key);
      if (reads) {
        for (const read of reads) if (!shadow.reads.includes(read)) shadow.reads.push(read);
      }
      const tried = attempted.get(o.photo.id);
      if (tried && o.cacheKey && tried.has(o.cacheKey) && !(reads?.length)) {
        // Remember an empty read so a cached rerun does not decode this crop again.
        shadow.reads.push({ cacheKey: o.cacheKey, kind: "back_number", text: "", confidence: 0, roiConfidence: 0 });
      }
    }
  }

  const rosterSummary = new Map<JerseyColor, Set<string>>();
  for (const entries of roster.values()) {
    for (const entry of entries) {
      const set = rosterSummary.get(entry.team) ?? new Set<string>();
      set.add(entry.jerseyNumber);
      rosterSummary.set(entry.team, set);
    }
  }

  return {
    shadows,
    roster,
    summary: {
      roster: [...rosterSummary.entries()]
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([team, numbers]) => ({ team, jerseyNumbers: [...numbers].sort((a, b) => Number(a) - Number(b)) })),
      tracklets: tracklets.length,
      suggested,
      conflicts,
      photosRead,
      cachedPhotos,
      cropsRead,
      failedPhotos,
      elapsedMs: Math.max(0, now() - started),
      ...(stoppedReason ? { stoppedReason } : {}),
    },
  };
}

/** Short, user-facing description of a run's result. */
export function describeBurstIdentity(summary: BurstIdentitySummary): string {
  const numbers = summary.roster.reduce((n, group) => n + group.jerseyNumbers.length, 0);
  if (summary.tracklets === 0) return "No posed players to read in bursts.";
  const learned = numbers === 0
    ? "No jersey numbers confirmed yet"
    : `Learned ${numbers} jersey ${numbers === 1 ? "number" : "numbers"}`;
  return `${learned}; suggested numbers for ${summary.suggested} of ${summary.tracklets} tracked players.`;
}
