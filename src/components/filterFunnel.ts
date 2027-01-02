import { hasPreview, isPhotoBlurry, measuredPlayerSharpness } from "../lib/photoAnalysis";
import { resolveCaptureTime } from "../lib/captureTime";
import type { PhotoRecord, PipelineProgress } from "../types";

export const FUNNEL_STEPS = [
  "captured",
  "pose",
  "player_sharp",
  "action",
  "distinct",
  "selected",
] as const;
export type FunnelStepId = (typeof FUNNEL_STEPS)[number];
export type DroppableStepId = Exclude<FunnelStepId, "captured">;

export const FUNNEL_LABELS: Record<FunnelStepId, string> = {
  captured: "Captured",
  pose: "Pose & Eyes",
  player_sharp: "Player Sharp",
  distinct: "Distinct",
  action: "Action",
  selected: "Best",
};

export const FUNNEL_EXPLANATIONS: Record<FunnelStepId, string> = {
  captured:
    "Scans the SD card or folder, pairs RAW+JPEG shots, reads EXIF capture times and oriented previews (≤768 px, using embedded previews for RAWs), computes file fingerprints, exposure, motion cues, and perceptual hashes, and splits sessions into games on 45+ min breaks.",
  pose:
    "Runs WebGPU pose detection (RTMO) and keypoint refinement (ViTPose) on every readable photo. Locates players, keypoints, face angle, and visible eyes; scores framing, stride/motion, group interactions, and off-balance poses; separates officials from skaters; and flags cut-off or occluded main subjects.",
  player_sharp:
    "Measures focus sharpness directly inside the detected player’s head, face, and jersey rather than the whole frame. Compares subject sharpness against the rink background to catch back-focused shots (sharp boards, soft player) and filters out frames below your Minimum player sharpness gate.",
  action:
    "Runs the WebGPU vision model (SigLIP) on the top-ranked sharp finalists from each scene (capped per run to keep processing fast). Scores hockey action intensity, portrait quality, framing appeal, peak moments (saves, shots, celebrations, net battles, scoreboards, slips/falls), group interactions, and panoramic action.",
  distinct:
    "Groups rapid-fire camera bursts using capture timestamps and perceptual hashes, splits sub-bursts when the scene changes, and keeps the strongest frame(s) from each moment by sharpness, eyes, framing, and action. Favorites are always protected from duplicate removal.",
  selected:
    "Ranks all surviving photos using your weighted Scoring controls (face & eyes, player sharpness, motion, framing, semantic quality), prioritizes your team’s jersey color, applies scoreboard-backtracked event bonuses, and fills each game’s portfolio up to Photos per game while respecting Maximum per burst.",
};

export const DROPPED_EXPLANATIONS: Record<DroppableStepId, string> = {
  pose: "Skipped before pose analysis because the file had no readable preview, couldn’t be decoded, or was excluded before running.",
  player_sharp:
    "Dropped because the player’s head and jersey fell below the Minimum player sharpness gate, or the camera back-focused on the boards or glass behind them.",
  action:
    "Skipped by the Action model’s finalist cap to keep WebGPU runs fast. Only the highest-scoring sharp photos from each scene advance to SigLIP action scoring. Click to browse them — any photo you Favorite is still included.",
  distinct:
    "Near-duplicate frames shot in the same rapid-fire burst where a sharper, better-framed, or higher-action frame from that moment was kept instead.",
  selected:
    "Finalists that finished outside your Photos per game target or exceeded your Maximum per burst quota. Adjust Scoring controls or Favorite any photo to include it.",
};

export const HOCKEY_DETECT_EXPLANATION =
  "Optional Hockey-Vision detectors run on the GPU one at a time after Player Sharp, once Pose has been unloaded. They find the puck, goalies and referees. A puck near the main player adds up to 3 points, a goalie in the frame adds 2, and a frame whose main subject is a referee with no players is treated like a photo with no player. This step never removes photos.";

export interface FunnelStep {
  id: FunnelStepId;
  /** Photos still in the running after this step. Null until the step has a result. */
  kept: number | null;
  dropped: number | null;
  /** Photos processed so far, for steps that report progress. */
  done: number | null;
  total: number | null;
  status: "done" | "current" | "upcoming";
}

/**
 * The last step a photo survived, as an index into `FUNNEL_STEPS`. A selected photo
 * survived all of them, even if it was too low in the queue for a later model to check.
 */
export function funnelDepth(photo: PhotoRecord): number {
  if (photo.selectedForGame) return 5;
  if (!hasPreview(photo) || !photo.layer2) return 0;
  if (isPhotoBlurry(photo)) return 1;
  const actionChecked =
    photo.layer3?.siglipActionScore != null || Boolean(photo.layer3?.burstActionScreened);
  if (photo.stageStatus === "burst_duplicate") return actionChecked ? 3 : 2;
  if (!actionChecked) return 2;
  return 4;
}

/** Includes photos that continued on to later steps. */
export function keptAt(photo: PhotoRecord, step: FunnelStepId): boolean {
  return step === "captured" ||
    (photo.stageStatus !== "discovered" && funnelDepth(photo) >= FUNNEL_STEPS.indexOf(step));
}

/** True when the photo left the funnel at `step`. */
export function droppedAt(photo: PhotoRecord, step: DroppableStepId): boolean {
  if (photo.stageStatus === "discovered") return false;
  return funnelDepth(photo) === FUNNEL_STEPS.indexOf(step) - 1;
}

/** Index of the step in progress. Works while paused, when the phase is not reported. */
export function currentStepIndex(p: PipelineProgress): number {
  switch (p.phase) {
    case "complete":
      return FUNNEL_STEPS.length;
    case "layer4_ranking":
      return 5;
    case "scanning":
      return 0;
    case "layer2_pose":
      return 1;
    case "layer2_player_sharp":
      return 2;
    case "hockey_detect":
    case "burst_identity":
      return 3;
    case "layer3_siglip":
      return p.semanticPass === "panoramic_verify" ? 4 : 3;
    case "grouping_bursts":
      return 4;
    default: {
      if (!p.capturePaused && p.layer1Completed < p.totalDiscovered) return 0;
      if (p.layer2Completed < p.layer2Total) return 1;
      if (p.playerSharpTotal > 0 && p.playerSharpCompleted < p.playerSharpTotal) return 2;
      if (p.semanticPass === "panoramic_verify") return 4;
      const distinctTotal = p.distinctTotal ?? p.playerSharpSurvivors;
      if (
        p.distinctCompleted > 0 &&
        distinctTotal > 0 &&
        p.distinctCompleted < distinctTotal
      ) {
        return 4;
      }
      if (p.distinctCompleted > 0) return 4;
      if (p.layer3Total > 0) return 3;
      if (p.playerSharpTotal > 0) return 2;
      return p.layer2Total > 0 ? 1 : 0;
    }
  }
}

const reachedCountsCache = new WeakMap<readonly PhotoRecord[], readonly number[]>();

function getReachedCounts(photos: readonly PhotoRecord[]): number[] {
  const cached = reachedCountsCache.get(photos);
  if (cached) return [...cached];
  const reached = new Array<number>(FUNNEL_STEPS.length).fill(0);
  for (const photo of photos) {
    if (photo.stageStatus === "discovered") continue;
    const depth = funnelDepth(photo);
    for (let i = 0; i <= depth; i += 1) reached[i]! += 1;
  }
  reachedCountsCache.set(photos, reached);
  return [...reached];
}

export function summarizeFunnel(
  photos: readonly PhotoRecord[],
  p: PipelineProgress,
): FunnelStep[] {
  const reached = getReachedCounts(photos);
  const current = currentStepIndex(p);
  const captured = p.capturePaused ? p.layer1Completed : Math.max(p.totalDiscovered, photos.length);

  const poseLiveKept = p.poseSurvivors ?? (p.playerSharpTotal > 0 ? p.playerSharpTotal : p.layer2Completed);
  const distinctTotal =
    p.distinctTotal ??
    (p.playerSharpSurvivors > 0
      ? p.playerSharpSurvivors
      : Math.max(p.distinctCompleted, p.distinctSurvivors + p.distinctDuplicates));

  // Keep completed upstream steps monotonic while batched gallery snapshots catch up to live progress.
  if (photos.length === 0 || p.phase !== "complete") {
    reached[0] = Math.max(reached[0]!, p.layer1Completed);
    reached[1] = Math.max(reached[1]!, poseLiveKept);
    reached[2] = Math.max(reached[2]!, p.playerSharpSurvivors);
    reached[3] = Math.max(reached[3]!, p.layer3Survivors ?? 0);
    reached[4] = Math.max(reached[4]!, p.distinctSurvivors);
    reached[5] = Math.max(reached[5]!, p.selectedCount);
    for (let i = FUNNEL_STEPS.length - 2; i >= 0; i -= 1) {
      reached[i] = Math.max(reached[i]!, reached[i + 1]!);
    }
  }

  return FUNNEL_STEPS.map((id, i) => {
    let status: "done" | "current" | "upcoming" =
      i < current ? "done" : i === current ? "current" : "upcoming";
    // Downstream stages can be active while earlier stages still have work.
    if (status === "upcoming") {
      if (id === "pose" && p.layer2Total > 0 && p.layer2Completed > 0) {
        status = "current";
      } else if (id === "player_sharp" && p.playerSharpTotal > 0 && p.playerSharpCompleted > 0) {
        status = "current";
      } else if (id === "distinct" && (p.distinctCompleted > 0 || (distinctTotal > 0 && p.distinctSurvivors + p.distinctDuplicates > 0))) {
        status = "current";
      } else if (
        id === "action" &&
        p.layer3Total > 0 &&
        (p.layer3Completed > 0 || (p.phase !== "idle" && p.phase !== "error"))
      ) {
        status = "current";
      }
    }
    if (id === "action" && (p.phase === "burst_identity" || (p.phase === "paused" && p.jerseyReader?.status === "running"))) {
      status = "upcoming";
    }
    // Upstream stages with pending queued work must stay "current" rather than "done"
    // while the pipeline is still draining separate phase queues.
    if (
      status === "done" &&
      p.phase !== "complete" &&
      p.phase !== "idle" &&
      p.phase !== "error"
    ) {
      if (
        id === "captured" &&
        !p.capturePaused &&
        p.totalDiscovered > 0 &&
        p.layer1Completed < p.totalDiscovered
      ) {
        status = "current";
      } else if (id === "pose" && p.layer2Total > 0 && p.layer2Completed < p.layer2Total) {
        status = "current";
      } else if (
        id === "player_sharp" &&
        p.playerSharpTotal > 0 &&
        p.playerSharpCompleted < p.playerSharpTotal
      ) {
        status = "current";
      } else if (id === "distinct" && distinctTotal > 0 && p.distinctCompleted < distinctTotal) {
        status = "current";
      }
    }
    // Action models load only after the optional hockey detectors release the GPU.
    if (id === "action" && status === "current" && p.phase === "hockey_detect") status = "upcoming";
    const base = { id, status, done: null, total: null } as const;
    if (id === "captured") {
      const reading =
        !p.capturePaused &&
        status !== "done" &&
        (p.phase === "scanning" || p.phase === "paused");
      return {
        ...base,
        kept: captured,
        dropped: null,
        done: reading ? p.layer1Completed : null,
        total: captured,
      };
    }
    if (id === "pose") {
      const plannedTotal = Math.max(p.layer2Total, p.layer2PlannedTotal ?? 0);
      const progress =
        p.layer2Total > 0
          ? { done: p.layer2Completed, total: status === "current" ? plannedTotal : p.layer2Total }
          : null;
      if (status === "current" && progress) {
        const hasPoseResult =
          (p.poseSurvivors ?? 0) > 0 || p.layer2Completed > 0;
        return {
          ...base,
          ...progress,
          kept: hasPoseResult ? (p.poseSurvivors ?? p.layer2Completed) : null,
          dropped: p.poseSkipped ?? null,
        };
      }
      return status === "done"
        ? { ...base, ...progress, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
        : { ...base, ...progress, kept: null, dropped: null };
    }
    if (id === "player_sharp") {
      const plannedTotal = Math.max(p.playerSharpTotal, p.playerSharpPlannedTotal ?? 0);
      const progress =
        p.playerSharpTotal > 0
          ? {
              done: p.playerSharpCompleted,
              total: status === "current" ? plannedTotal : p.playerSharpTotal,
            }
          : null;
      if (status === "current" && progress) {
        return {
          ...base,
          ...progress,
          kept: p.playerSharpSurvivors,
          dropped: Math.max(0, p.playerSharpCompleted - p.playerSharpSurvivors),
        };
      }
      return status === "done"
        ? { ...base, ...progress, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
        : { ...base, ...progress, kept: null, dropped: null };
    }
    if (id === "distinct") {
      const progress =
        distinctTotal > 0
          ? { done: Math.min(p.distinctCompleted, distinctTotal), total: distinctTotal }
          : null;
      if (status === "current" && progress && p.distinctCompleted > 0) {
        return {
          ...base,
          ...progress,
          kept: p.distinctSurvivors,
          dropped: p.distinctDuplicates,
        };
      }
      return status === "done"
        ? { ...base, ...progress, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
        : { ...base, ...progress, kept: null, dropped: null };
    }
    if (id === "action") {
      const plannedTotal = Math.max(p.layer3Total, p.layer3PlannedTotal ?? 0);
      const progress =
        p.layer3Total > 0 && status !== "done"
          ? { done: p.layer3Completed, total: status === "current" ? plannedTotal : p.layer3Total }
          : null;
      if (status === "current" && progress) {
        const hasLayer3Result =
          (p.layer3Survivors ?? 0) > 0 || p.layer3Completed > 0;
        return {
          ...base,
          ...progress,
          kept: hasLayer3Result ? (p.layer3Survivors ?? p.layer3Completed) : null,
          dropped: p.layer3Dropped ?? null,
        };
      }
      return status === "done"
        ? { ...base, ...progress, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
        : { ...base, ...progress, kept: null, dropped: null };
    }
    return status === "done"
      ? { ...base, kept: reached[i]!, dropped: reached[i - 1]! - reached[i]! }
      : { ...base, kept: null, dropped: null };
  });
}

/** Includes `startMs` and excludes `endMs`. */
export interface TimeRange {
  startMs: number;
  endMs: number;
}

export const captureTime = (photo: PhotoRecord): number =>
  resolveCaptureTime(photo).timestampMs ?? 0;

export interface TimelineBucket extends TimeRange {
  captured: number;
  sharp: number;
  selected: number;
  /** Distinct multi-frame bursts with at least one photo in this slot. */
  bursts: number;
  /** Index of the game this slot belongs to. Breaks between games are left out of the timeline. */
  game: number;
}

/** Same break as game detection: a longer pause in shooting starts another game. */
const GAME_GAP_MS = 45 * 60 * 1000;

/** Splits `count` slots between the games by their length, at least one slot each. */
function slotsPerGame(spans: readonly number[], count: number): number[] {
  const total = spans.reduce((sum, span) => sum + span, 0);
  const free = Math.max(0, count - spans.length);
  const shares = spans.map((span) => (total > 0 ? (span * free) / total : free / spans.length));
  const slots = shares.map((share) => 1 + Math.floor(share));
  const order = shares
    .map((share, i) => [share - Math.floor(share), i] as const)
    .sort((a, b) => b[0] - a[0]);
  let left = Math.max(count, spans.length) - slots.reduce((sum, n) => sum + n, 0);
  for (const [, i] of order) {
    if (left-- <= 0) break;
    slots[i]! += 1;
  }
  return slots;
}

/** Null when the photos have no usable time range. */
export function bucketByCaptureTime(
  photos: readonly PhotoRecord[],
  count: number,
): TimelineBucket[] | null {
  const times = photos.map(captureTime).sort((a, b) => a - b);
  if (!(times.length > 1 && times[times.length - 1]! > times[0]!)) return null;
  const games: { start: number; end: number }[] = [];
  for (const time of times) {
    const last = games[games.length - 1];
    if (last && time - last.end < GAME_GAP_MS) last.end = time;
    else games.push({ start: time, end: time });
  }
  const slots = slotsPerGame(games.map((g) => g.end - g.start), count);
  const buckets: TimelineBucket[] = [];
  const firstSlot: number[] = [];
  games.forEach(({ start, end }, game) => {
    const n = slots[game]!;
    const span = end - start;
    firstSlot.push(buckets.length);
    // Times are whole milliseconds, so rounding up keeps each photo in the slot that counts it.
    const edge = (i: number) => start + Math.ceil((span * i) / n);
    for (let i = 0; i < n; i++) {
      buckets.push({
        startMs: edge(i),
        endMs: i === n - 1 ? end + 1 : edge(i + 1),
        captured: 0,
        sharp: 0,
        selected: 0,
        bursts: 0,
        game,
      });
    }
  });
  const slotOf = (time: number) => {
    let game = games.length - 1;
    while (game > 0 && time < games[game]!.start) game -= 1;
    const { start, end } = games[game]!;
    const n = slots[game]!;
    const span = end - start;
    return firstSlot[game]! + (span > 0 ? Math.min(n - 1, Math.floor(((time - start) * n) / span)) : 0);
  };
  const burstsBySlot = new Map<number, Set<string>>();
  for (const photo of photos) {
    const slot = slotOf(captureTime(photo));
    const bucket = buckets[slot]!;
    bucket.captured += 1;
    if (measuredPlayerSharpness(photo) !== null && !isPhotoBlurry(photo)) bucket.sharp += 1;
    if (photo.selectedForGame) bucket.selected += 1;
    if (photo.burstSize > 1 && photo.burstId) {
      let ids = burstsBySlot.get(slot);
      if (!ids) burstsBySlot.set(slot, (ids = new Set()));
      ids.add(photo.burstId);
      bucket.bursts = ids.size;
    }
  }
  return buckets;
}
