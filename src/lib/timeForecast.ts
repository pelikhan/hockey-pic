import type { CompletionEstimate, PhotoRecord, PipelineConfig, PipelineProgress } from "../types";

/** The parts of a run that take noticeable time, in order. */
export type TimedStage = "previews" | "pose" | "playerSharp" | "action";
/** Measured photos per second. */
export type StageSpeeds = Partial<Record<TimedStage, number>>;

/** Used until a stage has run once in this browser. Measured on an M5 MacBook Pro. */
const TYPICAL_SPEEDS: Record<TimedStage, number> = {
  previews: 8.5,
  pose: 14,
  playerSharp: 35,
  action: 4,
};

const STAGE_OF_PHASE: Partial<Record<PipelineProgress["phase"], TimedStage>> = {
  scanning: "previews",
  layer2_pose: "pose",
  layer2_player_sharp: "playerSharp",
  layer3_siglip: "action",
};

export const timedStageOf = (phase: PipelineProgress["phase"]): TimedStage | null =>
  STAGE_OF_PHASE[phase] ?? null;

export interface TimeForecast {
  totalSeconds: number;
  /** Remaining compute seconds for each stage's own work. */
  seconds: Record<TimedStage, number>;
  /** Wall-clock seconds until each stage finishes, including upstream queued work. */
  stageLeftSeconds: Record<TimedStage, number>;
  /** True while a remaining stage has never been timed in this browser. */
  isRough: boolean;
}

interface PhotoStageCounts {
  measured: number;
  poseCandidates: number;
  posed: number;
  playerSharpChecked: number;
  scored: number;
}

const photoStageCountsCache = new WeakMap<readonly PhotoRecord[], PhotoStageCounts>();

function getPhotoStageCounts(photos: readonly PhotoRecord[]): PhotoStageCounts {
  const cached = photoStageCountsCache.get(photos);
  if (cached) return cached;
  let measured = 0;
  let poseCandidates = 0;
  let posed = 0;
  let playerSharpChecked = 0;
  let scored = 0;
  for (const photo of photos) {
    if (photo.layer1) measured += 1;
    if (photo.operatorDecision !== "reject" || photo.layer2) poseCandidates += 1;
    if (photo.layer2) posed += 1;
    if (photo.layer2?.playerSharpnessChecked) playerSharpChecked += 1;
    if (photo.layer3 && photo.layer3.siglipActionScore !== null) scored += 1;
  }
  const counts: PhotoStageCounts = {
    measured,
    poseCandidates,
    posed,
    playerSharpChecked,
    scored,
  };
  photoStageCountsCache.set(photos, counts);
  return counts;
}

/**
 * Forecasts the rest of the run. Photo counts of stages that have not started are
 * upper limits, so the forecast tends to shrink rather than grow.
 */
export function forecastRun({
  progress: p,
  activePhase,
  photos,
  config,
  speeds,
}: {
  progress: PipelineProgress;
  /** The phase in progress. While paused, the phase that was interrupted. */
  activePhase: PipelineProgress["phase"];
  photos: readonly PhotoRecord[];
  config: PipelineConfig;
  speeds: StageSpeeds;
}): TimeForecast | null {
  const order: PipelineProgress["phase"][] = [
    "scanning",
    "layer2_pose",
    "layer2_player_sharp",
    "layer3_siglip",
    "grouping_bursts",
    "layer4_ranking",
  ];
  const isBeforeRun = activePhase === "idle";
  const at = isBeforeRun ? 0
    : activePhase === "layer3_siglip" && p.semanticPass === "panoramic_verify"
      ? order.indexOf("grouping_bursts")
      : activePhase === "burst_identity" || activePhase === "hockey_detect"
        ? order.indexOf("layer2_player_sharp")
        : order.indexOf(activePhase);
  if (at < 0 || photos.length === 0) return null;

  const { measured, poseCandidates, posed, playerSharpChecked, scored } =
    getPhotoStageCounts(photos);
  const rawPoseTotal = p.layer2PlannedTotal ?? p.layer2Total;
  const poseTotal =
    at > 1 || (!isBeforeRun && rawPoseTotal > 0)
      ? rawPoseTotal
      : poseCandidates;
  const rawPlayerSharpTotal = p.playerSharpPlannedTotal ?? p.playerSharpTotal;
  const playerSharpTotal =
    at > 2 || (!isBeforeRun && rawPlayerSharpTotal > 0) ? rawPlayerSharpTotal : poseTotal;
  const actionLimit = Math.min(playerSharpTotal, config.maxActionCandidates);

  const left = (stage: number, total: number, done: number, alreadyDone: number) =>
    at > stage ? 0 : Math.max(0, total - (at === stage && !isBeforeRun ? done : alreadyDone));
  const poseDone = !isBeforeRun && at <= 1 ? Math.max(posed, p.layer2Completed) : posed;
  const focusDone =
    !isBeforeRun && at <= 2 ? Math.max(playerSharpChecked, p.playerSharpCompleted) : playerSharpChecked;
  const actionDone = !isBeforeRun && at <= 3 ? Math.max(scored, p.layer3Completed) : scored;
  const rawActionTotal = p.layer3PlannedTotal ?? p.layer3Total;
  const actionTotal =
    at === 3 ? p.layer3Total : !isBeforeRun && rawActionTotal > 0 ? rawActionTotal : actionLimit;
  const work: Record<TimedStage, number> = {
    previews: left(0, photos.length, p.layer1Completed, measured),
    pose: left(1, poseTotal, p.layer2Completed, poseDone),
    playerSharp: left(2, playerSharpTotal, p.playerSharpCompleted, focusDone),
    action: left(3, actionTotal, p.layer3Completed, actionDone),
  };

  const seconds = {} as Record<TimedStage, number>;
  let isRough = false;
  for (const stage of Object.keys(work) as TimedStage[]) {
    seconds[stage] = work[stage] / (speeds[stage] ?? TYPICAL_SPEEDS[stage]);
    if (work[stage] > 0 && speeds[stage] === undefined) isRough = true;
  }
  // Capture, Pose, and Player Sharp run concurrently via chunks before the Distinct barrier;
  // only the slowest of those stages adds to the total before Action.
  const beforeActionSeconds = Math.max(seconds.previews, seconds.pose, seconds.playerSharp);
  const totalSeconds = beforeActionSeconds + seconds.action;
  const stageLeftSeconds: Record<TimedStage, number> = {
    previews: seconds.previews,
    pose: Math.max(seconds.previews, seconds.pose),
    playerSharp: beforeActionSeconds,
    action: seconds.action > 0 ? totalSeconds : 0,
  };
  return { totalSeconds, seconds, stageLeftSeconds, isRough };
}

/** Reads speeds saved by an earlier run and drops anything that is not a usable number. */
export function parseStageSpeeds(raw: unknown): StageSpeeds {
  if (!raw) return {};
  try {
    const data = (typeof raw === "string" ? JSON.parse(raw) : raw) as Record<string, unknown> | null;
    const speeds: StageSpeeds = {};
    for (const stage of Object.keys(TYPICAL_SPEEDS) as TimedStage[]) {
      const value = data?.[stage];
      if (typeof value === "number" && Number.isFinite(value) && value > 0) speeds[stage] = value;
    }
    return speeds;
  } catch {
    return {};
  }
}

/**
 * Speed over the last minute. The first sample is only a starting point, so loading a
 * model does not count as work. Call `reset` after a pause.
 */
export class SpeedMeter {
  private samples: Array<{ at: number; done: number }> = [];

  constructor(private readonly windowMs = 60_000) {}

  reset(): void {
    this.samples = [];
  }

  add(done: number, at = Date.now()): number | undefined {
    this.samples.push({ at, done });
    // Always keep two older samples, because a slow model can take over a minute per photo.
    while (this.samples.length > 3 && at - this.samples[0]!.at > this.windowMs) {
      this.samples.shift();
    }
    const first = this.samples[0]!;
    const elapsed = at - first.at;
    return elapsed > 0 && done > first.done ? ((done - first.done) * 1000) / elapsed : undefined;
  }
}

export function forecastCompletion(
  { completed, total }: { completed: number; total: number },
  photosPerSecond: number | undefined,
  now = Date.now(),
): CompletionEstimate | undefined {
  if (!photosPerSecond || completed >= total) return undefined;
  const secondsLeft = Math.ceil((total - completed) / photosPerSecond);
  return { secondsLeft, finishAtMs: now + secondsLeft * 1000 };
}

export function formatClock(ms: number, showSeconds = false): string {
  return new Date(ms).toLocaleTimeString("en-US", {
    hour: "numeric", minute: "2-digit", second: showSeconds ? "2-digit" : undefined,
  });
}

export function formatForecast(seconds: number): string {
  if (seconds < 60) return "under 1 min";
  const exact = Math.round(seconds / 60);
  const minutes = exact >= 60 ? Math.round(exact / 5) * 5 : exact;
  if (minutes < 60) return `${minutes} min`;
  const rest = minutes % 60;
  return `${Math.floor(minutes / 60)} h${rest ? ` ${rest} min` : ""}`;
}

export function describeCompletionEstimate(estimate?: CompletionEstimate): string {
  if (!estimate) return "Estimating finish time...";
  const { secondsLeft, finishAtMs } = estimate;
  const short = secondsLeft < 60;
  const duration = short ? `${secondsLeft} sec` : formatForecast(secondsLeft);
  return `About ${duration} left · Finish around ${formatClock(finishAtMs, short)}`;
}
