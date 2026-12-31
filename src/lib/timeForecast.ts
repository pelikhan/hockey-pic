import { isPhotoBlurry } from "./photoAnalysis";
import type { PhotoRecord, PipelineConfig, PipelineProgress, PortfolioConfig } from "../types";

/** The parts of a run that take noticeable time, in order. */
export type TimedStage = "sharpness" | "pose" | "playerSharp" | "action" | "jersey";
/** Measured photos per second. */
export type StageSpeeds = Partial<Record<TimedStage, number>>;

export const MAX_RECOVERY_PHOTOS = 60;

/** Used until a stage has run once in this browser. Measured on an M5 MacBook Pro. */
const TYPICAL_SPEEDS: Record<TimedStage, number> = {
  sharpness: 8.5,
  pose: 14,
  playerSharp: 35,
  action: 4,
  jersey: 0.25,
};

export const layer2Limit = (total: number, config: PipelineConfig, portfolio: PortfolioConfig) =>
  Math.min(total, Math.max(config.maxVlmCandidates * 3, portfolio.targetCount * 6));

const STAGE_OF_PHASE: Partial<Record<PipelineProgress["phase"], TimedStage>> = {
  layer1_metrics: "sharpness",
  layer2_pose: "pose",
  layer2_player_sharp: "playerSharp",
  layer3_siglip: "action",
  layer3_vlm: "jersey",
};

export const timedStageOf = (phase: PipelineProgress["phase"]): TimedStage | null =>
  STAGE_OF_PHASE[phase] ?? null;

export interface TimeForecast {
  totalSeconds: number;
  seconds: Record<TimedStage, number>;
  /** True while a remaining stage has never been timed in this browser. */
  isRough: boolean;
}

/**
 * Forecasts the rest of the run. Photo counts of stages that have not started are
 * upper limits, so the forecast tends to shrink rather than grow.
 */
export function forecastRun({
  progress: p,
  activePhase,
  photos,
  rosterSize,
  config,
  portfolio,
  speeds,
}: {
  progress: PipelineProgress;
  /** The phase in progress. While paused, the phase that was interrupted. */
  activePhase: PipelineProgress["phase"];
  photos: readonly PhotoRecord[];
  rosterSize: number;
  config: PipelineConfig;
  portfolio: PortfolioConfig;
  speeds: StageSpeeds;
}): TimeForecast | null {
  const order: PipelineProgress["phase"][] = [
    "layer1_metrics",
    "layer2_pose",
    "layer2_player_sharp",
    "layer3_siglip",
    "layer3_vlm",
    "roster_recovery",
    "layer4_ranking",
  ];
  const isBeforeRun = activePhase === "idle";
  const at = isBeforeRun ? 0 : order.indexOf(activePhase);
  if (at < 0 || photos.length === 0) return null;

  let measured = 0;
  let sharp = 0;
  let posed = 0;
  let playerSharpChecked = 0;
  let scored = 0;
  let read = 0;
  for (const photo of photos) {
    if (photo.layer1) measured += 1;
    if (photo.layer1 && !isPhotoBlurry(photo)) sharp += 1;
    if (photo.layer2) posed += 1;
    if (photo.layer2?.playerSharpnessChecked) playerSharpChecked += 1;
    if (photo.layer3 && photo.layer3.siglipActionScore !== null) scored += 1;
    if (photo.layer3?.vlmAnalyzed) read += 1;
  }
  const checked = isBeforeRun ? measured : p.layer1Completed;
  const survivors = isBeforeRun ? sharp : p.layer1Survivors;
  const sharpShare = checked > 0 ? survivors / checked : 1;

  const poseTotal =
    at > 1 || (at === 1 && p.layer2Total > 0)
      ? p.layer2Total
      : Math.min(layer2Limit(photos.length, config, portfolio), Math.ceil(photos.length * sharpShare));
  const playerSharpTotal =
    at > 2 || (at >= 1 && p.playerSharpTotal > 0) ? p.playerSharpTotal : poseTotal;
  const finalists =
    at >= 3 && p.layer3Total > 0
      ? p.layer3Total
      : Math.min(playerSharpTotal, config.maxVlmCandidates);
  const recovery =
    config.enableRosterRecoveryPass && rosterSize > 0
      ? Math.min(MAX_RECOVERY_PHOTOS, Math.max(0, photos.length * sharpShare - finalists))
      : 0;

  const left = (stage: number, total: number, done: number, alreadyDone: number) =>
    at > stage ? 0 : Math.max(0, total - (at === stage && !isBeforeRun ? done : alreadyDone));
  const work: Record<TimedStage, number> = {
    sharpness: left(0, photos.length, p.layer1Completed, measured),
    pose: left(1, poseTotal, p.layer2Completed, posed),
    playerSharp: left(
      2, playerSharpTotal, p.playerSharpCompleted, at === 1 ? p.playerSharpCompleted : playerSharpChecked,
    ),
    action: left(3, finalists, p.layer3Completed, scored),
    jersey: left(4, finalists, p.layer3Completed, read),
  };
  if (at < 5) {
    work.action += recovery;
    work.jersey += recovery;
  } else if (at === 5) {
    work.action += p.recoveryActionLeft ?? recovery;
    work.jersey += p.recoveryJerseyLeft ?? recovery;
  }

  const seconds = {} as Record<TimedStage, number>;
  let totalSeconds = 0;
  let isRough = false;
  for (const stage of Object.keys(work) as TimedStage[]) {
    seconds[stage] = work[stage] / (speeds[stage] ?? TYPICAL_SPEEDS[stage]);
    totalSeconds += seconds[stage];
    if (work[stage] > 0 && speeds[stage] === undefined) isRough = true;
  }
  // Pose and focus run together; only the slower stage adds to the total.
  totalSeconds -= Math.min(seconds.pose, seconds.playerSharp);
  return { totalSeconds, seconds, isRough };
}

/** Reads speeds saved by an earlier run and drops anything that is not a usable number. */
export function parseStageSpeeds(raw: string | null): StageSpeeds {
  if (!raw) return {};
  try {
    const data = JSON.parse(raw) as Record<string, unknown> | null;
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

export function formatForecast(seconds: number): string {
  if (seconds < 60) return "under 1 min";
  const exact = Math.round(seconds / 60);
  const minutes = exact >= 60 ? Math.round(exact / 5) * 5 : exact;
  if (minutes < 60) return `${minutes} min`;
  const rest = minutes % 60;
  return `${Math.floor(minutes / 60)} h${rest ? ` ${rest} min` : ""}`;
}
