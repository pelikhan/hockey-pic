import { useEffect, useId, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent, type ReactNode } from "react";
import {
  ChevronDown,
  ChevronUp,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  LoaderCircle,
  PauseCircle,
} from "lucide-react";
import type { BurstIdentitySummary, PhotoRecord, PipelineProgress } from "../types";
import type { PlatformGateReport } from "../lib/platformGate";
import {
  bucketByCaptureTime,
  DROPPED_EXPLANATIONS,
  FUNNEL_EXPLANATIONS,
  FUNNEL_LABELS,
  HOCKEY_DETECT_EXPLANATION,
  summarizeFunnel,
  type DroppableStepId,
  type FunnelStep,
  type FunnelStepId,
  type TimeRange,
} from "./filterFunnel";
import { PhotoImage } from "./PhotoImage";
import { Tooltip } from "./Tooltip";
import { ReportIssue } from "./ReportIssue";
import { isPhotoBlurry } from "../lib/photoAnalysis";
import { evaluateHockeyVisionEvidence } from "../lib/hockeyVisionScoring";
import { formatClock, formatForecast, type TimeForecast } from "../lib/timeForecast";
import {
  formatPlayer,
  formatTimeRange,
  FRAMING_LABELS,
  formatPlayerFocus,
  resolvePhotoPlayer,
  type GalleryFilter,
  type LoadPhotoImage,
} from "./photoPresentation";

export interface FunnelTelemetryProps {
  progress: PipelineProgress;
  platformReport: PlatformGateReport | null;
  actions?: ReactNode;
  onPauseCapture: () => void;
  onResumeCapture: () => void;
  captureResumeQueued: boolean;
  captureResumeBlocked: string | null;
  /** Total target across the games in scope. */
  targetCount: number;
  /** Games ranked separately, each with its own portfolio. */
  gameCount?: number;
  /** Measured rate of the current layer. */
  photosPerSecond?: number | null;
  /** Time that the rest of the run needs. */
  forecast: TimeForecast | null;
  photos: readonly PhotoRecord[];
  /** Latest analyzed photos, newest first. */
  recentPhotos: readonly PhotoRecord[];
  loadImage: LoadPhotoImage;
  /** Opens one of the latest results. The list holds the photos that were on screen. */
  onOpenRecent: (photoId: string, shown: readonly PhotoRecord[]) => void;
  filter: GalleryFilter;
  onFilterChange: (filter: GalleryFilter) => void;
  /** The time range that the gallery shows, or null for the whole game. */
  timeRange: TimeRange | null;
  onTimeRangeChange: (range: TimeRange | null) => void;
}

const PHASE_LABELS: Record<PipelineProgress["phase"], string> = {
  idle: "Ready",
  scanning: "Reading the card",
  layer2_pose: "Finding poses and eyes",
  layer2_player_sharp: "Checking player sharpness",
  hockey_detect: "Running hockey detectors",
  burst_identity: "Reading jerseys in bursts",
  grouping_bursts: "Grouping bursts",
  layer3_siglip: "Scoring action",
  layer4_ranking: "Ranking",
  complete: "Complete",
  paused: "Paused",
  error: "Stopped with an error",
};

const DROPPED_TEXT: Record<DroppableStepId, string> = {
  pose: "not analyzed",
  player_sharp: "player blurry",
  distinct: "burst repeats",
  action: "not finalists",
  selected: "not chosen",
};

const BUCKETS = 60;

const JERSEY_GROUP_LABELS = { white: "white jerseys", color: "colored jerseys" } as const;

function formatBurstIdentity(summary: BurstIdentitySummary): string {
  if (summary.stoppedReason && summary.photosRead === 0 && summary.cachedPhotos === 0 && summary.suggested === 0) {
    return `Jersey reading skipped: ${summary.stoppedReason} Ranking is unaffected.`;
  }
  const groups = summary.roster
    .filter((group) => group.jerseyNumbers.length > 0)
    .map((group) => `${group.jerseyNumbers.map((n) => `#${n}`).join(", ")} on ${JERSEY_GROUP_LABELS[group.team]}`);
  const learned = groups.length > 0 ? `learned ${groups.join("; ")}` : "no numbers confirmed yet";
  const incomplete = summary.stoppedReason ? ` Reading stopped early: ${summary.stoppedReason}`
    : summary.failedPhotos > 0
      ? ` ${fmt(summary.failedPhotos)} ${summary.failedPhotos === 1 ? "photo" : "photos"} could not be read.`
      : "";
  return `Jersey reads (not used for ranking): ${learned}. ` +
    `Suggested for ${fmt(summary.suggested)} of ${fmt(summary.tracklets)} tracked players.${incomplete}`;
}

const fmt = (n: number) => n.toLocaleString("en-US");

function formatElapsed(ms: number): string {
  const total = Math.floor(ms / 1000);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

const formatFinish = (secondsLeft: number) => formatClock(Date.now() + secondsLeft * 1000);

function stepSeconds(step: FunnelStep, forecast: TimeForecast | null): number {
  if (!forecast) return 0;
  const { previews, pose, playerSharp, action } = step.status === "current"
    ? forecast.stageLeftSeconds
    : forecast.seconds;
  return step.id === "captured"
    ? previews
    : step.id === "pose"
      ? pose
      : step.id === "player_sharp"
        ? playerSharp
        : step.id === "action"
          ? action
          : 0;
}

function failedStep(progress: PipelineProgress): FunnelStepId | "jersey_reader" | null {
  if (progress.phase !== "error") return null;
  switch (progress.failedPhase) {
    case "scanning": return "captured";
    case "layer2_pose": return "pose";
    case "layer2_player_sharp": return "player_sharp";
    case "burst_identity": return "jersey_reader";
    case "layer3_siglip": return progress.semanticPass === "panoramic_verify" ? "distinct" : "action";
    case "grouping_bursts": return "distinct";
    case "layer4_ranking": return "selected";
    default: return null;
  }
}

function PhaseFailure({ progress, platformReport, stage }: {
  progress: PipelineProgress;
  platformReport: PlatformGateReport | null;
  stage: FunnelStepId | "jersey_reader";
}) {
  return (
    <div className="funnel__failure">
      <ReportIssue report={platformReport} phase={progress.phase} modelFailures={progress.modelFailures}
        modelLoads={progress.modelLoads} jerseyReader={progress.jerseyReader} burstIdentity={progress.burstIdentity}
        failedPhase={progress.failedPhase} errorDetail={progress.errorDetail} diagnosticStage={stage}
        label="View error details" className="text-button" />
    </div>
  );
}

export function FunnelTelemetry({
  progress: p,
  platformReport,
  actions,
  onPauseCapture,
  onResumeCapture,
  captureResumeQueued,
  captureResumeBlocked,
  targetCount,
  gameCount = 1,
  photosPerSecond,
  forecast,
  photos,
  recentPhotos,
  loadImage,
  onOpenRecent,
  filter,
  onFilterChange,
  timeRange,
  onTimeRangeChange,
}: FunnelTelemetryProps) {
  const id = useId();
  const isPaused = p.phase === "paused";
  const isRunning = !isPaused && !["idle", "complete", "error"].includes(p.phase);
  const steps = useMemo(() => summarizeFunnel(photos, p), [photos, p]);
  const failed = failedStep(p);
  const canPauseCapture = p.phase === "scanning" && !p.capturePaused &&
    p.layer1Completed > 0 && p.layer1Completed < p.totalDiscovered;
  const remaining = p.capturePaused ? p.totalDiscovered - p.layer1Completed : 0;
  const captureAction = remaining > 0 ? (
    <button
      type="button"
      className="text-button"
      disabled={captureResumeQueued || !!captureResumeBlocked}
      title={captureResumeBlocked ?? (isRunning || isPaused
        ? "Read the remaining photos after the current analysis finishes."
        : "Read the remaining photos and reuse saved results.")}
      onClick={onResumeCapture}
    >
      {captureResumeQueued ? "Capture resume queued" : "Resume capture"}
    </button>
  ) : canPauseCapture ? <PauseCaptureButton onPause={onPauseCapture} /> : null;

  // Keep the setup controls visible before photo details are available.
  const [choice, setChoice] = useState<boolean | null>(null);
  const hasDetails = recentPhotos.length > 0 || photos.some((photo) => photo.layer1);
  const expanded = choice ?? (!hasDetails || isRunning || isPaused || p.phase === "error" || p.jerseyReader?.status === "failed");
  const detailsLabel = expanded ? "Hide details" : "Show details";
  const detailsRef = useRef<HTMLDivElement>(null);
  const [retainDetails, setRetainDetails] = useState(expanded);
  if (expanded && !retainDetails) setRetainDetails(true);

  // Keep the exit content painted until CSS finishes, then release photo previews.
  useEffect(() => {
    if (expanded) return;
    let active = true;
    const animations = detailsRef.current?.getAnimations() ?? [];
    void Promise.allSettled(animations.map((animation) => animation.finished)).then(() => {
      if (active) setRetainDetails(false);
    });
    return () => { active = false; };
  }, [expanded]);

  return (
    <section className="funnel" aria-labelledby="funnel-heading">
      <div className="funnel__summary">
        <h2 id="funnel-heading" className="sr-only">
          Filtering progress
        </h2>
        <p className={`funnel__phase ${p.phase === "error" ? "text-fail" : ""}`}>
          {PHASE_LABELS[p.phase]}
        </p>
        <p className="muted funnel__message">
          {p.phase === "error" && p.errorDetail ? p.errorDetail : p.message}
        </p>
        {actions}
        {(p.startedAtMs !== null || forecast) && (
          <dl className="funnel__stats num">
            {forecast && (
              <div className="funnel__forecast">
                <dt>{isRunning ? "Time left" : isPaused ? "Left after you resume" : "Run time"}</dt>
                <dd>
                  {forecast.totalSeconds < 60 ? "" : "about "}
                  {formatForecast(forecast.totalSeconds)}
                  {isRunning && `, done at ${formatFinish(forecast.totalSeconds)}`}
                </dd>
              </div>
            )}
            {p.startedAtMs !== null && (
              <div>
                <dt>Elapsed</dt>
                <dd>{formatElapsed(p.elapsedMs)}</dd>
              </div>
            )}
            {isRunning && photosPerSecond ? (
              <div>
                <dt>Speed</dt>
                <dd>
                  {photosPerSecond >= 1 ? (
                    <>
                      {photosPerSecond.toFixed(1)}{" "}
                      <abbr title="photos per second">photos/s</abbr>
                    </>
                  ) : (
                    <>
                      {(photosPerSecond * 60).toFixed(1)}{" "}
                      <abbr title="photos per minute">photos/min</abbr>
                    </>
                  )}
                </dd>
              </div>
            ) : null}
          </dl>
        )}
        {p.hockeyDetectError && (
          <p className="muted funnel__hint" data-testid="hockey-detect-error">{p.hockeyDetectError}</p>
        )}
        {(p.burstIdentityError || p.burstIdentity || p.jerseyReader?.status === "failed") && (
          <p className="muted funnel__hint" data-testid="burst-identity-summary">
            {p.burstIdentityError ?? (p.burstIdentity ? formatBurstIdentity(p.burstIdentity) : "Jersey reading could not finish. Ranking is unaffected.")}
          </p>
        )}
        {forecast?.isRough && (
          <p className="muted funnel__hint">
            First estimate. It improves as each step runs. Model downloads are extra.
          </p>
        )}
        {(hasDetails || choice !== null) && (
          <button
            type="button"
            className="icon-button"
            aria-label={detailsLabel}
            title={detailsLabel}
            aria-expanded={expanded}
            aria-controls={`${id}-stages ${id}-details`}
            onClick={() => setChoice(!expanded)}
          >
            {expanded ? <ChevronUp size={16} aria-hidden="true" /> : <ChevronDown size={16} aria-hidden="true" />}
          </button>
        )}
      </div>

      <ol id={`${id}-stages`} className="funnel__stages" role="list" hidden={!expanded} inert={!expanded}>
        {steps.flatMap((step) => [
          <Step
            key={step.id}
            step={step}
            secondsLeft={stepSeconds(step, forecast)}
            captured={steps[0]!.kept ?? 0}
            targetCount={targetCount}
            gameCount={gameCount}
            isRunning={isRunning}
            isPaused={isPaused}
            isError={p.phase === "error" && !failed}
            failure={failed === step.id ? <PhaseFailure progress={p} platformReport={platformReport} stage={step.id} /> : null}
            filter={filter}
            onFilterChange={onFilterChange}
            remaining={step.id === "captured" ? remaining : 0}
            captureAction={step.id === "captured" ? captureAction : null}
          />,
          ...(step.id === "player_sharp" && p.hockeyDetect ? [
            <HockeyDetectStage
              key="hockey_detect"
              progress={p}
              photos={photos}
              isRunning={isRunning}
              isPaused={isPaused}
            />,
          ] : []),
          ...(step.id === "player_sharp" ? [<JerseyReaderStep key="jersey-reader" progress={p} platformReport={platformReport} failed={failed === "jersey_reader"} />] : []),
        ])}
      </ol>

      {p.modelDownloadPercent !== null && (p.modelDownloads?.length ? (
        <div className="funnel__downloads" aria-label="Model downloads">
          {p.modelDownloads.map((download) => {
            const label = `${download.modelId}: ${download.file}`;
            const percent = download.percent === null ? null : Math.max(0, Math.min(100, Math.round(download.percent)));
            return (
              <div className="funnel__model" key={JSON.stringify([download.modelId, download.file])}>
                <span className="funnel__model-file" title={label}>{label}</span>
                <div
                  className="bar"
                  role="progressbar"
                  aria-label={label}
                  aria-valuemin={0}
                  aria-valuemax={100}
                  {...(percent === null ? {} : { "aria-valuenow": percent, "aria-valuetext": `${percent}%` })}
                >
                  {percent !== null && <span style={{ inlineSize: `${percent}%` }} />}
                </div>
                <span className="num" aria-hidden="true">{percent === null ? "Starting" : `${percent}%`}</span>
              </div>
            );
          })}
        </div>
      ) : (
        <div className="funnel__model">
          <span id="funnel-model">{p.activeModelLabel ?? "Loading the WebGPU model"}</span>
          <div
            className="bar"
            role="progressbar"
            aria-labelledby="funnel-model"
            aria-valuemin={0}
            aria-valuemax={100}
            aria-valuenow={Math.round(p.modelDownloadPercent)}
            aria-valuetext={`${Math.round(p.modelDownloadPercent)}%`}
          >
            <span style={{ inlineSize: `${Math.min(100, p.modelDownloadPercent)}%` }} />
          </div>
          <span className="num" aria-hidden="true">
            {Math.round(p.modelDownloadPercent)}%
          </span>
        </div>
      ))}

      <div ref={detailsRef} id={`${id}-details`} className="funnel__details" hidden={!expanded} inert={!expanded}>
        {hasDetails && retainDetails && (
          <>
            {recentPhotos.length > 0 && (
              <RecentPhotos
                photos={recentPhotos}
                isRunning={isRunning}
                loadImage={loadImage}
                onOpen={onOpenRecent}
              />
            )}
            <Timeline photos={photos} range={timeRange} onRangeChange={onTimeRangeChange} />
          </>
        )}
      </div>
    </section>
  );
}

function JerseyReaderStep({ progress, platformReport, failed: phaseFailed }: {
  progress: PipelineProgress;
  platformReport: PlatformGateReport | null;
  failed: boolean;
}) {
  const reader = progress.jerseyReader;
  const running = reader?.status === "running" && progress.phase !== "idle";
  const paused = running && progress.phase === "paused";
  const failed = reader?.status === "failed" || phaseFailed;
  const done = reader?.status === "complete";
  const skipped = reader?.status === "skipped";
  const [Icon, label] = failed ? [CircleAlert, "Stopped early"]
    : paused ? [PauseCircle, "Paused"]
      : running ? [LoaderCircle, "In progress"]
        : done ? [CircleCheck, "Done"]
          : skipped ? [CircleDashed, "Skipped"]
            : [CircleDashed, "Waiting"];
  const hasProgress = reader?.total != null && reader.total > 0;
  const percent = hasProgress ? Math.min(100, Math.round(reader.done / reader.total! * 100)) : 0;

  return (
    <li className="funnel__stage" data-state={failed ? "failed" : done ? "done" : running ? "current" : "upcoming"}
      aria-current={running && !failed ? "step" : undefined}>
      <Tooltip id="funnel-jersey-reader-tip" text="Reads jersey numbers in bursts for player suggestions. This does not filter photos or affect ranking." wide className="funnel__kept-tip">
        {(tipId) => (
          <span className="funnel__label" id="funnel-jersey-reader" tabIndex={0} aria-describedby={tipId}>
            <Icon size={14} className={Icon === LoaderCircle ? "spin" : ""} />
            <span className="sr-only">{label}: </span>Jersey reader
          </span>
        )}
      </Tooltip>
      <span className="funnel__note num">
        {hasProgress ? `${fmt(reader.done)} of ${fmt(reader.total!)} photos checked` : label}
        {failed && hasProgress ? " · Stopped early" : ""}
      </span>
      {failed && <PhaseFailure progress={progress} platformReport={platformReport} stage="jersey_reader" />}
      {(running || hasProgress) && (
        <div className="funnel__work" role="progressbar" aria-labelledby="funnel-jersey-reader"
          aria-valuemin={0} aria-valuemax={100}
          {...(hasProgress ? { "aria-valuenow": percent, "aria-valuetext": `${fmt(reader.done)} of ${fmt(reader.total!)} photos checked` } : {})}>
          {hasProgress && <span style={{ inlineSize: `${percent}%` }} />}
        </div>
      )}
    </li>
  );
}

function PauseCaptureButton({ onPause }: { onPause: () => void }) {
  const [requested, setRequested] = useState(false);
  return (
    <button
      type="button"
      className="text-button"
      disabled={requested}
      title="Finish active reads and rank the photos captured so far. Resume capture to read the rest."
      onClick={() => {
        setRequested(true);
        onPause();
      }}
    >
      {requested ? "Finishing reads…" : "Pause capture"}
    </button>
  );
}

function Step({
  step,
  secondsLeft,
  captured,
  remaining,
  captureAction,
  targetCount,
  gameCount,
  isRunning,
  isPaused,
  isError,
  failure,
  filter,
  onFilterChange,
}: {
  step: FunnelStep;
  secondsLeft: number;
  captured: number;
  remaining: number;
  captureAction: ReactNode;
  targetCount: number;
  gameCount: number;
  isRunning: boolean;
  isPaused: boolean;
  isError: boolean;
  failure: ReactNode;
  filter: GalleryFilter;
  onFilterChange: FunnelTelemetryProps["onFilterChange"];
}) {
  const { id } = step;
  const keptFilter = id === "captured" ? "all" : id;
  const active = filter === keptFilter;
  const canFilter = captured > 0 && (id === "captured" || step.status === "done");
  const isCurrent = step.status === "current" && captured > 0;
  const [Icon, state] =
    failure
      ? ([CircleAlert, "Stopped"] as const)
      : remaining > 0
      ? ([PauseCircle, "Capture paused"] as const)
      : step.status === "done"
        ? ([CircleCheck, "Done"] as const)
        : !isCurrent
          ? ([CircleDashed, "Waiting"] as const)
          : isError
            ? ([CircleAlert, "Stopped"] as const)
            : isPaused
              ? ([PauseCircle, "Paused"] as const)
              : isRunning
                ? ([LoaderCircle, "In progress"] as const)
                : ([CircleDashed, "Not finished"] as const);
  const showsWork = isCurrent && step.total !== null && step.done !== null;
  const compactCapture = id === "captured" && remaining === 0 && !showsWork;
  const captureEstimate = secondsLeft < 60 ? "<1 min" : formatForecast(secondsLeft);
  const captureNote = compactCapture
    ? [
        gameCount > 1 ? `${fmt(gameCount)} games` : null,
        secondsLeft > 0 ? captureEstimate : null,
      ].filter(Boolean).join(" · ")
    : null;
  const share = step.kept !== null && captured > 0 ? (step.kept / captured) * 100 : 0;
  const work = showsWork && step.total! > 0 ? (step.done! / step.total!) * 100 : 0;
  const tipAlign = id === "distinct" || id === "selected" ? "end" : "start";
  const phaseTipId = `funnel-${id}-tip`;

  return (
    <li
      className="funnel__stage"
      data-state={failure ? "failed" : remaining > 0 ? "paused" : step.status}
      aria-current={isCurrent && !failure ? "step" : undefined}
    >
      <Tooltip
        id={phaseTipId}
        text={FUNNEL_EXPLANATIONS[id]}
        align={tipAlign}
        wide
        className="funnel__kept-tip"
      >
        {(tipId) => (
          <button
            type="button"
            className="funnel__kept"
            aria-disabled={!canFilter || undefined}
            aria-pressed={active && canFilter}
            aria-controls="photo-gallery-main"
            aria-describedby={tipId}
            onClick={() => {
              if (!canFilter) return;
              onFilterChange(active ? "all" : keptFilter);
            }}
          >
            <span className="funnel__label" id={`funnel-${id}`}>
              <Icon size={14} className={Icon === LoaderCircle ? "spin" : ""} />
              <span className="sr-only">{state}: </span>
              {FUNNEL_LABELS[id]}
            </span>
            <span className="funnel__count num">
              {step.kept === null ? <span className="muted">–</span> : fmt(step.kept)}
              <span className="sr-only"> kept{canFilter && ", show them in the gallery"}</span>
            </span>
          </button>
        )}
      </Tooltip>
      <span className={`funnel__note num${compactCapture ? " funnel__note--compact" : ""}`}>
        {id === "captured" ? (
          remaining > 0 ? `Paused · ${fmt(remaining)} left` : captureNote
        ) : step.dropped !== null && step.dropped > 0 && step.status === "done" ? (
          <Tooltip text={DROPPED_EXPLANATIONS[id]} align={tipAlign} wide>
            {(tipId) => (
              <button
                type="button"
                className="text-button"
                aria-pressed={filter === `dropped:${id}`}
                aria-controls="photo-gallery-main"
                aria-describedby={tipId}
                onClick={() => onFilterChange(`dropped:${id}`)}
              >
                {fmt(step.dropped!)} {DROPPED_TEXT[id]}
                <span className="sr-only">, show them in the gallery</span>
              </button>
            )}
          </Tooltip>
        ) : step.dropped !== null && step.dropped > 0 ? (
          <Tooltip text={DROPPED_EXPLANATIONS[id]} align={tipAlign} wide>
            {(tipId) => (
              <span className="funnel__dropped-text" tabIndex={0} aria-describedby={tipId}>
                {fmt(step.dropped!)} {DROPPED_TEXT[id]}
              </span>
            )}
          </Tooltip>
        ) : showsWork ? null : step.id === "selected" ? (
          gameCount > 1
            ? `target ${fmt(targetCount)} (${gameCount} games)`
            : `target ${fmt(targetCount)}`
        ) : (
          " "
        )}
        {showsWork && (
          <span className="funnel__checked">
            {" "}
            {fmt(step.done!)} of {fmt(step.total!)} checked
          </span>
        )}
        {captureAction ? (
          <span className="funnel__capture-actions">
            {remaining <= 0 && secondsLeft > 0 && `${formatForecast(secondsLeft)} left`}
            {captureAction}
          </span>
        ) : !compactCapture && secondsLeft > 0 && (
          <span className="funnel__time">
            {showsWork ? `${formatForecast(secondsLeft)} left` : `needs ${formatForecast(secondsLeft)}`}
          </span>
        )}
      </span>
      {failure}
      {/* The solid bar is the share of the game that is left, at true scale. */}
      <div className="funnel__share" aria-hidden="true">
        <span style={{ inlineSize: `${share}%` }} />
      </div>
      {showsWork && (
        <div
          className="funnel__work"
          role="progressbar"
          aria-labelledby={`funnel-${step.id}`}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(work)}
          aria-valuetext={`${fmt(step.done!)} of ${fmt(step.total!)} photos checked`}
        >
          <span style={{ inlineSize: `${work}%` }} />
        </div>
      )}
    </li>
  );
}

/** Optional detector pass. It never drops photos, so it is not a gallery filter. */
function HockeyDetectStage({
  progress: p,
  photos,
  isRunning,
  isPaused,
}: {
  progress: PipelineProgress;
  photos: readonly PhotoRecord[];
  isRunning: boolean;
  isPaused: boolean;
}) {
  const hd = p.hockeyDetect!;
  const status = hd.finished ? "done" : p.phase === "hockey_detect" || (isPaused && hd.modelIndex > 0)
    ? "current"
    : "upcoming";
  const findings = useMemo(() => {
    if (!hd.finished) return null;
    let puck = 0;
    let goalie = 0;
    let officials = 0;
    for (const photo of photos) {
      const evidence = evaluateHockeyVisionEvidence(photo);
      if (evidence.puckBonus > 0) puck += 1;
      if (evidence.goalieBonus > 0) goalie += 1;
      if (evidence.officialOnly) officials += 1;
    }
    return { puck, goalie, officials };
  }, [hd.finished, photos]);
  const [Icon, state] = status === "done"
    ? ([CircleCheck, "Done"] as const)
    : status === "upcoming"
      ? ([CircleDashed, "Waiting"] as const)
      : p.phase === "error"
        ? ([CircleAlert, "Stopped"] as const)
        : isPaused
          ? ([PauseCircle, "Paused"] as const)
          : isRunning
            ? ([LoaderCircle, "In progress"] as const)
            : ([CircleDashed, "Not finished"] as const);
  const showsWork = status === "current" && hd.total > 0;
  const work = showsWork ? (hd.completed / hd.total) * 100 : 0;
  const models = hd.modelCount === 1 ? "1 detector" : `${fmt(hd.modelCount)} detectors`;

  return (
    <li
      className="funnel__stage funnel__stage--aux"
      data-state={status}
      data-testid="funnel-hockey-detect"
      aria-current={status === "current" ? "step" : undefined}
    >
      <Tooltip id="funnel-hockey_detect-tip" text={HOCKEY_DETECT_EXPLANATION} wide className="funnel__kept-tip">
        {(tipId) => (
          <span className="funnel__kept" tabIndex={0} aria-describedby={tipId}>
            <span className="funnel__label" id="funnel-hockey_detect">
              <Icon size={14} className={Icon === LoaderCircle ? "spin" : ""} />
              <span className="sr-only">{state}: </span>
              Hockey detectors
            </span>
          </span>
        )}
      </Tooltip>
      <span className="funnel__note num">
        {showsWork ? (
          <span className="funnel__checked">
            {hd.modelCount > 1 && `Detector ${fmt(hd.modelIndex)} of ${fmt(hd.modelCount)} · `}
            {fmt(hd.completed)} of {fmt(hd.total)} checked
          </span>
        ) : findings ? (
          [
            `puck near player in ${fmt(findings.puck)}`,
            `goalie in ${fmt(findings.goalie)}`,
            findings.officials > 0 ? `${fmt(findings.officials)} officials only` : null,
          ].filter(Boolean).join(" · ")
        ) : (
          `${models} · ranking only`
        )}
      </span>
      {showsWork && (
        <div
          className="funnel__work"
          role="progressbar"
          aria-labelledby="funnel-hockey_detect"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(work)}
          aria-valuetext={`${fmt(hd.completed)} of ${fmt(hd.total)} photos checked`}
        >
          <span style={{ inlineSize: `${work}%` }} />
        </div>
      )}
    </li>
  );
}

/** What the latest layer found, in words, so the color is never the only signal. */
function describeResult(photo: PhotoRecord): { text: string; tone: "pass" | "fail" | "plain" } {
  if (photo.stageStatus === "error") return { text: "Unreadable", tone: "fail" };
  if (isPhotoBlurry(photo)) {
    if (photo.layer2?.playerFocusQuality === "back_focused") {
      return { text: "Back-focused", tone: "fail" };
    }
    return {
      text:
        photo.layer2?.playerSharpnessChecked ||
        photo.layer2?.playerSharpnessScore != null ||
        photo.layer2?.subjectSharpnessScore != null
          ? "Player blurry"
          : "Blurry",
      tone: "fail",
    };
  }
  const player = resolvePhotoPlayer(photo);
  if (player && !player.isUnconfirmed) return { text: formatPlayer(player), tone: "pass" };
  const action = photo.layer3?.siglipActionScore;
  if (action != null) return { text: `Action ${Math.round(action)}`, tone: "plain" };
  if (photo.layer2) {
    const focus = photo.layer2.playerFocusQuality;
    if (photo.layer2.playerSharpnessChecked && focus) {
      return {
        text: formatPlayerFocus(photo.layer2),
        tone: focus === "sharp" || focus === "tack_sharp" ? "pass" : "plain",
      };
    }
    return photo.layer2.eyesVisible
      ? { text: "Eyes visible", tone: "pass" }
      : { text: FRAMING_LABELS[photo.layer2.framingType], tone: "plain" };
  }
  return { text: "Preview ready", tone: "plain" };
}

function RecentPhotos({
  photos,
  isRunning,
  loadImage,
  onOpen,
}: {
  photos: readonly PhotoRecord[];
  isRunning: boolean;
  loadImage: LoadPhotoImage;
  onOpen: FunnelTelemetryProps["onOpenRecent"];
}) {
  // New results would move the photos under the pointer, so the list waits.
  const [isPointedAt, setIsPointedAt] = useState(false);
  const [isFocused, setIsFocused] = useState(false);
  const [held, setHeld] = useState(photos);
  const isHeld = isPointedAt || isFocused;
  if (!isHeld && held !== photos) setHeld(photos);
  const shown = isHeld ? held : photos;

  return (
    <div className="recent">
      <h3>
        Latest results
        {isHeld && isRunning && <span className="muted"> (on hold while you choose)</span>}
      </h3>
      <ul
        role="list"
        onPointerEnter={() => setIsPointedAt(true)}
        onPointerLeave={() => setIsPointedAt(false)}
        onFocus={(event) => setIsFocused(event.target.matches(":focus-visible"))}
        onBlur={() => setIsFocused(false)}
      >
        {shown.map((photo) => {
          const { text, tone } = describeResult(photo);
          return (
            <li key={photo.id} data-tone={tone}>
              <button
                type="button"
                title={photo.fileName}
                aria-haspopup="dialog"
                aria-label={`${text}, open ${photo.fileName}`}
                onClick={() => onOpen(photo.id, shown)}
              >
                <PhotoImage photo={photo} variant="thumbnail" loadImage={loadImage} alt="" />
                <span>{text}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function Timeline({
  photos,
  range,
  onRangeChange,
}: {
  photos: readonly PhotoRecord[];
  range: TimeRange | null;
  onRangeChange: (range: TimeRange | null) => void;
}) {
  const plotRef = useRef<HTMLDivElement>(null);
  const [tabSlot, setTabSlot] = useState(0);
  const buckets = useMemo(
    () => (photos.some((p) => p.layer1) ? bucketByCaptureTime(photos, BUCKETS) : null),
    [photos],
  );
  if (!buckets) return null;
  const maxCaptured = Math.max(...buckets.map((b) => b.captured));
  const maxSelected = Math.max(1, ...buckets.map((b) => b.selected));
  const maxBursts = Math.max(...buckets.map((b) => b.bursts));
  const start = buckets[0]!.startMs;
  const end = buckets[buckets.length - 1]!.endMs;
  const games = buckets.reduce<{ startMs: number; endMs: number; slots: number }[]>((all, b) => {
    const game = all[b.game];
    if (game) {
      game.endMs = b.endMs;
      game.slots += 1;
    } else all.push({ startMs: b.startMs, endMs: b.endMs, slots: 1 });
    return all;
  }, []);
  const severalDays = new Date(start).toDateString() !== new Date(end).toDateString();
  const formatGameStart = (ms: number) =>
    severalDays
      ? new Date(ms).toLocaleString("en-US", { weekday: "short", hour: "numeric", minute: "2-digit" })
      : formatClock(ms);
  const active = buckets.filter((b) => b.captured > 0).length;
  const covered = buckets.filter((b) => b.selected > 0).length;
  // One slot is in the tab order; arrow keys move between the slots that have photos.
  const filled = buckets.flatMap((b, i) => (b.captured > 0 ? [i] : []));
  const current = filled.includes(tabSlot) ? tabSlot : filled[0]!;
  // The slots move while capture times are read, so compare by the middle of the slot.
  const isChosen = (b: TimeRange) => {
    const middle = (b.startMs + b.endMs) / 2;
    return range !== null && middle >= range.startMs && middle < range.endMs;
  };
  const handleKeyDown = (event: KeyboardEvent) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const at = filled.indexOf(current);
    const moves: Record<string, number> = {
      ArrowLeft: Math.max(0, at - 1),
      ArrowRight: Math.min(filled.length - 1, at + 1),
      Home: 0,
      End: filled.length - 1,
    };
    const move = moves[event.key];
    if (move === undefined) return;
    event.preventDefault();
    const slot = filled[move]!;
    setTabSlot(slot);
    plotRef.current?.querySelector<HTMLElement>(`[data-slot="${slot}"]`)?.focus();
  };

  return (
    <figure className="timeline">
      <figcaption>
        <h3>Game timeline</h3>
        <span className="timeline__key timeline__key--captured">Captured</span>
        <span className="timeline__key timeline__key--sharp">Player sharp</span>
        <Tooltip text="Scaled to the busiest slot of Best picks so small counts stay visible below the baseline.">
          {(tipId) => (
            <span className="timeline__key timeline__key--selected tip-help" tabIndex={0} aria-describedby={tipId}>
              Best (own scale)
            </span>
          )}
        </Tooltip>
        {maxBursts > 0 && (
          <Tooltip text="Distinct multi-frame bursts per slot, scaled to the busiest burst slot. A burst spanning slots counts in each.">
            {(tipId) => (
              <span className="timeline__key timeline__key--bursts tip-help" tabIndex={0} aria-describedby={tipId}>
                Bursts (own scale)
              </span>
            )}
          </Tooltip>
        )}
        {games.length > 1 && (
          <span className="muted">{games.length} games, breaks between games left out.</span>
        )}
        <span className="muted">Click a bar to see its photos</span>
      </figcaption>
      <div
        ref={plotRef}
        className="timeline__plot"
        data-filtered={range !== null || undefined}
        data-bursts={maxBursts > 0 || undefined}
        role="group"
        onKeyDown={handleKeyDown}
        aria-label={`Photos by capture time, ${games.length > 1 ? `${games.length} games from ${formatGameStart(start)} to ${formatGameStart(end)}` : `${formatClock(start)} to ${formatClock(end)}`}. Selected photos cover ${covered} of the ${active} time slots with photos.`}
      >
        {buckets.map((b, i) => {
          const bars = (
            <>
              <span className="timeline__up">
                <span
                  className="timeline__captured"
                  style={{ blockSize: `${(b.captured / maxCaptured) * 100}%` }}
                />
                <span
                  className="timeline__sharp"
                  style={{ blockSize: `${(b.sharp / maxCaptured) * 100}%` }}
                />
              </span>
              <span className="timeline__down">
                <span
                  className="timeline__selected"
                  style={{ blockSize: `${(b.selected / maxSelected) * 100}%` }}
                />
              </span>
              {maxBursts > 0 && (
                <span className="timeline__burst-lane">
                  <span
                    className="timeline__burst-bar"
                    style={{ blockSize: `${(b.bursts / maxBursts) * 100}%` }}
                  />
                </span>
              )}
            </>
          );
          const slotStyle = { "--slot": i } as CSSProperties;
          const gap = i > 0 && buckets[i - 1]!.game !== b.game && (
            <span key={`gap-${b.game}`} className="timeline__gap" />
          );
          if (b.captured === 0) {
            return [gap, <span key={i} className="timeline__slot" style={slotStyle}>{bars}</span>];
          }
          const label = `${formatTimeRange(b)}: ${fmt(b.captured)} captured, ${fmt(b.sharp)} with sharp players, ${fmt(b.selected)} best${maxBursts > 0 ? `, ${fmt(b.bursts)} ${b.bursts === 1 ? "burst" : "bursts"}` : ""}`;
          const chosen = isChosen(b);
          return [gap, (
            <button
              key={i}
              type="button"
              className="timeline__slot"
              style={slotStyle}
              data-slot={i}
              tabIndex={i === current ? 0 : -1}
              aria-pressed={chosen}
              aria-label={label}
              title={label}
              onFocus={() => setTabSlot(i)}
              onClick={() =>
                onRangeChange(chosen ? null : { startMs: b.startMs, endMs: b.endMs })
              }
            >
              {bars}
            </button>
          )];
        })}
      </div>
      {games.length > 1 ? (
        <div className="timeline__axis timeline__axis--games num" aria-hidden="true">
          {games.map((game, i) => (
            <span key={i} style={{ flexGrow: game.slots }} title={formatTimeRange(game)}>
              {formatGameStart(game.startMs)}
            </span>
          ))}
        </div>
      ) : (
        <div className="timeline__axis num" aria-hidden="true">
          <span>{formatClock(start)}</span>
          <span>{formatClock((start + end) / 2)}</span>
          <span>{formatClock(end)}</span>
        </div>
      )}
    </figure>
  );
}
