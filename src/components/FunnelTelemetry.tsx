import { useId, useMemo, useState } from "react";
import {
  ChevronDown,
  ChevronUp,
  CircleAlert,
  CircleCheck,
  CircleDashed,
  LoaderCircle,
  PauseCircle,
} from "lucide-react";
import type { PhotoRecord, PipelineProgress } from "../types";
import { ActionButton } from "./ActionButton";
import {
  bucketByCaptureTime,
  summarizeFunnel,
  type DroppableStepId,
  type FunnelStep,
  type FunnelStepId,
} from "./filterFunnel";
import { PhotoImage } from "./PhotoImage";
import { formatForecast, type TimeForecast } from "../lib/timeForecast";
import {
  formatPlayer,
  FRAMING_LABELS,
  resolvePhotoPlayer,
  type LoadPhotoImage,
} from "./photoPresentation";

export interface FunnelTelemetryProps {
  progress: PipelineProgress;
  targetCount: number;
  /** Measured rate of the current layer. */
  photosPerSecond?: number | null;
  /** Time that the rest of the run needs. */
  forecast: TimeForecast | null;
  photos: readonly PhotoRecord[];
  /** Latest analyzed photos, newest first. */
  recentPhotos: readonly PhotoRecord[];
  loadImage: LoadPhotoImage;
  /** Shows the photos that were dropped at a step in the gallery. */
  onShowDropped: (step: DroppableStepId) => void;
}

const PHASE_LABELS: Record<PipelineProgress["phase"], string> = {
  idle: "Ready",
  scanning: "Reading the card",
  layer1_metrics: "Checking sharpness",
  layer2_pose: "Finding poses and eyes",
  layer3_siglip: "Scoring action",
  layer3_vlm: "Reading jerseys",
  roster_recovery: "Looking for missing players",
  layer4_ranking: "Ranking",
  complete: "Complete",
  paused: "Paused",
  error: "Stopped with an error",
};

const STEP_TEXT: Record<FunnelStepId, { label: string; dropped: string }> = {
  captured: { label: "Captured", dropped: "" },
  sharp: { label: "Sharp", dropped: "blurry" },
  distinct: { label: "Distinct", dropped: "burst repeats" },
  pose: { label: "Pose & Eyes", dropped: "ranked too low" },
  jersey: { label: "Jersey & Action", dropped: "not finalists" },
  selected: { label: "Selected", dropped: "not chosen" },
};

const BUCKETS = 60;

const fmt = (n: number) => n.toLocaleString("en-US");

function formatElapsed(ms: number): string {
  const total = Math.floor(ms / 1000);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

const formatClock = (ms: number) =>
  new Date(ms).toLocaleTimeString("en-US", { hour: "numeric", minute: "2-digit" });

const formatFinish = (secondsLeft: number) => formatClock(Date.now() + secondsLeft * 1000);

function stepSeconds(step: FunnelStepId, forecast: TimeForecast | null): number {
  if (!forecast) return 0;
  const { sharpness, pose, action, jersey } = forecast.seconds;
  return step === "sharp" ? sharpness : step === "pose" ? pose : step === "jersey" ? action + jersey : 0;
}

export function FunnelTelemetry({
  progress: p,
  targetCount,
  photosPerSecond,
  forecast,
  photos,
  recentPhotos,
  loadImage,
  onShowDropped,
}: FunnelTelemetryProps) {
  const id = useId();
  const isPaused = p.phase === "paused";
  const isRunning = !isPaused && !["idle", "complete", "error"].includes(p.phase);
  const steps = useMemo(() => summarizeFunnel(photos, p), [photos, p]);

  // Open during a run and closed after it, unless the operator chose otherwise.
  const [choice, setChoice] = useState<boolean | null>(null);
  const hasDetails = recentPhotos.length > 0 || photos.some((photo) => photo.layer1);
  const expanded = hasDetails && (choice ?? (isRunning || isPaused));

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
        {forecast?.isRough && (
          <p className="muted funnel__hint">
            First estimate. It improves as each step runs. Model downloads are extra.
          </p>
        )}
        {hasDetails && (
          <ActionButton
            className="button--small"
            icon={expanded ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            aria-expanded={expanded}
            aria-controls={`${id}-details`}
            onClick={() => setChoice(!expanded)}
          >
            {expanded ? "Hide details" : "Show details"}
          </ActionButton>
        )}
      </div>

      <ol className="funnel__stages" role="list">
        {steps.map((step) => (
          <Step
            key={step.id}
            step={step}
            secondsLeft={stepSeconds(step.id, forecast)}
            captured={steps[0]!.kept ?? 0}
            targetCount={targetCount}
            isRunning={isRunning}
            isPaused={isPaused}
            isError={p.phase === "error"}
            onShowDropped={onShowDropped}
          />
        ))}
      </ol>

      {p.modelDownloadPercent !== null && (
        <div className="funnel__model">
          <span id="funnel-model">Loading {p.activeModelLabel ?? "the WebGPU model"}</span>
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
      )}

      <div id={`${id}-details`} className="funnel__details" hidden={!expanded}>
        {expanded && (
          <>
            {recentPhotos.length > 0 && (
              <div className="recent">
                <h3>Latest results</h3>
                <ul role="list">
                  {recentPhotos.map((photo) => (
                    <RecentPhoto key={photo.id} photo={photo} loadImage={loadImage} />
                  ))}
                </ul>
              </div>
            )}
            <Timeline photos={photos} />
          </>
        )}
      </div>
    </section>
  );
}

function Step({
  step,
  secondsLeft,
  captured,
  targetCount,
  isRunning,
  isPaused,
  isError,
  onShowDropped,
}: {
  step: FunnelStep;
  secondsLeft: number;
  captured: number;
  targetCount: number;
  isRunning: boolean;
  isPaused: boolean;
  isError: boolean;
  onShowDropped: (step: DroppableStepId) => void;
}) {
  const { label, dropped } = STEP_TEXT[step.id];
  const isCurrent = step.status === "current" && captured > 0;
  const [Icon, state] =
    step.status === "done"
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
  const share = step.kept !== null && captured > 0 ? (step.kept / captured) * 100 : 0;
  const work = showsWork && step.total! > 0 ? (step.done! / step.total!) * 100 : 0;

  return (
    <li
      className="funnel__stage"
      data-state={isCurrent ? "current" : step.status}
      aria-current={isCurrent ? "step" : undefined}
    >
      <span className="funnel__label" id={`funnel-${step.id}`}>
        <Icon size={14} className={Icon === LoaderCircle ? "spin" : ""} />
        <span className="sr-only">{state}: </span>
        {label}
      </span>
      <span className="funnel__count num">
        {step.kept === null ? <span className="muted">–</span> : fmt(step.kept)}
        <span className="sr-only"> kept</span>
      </span>
      <span className="funnel__note num">
        {step.id === "captured" ? (
          "in this game"
        ) : step.dropped !== null && step.dropped > 0 && step.status === "done" ? (
          <button
            type="button"
            className="text-button"
            onClick={() => onShowDropped(step.id as DroppableStepId)}
          >
            {fmt(step.dropped)} {dropped}
            <span className="sr-only">, show them in the gallery</span>
          </button>
        ) : step.dropped !== null && step.dropped > 0 ? (
          `${fmt(step.dropped)} ${dropped}`
        ) : showsWork ? null : step.id === "selected" ? (
          `target ${fmt(targetCount)}`
        ) : (
          " "
        )}
        {showsWork && ` ${fmt(step.done!)} of ${fmt(step.total!)} checked`}
        {secondsLeft > 0 && (
          <span className="funnel__time">
            {showsWork ? `${formatForecast(secondsLeft)} left` : `needs ${formatForecast(secondsLeft)}`}
          </span>
        )}
      </span>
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

/** What the latest layer found, in words, so the color is never the only signal. */
function describeResult(photo: PhotoRecord): { text: string; tone: "pass" | "fail" | "plain" } {
  if (photo.stageStatus === "error") return { text: "Unreadable", tone: "fail" };
  // The action model scores every finalist before the jersey model starts.
  if (photo.layer3 && !photo.layer3.vlmAnalyzed && photo.layer3.siglipActionScore !== null) {
    return { text: `Action ${Math.round(photo.layer3.siglipActionScore)}`, tone: "plain" };
  }
  if (photo.layer3) {
    const player = resolvePhotoPlayer(photo);
    return player
      ? { text: formatPlayer(player), tone: "pass" }
      : { text: "No jersey", tone: "plain" };
  }
  if (photo.layer2) {
    return photo.layer2.eyesVisible
      ? { text: "Eyes visible", tone: "pass" }
      : { text: FRAMING_LABELS[photo.layer2.framingType], tone: "plain" };
  }
  return photo.layer1?.isBlurry
    ? { text: "Blurry", tone: "fail" }
    : { text: "Sharp", tone: "pass" };
}

function RecentPhoto({ photo, loadImage }: { photo: PhotoRecord; loadImage: LoadPhotoImage }) {
  const { text, tone } = describeResult(photo);
  return (
    <li data-tone={tone}>
      <PhotoImage photo={photo} variant="thumbnail" loadImage={loadImage} alt="" />
      <span>{text}</span>
    </li>
  );
}

function Timeline({ photos }: { photos: readonly PhotoRecord[] }) {
  const buckets = useMemo(
    () => (photos.some((p) => p.layer1) ? bucketByCaptureTime(photos, BUCKETS) : null),
    [photos],
  );
  if (!buckets) return null;
  const maxCaptured = Math.max(...buckets.map((b) => b.captured));
  const maxSelected = Math.max(1, ...buckets.map((b) => b.selected));
  const bucketMs = buckets[1]!.startMs - buckets[0]!.startMs;
  const start = buckets[0]!.startMs;
  const end = start + bucketMs * buckets.length;
  const active = buckets.filter((b) => b.captured > 0).length;
  const covered = buckets.filter((b) => b.selected > 0).length;

  return (
    <figure className="timeline">
      <figcaption>
        <h3>Game timeline</h3>
        <span className="timeline__key timeline__key--captured">Captured</span>
        <span className="timeline__key timeline__key--sharp">Sharp</span>
        <span className="timeline__key timeline__key--selected">Selected (own scale)</span>
      </figcaption>
      <div
        className="timeline__plot"
        role="img"
        aria-label={`Photos by capture time, ${formatClock(start)} to ${formatClock(end)}. Selected photos cover ${covered} of the ${active} time slots with photos.`}
      >
        {buckets.map((b) => (
          <span
            key={b.startMs}
            className="timeline__slot"
            title={`${formatClock(b.startMs)}: ${fmt(b.captured)} captured, ${fmt(b.sharp)} sharp, ${fmt(b.selected)} selected`}
          >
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
          </span>
        ))}
      </div>
      <div className="timeline__axis num" aria-hidden="true">
        <span>{formatClock(start)}</span>
        <span>{formatClock((start + end) / 2)}</span>
        <span>{formatClock(end)}</span>
      </div>
    </figure>
  );
}
