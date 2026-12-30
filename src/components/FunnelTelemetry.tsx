import type { PipelineProgress } from "../types";

export interface FunnelTelemetryProps {
  progress: PipelineProgress;
  targetCount: number;
  /** Measured rate. When omitted, it is derived from the average during Layer 1 only. */
  photosPerSecond?: number | null;
}

const PHASE_LABELS: Record<PipelineProgress["phase"], string> = {
  idle: "Ready",
  scanning: "Scanning card",
  layer1_metrics: "Checking sharpness",
  layer2_pose: "Finding poses and eyes",
  layer3_siglip: "Scoring action",
  layer3_vlm: "Reading jerseys",
  roster_recovery: "Recovering missing players",
  layer4_ranking: "Ranking",
  complete: "Complete",
  paused: "Paused",
  error: "Error",
};

const PHASE_STAGE: Partial<Record<PipelineProgress["phase"], string>> = {
  scanning: "scanned",
  layer1_metrics: "scanned",
  layer2_pose: "pose",
  layer3_siglip: "vlm",
  layer3_vlm: "vlm",
  roster_recovery: "vlm",
  layer4_ranking: "ranked",
};

const fmt = (n: number) => n.toLocaleString("en-US");
const percent = (value: number, max: number) =>
  max > 0 ? Math.min(100, Math.round((value / max) * 100)) : 0;

function formatElapsed(ms: number): string {
  const total = Math.floor(ms / 1000);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = String(total % 60).padStart(2, "0");
  return h > 0 ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

export function FunnelTelemetry({
  progress: p,
  targetCount,
  photosPerSecond,
}: FunnelTelemetryProps) {
  const rate =
    photosPerSecond !== undefined
      ? photosPerSecond
      : p.phase === "layer1_metrics" && p.elapsedMs > 0
        ? p.layer1Completed / (p.elapsedMs / 1000)
        : null;

  // Progress stages complete; the two ratio stages (Sharp, Ranked) are meters.
  const stages = [
    {
      id: "scanned",
      label: "Scanned",
      role: "progressbar",
      count: p.layer1Completed,
      max: p.totalDiscovered,
      text: `${fmt(p.layer1Completed)} of ${fmt(p.totalDiscovered)} photos scanned`,
      note: p.totalDiscovered > 0 ? `of ${fmt(p.totalDiscovered)}` : "4,000–8,000 per game",
    },
    {
      id: "sharp",
      label: "Sharp",
      role: "meter",
      count: p.layer1Survivors,
      max: p.layer1Completed,
      text: `${fmt(p.layer1Survivors)} sharp photos kept of ${fmt(p.layer1Completed)} scanned`,
      note: p.burstDistinctCount > 0 ? `${fmt(p.burstDistinctCount)} distinct` : "Blur removed",
    },
    {
      id: "pose",
      label: "Pose & Eyes",
      role: "progressbar",
      count: p.layer2Completed,
      max: p.layer2Total,
      text: `${fmt(p.layer2Completed)} of ${fmt(p.layer2Total)} photos checked for pose and eyes`,
      note: p.layer2Total > 0 ? `of ${fmt(p.layer2Total)}` : "Eyes visible",
    },
    {
      id: "vlm",
      label: "Jersey / VLM",
      role: "progressbar",
      count: p.layer3Completed,
      max: p.layer3Total,
      text: `${fmt(p.layer3Completed)} of ${fmt(p.layer3Total)} photos checked for jerseys and action`,
      note: p.layer3Total > 0 ? `of ${fmt(p.layer3Total)}` : "Roster match",
    },
    {
      id: "ranked",
      label: "Ranked",
      role: "meter",
      count: p.selectedCount,
      max: targetCount,
      text: `${fmt(p.selectedCount)} photos selected, target ${fmt(targetCount)}`,
      note: `target ~${fmt(targetCount)}`,
    },
  ] as const;

  return (
    <section className="funnel" aria-labelledby="funnel-heading">
      <div className="funnel__summary">
        <h2 id="funnel-heading">Pipeline</h2>
        <p className={p.phase === "error" ? "text-fail" : undefined}>
          <strong>{PHASE_LABELS[p.phase]}</strong>
        </p>
        <p className="muted funnel__message">
          {p.phase === "error" && p.errorDetail ? p.errorDetail : p.message}
        </p>
        <dl className="funnel__stats num">
          <div>
            <dt>Speed</dt>
            <dd>
              {rate === null ? "–" : rate.toFixed(1)}{" "}
              <abbr title="photos per second">photos/s</abbr>
            </dd>
          </div>
          <div>
            <dt>Elapsed</dt>
            <dd>{formatElapsed(p.elapsedMs)}</dd>
          </div>
        </dl>
      </div>

      <ol className="funnel__stages" role="list">
        {stages.map((stage) => {
          const value = percent(stage.count, stage.max);
          const isCurrent = PHASE_STAGE[p.phase] === stage.id;
          return (
            <li
              key={stage.id}
              className="funnel__stage"
              aria-current={isCurrent ? "step" : undefined}
            >
              <span className="funnel__label" id={`funnel-${stage.id}`}>
                {stage.label}
              </span>
              <span className="funnel__count num">{fmt(stage.count)}</span>
              <span className="funnel__note num">{stage.note}</span>
              <div
                className="bar"
                role={stage.role}
                aria-labelledby={`funnel-${stage.id}`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={value}
                aria-valuetext={stage.text}
              >
                <span style={{ inlineSize: `${value}%` }} />
              </div>
            </li>
          );
        })}
      </ol>

      {p.modelDownloadPercent !== null && (
        <div className="funnel__model">
          <span id="funnel-model">
            Downloading {p.activeModelLabel ?? "WebGPU model"}
          </span>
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
    </section>
  );
}
