import { useEffect, useId, useState, type CSSProperties } from "react";
import { Minus, Plus, RotateCcw } from "lucide-react";
import { CROP_AGGRESSIVENESS_DESCRIPTIONS } from "../lib/smartCrop";
import {
  CROP_AGGRESSIVENESS_LABELS,
  CROP_AGGRESSIVENESS_LEVELS,
  DEFAULT_CROP_AGGRESSIVENESS,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type CropAggressiveness,
  type EnhanceCropMode,
  type PortfolioConfig,
  type ScoringWeights,
} from "../types";

export interface WeightControlsProps {
  weights: ScoringWeights;
  portfolio: PortfolioConfig;
  enhanceCropMode?: EnhanceCropMode;
  cropAggressiveness?: CropAggressiveness;
  onWeightsChange: (weights: ScoringWeights) => void;
  onPortfolioChange: (portfolio: PortfolioConfig) => void;
  onCropAggressivenessChange?: (aggressiveness: CropAggressiveness) => void;
  /** Defaults to restoring both shared defaults through the change callbacks. */
  onReset?: () => void;
}

const WEIGHTS: Array<{ key: keyof ScoringWeights; label: string; hint: string }> = [
  { key: "faceEyes", label: "Face and eyes", hint: "Facing the camera, eyes visible" },
  { key: "playerSharpness", label: "Player sharpness", hint: "Focus on the player's head and jersey" },
  { key: "movement", label: "Motion", hint: "Stride, lean, and ice spray" },
  { key: "framing", label: "Framing", hint: "Whole body or close portrait" },
  { key: "editorial", label: "Semantic quality", hint: "Action and overall appeal" },
];

const QUOTAS: Array<{
  key: Exclude<keyof PortfolioConfig, "minSharpnessGate">;
  label: string;
  min: number;
  max: number;
  step: number;
}> = [
  { key: "targetCount", label: "Photos per game", min: 1, max: 2000, step: 10 },
  { key: "minPortraitsPerPlayer", label: "Minimum portraits per player", min: 0, max: 20, step: 1 },
  { key: "minBodyPerPlayer", label: "Minimum whole body per player", min: 0, max: 20, step: 1 },
  { key: "preferredMinPerPlayer", label: "Ideal total per player", min: 0, max: 50, step: 1 },
  { key: "softMaxPerPlayer", label: "Soft limit per player", min: 1, max: 200, step: 1 },
  { key: "maxPerBurst", label: "Maximum per burst", min: 1, max: 20, step: 1 },
];

const fill = (value: number) => ({ "--fill": `${value}%` }) as CSSProperties;

/** Applies one change and moves the other limits to keep portraits + whole body ≤ ideal ≤ max. */
export function updatePortfolio(
  portfolio: PortfolioConfig,
  key: keyof PortfolioConfig,
  value: number,
): PortfolioConfig {
  const next = { ...portfolio, [key]: value };
  if (key === "softMaxPerPlayer") {
    next.preferredMinPerPlayer = Math.min(next.preferredMinPerPlayer, value);
  }
  if (key === "minPortraitsPerPlayer" || key === "minBodyPerPlayer") {
    next.preferredMinPerPlayer = Math.max(
      next.preferredMinPerPlayer,
      next.minPortraitsPerPlayer + next.minBodyPerPlayer,
    );
  } else {
    // Lowers the larger minimum first.
    while (next.minPortraitsPerPlayer + next.minBodyPerPlayer > next.preferredMinPerPlayer) {
      if (next.minPortraitsPerPlayer > next.minBodyPerPlayer) next.minPortraitsPerPlayer -= 1;
      else next.minBodyPerPlayer -= 1;
    }
  }
  next.softMaxPerPlayer = Math.max(next.softMaxPerPlayer, next.preferredMinPerPlayer);
  return next;
}

export function WeightControls({
  weights,
  portfolio,
  enhanceCropMode = "original",
  cropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
  onWeightsChange,
  onPortfolioChange,
  onCropAggressivenessChange,
  onReset,
}: WeightControlsProps) {
  const id = useId();
  const total = WEIGHTS.reduce((sum, { key }) => sum + weights[key], 0);
  const aggIndex = Math.max(0, CROP_AGGRESSIVENESS_LEVELS.indexOf(cropAggressiveness));
  const aggFill = (aggIndex / Math.max(1, CROP_AGGRESSIVENESS_LEVELS.length - 1)) * 100;
  const cropDisabled = enhanceCropMode === "none";

  const reset = () => {
    if (onReset) return onReset();
    onWeightsChange({ ...DEFAULT_SCORING_WEIGHTS });
    onPortfolioChange({ ...DEFAULT_PORTFOLIO_CONFIG });
    onCropAggressivenessChange?.(DEFAULT_CROP_AGGRESSIVENESS);
  };

  return (
    <aside className="controls" aria-label="Scoring weights and portfolio quotas">
      <fieldset>
        <legend>Scoring weights</legend>
        {WEIGHTS.map(({ key, label, hint }) => {
          const share = total > 0 ? Math.round((weights[key] / total) * 100) : DEFAULT_SCORING_WEIGHTS[key];
          return (
            <div className="range" key={key}>
              <label htmlFor={`${id}-${key}`}>{label}</label>
              <output className="num" htmlFor={`${id}-${key}`} aria-live="off">
                {share}%
              </output>
              <input
                id={`${id}-${key}`}
                type="range"
                min={0}
                max={100}
                step={1}
                value={weights[key]}
                style={fill(weights[key])}
                aria-valuetext={`${weights[key]}, ${share}% of the score`}
                aria-describedby={`${id}-${key}-hint`}
                onChange={(e) =>
                  onWeightsChange({ ...weights, [key]: Number(e.target.value) })
                }
              />
              <p id={`${id}-${key}-hint`} className="hint">
                {hint}
              </p>
            </div>
          );
        })}
      </fieldset>

      <fieldset>
        <legend>Blur gate</legend>
        <div className="range">
          <label htmlFor={`${id}-gate`}>Minimum player sharpness</label>
          <output className="num" htmlFor={`${id}-gate`} aria-live="off">
            {portfolio.minSharpnessGate}
          </output>
          <input
            id={`${id}-gate`}
            type="range"
            min={0}
            max={100}
            step={1}
            value={portfolio.minSharpnessGate}
            style={fill(portfolio.minSharpnessGate)}
            aria-valuetext={`${portfolio.minSharpnessGate} of 100`}
            aria-describedby={`${id}-gate-hint`}
            onChange={(e) =>
              onPortfolioChange(
                updatePortfolio(portfolio, "minSharpnessGate", Number(e.target.value)),
              )
            }
          />
          <p id={`${id}-gate-hint`} className="hint">
            Photos below this score are treated as blurry
          </p>
        </div>
      </fieldset>

      {onCropAggressivenessChange && (
        <fieldset>
          <legend>Auto-crop</legend>
          <div className="range">
            <label htmlFor={`${id}-crop-agg`}>Crop aggressiveness</label>
            <output className="num" htmlFor={`${id}-crop-agg`} aria-live="off">
              {CROP_AGGRESSIVENESS_LABELS[cropAggressiveness]}
            </output>
            <input
              id={`${id}-crop-agg`}
              type="range"
              min={0}
              max={CROP_AGGRESSIVENESS_LEVELS.length - 1}
              step={1}
              value={aggIndex}
              disabled={cropDisabled}
              style={fill(aggFill)}
              aria-valuetext={`${CROP_AGGRESSIVENESS_LABELS[cropAggressiveness]}: ${CROP_AGGRESSIVENESS_DESCRIPTIONS[cropAggressiveness]}`}
              aria-describedby={`${id}-crop-agg-hint`}
              onChange={(e) => {
                const level =
                  CROP_AGGRESSIVENESS_LEVELS[Number(e.target.value)] ??
                  DEFAULT_CROP_AGGRESSIVENESS;
                onCropAggressivenessChange(level);
              }}
            />
            <div className="range__ticks" aria-hidden="true">
              <span>Conservative</span>
              <span>Balanced</span>
              <span>Aggressive</span>
              <span>Very agg.</span>
            </div>
            <p id={`${id}-crop-agg-hint`} className="hint">
              {cropDisabled
                ? "Auto-crop is currently off in Export Photos."
                : CROP_AGGRESSIVENESS_DESCRIPTIONS[cropAggressiveness]}
            </p>
          </div>
        </fieldset>
      )}

      <fieldset>
        <legend>Portfolio quotas</legend>
        {QUOTAS.map(({ key, ...quota }) => (
          <NumberStepper
            key={key}
            {...quota}
            value={portfolio[key]}
            onCommit={(value) => onPortfolioChange(updatePortfolio(portfolio, key, value))}
          />
        ))}
        <p className="hint">
          If a player has no portrait or whole-body photo, another photo of the player is used.
        </p>
      </fieldset>

      <button type="button" className="button button--default" onClick={reset}>
        <RotateCcw size={16} />
        <span>Reset Defaults</span>
      </button>
    </aside>
  );
}

/** Typing commits on Enter or blur, so "200" does not re-rank for "2" and "20". */
function NumberStepper({
  label,
  value,
  min,
  max,
  step,
  onCommit,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step: number;
  onCommit: (value: number) => void;
}) {
  const id = useId();
  const [draft, setDraft] = useState(String(value));
  useEffect(() => setDraft(String(value)), [value]);

  const commit = (raw: number) => {
    const next = Number.isFinite(raw) ? Math.min(max, Math.max(min, Math.round(raw))) : value;
    setDraft(String(next));
    if (next !== value) onCommit(next);
  };
  const typed = () => (draft.trim() === "" ? Number.NaN : Number(draft));
  const nudge = (direction: 1 | -1) => {
    const base = typed();
    commit((Number.isFinite(base) ? base : value) + direction * step);
  };

  return (
    <div className="stepper">
      <label htmlFor={id}>{label}</label>
      <div className="stepper__control">
        <button
          type="button"
          tabIndex={-1}
          aria-label={`Decrease ${label.toLowerCase()}`}
          onClick={() => nudge(-1)}
        >
          <Minus size={14} />
        </button>
        <input
          id={id}
          type="number"
          className="num"
          min={min}
          max={max}
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={() => commit(typed())}
          onKeyDown={(e) => {
            if (e.key === "Enter") commit(typed());
            else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
              e.preventDefault();
              nudge(e.key === "ArrowUp" ? 1 : -1);
            }
          }}
        />
        <button
          type="button"
          tabIndex={-1}
          aria-label={`Increase ${label.toLowerCase()}`}
          onClick={() => nudge(1)}
        >
          <Plus size={14} />
        </button>
      </div>
    </div>
  );
}
