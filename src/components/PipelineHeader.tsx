import { useEffect, useId, useState } from "react";
import {
  Github,
  HardDrive,
  ImagePlus,
  Pause,
  Play,
  RotateCcw,
  Square,
} from "lucide-react";
import {
  CROP_AGGRESSIVENESS_LABELS,
  CROP_AGGRESSIVENESS_LEVELS,
  DEFAULT_CROP_AGGRESSIVENESS,
  type BackgroundBlurMode,
  type CropAggressiveness,
  type EnhanceCropMode,
  type JerseyColor,
  type PipelineProgress,
} from "../types";
import type { PlatformGateReport } from "../lib/platformGate";
import { summarizeGameJerseys } from "../lib/teamJersey";
import { ActionButton } from "./ActionButton";
import { BackgroundBlurSelect } from "./BackgroundBlurSelect";
import { CopyButton } from "./CopyButton";
import { ModalDialog } from "./ModalDialog";
import { PlatformStatusButton } from "./PlatformGateModal";
import { GITHUB_REPO_URL, ReportIssue } from "./ReportIssue";
import { useLatestCallback } from "./useLatestCallback";
import { shortcutAction, useShortcuts } from "../lib/shortcuts";
import { isTextEntry } from "./decisionGuard";

export const PRIVACY_URL = "./privacy.html";

const MPB_SEARCH_PROMPT = `Search MPB US (https://www.mpb.com/en-us/) for these exact used items:
- Canon EOS 7D Mark II (camera body)
- Tamron SP 70–200mm f/2.8 G2 (Canon EF mount, not the original version)

For each, show the lowest-priced in-stock listing you can verify, with its price in USD, condition, and direct MPB link. If you can't verify a listing, say so and give the MPB product or search link instead. Don't guess prices or stock, and don't buy anything.`;

export interface DetectedGame {
  id: string;
  label: string;
}

export interface GameJerseyOption {
  id: string;
  label: string;
  photoCount: number;
  teamJersey: JerseyColor | "mixed" | null;
}

export interface PipelineHeaderProps {
  platformReport: PlatformGateReport | null;
  isCheckingPlatform?: boolean;
  phase: PipelineProgress["phase"];
  modelFailures?: PipelineProgress["modelFailures"];
  modelLoads?: PipelineProgress["modelLoads"];
  isSaving: boolean;
  photoCount: number;
  hasSelectedFolder: boolean;
  organization: { name: string; url: string };
  /** Games found on the opened card. The picker appears when there are two or more. */
  detectedGames?: DetectedGame[];
  selectedGameId?: string;
  onSelectGame?: (gameId: string) => void;
  gamesForSelection?: ReadonlyArray<DetectedGame>;
  excludedGameIds?: ReadonlySet<string>;
  onToggleGameIncluded?: (gameId: string, included: boolean) => void;
  /** Per-game jersey settings when two or more games are detected. */
  gameJerseys?: ReadonlyArray<GameJerseyOption>;
  onSelectGameTeamJersey?: (gameId: string, jersey: JerseyColor | null) => void;
  /** What the team wears in the shown game. "mixed" when the shown photos differ. */
  teamJersey: JerseyColor | "mixed" | null;
  onSelectTeamJersey: (jersey: JerseyColor | null) => void;
  onOpenFolder: () => void;
  onOpenLabelling?: () => void;
  onOpenDiagnostics: () => void;
  onOpenDoctor?: () => void;
  doctorBlocked?: string | null;
}

export interface PipelineActionsProps extends Pick<PipelineHeaderProps, "platformReport" | "phase" | "isSaving" | "photoCount"> {
  runBlocked?: string | null;
  /** Photos that the gallery shows with its current filter; Export Photos writes these. */
  exportCount: number;
  /** Games with at least one photo in `exportCount`. */
  exportGameCount?: number;
  onRun: () => void;
  onPause: () => void;
  onResume: () => void;
  onCancel: () => void;
  /** False until a photo has filter results or operator edits. */
  canReset: boolean;
  onOpenReset: () => void;
  enhancedFolder: string | null;
  enhanceCropMode?: EnhanceCropMode;
  cropAggressiveness?: CropAggressiveness;
  backgroundBlur?: BackgroundBlurMode;
  onBackgroundBlur?: (mode: BackgroundBlurMode) => void;
  onChooseEnhancedFolder: () => void;
  onEnhanceCropMode?: (mode: EnhanceCropMode) => void;
  onCropAggressiveness?: (aggressiveness: CropAggressiveness) => void;
  /** Experimental Burst Player Identification; off by default. */
  burstIdentityEnabled?: boolean;
  onBurstIdentityChange?: (enabled: boolean) => void;
  onEnhanceNow: () => void;
}

function pipelineAvailability({ platformReport, phase, isSaving }: Pick<PipelineHeaderProps, "platformReport" | "phase" | "isSaving">) {
  const isActive = phase !== "idle" && phase !== "complete" && phase !== "error";
  const fsBlocked = !platformReport
    ? "Checking this browser."
    : !platformReport.canReadWriteFilesystem
      ? "Needs the File System Access API. Open this page in Google Chrome or Microsoft Edge."
      : !platformReport.allRequiredPassed
        ? "A required system check failed. Open the system check for details."
        : null;
  const saving = isSaving ? "Wait for saving to finish." : null;
  const busy = isActive ? "Cancel the current run first." : saving;
  return { isActive, saving, busy, folderBlocked: fsBlocked ?? busy };
}

export function PipelineHeader(props: PipelineHeaderProps) {
  const {
    platformReport,
    phase,
    photoCount,
    detectedGames = [],
    gameJerseys = [],
  } = props;
  const publishedCommit = import.meta.env.VITE_PUBLISHED_COMMIT_SHA;
  const shortCommit = publishedCommit?.slice(0, 7);
  const githubLabel = publishedCommit
    ? `View published commit ${shortCommit} on GitHub`
    : "Source code on GitHub";
  const [showGear, setShowGear] = useState(false);
  const { bindings } = useShortcuts();
  const gearPromptId = useId();
  const gameSelectId = useId();
  const jerseySelectId = useId();
  const jerseysPopoverId = useId();
  const gamesPopoverId = useId();

  const selectedGameJersey = gameJerseys.find((game) => game.id === props.selectedGameId);
  const showPerGameJerseys =
    gameJerseys.length > 1 && !selectedGameJersey && Boolean(props.onSelectGameTeamJersey);
  const perGameJerseySummary = showPerGameJerseys
    ? summarizeGameJerseys(gameJerseys.map((game) => game.teamJersey))
    : null;

  const { isActive, busy, folderBlocked } = pipelineAvailability(props);

  const handleShortcut = useLatestCallback((event: globalThis.KeyboardEvent) => {
    if (isTextEntry(event.target)) return;
    if (shortcutAction(event, bindings) !== "openFolder") return;
    // Always claimed, so that a disabled shortcut never reloads the page.
    event.preventDefault();
    if (event.repeat || document.querySelector("dialog[open]")) return;
    if (!folderBlocked) props.onOpenFolder();
  });

  useEffect(() => {
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [handleShortcut]);

  return (
    <header className="app-header">
      <a
        className="skip-link"
        href="#photo-gallery-main"
        onClick={(event) => {
          event.preventDefault();
          document.getElementById("photo-gallery-main")?.focus();
        }}
      >
        Skip to photo gallery
      </a>

      <div className="app-header__brand">
        <div className="app-header__title">
          <img src={`${import.meta.env.BASE_URL}favicon.svg`} width={24} height={24} alt="" />
          <h1>RinkRank</h1>
          <a
            className="app-header__github"
            href={publishedCommit ? `${GITHUB_REPO_URL}/commit/${publishedCommit}` : GITHUB_REPO_URL}
            target="_blank"
            rel="noopener noreferrer"
            aria-label={githubLabel}
            title={githubLabel}
          >
            <Github size={14} aria-hidden="true" />
            {shortCommit && <code>{shortCommit}</code>}
          </a>
          <PlatformStatusButton
            report={platformReport}
            isChecking={props.isCheckingPlatform}
            onOpenDiagnostics={props.onOpenDiagnostics}
          />
        </div>
        <nav className="app-header__links" aria-label="Studio links">
          {props.onOpenLabelling && (
            <ActionButton
              disabledReason={folderBlocked}
              title="Select an eval photo suite folder to label good/bad photos directly in EXIF"
              onClick={props.onOpenLabelling}
            >
              Labelling Mode
            </ActionButton>
          )}
          {props.onOpenDoctor && (
            <ActionButton
              disabledReason={props.doctorBlocked}
              title="Run browser, WebGPU, and AI model health diagnostics"
              onClick={props.onOpenDoctor}
            >
              Doctor
            </ActionButton>
          )}
          <button type="button" aria-haspopup="dialog" onClick={() => setShowGear(true)}>
            Photographic gear
          </button>
          <a href={PRIVACY_URL} target="_blank" rel="noopener noreferrer">
            Privacy
          </a>
          <ReportIssue report={platformReport} phase={phase} modelFailures={props.modelFailures} modelLoads={props.modelLoads} />
        </nav>
        {showGear && (
          <ModalDialog title="Photographic gear" onClose={() => setShowGear(false)}>
            <p>RinkRank’s photo ranking was optimized using hockey photos shot with:</p>
            <ul>
              <li>Canon EOS 7D Mark II</li>
              <li>Tamron SP 70–200mm f/2.8 G2 — Canon EF</li>
            </ul>
            <p>This setup is not required, but results will vary with other gear and shooting conditions.</p>
            <div className="field">
              <label htmlFor={gearPromptId}>Find used gear on MPB: copy this prompt into an AI agent that can browse the web.</label>
              <textarea id={gearPromptId} rows={8} readOnly value={MPB_SEARCH_PROMPT} />
              <CopyButton value={MPB_SEARCH_PROMPT} label="Copy prompt" />
            </div>
          </ModalDialog>
        )}
      </div>

      <div className="app-header__organization">
        <span className="sr-only">Organization</span>
        <a href={props.organization.url} target="_blank" rel="noreferrer">{props.organization.name}</a>
      </div>

      {detectedGames.length > 1 && (
        <div className="app-header__picker">
          <label className="sr-only" htmlFor={gameSelectId}>Game</label>
          <select
            id={gameSelectId}
            value={props.selectedGameId ?? ""}
            disabled={isActive || !props.onSelectGame}
            onChange={(event) => props.onSelectGame?.(event.target.value)}
          >
            {props.selectedGameId === undefined && (
              <option value="" disabled>
                Choose a game
              </option>
            )}
            {detectedGames.map((game) => (
              <option key={game.id} value={game.id}>
                {game.label}
              </option>
            ))}
          </select>
        </div>
      )}

      {props.gamesForSelection && props.gamesForSelection.length > 1 && props.onToggleGameIncluded && (
        <div className="app-header__picker">
          <ActionButton popoverTarget={gamesPopoverId} disabledReason={busy}>
            Games: {props.gamesForSelection.length - (props.excludedGameIds?.size ?? 0)} of {props.gamesForSelection.length}
          </ActionButton>
          <section id={gamesPopoverId} popover="auto" className="finder-help jersey-popover" aria-label="Select games">
            <h2>Select games</h2>
            <p className="muted">Unchecked games are ignored until selected again.</p>
            <div className="jersey-popover__list">
              {props.gamesForSelection.map((game) => (
                <label key={game.id} className="game-inclusion">
                  <input
                    type="checkbox"
                    checked={!props.excludedGameIds?.has(game.id)}
                    disabled={busy !== null}
                    onChange={(event) => props.onToggleGameIncluded?.(game.id, event.target.checked)}
                  />
                  {game.label}
                </label>
              ))}
            </div>
          </section>
        </div>
      )}

      {photoCount > 0 && showPerGameJerseys && (
        <div className="app-header__picker">
          <ActionButton
            popoverTarget={jerseysPopoverId}
            disabledReason={busy}
            title={busy ?? "Set what your organization wears in each game. The other team ranks lower."}
          >
            Our jerseys: {perGameJerseySummary}
          </ActionButton>
          <section
            id={jerseysPopoverId}
            popover="auto"
            className="finder-help jersey-popover"
            aria-label="Our jerseys by game"
          >
            <h2>Our jerseys by game</h2>
            <p className="muted">
              Choose what your organization wears in each game. The other team ranks lower.
            </p>
            <ul className="jersey-popover__list">
              {gameJerseys.map((game) => {
                const rowSelectId = `${jerseysPopoverId}-${game.id}`;
                return (
                  <li key={game.id} className="jersey-popover__row">
                    <label htmlFor={rowSelectId}>{game.label}</label>
                    <select
                      id={rowSelectId}
                      value={game.teamJersey ?? ""}
                      disabled={busy !== null}
                      onChange={(event) =>
                        props.onSelectGameTeamJersey?.(
                          game.id,
                          (event.target.value || null) as JerseyColor | null,
                        )
                      }
                    >
                      {game.teamJersey === "mixed" && (
                        <option value="mixed" disabled>
                          Varies
                        </option>
                      )}
                      <option value="">Not set</option>
                      <option value="white">White</option>
                      <option value="color">Color</option>
                    </select>
                  </li>
                );
              })}
            </ul>
            <div className="jersey-popover__bulk">
              <span className="muted">Set all games:</span>
              <div className="button-row">
                <ActionButton
                  className="button--small"
                  disabledReason={busy}
                  onClick={() => props.onSelectTeamJersey("white")}
                >
                  White
                </ActionButton>
                <ActionButton
                  className="button--small"
                  disabledReason={busy}
                  onClick={() => props.onSelectTeamJersey("color")}
                >
                  Color
                </ActionButton>
                <ActionButton
                  className="button--small"
                  disabledReason={busy}
                  onClick={() => props.onSelectTeamJersey(null)}
                >
                  Not set
                </ActionButton>
              </div>
            </div>
            <p>
              <ActionButton popoverTarget={jerseysPopoverId} popoverTargetAction="hide">
                Close
              </ActionButton>
            </p>
          </section>
        </div>
      )}

      {photoCount > 0 && !showPerGameJerseys && (
        <div className="app-header__picker">
          <label className="sr-only" htmlFor={jerseySelectId}>Our jerseys</label>
          <select
            id={jerseySelectId}
            value={props.teamJersey ?? ""}
            disabled={busy !== null}
            title={
              busy ??
              (selectedGameJersey
                ? `What your organization wears in ${selectedGameJersey.label}. The other team ranks lower.`
                : "What your organization wears in this game. The other team ranks lower.")
            }
            onChange={(event) =>
              props.onSelectTeamJersey((event.target.value || null) as JerseyColor | null)
            }
          >
            {props.teamJersey === "mixed" && (
              <option value="mixed" disabled>
                Varies
              </option>
            )}
            <option value="">Not set</option>
            <option value="white">White</option>
            <option value="color">Color</option>
          </select>
        </div>
      )}

      <div className="app-header__actions" role="group" aria-label="Source">
        <ActionButton
          icon={<HardDrive size={16} />}
          iconOnly={props.hasSelectedFolder}
          aria-label="Open SD Card / Folder"
          action="openFolder"
          disabledReason={folderBlocked}
          onClick={props.onOpenFolder}
          variant={props.hasSelectedFolder ? "default" : "primary"}
        >
          Open SD Card / Folder
        </ActionButton>
      </div>
    </header>
  );
}

export function PipelineActions(props: PipelineActionsProps) {
  const { phase, isSaving, photoCount, exportCount, exportGameCount = 1 } = props;
  const { isActive, busy, saving, folderBlocked } = pipelineAvailability(props);
  const exportPhotos = `${exportCount.toLocaleString("en-US")} ${exportCount === 1 ? "photo" : "photos"}`;
  const enhanceId = useId();
  const enhanceCropId = useId();
  const enhanceCropAggId = useId();
  const burstIdentityHintId = useId();
  const runReason = isActive ? null : saving ??
    (photoCount === 0 ? "Open a card or folder first." : props.runBlocked);
  const exportReason = folderBlocked ??
    (!props.enhancedFolder ? "Choose an output folder first." :
      exportCount === 0 ? "The gallery shows no photos. Change the filter first." : null);
  const primary = !isActive
    ? { label: "Run", icon: <Play size={16} />, action: props.onRun }
    : phase === "paused"
      ? { label: "Resume", icon: <Play size={16} />, action: props.onResume }
      : { label: "Pause", icon: <Pause size={16} />, action: props.onPause };

  return (
    <div className="funnel__actions">
      <div className="button-row" role="group" aria-label="Pipeline">
        <ActionButton
          variant={photoCount > 0 ? "primary" : "default"}
          icon={primary.icon}
          disabledReason={runReason}
          onClick={primary.action}
        >
          {primary.label}
        </ActionButton>
        <ActionButton
          icon={<Square size={14} />}
          disabledReason={isActive ? null : "Nothing is running."}
          onClick={props.onCancel}
        >
          Cancel
        </ActionButton>
        <ActionButton
          icon={<RotateCcw size={14} />}
          aria-haspopup="dialog"
          disabledReason={busy ?? (props.canReset ? null : "Nothing to reset yet.")}
          onClick={props.onOpenReset}
        >
          Reset
        </ActionButton>
      </div>

      {props.onBurstIdentityChange && (
        <label
          className="game-inclusion"
          title={busy ?? "Shadow suggestions only. Ranking, tags and exports do not change."}
        >
          <input
            type="checkbox"
            checked={Boolean(props.burstIdentityEnabled)}
            disabled={busy !== null}
            aria-describedby={burstIdentityHintId}
            onChange={(event) => props.onBurstIdentityChange?.(event.target.checked)}
          />
          Read jerseys in bursts (experimental)
          <span id={burstIdentityHintId} className="sr-only">
            After Player Sharp, reads jersey numbers on a few clear frames of each burst with a local
            WebGPU model and learns this game&apos;s numbers. Suggestions are kept for evaluation only and
            do not change ranking, tags or exports.
          </span>
        </label>
      )}

      <div className="button-row" role="group" aria-label="Save">
        <ActionButton
          icon={<ImagePlus size={16} />}
          popoverTarget={enhanceId}
          disabledReason={folderBlocked}
        >
          Export Photos
        </ActionButton>
        <section id={enhanceId} popover="auto" className="finder-help" aria-label="Export Photos">
          <h2>Export Photos</h2>
          <p>
            Saves edited copies of the {exportPhotos} shown in the gallery
            {exportGameCount > 1 ? ` from ${exportGameCount} games` : ""}: cropped around the player,
            with rink colors and contrast balanced. Change the gallery filter to export other photos.
            Originals stay unchanged. Full-size processing can take several minutes.
          </p>
          <p className="field">
            <span className="field__label">Output folder</span>
            <span>
              <ActionButton onClick={props.onChooseEnhancedFolder} disabledReason={folderBlocked}>
                {props.enhancedFolder ? "Change folder" : "Choose output folder"}
              </ActionButton>{" "}
              <strong>{props.enhancedFolder ?? "None chosen"}</strong>
            </span>
          </p>
          <p>
            Choose a folder outside the source.{" "}
            {exportGameCount > 1
              ? "Each game's picks go into their own subfolder, named by the game's start time (for example 2026-01-17_18-30-00). "
              : ""}
            RAW-only picks use the camera’s embedded JPEG.
          </p>
          {props.onEnhanceCropMode && (
            <p className="field">
              <label htmlFor={enhanceCropId}>Auto-crop</label>
              <select
                id={enhanceCropId}
                value={props.enhanceCropMode ?? "original"}
                disabled={isSaving}
                onChange={(event) =>
                  props.onEnhanceCropMode?.(event.target.value as EnhanceCropMode)
                }
              >
                <option value="original">Player crop (keep original ratio)</option>
                <option value="adaptive">Allow portrait (best landscape or Instagram 4:5)</option>
                <option value="none">Off (full frame only)</option>
              </select>
            </p>
          )}
          {props.onCropAggressiveness && (
            <p className="field">
              <label htmlFor={enhanceCropAggId}>Crop aggressiveness</label>
              <select
                id={enhanceCropAggId}
                value={props.cropAggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS}
                disabled={isSaving || props.enhanceCropMode === "none"}
                onChange={(event) =>
                  props.onCropAggressiveness?.(event.target.value as CropAggressiveness)
                }
              >
                {CROP_AGGRESSIVENESS_LEVELS.map((level) => (
                  <option key={level} value={level}>
                    {CROP_AGGRESSIVENESS_LABELS[level]}
                  </option>
                ))}
              </select>
            </p>
          )}
          {props.onBackgroundBlur && (
            <BackgroundBlurSelect
              value={props.backgroundBlur ?? "off"}
              disabled={isSaving}
              onChange={props.onBackgroundBlur}
            />
          )}
          <p>
            <ActionButton variant="primary" disabledReason={exportReason}
              onClick={props.onEnhanceNow} popoverTarget={enhanceId} popoverTargetAction="hide">
              Export now ({exportPhotos}
              {exportGameCount > 1 ? `, ${exportGameCount} games` : ""})
            </ActionButton>{" "}
            <ActionButton popoverTarget={enhanceId} popoverTargetAction="hide">Close</ActionButton>
          </p>
        </section>
      </div>
    </div>
  );
}
