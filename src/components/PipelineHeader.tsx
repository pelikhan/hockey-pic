import { useEffect, useId, useState } from "react";
import {
  FileDown,
  Github,
  HardDrive,
  ImagePlus,
  Images,
  Pause,
  Play,
  RotateCcw,
  Square,
  Tag,
  Users,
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
import { ActionButton } from "./ActionButton";
import { BackgroundBlurSelect } from "./BackgroundBlurSelect";
import { CopyButton } from "./CopyButton";
import { ModalDialog } from "./ModalDialog";
import { PlatformStatusBar } from "./PlatformGateModal";
import { useLatestCallback } from "./useLatestCallback";

export const GITHUB_REPO_URL = "https://github.com/pelikhan/hockey-pic";
export const PRIVACY_URL = "./privacy.html";

const MPB_SEARCH_PROMPT = `Search MPB US (https://www.mpb.com/en-us/) for these exact used items:
- Canon EOS 7D Mark II (camera body)
- Tamron SP 70–200mm f/2.8 G2 (Canon EF mount, not the original version)

For each, show the lowest-priced in-stock listing you can verify, with its price in USD, condition, and direct MPB link. If you can't verify a listing, say so and give the MPB product or search link instead. Don't guess prices or stock, and don't buy anything.`;

export interface DetectedGame {
  id: string;
  label: string;
  photoCount: number;
}

export interface PipelineHeaderProps {
  platformReport: PlatformGateReport | null;
  isCheckingPlatform?: boolean;
  phase: PipelineProgress["phase"];
  isSaving: boolean;
  /** Name of the opened folder or card, for example "EOS_DIGITAL". */
  sourceName?: string | null;
  photoCount: number;
  selectedCount: number;
  teams: ReadonlyArray<{ id: string; label?: string; teamName: string }>;
  selectedTeamId: string;
  onSelectTeam: (teamId: string) => void;
  rosterCount: number;
  /** Games found on the opened card. The picker appears when there are two or more. */
  detectedGames?: DetectedGame[];
  selectedGameId?: string;
  onSelectGame?: (gameId: string) => void;
  /** What the team wears in the shown game. "mixed" when the shown photos differ. */
  teamJersey: JerseyColor | "mixed" | null;
  onSelectTeamJersey: (jersey: JerseyColor | null) => void;
  onOpenFolder: () => void;
  onOpenLabelling?: () => void;
  onRun: () => void;
  onPause: () => void;
  onResume: () => void;
  onCancel: () => void;
  /** False until a photo has filter results. */
  canReset: boolean;
  onOpenReset: () => void;
  onOpenRoster: () => void;
  onSave: () => void;
  enhancedFolder: string | null;
  enhanceAfterRun: boolean;
  enhanceCropMode?: EnhanceCropMode;
  cropAggressiveness?: CropAggressiveness;
  backgroundBlur?: BackgroundBlurMode;
  onBackgroundBlur?: (mode: BackgroundBlurMode) => void;
  onChooseEnhancedFolder: () => void;
  onEnhanceAfterRun: (enabled: boolean) => void;
  onEnhanceCropMode?: (mode: EnhanceCropMode) => void;
  onCropAggressiveness?: (aggressiveness: CropAggressiveness) => void;
  onEnhanceNow: () => void;
  onDownloadPhotosImport: () => void;
  onOpenDiagnostics: () => void;
}

export function PipelineHeader(props: PipelineHeaderProps) {
  const { platformReport, phase, isSaving, photoCount, selectedCount, detectedGames = [] } = props;
  const publishedCommit = import.meta.env.VITE_PUBLISHED_COMMIT_SHA;
  const shortCommit = publishedCommit?.slice(0, 7);
  const githubLabel = publishedCommit
    ? `View published commit ${shortCommit} on GitHub`
    : "Source code on GitHub";
  const [showGear, setShowGear] = useState(false);
  const gearPromptId = useId();
  const gameSelectId = useId();
  const teamSelectId = useId();
  const jerseySelectId = useId();
  const finderId = useId();
  const photosId = useId();
  const enhanceId = useId();
  const enhanceCropId = useId();
  const enhanceCropAggId = useId();

  const isPaused = phase === "paused";
  const isStopped = phase === "idle" || phase === "complete" || phase === "error";
  const isActive = !isStopped;

  const fsBlocked = !platformReport
    ? "Checking this browser."
    : !platformReport.canReadWriteFilesystem
      ? "Needs the File System Access API. Open this page in Google Chrome or Microsoft Edge."
      : !platformReport.allRequiredPassed
        ? "A required system check failed. Open the system check for details."
        : null;
  const saving = isSaving ? "Wait for saving to finish." : null;
  const busy = isActive ? "Cancel the current run first." : saving;
  const openReason = fsBlocked ?? busy;
  const enhanceReason = openReason ?? (!props.enhancedFolder ? "Choose an output folder first." : null);
  const runReason = isStopped
    ? saving ?? (photoCount === 0 ? "Open a card or folder first." : null)
    : null;
  const saveReason =
    fsBlocked ??
    saving ??
    (phase === "scanning"
      ? "Wait for the folder to open."
      : selectedCount === 0
        ? "No photos are selected yet."
        : null);

  const handleShortcut = useLatestCallback((event: globalThis.KeyboardEvent) => {
    if (!event.metaKey || event.shiftKey || event.altKey || event.ctrlKey) return;
    const actions: Record<string, [string | null, () => void]> = {
      o: [openReason, props.onOpenFolder],
      r: [null, props.onOpenRoster],
      e: [saveReason, props.onSave],
    };
    const action = actions[event.key.toLowerCase()];
    if (!action) return;
    // Always claimed, so that a disabled shortcut never reloads the page.
    event.preventDefault();
    if (event.repeat || document.querySelector("dialog[open]")) return;
    if (!action[0]) action[1]();
  });

  useEffect(() => {
    window.addEventListener("keydown", handleShortcut);
    return () => window.removeEventListener("keydown", handleShortcut);
  }, [handleShortcut]);

  const primary = isStopped
    ? { label: "Run", icon: <Play size={16} />, action: props.onRun }
    : isPaused
      ? { label: "Resume", icon: <Play size={16} />, action: props.onResume }
      : { label: "Pause", icon: <Pause size={16} />, action: props.onPause };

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
          <h1>Hockey Pic Studio</h1>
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
        </div>
        <p className="muted">
          {props.sourceName ? (
            <>
              <span className="sr-only">Source: </span>
              {props.sourceName}, <span className="num">{photoCount.toLocaleString("en-US")}</span>{" "}
              photos
            </>
          ) : (
            "Insert a Canon card (EOS_DIGITAL) or choose a folder"
          )}
        </p>
        <nav className="app-header__links" aria-label="About">
          <button type="button" aria-haspopup="dialog" onClick={() => setShowGear(true)}>
            Photographic gear
          </button>
          <a href={PRIVACY_URL} target="_blank" rel="noopener noreferrer">
            Privacy
          </a>
        </nav>
        {showGear && (
          <ModalDialog title="Photographic gear" onClose={() => setShowGear(false)}>
            <p>Hockey Pic Studio’s photo ranking was optimized using hockey photos shot with:</p>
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

      <div className="app-header__picker">
        <label htmlFor={teamSelectId}>Team</label>
        <select
          id={teamSelectId}
          value={props.selectedTeamId}
          disabled={isActive}
          title={isActive ? "Cancel the current run first." : undefined}
          onChange={(event) => props.onSelectTeam(event.target.value)}
        >
          {props.teams.map((team) => (
            <option key={team.id} value={team.id} title={team.teamName}>
              {team.label ?? team.teamName}
            </option>
          ))}
        </select>
      </div>

      {detectedGames.length > 1 && (
        <div className="app-header__picker">
          <label htmlFor={gameSelectId}>Game</label>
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
                {game.label} ({game.photoCount.toLocaleString("en-US")} photos)
              </option>
            ))}
          </select>
        </div>
      )}

      {photoCount > 0 && (
        <div className="app-header__picker">
          <label htmlFor={jerseySelectId}>Our jerseys</label>
          <select
            id={jerseySelectId}
            value={props.teamJersey ?? ""}
            disabled={busy !== null}
            title={busy ?? "What your team wears in this game. The other team ranks lower."}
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
          shortcut="⌘O"
          aria-keyshortcuts="Meta+O"
          disabledReason={openReason}
          onClick={props.onOpenFolder}
          variant={photoCount === 0 ? "primary" : "default"}
        >
          Open SD Card / Folder
        </ActionButton>
        {props.onOpenLabelling && (
          <ActionButton
            icon={<Tag size={16} />}
            disabledReason={openReason}
            title="Select an eval photo suite folder to label good/bad photos directly in EXIF"
            onClick={props.onOpenLabelling}
          >
            Labelling Mode
          </ActionButton>
        )}
      </div>

      <div className="app-header__actions" role="group" aria-label="Pipeline">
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
          disabledReason={busy ?? (props.canReset ? null : "Nothing has been processed yet.")}
          onClick={props.onOpenReset}
        >
          Reset
        </ActionButton>
        <ActionButton
          icon={<ImagePlus size={16} />}
          popoverTarget={enhanceId}
          disabledReason={openReason}
          title={props.enhanceAfterRun ? `After Run, export to "${props.enhancedFolder}"` : undefined}
        >
          {props.enhanceAfterRun ? "Enhance picks: On" : "Enhance picks"}
        </ActionButton>
        <section id={enhanceId} popover="auto" className="finder-help" aria-label="Enhance picks">
          <h2>Export enhanced JPEGs</h2>
          <p>
            Auto-crop around the player, then balance rink colors and contrast on selected photos
            only. Full-size processing can take several minutes. Originals stay unchanged.
          </p>
          <p>Choose a folder outside the source. RAW-only picks use the camera’s embedded JPEG.</p>
          <p>
            <ActionButton onClick={props.onChooseEnhancedFolder} disabledReason={openReason}>
              {props.enhancedFolder ? "Change folder" : "Choose output folder"}
            </ActionButton>{" "}
            <strong>{props.enhancedFolder}</strong>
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
            <label>
              <input type="checkbox" checked={props.enhanceAfterRun} disabled={!!enhanceReason}
                onChange={(event) => props.onEnhanceAfterRun(event.target.checked)} />{" "}
              Export automatically after each Run
            </label>
          </p>
          <p>
            <ActionButton variant="primary" disabledReason={enhanceReason ?? saveReason}
              onClick={props.onEnhanceNow} popoverTarget={enhanceId} popoverTargetAction="hide">
              Export now ({selectedCount.toLocaleString("en-US")} selected)
            </ActionButton>{" "}
            <ActionButton popoverTarget={enhanceId} popoverTargetAction="hide">Close</ActionButton>
          </p>
        </section>
      </div>

      <div className="app-header__actions" role="group" aria-label="Roster and save">
        <ActionButton
          icon={<Users size={16} />}
          shortcut="⌘R"
          aria-keyshortcuts="Meta+R"
          aria-haspopup="dialog"
          onClick={props.onOpenRoster}
        >
          Roster<span className="sr-only">, {props.rosterCount} players</span>
        </ActionButton>
        <ActionButton
          icon={<FileDown size={16} />}
          shortcut="⌘E"
          aria-keyshortcuts="Meta+E"
          disabledReason={saveReason}
          title={!saveReason && isActive ? "Save the current selection. Rankings may still change." : undefined}
          onClick={props.onSave}
        >
          Save to Folder
        </ActionButton>
        {typeof navigator !== "undefined" && navigator.platform?.startsWith("Mac") && (
          <>
            <ActionButton icon={<Tag size={16} />} popoverTarget={finderId}>
              Finder Tags
            </ActionButton>
            <section id={finderId} popover="auto" className="finder-help" aria-label="Finder Tags">
              <h2>Tag selected JPEGs Red in Finder</h2>
              <p>
                Before saving, <a href="./finder-tags.swift" download>download the Mac helper</a>.
                The browser alone can only write photo metadata.
              </p>
              <p>Run this in Terminal with Apple’s Command Line Tools installed:</p>
              <code>swift ~/Downloads/finder-tags.swift</code>
              <p>
                Choose the same folder here and in the helper. Leave Terminal open while you
                use Save to Folder. Press Control-C in Terminal when you’re done.
              </p>
              <p>In Finder, switch to List view and click the Tags column to sort.</p>
              <ActionButton popoverTarget={finderId} popoverTargetAction="hide">Close</ActionButton>
            </section>
            <ActionButton icon={<Images size={16} />} popoverTarget={photosId} disabledReason={saveReason}>
              Apple Photos
            </ActionButton>
            <section id={photosId} popover="auto" className="finder-help" aria-label="Apple Photos">
              <h2>Copy picks to Apple Photos</h2>
              <p>
                In Photos → Settings → General, turn on <strong>Copy items to the Photos library</strong>.
                Enable iCloud Photos if you want Photos to sync the copies.
              </p>
              <p>
                Download the script for the current selection. Open it in Script Editor, click
                Run, then choose the same card or folder you opened here. The originals stay unchanged.
              </p>
              <ActionButton
                variant="primary"
                disabledReason={saveReason}
                onClick={props.onDownloadPhotosImport}
              >
                Download import script ({selectedCount.toLocaleString("en-US")} selected)
              </ActionButton>{" "}
              <ActionButton popoverTarget={photosId} popoverTargetAction="hide">Close</ActionButton>
            </section>
          </>
        )}
      </div>

      <PlatformStatusBar
        report={platformReport}
        isChecking={props.isCheckingPlatform}
        onOpenDiagnostics={props.onOpenDiagnostics}
      />
    </header>
  );
}
