import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import {
  FileDown,
  HardDrive,
  Pause,
  Play,
  Settings2,
  Sparkles,
  Square,
  Users,
} from "lucide-react";
import type { InferenceBackendMode, PipelineConfig, PipelineProgress } from "../types";
import type { PlatformGateReport } from "../lib/platformGate";
import { ActionButton } from "./ActionButton";
import { validateLoopbackUrl } from "./loopbackUrl";
import { PlatformStatusBar } from "./PlatformGateModal";
import { useLatestCallback } from "./useLatestCallback";

export interface DetectedGame {
  id: string;
  label: string;
  photoCount: number;
}

export interface PipelineHeaderProps {
  platformReport: PlatformGateReport | null;
  isCheckingPlatform?: boolean;
  phase: PipelineProgress["phase"];
  /** Name of the opened folder or card, for example "EOS_DIGITAL". */
  sourceName?: string | null;
  photoCount: number;
  selectedCount: number;
  rosterCount: number;
  pipelineConfig: PipelineConfig;
  /** Games found on the opened card. The picker appears when there are two or more. */
  detectedGames?: DetectedGame[];
  selectedGameId?: string;
  onSelectGame?: (gameId: string) => void;
  onOpenFolder: () => void;
  onLoadDemo: () => void;
  onRun: () => void;
  onPause: () => void;
  onResume: () => void;
  onCancel: () => void;
  onOpenRoster: () => void;
  onOpenExport: () => void;
  onPipelineConfigChange: (patch: Partial<PipelineConfig>) => void;
  onOpenDiagnostics: () => void;
}

export function PipelineHeader(props: PipelineHeaderProps) {
  const { platformReport, phase, photoCount, selectedCount, detectedGames = [] } = props;
  const gameSelectId = useId();

  const isPaused = phase === "paused";
  const isStopped = phase === "idle" || phase === "complete" || phase === "error";
  const isActive = !isStopped;

  const fsBlocked = !platformReport
    ? "Checking this browser."
    : !platformReport.canReadWriteFilesystem
      ? "Needs the File System Access API. Open this page in Google Chrome on macOS."
      : !platformReport.allRequiredPassed
        ? "A required system check failed. Open the system check for details."
        : null;
  const busy = isActive ? "Cancel the current run first." : null;
  const openReason = fsBlocked ?? busy;
  const runReason = isStopped && photoCount === 0 ? "Open a card or folder first." : null;
  const exportReason =
    fsBlocked ??
    (isActive && !isPaused
      ? "Wait for the run to finish, or pause it."
      : selectedCount === 0
        ? "No photos are selected yet."
        : null);

  const handleShortcut = useLatestCallback((event: globalThis.KeyboardEvent) => {
    if (!event.metaKey || event.shiftKey || event.altKey || event.ctrlKey) return;
    const actions: Record<string, [string | null, () => void]> = {
      o: [openReason, props.onOpenFolder],
      r: [null, props.onOpenRoster],
      e: [exportReason, props.onOpenExport],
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
      <a className="skip-link" href="#photo-gallery-main">
        Skip to photo gallery
      </a>

      <div className="app-header__brand">
        <h1>Hockey Pic Studio</h1>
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
      </div>

      {detectedGames.length > 1 && (
        <div className="app-header__game">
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
        <ActionButton
          icon={<Sparkles size={16} />}
          disabledReason={busy}
          onClick={props.onLoadDemo}
        >
          Load Demo Batch
        </ActionButton>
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
      </div>

      <div className="app-header__actions" role="group" aria-label="Roster and export">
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
          aria-haspopup="dialog"
          disabledReason={exportReason}
          onClick={props.onOpenExport}
        >
          Write to Finder
        </ActionButton>
        <InferenceSettings
          config={props.pipelineConfig}
          disabled={isActive}
          onApply={props.onPipelineConfigChange}
        />
      </div>

      <PlatformStatusBar
        report={platformReport}
        isChecking={props.isCheckingPlatform}
        onOpenDiagnostics={props.onOpenDiagnostics}
      />
    </header>
  );
}

const INFERENCE_MODES: Array<{ value: InferenceBackendMode; label: string }> = [
  { value: "webgpu_full", label: "WebGPU, full (reads jerseys in Chrome)" },
  { value: "webgpu_fast", label: "WebGPU, fast (no jersey reading)" },
  { value: "webgpu_plus_omlx", label: "WebGPU + loopback VLM" },
];

function InferenceSettings({
  config,
  disabled,
  onApply,
}: {
  config: PipelineConfig;
  disabled: boolean;
  onApply: (patch: Partial<PipelineConfig>) => void;
}) {
  const id = useId();
  const popoverRef = useRef<HTMLDivElement>(null);
  const urlRef = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState(config);
  const [urlError, setUrlError] = useState<string | null>(null);

  const patch = (next: Partial<PipelineConfig>) => setDraft((prev) => ({ ...prev, ...next }));

  const submit = (event: FormEvent) => {
    event.preventDefault();
    const error = validateLoopbackUrl(draft.loopbackBaseUrl);
    setUrlError(error);
    if (error) {
      urlRef.current?.focus();
      return;
    }
    onApply({
      inferenceMode: draft.inferenceMode,
      loopbackBaseUrl: draft.loopbackBaseUrl.trim(),
      loopbackModel: draft.loopbackModel.trim(),
      loopbackOcrModel: draft.loopbackOcrModel.trim(),
      loopbackApiKey: draft.loopbackApiKey.trim(),
    });
    popoverRef.current?.hidePopover();
  };

  return (
    <>
      <button type="button" className="button button--default" popoverTarget={`${id}-panel`}>
        <Settings2 size={16} />
        <span>Loopback VLM</span>
      </button>
      <div
        ref={popoverRef}
        id={`${id}-panel`}
        popover="auto"
        role="dialog"
        aria-labelledby={`${id}-title`}
        className="popover"
        onToggle={(event) => {
          if (event.newState !== "open") return;
          setDraft(config);
          setUrlError(null);
        }}
      >
        <form onSubmit={submit} noValidate className="stack">
          <h2 id={`${id}-title`} className="popover__title">
            Vision model
          </h2>
          <div className="field">
            <label htmlFor={`${id}-mode`}>Inference stack</label>
            <select
              id={`${id}-mode`}
              autoFocus
              value={draft.inferenceMode}
              onChange={(e) =>
                patch({ inferenceMode: e.target.value as InferenceBackendMode })
              }
            >
              {INFERENCE_MODES.map((mode) => (
                <option key={mode.value} value={mode.value}>
                  {mode.label}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor={`${id}-url`}>Loopback URL</label>
            <input
              ref={urlRef}
              id={`${id}-url`}
              type="url"
              className="mono"
              spellCheck={false}
              value={draft.loopbackBaseUrl}
              aria-invalid={urlError ? true : undefined}
              aria-describedby={`${id}-url-hint ${id}-url-error`}
              onChange={(e) => patch({ loopbackBaseUrl: e.target.value })}
            />
            <p id={`${id}-url-hint`} className="hint">
              Only 127.0.0.1 or localhost. Chrome may ask to allow local network access.
            </p>
            <p id={`${id}-url-error`} className="field__error" role="alert">
              {urlError}
            </p>
          </div>
          <div className="field">
            <label htmlFor={`${id}-model`}>Vision model name</label>
            <input
              id={`${id}-model`}
              type="text"
              className="mono"
              spellCheck={false}
              value={draft.loopbackModel}
              onChange={(e) => patch({ loopbackModel: e.target.value })}
            />
          </div>
          <div className="field">
            <label htmlFor={`${id}-ocr`}>Jersey OCR model name</label>
            <input
              id={`${id}-ocr`}
              type="text"
              className="mono"
              spellCheck={false}
              value={draft.loopbackOcrModel}
              onChange={(e) => patch({ loopbackOcrModel: e.target.value })}
            />
          </div>
          <div className="field">
            <label htmlFor={`${id}-key`}>API key (optional)</label>
            <input
              id={`${id}-key`}
              type="password"
              autoComplete="off"
              value={draft.loopbackApiKey}
              onChange={(e) => patch({ loopbackApiKey: e.target.value })}
            />
          </div>
          <div className="button-row button-row--end">
            <button
              type="button"
              className="button button--default"
              popoverTarget={`${id}-panel`}
              popoverTargetAction="hide"
            >
              Close
            </button>
            <ActionButton
              type="submit"
              variant="primary"
              disabledReason={disabled ? "Cancel the current run first." : null}
            >
              Apply
            </ActionButton>
          </div>
        </form>
      </div>
    </>
  );
}
