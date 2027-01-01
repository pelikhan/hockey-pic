import { useId } from "react";
import { FolderSync, RotateCcw, Square, X } from "lucide-react";
import { describeCompletionEstimate } from "../lib/timeForecast";
import type { ImportProgress, ImportSummary } from "../lib/workspace";
import type { LogStatus } from "../lib/workspaceLog";
import { ActionButton } from "./ActionButton";

export interface WorkspaceStatusProps {
  isDisconnected: boolean;
  /** Why the workspace cannot reconnect now. */
  reconnectBlocked: string | null;
  logStatus: LogStatus;
  importProgress: ImportProgress | null;
  importSummary: ImportSummary | null;
  error: string | null;
  onReconnect: () => void;
  onRetry: () => void;
  onStop: () => void;
  onDismiss: () => void;
}

const MAX_LISTED_FILES = 5;

const count = (n: number, one: string, many: string) =>
  `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

export function describeImport(summary: ImportSummary): { title: string; notes: string[] } {
  const { photos, games, alreadyImported, failedFiles } = summary;
  const more = failedFiles.length - MAX_LISTED_FILES;
  return {
    title: (summary.stopped ? "Stopped. " : "") + (photos > 0
      ? `Imported ${count(photos, "photo", "photos")} from "${summary.source}" into ${count(games.length, "game folder", "game folders")}.`
      : `Imported no new photos from "${summary.source}".`),
    notes: [
      alreadyImported > 0 && `${count(alreadyImported, "photo was", "photos were")} already in the workspace.`,
      failedFiles.length > 0 &&
        `Could not import ${failedFiles.slice(0, MAX_LISTED_FILES).join(", ")}${more > 0 ? ` and ${more.toLocaleString("en-US")} more` : ""}. ${summary.error ?? ""}`,
      summary.stopped && "To continue, choose Import Photos again and select the same card or folder.",
    ].filter((note): note is string => Boolean(note)),
  };
}

/** Shows the photo import, and problems with saving annotations to the workspace. */
export function WorkspaceStatus(props: WorkspaceStatusProps) {
  const { isDisconnected, logStatus, importProgress, importSummary } = props;
  const id = useId();

  if (importProgress) {
    const { completed, total, currentFile, estimate } = importProgress;
    const percent = total > 0 ? Math.floor((completed / total) * 100) : undefined;
    return (
      <section className="save-status" aria-label="Import Photos">
        <p id={id} className="save-status__title num">
          {total > 0
            ? `Importing ${completed.toLocaleString("en-US")} of ${total.toLocaleString("en-US")}`
            : "Looking for photos..."}
          {completed < total && (
            <span className="save-status__estimate hint">{describeCompletionEstimate(estimate)}</span>
          )}
        </p>
        <div
          className="bar bar--large"
          role="progressbar"
          aria-labelledby={id}
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={percent}
        >
          <span style={{ inlineSize: `${percent ?? 0}%` }} />
        </div>
        <p className="save-status__file hint mono">{currentFile}</p>
        <ActionButton icon={<Square size={14} />} onClick={props.onStop}>Stop</ActionButton>
      </section>
    );
  }

  const report = props.error
    ? { title: props.error, notes: [] }
    : importSummary && describeImport(importSummary);
  const waiting = logStatus.pending > 0
    ? ` ${count(logStatus.pending, "record is", "records are")} waiting in this browser.`
    : "";
  return (
    <>
      {isDisconnected && (
        <section className="save-status save-status--fail" aria-label="Workspace">
          <p className="save-status__title">Reconnect the workspace to save your decisions in it.{waiting}</p>
          <ActionButton
            icon={<FolderSync size={16} />}
            disabledReason={props.reconnectBlocked}
            onClick={props.onReconnect}
          >
            Reconnect
          </ActionButton>
        </section>
      )}
      {!isDisconnected && logStatus.error && (
        <section className="save-status save-status--fail" aria-label="Workspace" role="alert">
          <div className="save-status__report">
            <p className="save-status__title">Could not save decisions to the workspace.{waiting}</p>
            <p>{logStatus.error}</p>
          </div>
          <ActionButton icon={<RotateCcw size={16} />} onClick={props.onRetry}>Retry</ActionButton>
        </section>
      )}
      {report && (
        <section
          className={`save-status ${props.error || importSummary?.failedFiles.length ? "save-status--fail" : "save-status--pass"}`}
          aria-label="Import Photos"
        >
          <div className="save-status__report">
            <p className="save-status__title">{report.title}</p>
            {report.notes.map((note) => <p key={note}>{note}</p>)}
          </div>
          <ActionButton icon={<X size={16} />} onClick={props.onDismiss}>Close</ActionButton>
        </section>
      )}
    </>
  );
}
