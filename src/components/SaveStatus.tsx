import { useId } from "react";
import { Square, X } from "lucide-react";
import type { SaveProgress, SaveSummary } from "../types";
import { formatClock, formatForecast } from "../lib/timeForecast";
import { ActionButton } from "./ActionButton";

export interface SaveStatusProps {
  /** Non-null while files are being written. */
  progress: SaveProgress | null;
  summary: SaveSummary | null;
  /** Why saving could not start. */
  error: string | null;
  onStop: () => void;
  onDismiss: () => void;
}

const MAX_LISTED_FILES = 5;

const count = (n: number, one: string, many: string) =>
  `${n.toLocaleString("en-US")} ${n === 1 ? one : many}`;

function describeEstimate(estimate: SaveProgress["estimate"]): string {
  if (!estimate) return "Estimating finish time...";
  const { secondsLeft, finishAtMs } = estimate;
  const short = secondsLeft < 60;
  const duration = short ? `${secondsLeft} sec` : formatForecast(secondsLeft);
  return `About ${duration} left · Finish around ${formatClock(finishAtMs, short)}`;
}

export function describeSave(summary: SaveSummary): { title: string; notes: string[] } {
  const { saved, unchanged, skippedNoJpeg, skippedOtherEdits, failedFiles } = summary;
  const names = failedFiles.slice(0, MAX_LISTED_FILES).join(", ");
  const more = failedFiles.length - MAX_LISTED_FILES;
  return {
    title: (summary.stopped ? "Stopped. " : "") + (summary.enhancedFolder
      ? `Saved ${count(saved, "enhanced JPEG", "enhanced JPEGs")} to "${summary.enhancedFolder}".`
      : `Saved ${count(saved, "photo", "photos")}.`),
    notes: [
      summary.enhancedFolder &&
        summary.cropped !== undefined &&
        summary.cropped > 0 &&
        `Auto-cropped ${count(summary.cropped, "photo", "photos")} around the player.`,
      summary.finderTagged !== undefined &&
        `Finder: ${count(summary.finderTagged, "selected photo has", "selected photos have")} the Red tag.`,
      summary.finderError,
      unchanged > 0 && `${count(unchanged, "photo was", "photos were")} already up to date.`,
      skippedNoJpeg > 0 &&
        `${count(skippedNoJpeg, "photo has", "photos have")} no JPEG, so nothing was saved for ${skippedNoJpeg === 1 ? "it" : "them"}.`,
      skippedOtherEdits > 0 &&
        `${count(skippedOtherEdits, "photo was", "photos were")} skipped to keep edits from another app.`,
      failedFiles.length > 0 &&
        `Could not save ${names}${more > 0 ? ` and ${more.toLocaleString("en-US")} more` : ""}.`,
      summary.error,
    ].filter((note): note is string => Boolean(note)),
  };
}

/** Shows saving in the page, so that the operator can keep choosing photos. */
export function SaveStatus({ progress, summary, error, onStop, onDismiss }: SaveStatusProps) {
  const id = useId();

  if (progress) {
    const { completed, total, currentFile, estimate } = progress;
    const percent = total > 0 ? Math.floor((completed / total) * 100) : 0;
    return (
      <section className="save-status" aria-label={progress.enhancedFolder ? "Enhance picks" : "Save to Folder"}>
        <p id={id} className="save-status__title num">
          {progress.enhancedFolder ? "Enhancing" : "Saving"} {completed.toLocaleString("en-US")} of {total.toLocaleString("en-US")}
          {completed < total && (
            <span className="save-status__estimate hint">{describeEstimate(estimate)}</span>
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
          <span style={{ inlineSize: `${percent}%` }} />
        </div>
        <p className="save-status__file hint mono">{currentFile}</p>
        <ActionButton icon={<Square size={14} />} onClick={onStop}>
          Stop
        </ActionButton>
      </section>
    );
  }

  const report = error ? { title: error, notes: [] } : summary && describeSave(summary);
  if (!report) return null;
  const hasFailed = Boolean(error || summary?.failedFiles.length || summary?.finderError);
  const savedMetadata = summary && !summary.enhancedFolder && summary.saved + summary.unchanged > 0;
  const showHelper = savedMetadata &&
    summary.finderTagged === undefined && !summary.finderError &&
    typeof navigator !== "undefined" && navigator.platform?.startsWith("Mac");
  return (
    <section
      className={`save-status ${hasFailed ? "save-status--fail" : "save-status--pass"}`}
      aria-label={summary?.enhancedFolder ? "Enhance picks" : "Save to Folder"}
    >
      <div className="save-status__report">
        <p className="save-status__title">{report.title}</p>
        {report.notes.map((note) => (
          <p key={note}>{note}</p>
        ))}
        {showHelper && <p>No Finder tags added. Open Finder Tags to set up the Mac helper, then save again.</p>}
        {savedMetadata ? (
          <p>In Finder, search the source folder for the Selected-Top-200 keyword. Sort by Date Modified to see recently saved files, not rank.</p>
        ) : null}
      </div>
      <ActionButton icon={<X size={16} />} onClick={onDismiss}>
        Close
      </ActionButton>
    </section>
  );
}
