import { useId, useState } from "react";
import { FileDown } from "lucide-react";
import {
  DEFAULT_EXPORT_OPTIONS,
  type ExportOptions,
  type ExportScope,
  type ExportSummary,
  type FinderWriteMode,
  type PhotoRecord,
} from "../types";
import { ActionButton } from "./ActionButton";
import { ModalDialog } from "./ModalDialog";
import { resolvePhotoPlayer } from "./photoPresentation";

export interface ExportProgress {
  completed: number;
  total: number;
  currentFile?: string;
}

export interface ExportModalProps {
  selectedCount: number;
  /** All ranked photos, for the "every ranked photo" scope. */
  rankedCount: number;
  /** Photo used for the Finder name preview, normally the top selection. */
  samplePhoto?: PhotoRecord | null;
  /** Pass the exporter's own naming function so the preview cannot drift from it. */
  buildFileName?: (photo: PhotoRecord, options: ExportOptions) => string;
  initialOptions?: ExportOptions;
  /** From `PlatformGateReport.canReadWriteFilesystem`. */
  canWriteFilesystem: boolean;
  /** Non-null while files are being written. */
  progress: ExportProgress | null;
  summary: ExportSummary | null;
  error: string | null;
  onExport: (options: ExportOptions) => void;
  onCancelExport?: () => void;
  onClose: () => void;
}

const MODES: Array<{ value: FinderWriteMode; label: string; hint: string }> = [
  {
    value: "organized_folder",
    label: "Ranked and by-player folders",
    hint: "Creates 01_Top-200_Ranked and 02_By-Player in a folder you choose.",
  },
  {
    value: "flat_ranked",
    label: "One ranked folder",
    hint: "Writes every photo to one folder. Finder sorts them by rank.",
  },
  {
    value: "in_place_subfolder",
    label: "Subfolders in the opened folder",
    hint: "Adds Selected-Top-200 and By-Player next to the originals.",
  },
  {
    value: "in_place_rename",
    label: "Update metadata in place",
    hint: "Patches XMP metadata directly inside original files via Browser File System APIs without full rewrites.",
  },
];

const SCOPES: Array<{ value: ExportScope; label: string }> = [
  { value: "selected_only", label: "Selected photos" },
  { value: "selected_plus_alternates", label: "Selected photos and alternates" },
  { value: "all_ranked", label: "Every ranked photo" },
];

/** Mirrors the naming in the README; used when `buildFileName` is not provided. */
export function previewFileName(
  photo: PhotoRecord | null | undefined,
  options: Pick<ExportOptions, "writeMode" | "renameWithRankAndPlayer">,
): string {
  const player = photo ? resolvePhotoPlayer(photo) : null;
  const jersey = photo ? player?.jerseyNumber : "14";
  const name = photo ? player?.playerName : "Maya Chen";
  const original = photo?.fileName ?? "IMG_4012.JPG";
  const rank = String(photo?.selectionRank ?? photo?.globalRank ?? 1).padStart(4, "0");
  const score = String(Math.round(photo?.finalScore ?? 96)).padStart(2, "0");

  if (!options.renameWithRankAndPlayer) return original;
  if (options.writeMode === "in_place_rename") {
    return `[R${rank}_S${score}${jersey ? `_#${jersey}` : ""}]_${original}`;
  }
  const who = jersey ? `#${jersey}${name ? `-${name.trim().replace(/\s+/g, "-")}` : ""}` : null;
  return [`R${rank}`, `S${score}`, who, original].filter(Boolean).join("_");
}

export function ExportModal({
  selectedCount,
  rankedCount,
  samplePhoto = null,
  buildFileName,
  initialOptions = DEFAULT_EXPORT_OPTIONS,
  canWriteFilesystem,
  progress,
  summary,
  error,
  onExport,
  onCancelExport,
  onClose,
}: ExportModalProps) {
  const id = useId();
  const [options, setOptions] = useState(initialOptions);
  const [confirmedRename, setConfirmedRename] = useState(false);
  const patch = (next: Partial<ExportOptions>) => setOptions((prev) => ({ ...prev, ...next }));

  const isWriting = progress !== null;
  const renamesOriginals = options.writeMode === "in_place_rename";
  const percent =
    progress && progress.total > 0
      ? Math.round((progress.completed / progress.total) * 100)
      : 0;
  const fileName =
    samplePhoto && buildFileName
      ? buildFileName(samplePhoto, options)
      : previewFileName(samplePhoto, options);

  const blocked = isWriting
    ? "Files are being written."
    : !canWriteFilesystem
      ? "Needs the File System Access API. Open this page in Google Chrome or Microsoft Edge."
      : !renamesOriginals && !options.includeJpeg && !options.includeRaw
        ? "Choose JPEG, RAW, or both."
        : renamesOriginals &&
            !options.embedXmpInJpeg &&
            !options.writeXmpSidecars &&
            !options.renameWithRankAndPlayer &&
            !options.writeCsvManifest
          ? "Choose XMP metadata tags, sidecars, or Finder renaming."
          : renamesOriginals && !confirmedRename
            ? "Confirm that the originals may be changed."
            : null;

  const toggles: Array<{
    key: keyof ExportOptions & `${string}`;
    label: string;
    hint?: string;
    unavailable?: boolean;
  }> = [
    {
      key: "includeJpeg",
      label: "JPEG files",
      hint: "RAW-only photos use the camera’s embedded preview.",
      unavailable: renamesOriginals,
    },
    {
      key: "includeRaw",
      label: "RAW originals (.CR3 and .CR2)",
      hint: "Copies the paired RAW file. This needs much more space.",
      unavailable: renamesOriginals,
    },
    {
      key: "embedXmpInJpeg",
      label: "Embed XMP tags in JPEGs",
      hint: "Updates XMP rating, player, and rank metadata in place without rewriting or recompressing image pixels.",
      unavailable: !options.includeJpeg && !renamesOriginals,
    },
    { key: "writeXmpSidecars", label: "XMP sidecar files (.xmp)" },
    {
      key: "createByPlayerFolders",
      label: "By-player folders",
      unavailable: renamesOriginals || options.writeMode === "flat_ranked",
    },
    {
      key: "renameWithRankAndPlayer",
      label: "Start file names with rank, score, and player",
      hint: renamesOriginals
        ? "Uses FileSystemFileHandle.move() when supported; uncheck to update XMP metadata only."
        : undefined,
    },
    { key: "writeCsvManifest", label: "Ranked manifest (.csv)" },
  ];

  // Renaming in place has its own fixed file handling, so these do not apply.
  const shownToggles = renamesOriginals ? toggles.filter((t) => !t.unavailable) : toggles;

  return (
    <ModalDialog
      className="sheet--export"
      title="Save to Drive"
      description="Choose where the photos go and what is written with them."
      onClose={isWriting ? undefined : onClose}
      alertMessage={error ?? ""}
      statusMessage={
        summary
          ? `Finished. ${summary.exportedPhotos} photos written to ${summary.destinationName}.`
          : isWriting
            ? "Writing files."
            : ""
      }
      notice={
        (progress || error || summary) && (
          <>
          {progress && (
            <div className="stack">
              <p id={`${id}-progress`} className="num">
                Writing {progress.completed.toLocaleString("en-US")} of{" "}
                {progress.total.toLocaleString("en-US")}
              </p>
              <div
                className="bar bar--large"
                role="progressbar"
                aria-labelledby={`${id}-progress`}
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={percent}
              >
                <span style={{ inlineSize: `${percent}%` }} />
              </div>
              <p className="hint mono">{progress.currentFile}</p>
            </div>
          )}
          {error && <p className="notice notice--fail">{error}</p>}
          {summary && !isWriting && (
            <section className="notice notice--pass" aria-labelledby={`${id}-report`}>
              <h3 id={`${id}-report`}>Written to {summary.destinationName}</h3>
              <dl className="facts num">
                <dt>Photos</dt>
                <dd>{summary.exportedPhotos}</dd>
                <dt>Files copied</dt>
                <dd>{summary.copiedFiles}</dd>
                <dt>JPEGs tagged</dt>
                <dd>{summary.modifiedJpegs}</dd>
                <dt>XMP sidecars</dt>
                <dd>{summary.sidecarsWritten}</dd>
                <dt>By-player files</dt>
                <dd>{summary.byPlayerFilesWritten}</dd>
                <dt>Manifest</dt>
                <dd>{summary.manifestWritten ? "Written" : "Not written"}</dd>
              </dl>
            </section>
          )}
          </>
        )
      }
      footer={
        <>
          {isWriting ? (
            onCancelExport && <ActionButton onClick={onCancelExport}>Stop Writing</ActionButton>
          ) : (
            <ActionButton onClick={onClose}>{summary ? "Done" : "Cancel"}</ActionButton>
          )}
          <ActionButton
            variant={renamesOriginals ? "danger" : "primary"}
            icon={<FileDown size={16} />}
            disabledReason={blocked}
            onClick={() => onExport(options)}
          >
            {renamesOriginals
              ? "Change Originals"
              : options.writeMode === "in_place_subfolder"
                ? "Write Files"
                : "Choose Folder and Write"}
          </ActionButton>
        </>
      }
    >
      {!isWriting && (
        <>
          <fieldset>
            <legend>Destination</legend>
            <div className="radio-cards">
              {MODES.map(({ value, label, hint }) => (
                <label key={value} className="radio-card">
                  <input
                    type="radio"
                    name={`${id}-mode`}
                    value={value}
                    checked={options.writeMode === value}
                    aria-describedby={`${id}-${value}`}
                    onChange={() => {
                      patch({ writeMode: value });
                      setConfirmedRename(false);
                    }}
                  />
                  <span>
                    <span className="radio-card__label">{label}</span>
                    <span id={`${id}-${value}`} className="hint">
                      {hint}
                    </span>
                  </span>
                </label>
              ))}
            </div>
            {renamesOriginals && (
              <label className="check check--danger">
                <input
                  type="checkbox"
                  checked={confirmedRename}
                  onChange={(e) => setConfirmedRename(e.target.checked)}
                />
                <span>
                  I have a backup. Change and rename the original files, not copies of them.
                </span>
              </label>
            )}
          </fieldset>

          <fieldset>
            <legend>Photos</legend>
            {SCOPES.map(({ value, label }) => (
              <label key={value} className="check">
                <input
                  type="radio"
                  name={`${id}-scope`}
                  value={value}
                  checked={options.exportScope === value}
                  onChange={() => patch({ exportScope: value })}
                />
                <span>
                  {label}
                  {value !== "selected_plus_alternates" && (
                    <span className="muted num">
                      {" "}
                      ({(value === "selected_only" ? selectedCount : rankedCount).toLocaleString(
                        "en-US",
                      )})
                    </span>
                  )}
                </span>
              </label>
            ))}
          </fieldset>

          <fieldset>
            <legend>Files and tags</legend>
            {shownToggles.map(({ key, label, hint, unavailable }) => (
              <label key={key} className="check">
                <input
                  type="checkbox"
                  checked={Boolean(options[key]) && !unavailable}
                  disabled={unavailable}
                  aria-describedby={hint ? `${id}-${key}` : undefined}
                  onChange={(e) => patch({ [key]: e.target.checked })}
                />
                <span>
                  {label}
                  {hint && (
                    <span id={`${id}-${key}`} className="hint">
                      {hint}
                    </span>
                  )}
                </span>
              </label>
            ))}
          </fieldset>
        </>
      )}

      <div className="finder-preview">
        <h3>Name in Finder</h3>
        <code>{fileName}</code>
      </div>
    </ModalDialog>
  );
}
