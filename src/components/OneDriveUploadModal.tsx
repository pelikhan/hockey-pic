import { useId, useState } from "react";
import {
  CloudUpload,
  ExternalLink,
  Eye,
  EyeOff,
  KeyRound,
  Lock,
  Trash2,
  Unlock,
} from "lucide-react";
import type { ExportScope } from "../types";
import {
  buildDefaultOneDriveFolderName,
  sanitizeOneDriveFolderName,
  type OneDriveUploadOptions,
  type OneDriveUploadProgress,
  type OneDriveUploadSummary,
} from "../lib/onedriveUpload";
import {
  clearOneDriveVault,
  isValidNumericPin,
  loadEncryptedOneDriveVaultRecord,
  PinVaultError,
  saveEncryptedOneDriveVault,
  unlockOneDriveVault,
  type EncryptedPinVaultRecord,
} from "../lib/pinVault";
import { ActionButton } from "./ActionButton";
import { ModalDialog } from "./ModalDialog";

export interface OneDriveUploadModalProps {
  selectedCount: number;
  rankedCount: number;
  defaultFolderHint?: string | null;
  progress: OneDriveUploadProgress | null;
  summary: OneDriveUploadSummary | null;
  error: string | null;
  errorCode?: string | null;
  onUpload: (options: OneDriveUploadOptions) => void;
  onCancelUpload?: () => void;
  onClose: () => void;
}

const SCOPES: Array<{ value: ExportScope; label: string }> = [
  { value: "selected_only", label: "Selected photos" },
  { value: "selected_plus_alternates", label: "Selected photos and alternates" },
  { value: "all_ranked", label: "Every ranked photo" },
];

function formatMegabytes(bytes: number): string {
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function OneDriveUploadModal({
  selectedCount,
  rankedCount,
  defaultFolderHint = null,
  progress,
  summary,
  error,
  errorCode = null,
  onUpload,
  onCancelUpload,
  onClose,
}: OneDriveUploadModalProps) {
  const id = useId();
  const [vaultRecord, setVaultRecord] = useState<EncryptedPinVaultRecord | null>(
    () => loadEncryptedOneDriveVaultRecord(),
  );
  const [isUnlocked, setIsUnlocked] = useState<boolean>(
    () => loadEncryptedOneDriveVaultRecord() === null,
  );

  const [shareUrl, setShareUrl] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [proxyUrl, setProxyUrl] = useState("");

  const [unlockPin, setUnlockPin] = useState("");
  const [savePin, setSavePin] = useState("");
  const [vaultBusy, setVaultBusy] = useState(false);
  const [vaultError, setVaultError] = useState<string | null>(null);
  const [vaultStatus, setVaultStatus] = useState<string | null>(null);

  const [folderName, setFolderName] = useState(() =>
    buildDefaultOneDriveFolderName(defaultFolderHint),
  );
  const [exportScope, setExportScope] = useState<ExportScope>("selected_only");
  const [embedXmpInJpeg, setEmbedXmpInJpeg] = useState(true);
  const [renameWithRankAndPlayer, setRenameWithRankAndPlayer] = useState(true);
  const [writeCsvManifest, setWriteCsvManifest] = useState(true);

  const isUploading = progress !== null;
  const sanitizedFolder = sanitizeOneDriveFolderName(folderName);
  const percent =
    progress && progress.total > 0
      ? Math.round((progress.completed / progress.total) * 100)
      : 0;

  const handleUnlock = async () => {
    setVaultError(null);
    setVaultStatus(null);
    if (!isValidNumericPin(unlockPin)) {
      setVaultError("Enter your 4 to 8 digit numeric PIN.");
      return;
    }
    setVaultBusy(true);
    try {
      const creds = await unlockOneDriveVault(unlockPin);
      setShareUrl(creds.url);
      setPassword(creds.password);
      setProxyUrl(creds.proxyUrl ?? "");
      setUnlockPin("");
      setIsUnlocked(true);
      setVaultStatus("Unlocked saved OneDrive link.");
    } catch (err) {
      setVaultError(
        err instanceof PinVaultError
          ? err.message
          : "Could not unlock the saved OneDrive credentials.",
      );
    } finally {
      setVaultBusy(false);
    }
  };

  const handleSaveVault = async () => {
    setVaultError(null);
    setVaultStatus(null);
    if (!shareUrl.trim()) {
      setVaultError("Enter the OneDrive folder URL before saving.");
      return;
    }
    if (!isValidNumericPin(savePin)) {
      setVaultError("Choose an easy numeric PIN with 4 to 8 digits (0–9 only).");
      return;
    }
    setVaultBusy(true);
    try {
      const record = await saveEncryptedOneDriveVault(
        {
          url: shareUrl.trim(),
          password,
          proxyUrl: proxyUrl.trim() || undefined,
        },
        savePin,
      );
      setVaultRecord(record);
      setSavePin("");
      setVaultStatus(
        `Encrypted and saved for ${record.hintHost} in this browser.`,
      );
    } catch (err) {
      setVaultError(
        err instanceof Error
          ? err.message
          : "Failed to encrypt and save OneDrive credentials.",
      );
    } finally {
      setVaultBusy(false);
    }
  };

  const handleLock = () => {
    setShareUrl("");
    setPassword("");
    setProxyUrl("");
    setShowPassword(false);
    setIsUnlocked(false);
    setVaultStatus("Locked saved OneDrive credentials.");
    setVaultError(null);
  };

  const handleForgetVault = () => {
    clearOneDriveVault();
    setVaultRecord(null);
    setShareUrl("");
    setPassword("");
    setProxyUrl("");
    setUnlockPin("");
    setSavePin("");
    setIsUnlocked(true);
    setVaultError(null);
    setVaultStatus("Removed saved OneDrive credentials from this browser.");
  };

  const blocked = isUploading
    ? "Uploading photos to OneDrive."
    : !isUnlocked
      ? "Unlock your saved OneDrive location with your PIN first."
      : !shareUrl.trim()
        ? "Enter a OneDrive or SharePoint folder URL."
        : !sanitizedFolder
          ? "Enter a name for the new OneDrive folder."
          : exportScope === "selected_only" && selectedCount === 0
            ? "No photos are selected yet."
            : exportScope !== "selected_only" && rankedCount === 0
              ? "No ranked photos are available."
              : null;

  const trimmedShareUrl = shareUrl.trim();
  const canOpenShareLink =
    trimmedShareUrl.startsWith("https://") ||
    trimmedShareUrl.startsWith("http://");

  return (
    <ModalDialog
      className="sheet--export"
      title="Upload to OneDrive"
      description="Create a new subfolder in a password-protected OneDrive or SharePoint location and upload your game photos."
      onClose={isUploading ? undefined : onClose}
      alertMessage={error ?? vaultError ?? ""}
      statusMessage={
        summary
          ? `Uploaded ${summary.uploadedPhotos} photos into ${summary.folderName}.`
          : isUploading
            ? progress.currentFile ?? "Uploading to OneDrive."
            : vaultStatus ?? ""
      }
      notice={
        (progress || error || summary || vaultError || vaultStatus) && (
          <>
            {progress && (
              <div className="stack">
                <p id={`${id}-progress`} className="num">
                  {progress.phase === "authenticating"
                    ? "Authenticating with OneDrive…"
                    : progress.phase === "creating_folder"
                      ? `Creating folder "${sanitizedFolder}"…`
                      : progress.phase === "manifest"
                        ? "Uploading CSV manifest…"
                        : `Uploading ${progress.completed.toLocaleString("en-US")} of ${progress.total.toLocaleString("en-US")}`}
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
            {vaultError && <p className="notice notice--fail">{vaultError}</p>}
            {vaultStatus && !vaultError && (
              <p className="notice notice--pass">{vaultStatus}</p>
            )}
            {error && (
              <div className="notice notice--fail stack">
                <p>{error}</p>
                {errorCode === "cors_blocked" && canOpenShareLink && (
                  <p>
                    <a
                      href={trimmedShareUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="button button--small"
                    >
                      <ExternalLink size={14} />
                      <span>Open OneDrive Folder in Browser</span>
                    </a>
                  </p>
                )}
              </div>
            )}
            {summary && !isUploading && (
              <section
                className="notice notice--pass stack"
                aria-labelledby={`${id}-report`}
              >
                <h3 id={`${id}-report`}>Uploaded to {summary.folderName}</h3>
                <dl className="facts num">
                  <dt>Uploaded</dt>
                  <dd>{summary.uploadedPhotos}</dd>
                  <dt>Skipped</dt>
                  <dd>{summary.skippedPhotos}</dd>
                  <dt>Failed</dt>
                  <dd>{summary.failedPhotos}</dd>
                  <dt>Data sent</dt>
                  <dd>{formatMegabytes(summary.totalBytes)}</dd>
                  <dt>Manifest</dt>
                  <dd>{summary.manifestUploaded ? "Uploaded" : "Not uploaded"}</dd>
                </dl>
                {summary.folderWebUrl && (
                  <p>
                    <a
                      href={summary.folderWebUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="button button--small"
                    >
                      <ExternalLink size={14} />
                      <span>Open Folder in OneDrive</span>
                    </a>
                  </p>
                )}
              </section>
            )}
          </>
        )
      }
      footer={
        <>
          {isUploading ? (
            onCancelUpload && (
              <ActionButton onClick={onCancelUpload}>Cancel Upload</ActionButton>
            )
          ) : (
            <ActionButton onClick={onClose}>
              {summary ? "Done" : "Cancel"}
            </ActionButton>
          )}
          <ActionButton
            variant="primary"
            icon={<CloudUpload size={16} />}
            disabledReason={blocked}
            onClick={() =>
              onUpload({
                shareUrl: shareUrl.trim(),
                password,
                folderName: sanitizedFolder,
                proxyUrl: proxyUrl.trim() || undefined,
                exportScope,
                embedXmpInJpeg,
                renameWithRankAndPlayer,
                writeCsvManifest,
              })
            }
          >
            Create Folder and Upload
          </ActionButton>
        </>
      }
    >
      {!isUploading && (
        <>
          <fieldset>
            <legend>OneDrive location and PIN vault</legend>
            {vaultRecord && !isUnlocked ? (
              <div className="stack">
                <p className="hint">
                  Saved encrypted for{" "}
                  <strong className="mono">{vaultRecord.hintHost}</strong>. Enter
                  your numeric PIN to unlock the URL and folder password.
                </p>
                <div className="field">
                  <label htmlFor={`${id}-unlock-pin`}>Numeric PIN (4–8 digits)</label>
                  <input
                    id={`${id}-unlock-pin`}
                    type="password"
                    inputMode="numeric"
                    pattern="[0-9]*"
                    autoComplete="off"
                    maxLength={8}
                    placeholder="e.g. 2627"
                    value={unlockPin}
                    onChange={(e) =>
                      setUnlockPin(e.target.value.replace(/\D/g, "").slice(0, 8))
                    }
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void handleUnlock();
                      }
                    }}
                  />
                </div>
                <div className="button-row">
                  <ActionButton
                    variant="primary"
                    icon={<Unlock size={16} />}
                    disabledReason={
                      vaultBusy
                        ? "Unlocking…"
                        : !isValidNumericPin(unlockPin)
                          ? "Enter 4 to 8 digits."
                          : null
                    }
                    onClick={() => {
                      void handleUnlock();
                    }}
                  >
                    Unlock Saved Link
                  </ActionButton>
                  <ActionButton
                    icon={<Trash2 size={16} />}
                    onClick={handleForgetVault}
                  >
                    Forget Saved Link
                  </ActionButton>
                </div>
              </div>
            ) : (
              <div className="stack">
                <div className="field">
                  <label htmlFor={`${id}-url`}>OneDrive / SharePoint Folder URL</label>
                  <input
                    id={`${id}-url`}
                    type="url"
                    autoComplete="off"
                    placeholder="https://...-my.sharepoint.com/:f:/g/personal/..."
                    value={shareUrl}
                    onChange={(e) => setShareUrl(e.target.value)}
                  />
                </div>

                <div className="field">
                  <label htmlFor={`${id}-pw`}>Folder Password</label>
                  <div className="button-row">
                    <input
                      id={`${id}-pw`}
                      type={showPassword ? "text" : "password"}
                      autoComplete="off"
                      placeholder="Leave blank if the link has no password"
                      value={password}
                      style={{ flex: "1 1 200px" }}
                      onChange={(e) => setPassword(e.target.value)}
                    />
                    <ActionButton
                      icon={showPassword ? <EyeOff size={15} /> : <Eye size={15} />}
                      onClick={() => setShowPassword((prev) => !prev)}
                    >
                      {showPassword ? "Hide" : "Show"}
                    </ActionButton>
                  </div>
                </div>

                <div className="field">
                  <label htmlFor={`${id}-save-pin`}>
                    Save encrypted in this browser with an easy numeric PIN (4–8 digits)
                  </label>
                  <div className="button-row">
                    <input
                      id={`${id}-save-pin`}
                      type="password"
                      inputMode="numeric"
                      pattern="[0-9]*"
                      autoComplete="new-password"
                      maxLength={8}
                      placeholder="4–8 digits (e.g. 1234)"
                      value={savePin}
                      style={{ flex: "1 1 160px" }}
                      onChange={(e) =>
                        setSavePin(e.target.value.replace(/\D/g, "").slice(0, 8))
                      }
                    />
                    <ActionButton
                      icon={<KeyRound size={15} />}
                      disabledReason={
                        vaultBusy
                          ? "Encrypting…"
                          : !shareUrl.trim()
                            ? "Enter a OneDrive URL first."
                            : !isValidNumericPin(savePin)
                              ? "Enter a 4 to 8 digit PIN."
                              : null
                      }
                      onClick={() => {
                        void handleSaveVault();
                      }}
                    >
                      {vaultRecord ? "Update PIN Vault" : "Save with PIN"}
                    </ActionButton>
                    {vaultRecord && (
                      <>
                        <ActionButton
                          icon={<Lock size={15} />}
                          onClick={handleLock}
                        >
                          Lock
                        </ActionButton>
                        <ActionButton
                          icon={<Trash2 size={15} />}
                          onClick={handleForgetVault}
                        >
                          Forget
                        </ActionButton>
                      </>
                    )}
                  </div>
                  <p className="hint">
                    Encrypted locally with PBKDF2-SHA256 + AES-GCM before storing in
                    localStorage. Your URL and password are never stored in plaintext.
                  </p>
                </div>

                <details>
                  <summary className="hint">
                    Advanced: CORS Relay URL (optional)
                  </summary>
                  <div className="field" style={{ marginBlockStart: "8px" }}>
                    <label htmlFor={`${id}-proxy`}>CORS Relay / Proxy Endpoint</label>
                    <input
                      id={`${id}-proxy`}
                      type="url"
                      autoComplete="off"
                      placeholder="https://your-relay.workers.dev/?url="
                      value={proxyUrl}
                      onChange={(e) => setProxyUrl(e.target.value)}
                    />
                    <p className="hint">
                      Optional. SharePoint blocks direct browser cross-origin password
                      cookies; provide a personal CORS relay URL (saved encrypted in
                      your PIN vault) if uploading directly from a hosted web origin.
                    </p>
                  </div>
                </details>
              </div>
            )}
          </fieldset>

          <fieldset>
            <legend>New subfolder</legend>
            <div className="field">
              <label htmlFor={`${id}-folder`}>Folder Name</label>
              <input
                id={`${id}-folder`}
                type="text"
                value={folderName}
                placeholder="2026-04-17 Game Picks"
                onChange={(e) => setFolderName(e.target.value)}
              />
              {sanitizedFolder && sanitizedFolder !== folderName.trim() && (
                <p className="hint">
                  Will be created as <span className="mono">{sanitizedFolder}</span>
                </p>
              )}
            </div>
          </fieldset>

          <fieldset>
            <legend>Photos</legend>
            {SCOPES.map(({ value, label }) => (
              <label key={value} className="check">
                <input
                  type="radio"
                  name={`${id}-scope`}
                  value={value}
                  checked={exportScope === value}
                  onChange={() => setExportScope(value)}
                />
                <span>
                  {label}
                  {value !== "selected_plus_alternates" && (
                    <span className="muted num">
                      {" "}
                      (
                      {(value === "selected_only"
                        ? selectedCount
                        : rankedCount
                      ).toLocaleString("en-US")}
                      )
                    </span>
                  )}
                </span>
              </label>
            ))}
          </fieldset>

          <fieldset>
            <legend>Files and tags</legend>
            <label className="check">
              <input
                type="checkbox"
                checked={embedXmpInJpeg}
                onChange={(e) => setEmbedXmpInJpeg(e.target.checked)}
              />
              <span>
                Embed XMP tags in JPEGs
                <span className="hint">
                  Adds rating, player, and rank without recompressing the image.
                </span>
              </span>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={renameWithRankAndPlayer}
                onChange={(e) => setRenameWithRankAndPlayer(e.target.checked)}
              />
              <span>Start file names with rank, score, and player</span>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={writeCsvManifest}
                onChange={(e) => setWriteCsvManifest(e.target.checked)}
              />
              <span>Upload ranked manifest (.csv)</span>
            </label>
          </fieldset>
        </>
      )}
    </ModalDialog>
  );
}
