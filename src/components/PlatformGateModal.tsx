import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  DatabaseZap,
  FolderOpen,
  LoaderCircle,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import type {
  PlatformCheckItem,
  PlatformCheckStatus,
  PlatformGateReport,
} from "../lib/platformGate";
import { clearBrowserData } from "../lib/clearBrowserData";
import { clearCachedModelFiles, listCachedModelFiles, type CachedModelFile } from "../lib/modelCache";
import { MODEL_DB_NAME } from "../pipeline/storageNamespace";
import { ActionButton } from "./ActionButton";
import { CopyButton } from "./CopyButton";
import { ModalDialog } from "./ModalDialog";
import { ReportIssue } from "./ReportIssue";

const STATUS_TEXT: Record<PlatformCheckStatus, string> = {
  pass: "Passed",
  warn: "Warning",
  fail: "Failed",
};

function StatusIcon({ status, size = 18 }: { status: PlatformCheckStatus; size?: number }) {
  const Icon =
    status === "pass" ? CheckCircle2 : status === "warn" ? AlertTriangle : XCircle;
  return <Icon size={size} className={`status-icon status-icon--${status}`} aria-hidden="true" />;
}

export interface PlatformGateModalProps {
  /** Null while the first preflight is running; nothing is rendered. */
  report: PlatformGateReport | null;
  isChecking?: boolean;
  onRecheck: () => void;
  /** Shows the same checklist as a dismissible sheet, opened from `PlatformStatusButton`. */
  diagnosticsOpen?: boolean;
  onCloseDiagnostics?: () => void;
  storageBusy?: boolean;
}

export function PlatformGateModal({
  report,
  isChecking = false,
  onRecheck,
  diagnosticsOpen = false,
  onCloseDiagnostics,
  storageBusy = false,
}: PlatformGateModalProps) {
  if (!report) return null;
  const isBlocking = !report.allRequiredPassed;
  if (!isBlocking && !diagnosticsOpen) return null;

  const failed = report.checks.filter((c) => c.required && c.status === "fail").length;
  const summary =
    failed === 0
      ? "All required checks passed."
      : `${failed} required ${failed === 1 ? "check" : "checks"} failed.`;
  const passed = report.checks.filter((check) => check.status === "pass").length;

  return (
    <ModalDialog
      key={isBlocking ? "gate" : "diagnostics"}
      className={isBlocking ? "sheet--gate" : "sheet--diagnostics"}
      title={
        isBlocking ? (
          <span className="gate__title">
            <img
              src={`${import.meta.env.BASE_URL}favicon.svg`}
              width={38}
              height={38}
              alt=""
            />
            <span>
              <span className="gate__eyebrow">RinkRank setup</span>
              Let’s get your browser rink-ready
            </span>
          </span>
        ) : "System check"
      }
      description={
        isBlocking
          ? "One quick pre-check keeps your photos private and helps RinkRank run every tool safely."
          : summary
      }
      onClose={isBlocking ? undefined : onCloseDiagnostics}
      statusMessage={isChecking ? "Checking this browser." : summary}
      footer={
        <>
          {isBlocking ? <ReportIssue report={report} phase="idle" /> : <ClearDatabasesButton busy={storageBusy || isChecking} />}
          <ActionButton
            variant="primary"
            icon={
              isChecking ? (
                <LoaderCircle size={16} className="spin" />
              ) : (
                <RefreshCw size={16} />
              )
            }
            disabledReason={isChecking ? "The check is running." : null}
            onClick={onRecheck}
          >
            Re-run Preflight Check
          </ActionButton>
        </>
      }
    >
      {isBlocking && (
        <div className="gate__intro">
          <div className="gate__intro-copy">
            <p className="gate__summary">
              {failed === 0 ? "Your browser is ready." : summary}
            </p>
            <p>
              RinkRank opens your SD card or folder, ranks the photos, and runs its AI
              models entirely on this device. No photo uploads. No account. No cloud bill.
            </p>
          </div>
          <div className="gate__privacy">
            <div>
              <FolderOpen size={18} aria-hidden="true" />
              <span><strong>Local files</strong><small>Only you choose the folder</small></span>
            </div>
            <div>
              <Sparkles size={18} aria-hidden="true" />
              <span><strong>On-device AI</strong><small>Models run in your browser</small></span>
            </div>
            <div>
              <ShieldCheck size={18} aria-hidden="true" />
              <span><strong>Private by design</strong><small>Photos never leave the device</small></span>
            </div>
          </div>
          <div className="gate__progress" aria-label={`${passed} of ${report.checks.length} checks passed`}>
            <span style={{ inlineSize: `${(passed / report.checks.length) * 100}%` }} />
          </div>
        </div>
      )}
      <PlatformChecklist checks={report.checks} />
      {!isBlocking && <ModelCacheInventory busy={storageBusy || isChecking} />}
    </ModalDialog>
  );
}

function formatCacheSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
  if (bytes < 1024 ** 3) return `${(bytes / 1024 ** 2).toFixed(1)} MiB`;
  return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
}

function modelFileLabel(url: string): { model: string; file: string } {
  try {
    const parsed = new URL(url);
    const match = parsed.pathname.match(/^\/([^/]+\/[^/]+)\/resolve\/(.+)$/);
    if (parsed.hostname === "huggingface.co" && match) {
      return { model: match[1], file: `${match[2]}${parsed.search}` };
    }
  } catch {
    // Keep unexpected cache keys visible rather than hiding them.
  }
  return { model: "Other cached files", file: url };
}

function ModelCacheInventory({ busy }: { busy: boolean }) {
  const [files, setFiles] = useState<CachedModelFile[] | null>(null);
  const [error, setError] = useState("");
  const [working, setWorking] = useState(false);
  const [confirm, setConfirm] = useState(false);

  useEffect(() => {
    let active = true;
    listCachedModelFiles(MODEL_DB_NAME).then(
      (result) => { if (active) setFiles(result); },
      (reason) => {
        console.error("[hockey-pic] Could not list cached models.", reason);
        if (active) setError("Could not read the model cache.");
      },
    );
    return () => { active = false; };
  }, []);

  async function refresh() {
    setWorking(true);
    setError("");
    try {
      setFiles(await listCachedModelFiles(MODEL_DB_NAME));
    } catch (reason) {
      console.error("[hockey-pic] Could not list cached models.", reason);
      setError("Could not read the model cache.");
    } finally {
      setWorking(false);
    }
  }

  async function clear() {
    setConfirm(false);
    setWorking(true);
    setError("");
    try {
      await clearCachedModelFiles(MODEL_DB_NAME);
      setFiles(await listCachedModelFiles(MODEL_DB_NAME));
    } catch (reason) {
      console.error("[hockey-pic] Could not clear cached models.", reason);
      setError("Could not clear or refresh the model cache. Try again.");
    } finally {
      setWorking(false);
    }
  }

  const groups = new Map<string, { file: string; size: number; url: string }[]>();
  for (const entry of files ?? []) {
    const { model, file } = modelFileLabel(entry.url);
    const group = groups.get(model) ?? [];
    group.push({ file, size: entry.size, url: entry.url });
    groups.set(model, group);
  }
  const disabledReason = busy ? "Wait for processing, saving and learning to finish."
    : working ? "The model cache is being updated."
      : !files?.length ? "No cached model files to clear." : null;

  return (
    <section className="model-cache" aria-labelledby="model-cache-title">
      <h3 id="model-cache-title">Downloaded models and files</h3>
      <p className="muted">Hugging Face files saved in this browser, including model weights and configuration.</p>
      {error && <p role="alert">{error}</p>}
      {!files && !error && <p role="status">Loading model cache…</p>}
      {files && (files.length === 0 ? <p>No model files downloaded.</p> : (
        <>
          <p>{files.length} {files.length === 1 ? "file" : "files"} · {formatCacheSize(files.reduce((sum, file) => sum + file.size, 0))}</p>
          <ul className="model-cache__models">
            {[...groups.entries()].map(([model, entries]) => (
              <li key={model}>
                <strong>{model}</strong>
                <ul>
                  {entries.map((entry) => <li key={entry.url}>{entry.file} <span className="muted">({formatCacheSize(entry.size)})</span></li>)}
                </ul>
              </li>
            ))}
          </ul>
        </>
      ))}
      <div className="model-cache__actions">
        <ActionButton icon={<RefreshCw size={16} />} disabledReason={working || (!files && !error) ? "The model cache is being updated." : null} onClick={refresh}>
          Refresh model list
        </ActionButton>
        <ActionButton icon={<DatabaseZap size={16} />} disabledReason={disabledReason} onClick={() => setConfirm(true)}>
          Clear downloaded models
        </ActionButton>
      </div>
      {confirm && (
        <ModalDialog title="Clear downloaded models?" onClose={() => setConfirm(false)}
          description="This removes the downloaded model files from this browser."
          footer={<>
            <ActionButton onClick={() => setConfirm(false)}>Cancel</ActionButton>
            <ActionButton variant="danger" disabledReason={busy ? "Wait for processing, saving and learning to finish." : null} onClick={clear}>
              Clear downloaded models
            </ActionButton>
          </>}>
          <p>Models will download again when needed. Saved sessions, settings and photos are not affected. Other open tabs may download models again.</p>
        </ModalDialog>
      )}
    </section>
  );
}

function ClearDatabasesButton({ busy }: { busy: boolean }) {
  const [state, setState] = useState<"idle" | "confirm" | "clearing" | "blocked" | "failed">("idle");
  const disabledReason = busy ? "Wait for processing, saving and learning to finish." : null;

  async function clear() {
    setState("clearing");
    const blocked = () => setState("blocked");
    try {
      await clearBrowserData(blocked);
      window.location.reload();
    } catch (error) {
      console.error("[hockey-pic] Could not clear all databases.", error);
      setState("failed");
    }
  }

  const cancel = () => setState("idle");
  return (
    <>
      <ActionButton icon={<DatabaseZap size={16} />} aria-haspopup="dialog"
        disabledReason={disabledReason} onClick={() => setState("confirm")}>
        Clear all databases
      </ActionButton>
      {state === "confirm" && (
        <ModalDialog title="Clear all databases?" onClose={cancel}
          description="This permanently deletes RinkRank’s databases in this browser and reloads the page."
          footer={<>
            <ActionButton onClick={cancel}>Cancel</ActionButton>
            <ActionButton variant="danger" disabledReason={disabledReason} onClick={clear}>
              Clear all databases
            </ActionButton>
          </>}>
          <p>Saved sessions, selections, previews, folder access, settings and
            local learning data will be lost. Sync any pending learning changes first.</p>
          <p>Hugging Face models will download again when needed. Photos and libraries on disk stay unchanged.</p>
        </ModalDialog>
      )}
      {state !== "idle" && state !== "confirm" && (
        <ModalDialog title={state === "failed" ? "Could not clear all databases" : "Clearing databases…"}
          footer={state === "failed" && <ActionButton onClick={() => window.location.reload()}>Reload</ActionButton>}>
          <p role="status">
            {state === "failed" ? "Some data may already be cleared. Reload and try again."
              : state === "blocked" ? "Close other RinkRank tabs to finish clearing databases."
                : "The page will reload when finished."}
          </p>
        </ModalDialog>
      )}
    </>
  );
}

export function PlatformChecklist({ checks }: { checks: readonly PlatformCheckItem[] }) {
  return (
    <ul className="checklist" role="list" aria-label="Platform requirements">
      {checks.map((check) => <CheckRow key={check.id} check={check} />)}
    </ul>
  );
}

function CheckRow({ check }: { check: PlatformCheckItem }) {
  const why =
    check.id === "chrome"
      ? "Chrome and Edge provide the local APIs RinkRank needs."
      : check.id === "secure-context"
        ? "A secure connection protects the page and enables modern browser features."
        : check.id === "filesystem"
          ? "This lets you open an SD card or folder and save results beside the originals."
          : check.id === "webgpu"
            ? "Your graphics processor accelerates the on-device AI without sending photos to a server."
            : check.id === "webgpu-fp16"
              ? "16-bit support makes the jersey-number model faster and more memory-efficient."
              : "Background workers keep analysis moving while you keep browsing.";

  return (
    <li className="checklist__item">
      <StatusIcon status={check.status} />
      <div className="checklist__text">
        <p className="checklist__label">
          {check.label}
          {!check.required && <span className="muted"> (optional)</span>}
        </p>
        <p className="checklist__why">{why}</p>
        <p className="muted">{check.detail}</p>
        {check.remediation && (
          <p className="checklist__fix">
            <strong>Fix:</strong> {check.remediation}
          </p>
        )}
        {check.remediation && (
          <CopyButton
            value={check.copyValue ?? check.remediation}
            what={check.copyValue ? "address" : `fix for ${check.label}`}
            showValue={check.copyValue !== undefined}
          />
        )}
      </div>
      <span className={`status-text status-text--${check.status}`}>
        {STATUS_TEXT[check.status]}
      </span>
    </li>
  );
}

export interface PlatformStatusButtonProps {
  report: PlatformGateReport | null;
  isChecking?: boolean;
  onOpenDiagnostics: () => void;
}

export function PlatformStatusButton({
  report,
  isChecking = false,
  onOpenDiagnostics,
}: PlatformStatusButtonProps) {
  if (!report) {
    return (
      <span className="icon-button" role="status" title="Checking browser">
        <LoaderCircle size={16} className="spin" aria-hidden="true" />
        <span className="sr-only">Checking browser</span>
      </span>
    );
  }

  const status: PlatformCheckStatus = !report.allRequiredPassed
    ? "fail"
    : report.checks.some((check) => check.status !== "pass") ? "warn" : "pass";
  const statusText = isChecking ? "Checking browser" : STATUS_TEXT[status];

  return (
    <button
      type="button"
      className="icon-button"
      aria-label="System check"
      aria-description={statusText}
      title={`System check: ${statusText}`}
      aria-haspopup="dialog"
      aria-busy={isChecking || undefined}
      onClick={onOpenDiagnostics}
    >
      {isChecking
        ? <LoaderCircle size={16} className="spin" aria-hidden="true" />
        : <StatusIcon status={status} size={16} />}
    </button>
  );
}
