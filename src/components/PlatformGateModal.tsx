import { useState } from "react";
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
    </ModalDialog>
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
