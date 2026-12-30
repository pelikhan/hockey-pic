import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Copy,
  LoaderCircle,
  RefreshCw,
  XCircle,
} from "lucide-react";
import type {
  PlatformCheckItem,
  PlatformCheckStatus,
  PlatformGateReport,
} from "../lib/platformGate";
import { ActionButton } from "./ActionButton";
import { ModalDialog } from "./ModalDialog";

const STATUS_TEXT: Record<PlatformCheckStatus, string> = {
  pass: "Passed",
  warn: "Warning",
  fail: "Failed",
};

function StatusIcon({ status, size = 18 }: { status: PlatformCheckStatus; size?: number }) {
  const Icon =
    status === "pass" ? CheckCircle2 : status === "warn" ? AlertTriangle : XCircle;
  return <Icon size={size} className={`status-icon status-icon--${status}`} />;
}

export interface PlatformGateModalProps {
  /** Null while the first preflight is running; nothing is rendered. */
  report: PlatformGateReport | null;
  isChecking?: boolean;
  onRecheck: () => void;
  /** Omit to remove the demo option. Real file access must stay disabled after a bypass. */
  onBypassForDemo?: () => void;
  /** Set after `onBypassForDemo` so the blocking gate stays closed. */
  bypassed?: boolean;
  /** Shows the same checklist as a dismissible sheet, opened from `PlatformStatusBar`. */
  diagnosticsOpen?: boolean;
  onCloseDiagnostics?: () => void;
}

export function PlatformGateModal({
  report,
  isChecking = false,
  onRecheck,
  onBypassForDemo,
  bypassed = false,
  diagnosticsOpen = false,
  onCloseDiagnostics,
}: PlatformGateModalProps) {
  if (!report) return null;
  const isBlocking = !report.allRequiredPassed && !bypassed;
  if (!isBlocking && !diagnosticsOpen) return null;

  const failed = report.checks.filter((c) => c.required && c.status === "fail").length;
  const summary =
    failed === 0
      ? "All required checks passed."
      : `${failed} required ${failed === 1 ? "check" : "checks"} failed.`;

  return (
    <ModalDialog
      key={isBlocking ? "gate" : "diagnostics"}
      className={isBlocking ? "sheet--gate" : "sheet--diagnostics"}
      title={isBlocking ? "This browser can’t run Hockey Pic Studio" : "System check"}
      description={
        isBlocking
          ? "The studio reads your SD card and runs its models locally. That needs Google Chrome on macOS with File System Access and WebGPU."
          : summary
      }
      onClose={isBlocking ? undefined : onCloseDiagnostics}
      statusMessage={isChecking ? "Checking this browser." : summary}
      footer={
        <>
          {isBlocking && onBypassForDemo && (
            <ActionButton onClick={onBypassForDemo}>
              Preview Studio with Synthetic Demo (Sandbox Fallback)
            </ActionButton>
          )}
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
      {isBlocking && <p className="gate__summary">{summary}</p>}
      <ul className="checklist" role="list" aria-label="Platform requirements">
        {report.checks.map((check) => (
          <CheckRow key={check.id} check={check} />
        ))}
      </ul>
      {isBlocking && onBypassForDemo && (
        <p className="hint">
          The demo uses generated photos. Opening folders and writing to Finder stay
          disabled.
        </p>
      )}
    </ModalDialog>
  );
}

function CheckRow({ check }: { check: PlatformCheckItem }) {
  return (
    <li className="checklist__item">
      <StatusIcon status={check.status} />
      <div className="checklist__text">
        <p className="checklist__label">
          {check.label}
          {!check.required && <span className="muted"> (optional)</span>}
        </p>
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

function CopyButton({
  value,
  what,
  showValue,
}: {
  value: string;
  what: string;
  showValue: boolean;
}) {
  const [result, setResult] = useState<"idle" | "copied" | "failed">("idle");

  const copy = async () => {
    try {
      // `navigator.clipboard` is undefined in insecure contexts.
      await navigator.clipboard.writeText(value);
      setResult("copied");
    } catch {
      setResult("failed");
    }
  };

  return (
    <div className="copy-row">
      {showValue && <code>{value}</code>}
      <button type="button" className="button button--small" onClick={() => void copy()}>
        <Copy size={14} />
        <span>
          Copy<span className="sr-only"> {what}</span>
        </span>
      </button>
      <span role="status" className="muted">
        {result === "copied" && "Copied"}
        {result === "failed" && "Copy failed. Select the text instead."}
      </span>
    </div>
  );
}

export interface PlatformStatusBarProps {
  report: PlatformGateReport | null;
  isChecking?: boolean;
  onOpenDiagnostics: () => void;
}

export function PlatformStatusBar({
  report,
  isChecking = false,
  onOpenDiagnostics,
}: PlatformStatusBarProps) {
  if (!report) {
    return (
      <span className="platform-pill" role="status">
        <LoaderCircle size={14} className="spin" /> Checking browser
      </span>
    );
  }

  const statusOf = (id: PlatformCheckItem["id"]): PlatformCheckStatus =>
    report.checks.find((c) => c.id === id)?.status ?? "fail";
  const items: Array<{ label: string; status: PlatformCheckStatus }> = [
    { label: "macOS", status: statusOf("macos") },
    { label: "Chrome", status: statusOf("chrome") },
    { label: "FileSystem R/W", status: statusOf("filesystem") },
    report.canRunWebGpu
      ? {
          label: report.webgpu.fp16Supported ? "WebGPU fp16" : "WebGPU (no fp16)",
          status: statusOf("webgpu-fp16"),
        }
      : { label: "WebGPU", status: "fail" },
  ];

  return (
    <button
      type="button"
      className="platform-pill"
      aria-haspopup="dialog"
      aria-busy={isChecking || undefined}
      onClick={onOpenDiagnostics}
    >
      <span className="sr-only">System check: </span>
      {items.map(({ label, status }) => (
        <span key={label} className="platform-pill__item">
          <StatusIcon status={status} size={13} />
          {label}
          <span className="sr-only"> {STATUS_TEXT[status].toLowerCase()}. </span>
        </span>
      ))}
    </button>
  );
}
