import { useState } from "react";
import type { PlatformGateReport } from "../lib/platformGate";
import type { PipelineProgress } from "../types";
import { FUNNEL_LABELS, type FunnelStepId } from "./filterFunnel";
import { ModalDialog } from "./ModalDialog";

export const GITHUB_REPO_URL = "https://github.com/pelikhan/hockey-pic";

type ReportContext = Pick<PipelineProgress, "phase" | "modelFailures" | "modelLoads" | "jerseyReader" | "burstIdentity" | "failedPhase" | "errorDetail"> & {
  report: PlatformGateReport | null;
  diagnosticStage?: FunnelStepId | "jersey_reader";
};

function jerseyFailureReason(reason: string | undefined): string {
  switch (reason) {
    case "The WebGPU jersey model could not load.":
    case "The jersey reader timed out.":
    case "The jersey reader became unavailable.":
    case "Several photos could not be read.":
      return reason;
    default:
      return "Jersey reading could not finish.";
  }
}

// Never put arbitrary exception text, paths or URLs in a public issue.
function failureCategory(reason: string, fallback = "Inference failed"): string {
  if (/\b404\b|model file not found/i.test(reason)) return "Model file not found";
  if (/\b(401|403)\b|forbidden|unauthorized/i.test(reason)) return "Download denied";
  if (/failed to fetch huggingface\.co\//i.test(reason)) return "Hugging Face download failed";
  if (/failed to fetch|networkerror/i.test(reason)) return "Network request failed";
  if (/requires WebGPU/i.test(reason)) return "WebGPU unavailable in worker";
  if (/CPU EP|CPU execution provider|fallback.*disabled/i.test(reason)) return "Graph requires CPU operators";
  if (/unsupported op|not implemented|could not find an implementation/i.test(reason)) return "Unsupported ONNX operator";
  if (/shader|WGSL/i.test(reason)) return "WebGPU shader error";
  if (/out of memory|\bOOM\b|buffer allocation|invalid array length/i.test(reason)) return "Memory allocation failed";
  if (/device (was )?lost/i.test(reason)) return "GPU device lost";
  if (/create (inference )?session/i.test(reason)) return "ONNX session creation failed";
  if (/WebGPU load/i.test(reason)) return "WebGPU model load failed";
  return fallback;
}

export function issueDiagnostics({ report, phase, modelFailures, modelLoads, jerseyReader, burstIdentity, failedPhase, errorDetail, diagnosticStage }: ReportContext) {
  const gpu = report?.webgpu;
  const browserVersion = /(?:Chrome|Edg)\/(\d+)/.exec(globalThis.navigator?.userAgent ?? "")?.[1];
  return [
    `Commit SHA: ${import.meta.env.VITE_PUBLISHED_COMMIT_SHA || "unpublished build"}`,
    `Phase: ${phase}`,
    failedPhase && `Failed phase: ${failedPhase}`,
    diagnosticStage && `Reported stage: ${diagnosticStage === "jersey_reader" ? "Jersey reader" : FUNNEL_LABELS[diagnosticStage]}`,
    phase === "error" && errorDetail && `Pipeline error: ${failureCategory(errorDetail, "Uncategorized error")}`,
    `Browser: ${report?.isEdge ? "Edge" : report?.isChrome ? "Chrome" : "other/unknown"} ${browserVersion ?? ""}`.trim(),
    `Checks: ${report?.checks.map(({ id, status }) => `${id}=${status}`).join(", ") ?? "pending"}`,
    `WebGPU: ${gpu?.webgpuAvailable ?? "unknown"}, shader-f16: ${gpu?.fp16Supported ?? "unknown"}, max buffer: ${gpu?.maxBufferSizeMb ?? "unknown"} MB`,
    ...Object.values(modelLoads ?? {}).map(load =>
      `${load.stage === "jersey_reader" ? "Jersey reader" : "Action"} load: ${load.state}, ${load.precision}, attempt ${load.attempt}, ${load.filesLoaded}/${load.filesStarted} files, ${load.elapsedMs} ms`),
    modelFailures?.siglip && `Action: ${failureCategory(modelFailures.siglip)}`,
    jerseyReader?.status === "failed" && `Jersey reader: ${jerseyFailureReason(burstIdentity?.stoppedReason)} Checked ${jerseyReader.done}/${jerseyReader.total ?? "unknown"} photos.`,
  ].filter(Boolean).join("\n");
}

export function ReportIssue({ label = "Report an issue", className, ...context }: ReportContext & {
  label?: string;
  className?: string;
}) {
  const [diagnostics, setDiagnostics] = useState("");
  const query = new URLSearchParams({
    title: "RinkRank: ",
    body: `## What happened?\n\n\n## Steps to reproduce\n\n\n## Expected result\n\n\n## Diagnostics\n\`\`\`\n${diagnostics}\n\`\`\``,
  });
  return (
    <>
      <button
        type="button"
        className={className ?? (context.report?.allRequiredPassed === false ? "button button--default" : undefined)}
        aria-haspopup="dialog"
        onClick={() => setDiagnostics(issueDiagnostics(context))}
      >
        {label}
      </button>
      {diagnostics && (
        <ModalDialog title="Report an issue" onClose={() => setDiagnostics("")}>
          <p>GitHub will open a public issue draft with these diagnostics. Add what happened and review it before submitting. Leave out photos, player details and local paths.</p>
          <div className="field">
            <textarea aria-label="Issue diagnostics" readOnly rows={8} value={diagnostics} />
          </div>
          <a href={`${GITHUB_REPO_URL}/issues/new?${query}`} target="_blank" rel="noopener noreferrer">
            Open draft on GitHub
          </a>
        </ModalDialog>
      )}
    </>
  );
}
