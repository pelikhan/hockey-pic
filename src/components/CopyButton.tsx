import { useState } from "react";
import { Copy } from "lucide-react";

export function CopyButton({
  value,
  label = "Copy",
  what,
  showValue = false,
}: {
  value: string;
  label?: string;
  what?: string;
  showValue?: boolean;
}) {
  const [result, setResult] = useState<"idle" | "copied" | "failed">("idle");

  const copy = async () => {
    try {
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
          {label}{what && <span className="sr-only"> {what}</span>}
        </span>
      </button>
      <span role="status" className="muted">
        {result === "copied" && "Copied"}
        {result === "failed" && "Copy failed. Select the text instead."}
      </span>
    </div>
  );
}
