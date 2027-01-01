import { useId, useState, type ReactNode } from "react";

export interface TooltipProps {
  /** Tooltip text. When empty, children render directly with no tooltip wrapper. */
  text?: string | null;
  /** Horizontal alignment relative to the anchor. Use "end" near the right edge. */
  align?: "start" | "end";
  /** Vertical placement relative to the anchor. */
  placement?: "below" | "above";
  /** Wider max-width for detailed multi-sentence explanations. */
  wide?: boolean;
  className?: string;
  /**
   * Either a static node or a render function receiving the tooltip's `id` so
   * interactive triggers can wire `aria-describedby={tipId}`.
   */
  children: ReactNode | ((tipId: string | undefined) => ReactNode);
}

export function Tooltip({
  text,
  align = "start",
  placement = "below",
  wide = false,
  className = "",
  children,
}: TooltipProps) {
  const tipId = useId();
  const [dismissed, setDismissed] = useState(false);

  if (!text) {
    return <>{typeof children === "function" ? children(undefined) : children}</>;
  }

  const tipClasses = [
    "tip",
    align === "end" ? "tip--end" : "",
    placement === "above" ? "tip--above" : "",
    wide ? "tip--wide" : "",
  ]
    .filter(Boolean)
    .join(" ");

  return (
    <span
      className={className ? `tip-anchor ${className}` : "tip-anchor"}
      data-dismissed={dismissed || undefined}
      onMouseLeave={() => setDismissed(false)}
      onBlur={() => setDismissed(false)}
      onKeyDown={(event) => {
        if (event.key === "Escape") setDismissed(true);
      }}
    >
      {typeof children === "function" ? children(tipId) : children}
      <span id={tipId} role="tooltip" className={tipClasses}>
        {text}
      </span>
    </span>
  );
}
