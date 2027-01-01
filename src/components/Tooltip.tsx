import { useId, useLayoutEffect, useRef, useState, type ReactNode } from "react";

const GAP = 6;
const EDGE = 8;

export interface TooltipProps {
  /** Tooltip text. When empty, no description is attached. */
  text?: string | null;
  /** Horizontal alignment relative to the anchor. Use "end" near the right edge. */
  align?: "start" | "end";
  /** Vertical placement relative to the anchor. */
  placement?: "below" | "above";
  /** Wider max-width for detailed multi-sentence explanations. */
  wide?: boolean;
  className?: string;
  id?: string;
  /**
   * Either a static node or a render function receiving the tooltip's `id` so
   * interactive triggers can wire `aria-describedby={tipId}`.
   */
  children: ReactNode | ((tipId: string | undefined) => ReactNode);
}

export function Tooltip({
  text,
  align,
  placement,
  wide = false,
  className = "",
  id,
  children,
}: TooltipProps) {
  const generatedId = useId();
  const tipId = id ?? generatedId;
  const anchorRef = useRef<HTMLSpanElement>(null);
  const tipRef = useRef<HTMLSpanElement>(null);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  const [dismissed, setDismissed] = useState(false);
  const open = Boolean(text) && (hovered || focused) && !dismissed;

  useLayoutEffect(() => {
    const anchor = anchorRef.current;
    const tip = tipRef.current;
    if (!open || !anchor || !tip) return;

    // Keep the tooltip in the DOM for aria-describedby, but paint it above scroll containers.
    tip.showPopover();
    const position = () => {
      const trigger = anchor.getBoundingClientRect();
      const box = tip.getBoundingClientRect();
      const { clientWidth: width, clientHeight: height } = document.documentElement;
      const preferAbove = placement === "above" || (!placement && anchor.closest(".sheet__footer, .loupe__bar") !== null);
      const aboveSpace = trigger.top - GAP - EDGE;
      const belowSpace = height - trigger.bottom - GAP - EDGE;
      const above = preferAbove
        ? aboveSpace >= box.height || aboveSpace >= belowSpace
        : belowSpace < box.height && aboveSpace > belowSpace;
      const end = align === "end" || (!align && anchor.closest(".sheet__footer") !== null);
      const alignRight = end !== (getComputedStyle(anchor).direction === "rtl");
      const x = alignRight ? trigger.right - box.width : trigger.left;
      const y = above ? trigger.top - GAP - box.height : trigger.bottom + GAP;
      tip.style.left = `${Math.max(EDGE, Math.min(x, width - box.width - EDGE))}px`;
      tip.style.top = `${Math.max(EDGE, Math.min(y, height - box.height - EDGE))}px`;
      tip.dataset.above = String(above);
    };
    position();

    const resize = new ResizeObserver(position);
    resize.observe(anchor);
    resize.observe(tip);
    const intersection = new IntersectionObserver(([entry]) => {
      if (entry && !entry.isIntersecting) {
        setHovered(false);
        setDismissed(true);
      }
    });
    intersection.observe(anchor);
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      setDismissed(true);
    };
    window.addEventListener("scroll", position, true);
    window.addEventListener("resize", position);
    document.addEventListener("keydown", escape, true);
    return () => {
      resize.disconnect();
      intersection.disconnect();
      window.removeEventListener("scroll", position, true);
      window.removeEventListener("resize", position);
      document.removeEventListener("keydown", escape, true);
      tip.hidePopover();
    };
  }, [align, open, placement]);

  return (
    <span
      ref={anchorRef}
      className={className ? `tip-anchor ${className}` : "tip-anchor"}
      onMouseEnter={() => {
        if (!focused) setDismissed(false);
        setHovered(true);
      }}
      onMouseLeave={() => setHovered(false)}
      onFocus={(event) => {
        if (event.target.matches(":focus-visible")) {
          setDismissed(false);
          setFocused(true);
        }
      }}
      onBlur={() => setFocused(false)}
    >
      {typeof children === "function" ? children(text ? tipId : undefined) : children}
      {text && (
        <span ref={tipRef} id={tipId} role="tooltip" popover="manual" className={wide ? "tip tip--wide" : "tip"}>
          {text}
        </span>
      )}
    </span>
  );
}
