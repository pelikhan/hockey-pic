import { useId, useState, type ButtonHTMLAttributes, type ReactNode } from "react";

export interface ActionButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "disabled"> {
  /**
   * When set, the button is `aria-disabled` but stays focusable, and the reason is
   * shown as a tooltip and exposed to assistive technology.
   */
  disabledReason?: string | null;
  variant?: "default" | "primary" | "danger";
  icon?: ReactNode;
  /** Visible macOS shortcut, for example "⌘O". */
  shortcut?: string;
}

export function ActionButton({
  disabledReason,
  variant = "default",
  icon,
  shortcut,
  className = "",
  onClick,
  children,
  ...rest
}: ActionButtonProps) {
  const tipId = useId();
  const [dismissed, setDismissed] = useState(false);

  return (
    <span
      className="tip-anchor"
      data-dismissed={dismissed || undefined}
      onMouseLeave={() => setDismissed(false)}
      onBlur={() => setDismissed(false)}
      onKeyDown={(event) => {
        if (event.key === "Escape") setDismissed(true);
      }}
    >
      <button
        type="button"
        {...rest}
        className={`button button--${variant} ${className}`}
        aria-disabled={disabledReason ? true : undefined}
        aria-describedby={disabledReason ? tipId : rest["aria-describedby"]}
        onClick={(event) => {
          if (disabledReason) {
            event.preventDefault();
            return;
          }
          onClick?.(event);
        }}
      >
        {icon}
        <span>{children}</span>
        {shortcut && <kbd aria-hidden="true">{shortcut}</kbd>}
      </button>
      {disabledReason && (
        <span id={tipId} role="tooltip" className="tip">
          {disabledReason}
        </span>
      )}
    </span>
  );
}
