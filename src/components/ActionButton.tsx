import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Tooltip } from "./Tooltip";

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
  return (
    <Tooltip text={disabledReason}>
      {(tipId) => (
        <button
          type="button"
          {...rest}
          className={`button button--${variant} ${className}`}
          aria-disabled={disabledReason ? true : undefined}
          aria-describedby={[rest["aria-describedby"], tipId].filter(Boolean).join(" ") || undefined}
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
      )}
    </Tooltip>
  );
}
