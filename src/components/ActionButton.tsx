import type { ButtonHTMLAttributes, ReactNode } from "react";
import { Tooltip } from "./Tooltip";
import { shortcutAria, useShortcuts, type ShortcutAction } from "../lib/shortcuts";

export interface ActionButtonProps
  extends Omit<ButtonHTMLAttributes<HTMLButtonElement>, "disabled"> {
  /**
   * When set, the button is `aria-disabled` but stays focusable, and the reason is
   * shown as a tooltip and exposed to assistive technology.
   */
  disabledReason?: string | null;
  variant?: "default" | "primary" | "danger";
  icon?: ReactNode;
  iconOnly?: boolean;
  /** Visible macOS shortcut, for example "⌘O". */
  shortcut?: string;
  action?: ShortcutAction;
}

export function ActionButton({
  disabledReason,
  variant = "default",
  icon,
  iconOnly = false,
  shortcut,
  action,
  className = "",
  onClick,
  children,
  ...rest
}: ActionButtonProps) {
  const { label } = useShortcuts();
  if (action) shortcut = label(action);
  return (
    <Tooltip text={disabledReason ?? (iconOnly ? rest["aria-label"] : undefined)}>
      {(tipId) => (
        <button
          type="button"
          {...rest}
          aria-keyshortcuts={action ? shortcutAria(action) : rest["aria-keyshortcuts"]}
          className={`button button--${variant} ${className}`}
          aria-disabled={disabledReason ? true : undefined}
          aria-describedby={[rest["aria-describedby"], disabledReason ? tipId : undefined].filter(Boolean).join(" ") || undefined}
          onClick={(event) => {
            if (disabledReason) {
              event.preventDefault();
              return;
            }
            onClick?.(event);
          }}
        >
          {icon}
          {!iconOnly && <span>{children}</span>}
          {!iconOnly && shortcut && <kbd aria-hidden="true">{shortcut}</kbd>}
        </button>
      )}
    </Tooltip>
  );
}
