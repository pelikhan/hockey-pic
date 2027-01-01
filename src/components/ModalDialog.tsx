import {
  useId,
  useLayoutEffect,
  useRef,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { X } from "lucide-react";
import { LiveAnnouncer } from "./LiveAnnouncer";

const FOCUSABLE =
  'a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, [tabindex]:not([tabindex="-1"])';

export interface ModalDialogProps {
  title: ReactNode;
  description?: ReactNode;
  headerActions?: ReactNode;
  /** Omit to make the dialog blocking: no close button, and Escape is ignored. */
  onClose?: () => void;
  /** Progress, errors, and results. Stays in view above the footer. */
  notice?: ReactNode;
  footer?: ReactNode;
  className?: string;
  statusMessage?: string;
  alertMessage?: string;
  /** Focused on close when the element that opened the dialog no longer exists. */
  fallbackFocusId?: string;
  onKeyDown?: (event: KeyboardEvent<HTMLDialogElement>) => void;
  children: ReactNode;
}

/**
 * Modal built on the native top layer, so the page behind it is inert. Mount it to
 * open it and unmount it to close it. Focus starts on the title, or on a child
 * marked `data-autofocus`, and returns to the opener.
 */
export function ModalDialog({
  title,
  description,
  headerActions,
  onClose,
  notice,
  footer,
  className = "",
  statusMessage,
  alertMessage,
  fallbackFocusId,
  onKeyDown,
  children,
}: ModalDialogProps) {
  const ref = useRef<HTMLDialogElement>(null);
  const titleRef = useRef<HTMLHeadingElement>(null);
  const titleId = useId();
  const descriptionId = useId();

  useLayoutEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    const opener = document.activeElement;
    dialog.showModal();
    (dialog.querySelector<HTMLElement>("[data-autofocus]") ?? titleRef.current)?.focus();
    return () => {
      dialog.close();
      if (!(opener instanceof HTMLElement) || opener === document.body) return;
      const target =
        opener.isConnected || !fallbackFocusId
          ? opener
          : document.getElementById(fallbackFocusId);
      target?.focus();
    };
  }, [fallbackFocusId]);

  const handleKeyDown = (event: KeyboardEvent<HTMLDialogElement>) => {
    if (event.key === "Escape") {
      event.preventDefault();
      event.stopPropagation();
      onClose?.();
      return;
    }
    if (event.key === "Tab") {
      const items = [
        ...event.currentTarget.querySelectorAll<HTMLElement>(FOCUSABLE),
      ].filter((el) => el.checkVisibility());
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      if (!first || !last) {
        event.preventDefault();
      } else if (event.shiftKey && (active === first || active === titleRef.current)) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && active === last) {
        event.preventDefault();
        first.focus();
      }
      return;
    }
    onKeyDown?.(event);
  };

  return (
    <dialog
      ref={ref}
      className={`sheet ${className}`}
      role="dialog"
      aria-modal="true"
      aria-labelledby={titleId}
      aria-describedby={description ? descriptionId : undefined}
      onKeyDown={handleKeyDown}
      onCancel={(event) => {
        // `cancel` also bubbles up from file inputs inside the dialog.
        if (event.target !== event.currentTarget) return;
        event.preventDefault();
        onClose?.();
      }}
    >
      <div className="sheet__header">
        <div>
          <h2 ref={titleRef} id={titleId} tabIndex={-1} className="sheet__title">
            {title}
          </h2>
          {description && (
            <p id={descriptionId} className="sheet__description">
              {description}
            </p>
          )}
        </div>
        <div className="sheet__header-actions">
        {headerActions}
        {onClose && (
          <button type="button" className="icon-button" onClick={onClose} aria-label="Close">
            <X size={18} />
          </button>
        )}
        </div>
      </div>
      <div className="sheet__body">{children}</div>
      {notice && <div className="sheet__notice">{notice}</div>}
      {footer && <div className="sheet__footer">{footer}</div>}
      <LiveAnnouncer politeMessage={statusMessage} assertiveMessage={alertMessage} />
    </dialog>
  );
}
