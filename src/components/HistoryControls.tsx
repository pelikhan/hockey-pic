import { Lock, LockOpen, Redo2, Undo2 } from "lucide-react";
import { ActionButton } from "./ActionButton";
import { decisionGuard, useDecisionLock } from "./decisionGuard";

export interface OperatorHistoryControls {
  /** What Undo would reverse, for example "Excluded IMG_4012.JPG". Null when empty. */
  undoLabel: string | null;
  redoLabel: string | null;
  onUndo: () => void;
  onRedo: () => void;
}

/**
 * The last action with Undo and Redo, plus the keyboard lock. It stays on screen, so
 * there is no time limit on undoing a mistake.
 */
export function HistoryControls({
  undoLabel,
  redoLabel,
  onUndo,
  onRedo,
  warning,
}: OperatorHistoryControls & { warning?: string }) {
  const isLocked = useDecisionLock();
  return (
    <div className="history">
      <span className={warning || isLocked ? "history__warning" : "history__last"}>
        {isLocked
          ? "Decision keys are locked. Press Shift+L to unlock."
          : warning || (undoLabel ?? "No decisions yet. Every decision can be undone.")}
      </span>
      <ActionButton
        className="button--small"
        icon={<Undo2 size={14} />}
        shortcut="⌘Z"
        aria-keyshortcuts="Meta+Z"
        disabledReason={undoLabel ? null : "Nothing to undo."}
        onClick={onUndo}
      >
        Undo
      </ActionButton>
      <ActionButton
        className="button--small"
        icon={<Redo2 size={14} />}
        shortcut="⇧⌘Z"
        aria-keyshortcuts="Shift+Meta+Z"
        disabledReason={redoLabel ? null : "Nothing to redo."}
        onClick={onRedo}
      >
        Redo
      </ActionButton>
      <ActionButton
        className="button--small"
        icon={isLocked ? <Lock size={14} /> : <LockOpen size={14} />}
        shortcut="⇧L"
        aria-keyshortcuts="Shift+L"
        aria-pressed={isLocked}
        title="Ignore the favorite, exclude, clear, swap, and star keys"
        onClick={() => decisionGuard.setLocked(!isLocked)}
      >
        Lock Keys
      </ActionButton>
    </div>
  );
}
