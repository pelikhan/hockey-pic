import { Lock, LockOpen, Redo2, Undo2 } from "lucide-react";
import { ActionButton } from "./ActionButton";
import { decisionGuard, useDecisionLock } from "./decisionGuard";
import { useShortcuts } from "../lib/shortcuts";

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
  const { label } = useShortcuts();
  return (
    <div className="history">
      <span className={warning || isLocked ? "history__warning" : "history__last"}>
        {isLocked
          ? `Decision keys are locked. Press ${label("lock")} to unlock.`
          : warning || (undoLabel ?? "No decisions yet. Every decision can be undone.")}
      </span>
      <ActionButton
        className="button--small"
        icon={<Undo2 size={14} />}
        action="undo"
        disabledReason={undoLabel ? null : "Nothing to undo."}
        onClick={onUndo}
      >
        Undo
      </ActionButton>
      <ActionButton
        className="button--small"
        icon={<Redo2 size={14} />}
        action="redo"
        disabledReason={redoLabel ? null : "Nothing to redo."}
        onClick={onRedo}
      >
        Redo
      </ActionButton>
      <ActionButton
        className="button--small"
        icon={isLocked ? <Lock size={14} /> : <LockOpen size={14} />}
        action="lock"
        aria-pressed={isLocked}
        title="Ignore the favorite, exclude, clear, swap, and star keys"
        onClick={() => decisionGuard.setLocked(!isLocked)}
      >
        Lock Keys
      </ActionButton>
    </div>
  );
}
