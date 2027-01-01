import { useState } from "react";
import { RotateCcw } from "lucide-react";
import { ActionButton } from "./ActionButton";
import { ModalDialog } from "./ModalDialog";

export interface ResetModalProps {
  processedCount: number;
  /** True when the weights, quotas, or sharpness limit differ from the current defaults. */
  hasCustomScoring: boolean;
  onReset: (options: { useDefaultScoring: boolean }) => void;
  onClose: () => void;
}

export function ResetModal({ processedCount, hasCustomScoring, onReset, onClose }: ResetModalProps) {
  const [useDefaultScoring, setUseDefaultScoring] = useState(false);
  return (
    <ModalDialog
      title="Reset processing?"
      description={`This clears all filter results, favorites, exclusions, blurry flags, stars, player assignments, and crop overrides for ${processedCount.toLocaleString("en-US")} photos, so the next run starts fresh.`}
      onClose={onClose}
      footer={
        <>
          <ActionButton onClick={onClose}>Keep Results</ActionButton>
          <ActionButton
            variant="danger"
            icon={<RotateCcw size={16} />}
            onClick={() => onReset({ useDefaultScoring })}
          >
            Reset
          </ActionButton>
        </>
      }
    >
      <p>
        The original photo files on your card or folder are not changed. You need the card or
        folder with the original photos to run again.
      </p>
      {hasCustomScoring && (
        <label className="check">
          <input
            type="checkbox"
            checked={useDefaultScoring}
            onChange={(event) => setUseDefaultScoring(event.target.checked)}
          />
          <span>Also replace your saved weights and quotas with the current defaults</span>
        </label>
      )}
    </ModalDialog>
  );
}
