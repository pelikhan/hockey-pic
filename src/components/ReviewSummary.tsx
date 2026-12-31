import { useMemo } from "react";
import { ChevronLeft, FolderOutput, ListChecks, SkipForward } from "lucide-react";
import { operatorVerdict } from "../lib/operatorEdits";
import type { PhotoRecord, RosterCoverageSummary } from "../types";
import { ActionButton } from "./ActionButton";
import { missingFramingText } from "./photoPresentation";

export interface ReviewSummaryProps {
  queue: readonly PhotoRecord[];
  allPhotos: readonly PhotoRecord[];
  coverage: readonly RosterCoverageSummary[];
  onReview: (photoIds: string[]) => void;
  onReviewUndecided: () => void;
  onBack: () => void;
  isSaving: boolean;
  onSave: () => void;
}

const photosText = (n: number) => `${n.toLocaleString("en-US")} ${n === 1 ? "photo" : "photos"}`;

/** Shown after the last photo in a review queue: what was decided and what is left. */
export function ReviewSummary({
  queue,
  allPhotos,
  coverage,
  onReview,
  onReviewUndecided,
  onBack,
  isSaving,
  onSave,
}: ReviewSummaryProps) {
  const verdicts = { auto: 0, pick: 0, reject: 0, blurry: 0, wrong_team: 0 };
  for (const photo of queue) verdicts[operatorVerdict(photo)] += 1;
  const undecided = verdicts.auto;
  const selectedCount = allPhotos.filter((p) => p.selectedForGame).length;
  // Every exclusion frees a place, and the ranking fills it with a photo nobody has seen.
  const unseen = useMemo(() => {
    const seen = new Set(queue.map((p) => p.id));
    return allPhotos
      .filter((p) => p.selectedForGame && p.operatorDecision === "auto" && !seen.has(p.id))
      .sort((a, b) => (a.selectionRank ?? 0) - (b.selectionRank ?? 0));
  }, [queue, allPhotos]);
  const missing = coverage.filter((c) => c.status === "missing");
  const partial = coverage.filter((c) => c.status === "partial");
  const names = (list: readonly RosterCoverageSummary[]) =>
    list
      .map((c) => {
        const needs = c.status === "partial" ? missingFramingText(c) : "";
        return `#${c.player.jerseyNumber} ${c.player.playerName}${needs && ` (needs ${needs})`}`;
      })
      .join(", ");

  return (
    <div className="review-summary">
      <dl className="review-summary__counts num">
        <div>
          <dt>Favorites</dt>
          <dd>{verdicts.pick}</dd>
        </div>
        <div>
          <dt>Excluded</dt>
          <dd>{verdicts.reject}</dd>
        </div>
        <div>
          <dt>Blurry</dt>
          <dd>{verdicts.blurry}</dd>
        </div>
        <div>
          <dt>Wrong team</dt>
          <dd>{verdicts.wrong_team}</dd>
        </div>
        <div>
          <dt>Undecided</dt>
          <dd>{undecided}</dd>
        </div>
        <div>
          <dt>Selected in the game</dt>
          <dd>{selectedCount}</dd>
        </div>
      </dl>

      <ul role="list" className="review-summary__notes">
        {unseen.length > 0 && (
          <li>
            {photosText(unseen.length)} in the selection {unseen.length === 1 ? "was" : "were"} not
            in this review.
          </li>
        )}
        {undecided > 0 && (
          <li>Undecided photos are saved too, if they are in the selection.</li>
        )}
        {missing.length > 0 && <li>No confirmed selected photo: {names(missing)}.</li>}
        {partial.length > 0 && <li>Below the per-player target: {names(partial)}.</li>}
        <li>Excluding a photo or flagging it as blurry or wrong team never deletes the file.</li>
      </ul>

      <div className="button-row">
        {unseen.length > 0 && (
          <ActionButton
            variant="primary"
            icon={<ListChecks size={16} />}
            onClick={() => onReview(unseen.map((p) => p.id))}
          >
            Review {photosText(unseen.length)}
          </ActionButton>
        )}
        {undecided > 0 && (
          <ActionButton icon={<SkipForward size={16} />} onClick={onReviewUndecided}>
            Go to First Undecided
          </ActionButton>
        )}
        <ActionButton
          variant={unseen.length > 0 ? "default" : "primary"}
          icon={<FolderOutput size={16} />}
          disabledReason={
            isSaving
              ? "Wait for saving to finish."
              : selectedCount === 0
                ? "No photos are selected."
                : null
          }
          onClick={onSave}
        >
          Save to Folder
        </ActionButton>
        <ActionButton
          icon={<ChevronLeft size={16} />}
          shortcut="←"
          aria-keyshortcuts="ArrowLeft"
          onClick={onBack}
        >
          Back to Last Photo
        </ActionButton>
      </div>
    </div>
  );
}
