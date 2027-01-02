import {
  memo,
  useCallback,
  useDeferredValue,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { ArrowDown, ArrowUp, Ban, Crop, Droplet, Eye, Heart, Layers, List, ListChecks, Shirt, X } from "lucide-react";
import {
  autoCropEdit,
  confirmReviewEdit,
  cropAdjustmentEdit,
  decisionEdit,
  operatorVerdict,
  ratingEdit,
  VERDICT_LABELS,
  type OperatorEdit,
  type OperatorVerdict,
} from "../lib/operatorEdits";
import { isPhotoBlurry } from "../lib/photoAnalysis";
import {
  isActivePanoramicPhoto,
  resolveEffectivePanoramicAction,
} from "../lib/panoramicDetection";
import {
  CROP_AGGRESSIVENESS_DESCRIPTIONS,
  cropProfileLabel,
  effectivePhotoAutoCrop,
  formatCropAspectLabel,
  normalizeCropAdjustment,
} from "../lib/smartCrop";
import {
  CROP_AGGRESSIVENESS_LABELS,
  CROP_AGGRESSIVENESS_LEVELS,
  DEFAULT_CROP_AGGRESSIVENESS,
  type CropAggressiveness,
  type EnhanceCropMode,
  type PhotoRecord,
} from "../types";
import { ActionButton } from "./ActionButton";
import { blocksButtonKey, decisionGuard, isTextEntry } from "./decisionGuard";
import {
  DROPPED_EXPLANATIONS,
  FUNNEL_EXPLANATIONS,
  FUNNEL_LABELS,
} from "./filterFunnel";
import { HistoryControls, type OperatorHistoryControls } from "./HistoryControls";
import { Tooltip } from "./Tooltip";
import {
  countByFilter,
  formatGroupBadge,
  formatScoreboardSecondsBefore,
  formatTimeRange,
  displayRank,
  filterAndSortPhotos,
  formatExif,
  formatPlayer,
  FRAMING_LABELS,
  GALLERY_SORTS,
  isRejected,
  offBalanceLabel,
  formatPlayerFocus,
  PANORAMIC_PHASE_LABELS,
  PANORAMIC_TYPE_LABELS,
  photoMatchesGroupFilter,
  POSE_ARCHETYPE_LABELS,
  primaryAction,
  resolvePhotoPlayer,
  SCOREBOARD_EVENT_LABELS,
  type GalleryFilter,
  type GallerySort,
  type GalleryTab,
  type GalleryView,
  type GroupFilter,
  type LoadPhotoImage,
} from "./photoPresentation";
import { PhotoImage } from "./PhotoImage";
import { useLatestCallback } from "./useLatestCallback";
import { shortcutAction, useShortcuts } from "../lib/shortcuts";
import { reviewProgress, type ReviewFilter } from "../lib/review";
import { ShortcutSettings } from "./ShortcutSettings";

export interface PhotoGridProps {
  /** Every photo in the game. Filtering, sorting, and search happen here. */
  photos: readonly PhotoRecord[];
  view: GalleryView;
  onViewChange: (view: GalleryView) => void;
  /** Total target across the games in scope. */
  targetCount: number;
  /** Games ranked separately, each with its own portfolio. */
  gameCount?: number;
  loadImage: LoadPhotoImage;
  /** `orderedIds` is the visible order; pass it to the Loupe for previous and next. */
  onOpenPhoto: (photoId: string, orderedIds: string[]) => void;
  onEdit: (label: string, edits: OperatorEdit[]) => void;
  history: OperatorHistoryControls;
  /** Moves to a photo, for example after undo. Increase `count` for each request. */
  reveal?: { photoId: string; count: number } | null;
  /** False until the first photos are scored, when there is nothing to filter yet. */
  hasRanking: boolean;
  /** Read-only samples shown in the empty gallery before capture. */
  sourcePreviews?: ReactNode;
  needsJersey?: boolean;
  /** Current global auto-crop framing mode. */
  enhanceCropMode?: EnhanceCropMode;
  onEnhanceCropMode?: (mode: EnhanceCropMode) => void;
  /** Current global auto-crop aggressiveness preset. */
  cropAggressiveness?: CropAggressiveness;
  onCropAggressiveness?: (aggressiveness: CropAggressiveness) => void;
  learningControls?: ReactNode;
  resumeReview?: () => void;
  resumeLabel?: string;
}

const GROUP_FILTERS: Array<{ value: GroupFilter; label: string }> = [
  { value: "all", label: "All shots" },
  { value: "groups_only", label: "Groups only" },
  { value: "celebrations", label: "Celebrations" },
  { value: "portraits", label: "Shared portraits" },
  { value: "teammates", label: "Teammates" },
  { value: "duels", label: "Duels & battles" },
];

const FUNNEL_FILTER_LABELS: Partial<Record<GalleryFilter, string>> = {
  distinct: FUNNEL_LABELS.distinct,
  pose: FUNNEL_LABELS.pose,
  player_sharp: FUNNEL_LABELS.player_sharp,
  action: FUNNEL_LABELS.action,
  "dropped:distinct": "Dropped: burst repeats",
  "dropped:pose": "Dropped: unreadable or not analyzed for pose",
  "dropped:player_sharp": "Dropped: player blurry or back-focused",
  "dropped:action": "Dropped: not finalists",
  "dropped:selected": "Dropped: finalists that were not chosen",
};

const FUNNEL_FILTER_EXPLANATIONS: Partial<Record<GalleryFilter, string>> = {
  distinct: FUNNEL_EXPLANATIONS.distinct,
  pose: FUNNEL_EXPLANATIONS.pose,
  player_sharp: FUNNEL_EXPLANATIONS.player_sharp,
  action: FUNNEL_EXPLANATIONS.action,
  "dropped:distinct": DROPPED_EXPLANATIONS.distinct,
  "dropped:pose": DROPPED_EXPLANATIONS.pose,
  "dropped:player_sharp": DROPPED_EXPLANATIONS.player_sharp,
  "dropped:action": DROPPED_EXPLANATIONS.action,
  "dropped:selected": DROPPED_EXPLANATIONS.selected,
};

const GALLERY_TAB_EXPLANATIONS: Record<GalleryTab, string> = {
  selected:
    "Top-ranked picks balanced across the game up to your Photos per game target, plus any photos you Favorited.",
  panoramic:
    "Wide-angle action sequences (breakaways, rushes, net-front battles) detected for panoramic 21:9–32:9 framing.",
  off_balance:
    "Possible slips, falls, or collisions detected from player pose. Check for injuries or fouls before sharing.",
  all: "Every analyzed photo in this game, sorted by your selected metric.",
  assigned:
    "Photos matched to a player jersey number (by pose inference or manual assignment).",
  favorites: "Photos you marked Favorite. Favorites always stay in Best.",
  rejected:
    "Photos flagged as blurry, back-focused, wrong team, or manually excluded.",
};

const MIN_CARD_WIDTH = 216;
const LIST_ROW_HEIGHT = 52;
const DECISIONS: Record<OperatorVerdict, string> = {
  pick: "Favorite",
  reject: "Exclude",
  blurry: "Blurry",
  wrong_team: "Wrong team",
  auto: "Clear decision",
};
const GAP = 12;
const CARD_TEXT_REM = 5.75;
const OVERSCAN_ROWS = 2;

interface GridMetrics {
  columns: number;
  cardWidth: number;
  rowHeight: number;
  textHeight: number;
  viewportHeight: number;
}

function measure(el: HTMLElement): GridMetrics {
  const style = getComputedStyle(el);
  const width =
    el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
  const columns = Math.max(1, Math.floor((width + GAP) / (MIN_CARD_WIDTH + GAP)));
  const cardWidth = (width - GAP * (columns - 1)) / columns;
  const rem = parseFloat(getComputedStyle(document.documentElement).fontSize);
  const textHeight = Math.round(CARD_TEXT_REM * rem);
  return {
    columns,
    cardWidth,
    rowHeight: Math.round((cardWidth * 2) / 3 + textHeight),
    textHeight,
    viewportHeight: el.clientHeight,
  };
}

interface PlacedCard {
  index: number;
  x: number;
  y: number;
  width: number;
  height: number;
  isPanoramicWide: boolean;
  frameRatio: number;
}

function computeGridLayout(
  visible: readonly PhotoRecord[],
  metrics: GridMetrics | null,
  cropPreview: boolean,
  list: boolean,
): { items: PlacedCard[]; totalHeight: number } {
  if (!metrics || visible.length === 0) return { items: [], totalHeight: 0 };
  if (list) {
    return {
      items: visible.map((_, index) => ({
        index, x: 0, y: index * LIST_ROW_HEIGHT,
        width: metrics.columns * (metrics.cardWidth + GAP) - GAP,
        height: LIST_ROW_HEIGHT, isPanoramicWide: false, frameRatio: 1.5,
      })),
      totalHeight: visible.length * LIST_ROW_HEIGHT,
    };
  }
  const items: PlacedCard[] = [];
  let col = 0;
  let rowTop = 0;
  let rowMaxHeight = 0;

  for (let i = 0; i < visible.length; i += 1) {
    const photo = visible[i]!;
    const activeCrop = cropPreview ? effectivePhotoAutoCrop(photo) : null;
    const isPanoCrop = Boolean(
      activeCrop?.profile === "panoramic_action" && isActivePanoramicPhoto(photo),
    );
    const span = isPanoCrop && metrics.columns >= 2 ? 2 : 1;
    if (col + span > metrics.columns) {
      rowTop += rowMaxHeight + GAP;
      col = 0;
      rowMaxHeight = 0;
    }
    const width = metrics.cardWidth * span + GAP * (span - 1);
    const frameRatio = isPanoCrop && activeCrop ? Math.max(2.6, Math.min(5.0, activeCrop.aspectRatio)) : 1.5;
    const height = isPanoCrop
      ? Math.max(
          Math.round(width / frameRatio + metrics.textHeight),
          Math.round(metrics.rowHeight * 0.72),
        )
      : metrics.rowHeight;
    const x = col * (metrics.cardWidth + GAP);
    items.push({
      index: i,
      x,
      y: rowTop,
      width,
      height,
      isPanoramicWide: isPanoCrop,
      frameRatio,
    });
    rowMaxHeight = Math.max(rowMaxHeight, height);
    col += span;
    if (col >= metrics.columns) {
      rowTop += rowMaxHeight + GAP;
      col = 0;
      rowMaxHeight = 0;
    }
  }
  const totalHeight = Math.max(0, rowMaxHeight > 0 ? rowTop + rowMaxHeight : rowTop - GAP);
  return { items, totalHeight };
}

export const PhotoGrid = memo(function PhotoGrid({
  photos,
  view,
  onViewChange,
  targetCount,
  gameCount = 1,
  loadImage,
  onOpenPhoto,
  onEdit,
  history,
  reveal,
  hasRanking,
  sourcePreviews,
  needsJersey,
  enhanceCropMode,
  onEnhanceCropMode,
  cropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
  onCropAggressiveness,
  learningControls,
  resumeReview,
  resumeLabel,
}: PhotoGridProps) {
  const id = useId();
  const { bindings, label: keyLabel } = useShortcuts();
  const scrollRef = useRef<HTMLDivElement>(null);
  const deferredQuery = useDeferredValue(view.query);
  const { filter, sort, reverse = false, time, group = "all", review } = view;
  const hasPhotos = photos.length > 0 || Boolean(sourcePreviews);
  const ascending = ["rank", "capture_time", "file_name"].includes(sort) !== reverse;
  const [list, setList] = useState(false);
  const [checked, setChecked] = useState<Set<string>>(new Set());

  const visible = useMemo(
    () => filterAndSortPhotos(photos, { filter, sort, reverse, time, group, review, query: deferredQuery }),
    [photos, filter, sort, reverse, time, group, review, deferredQuery],
  );
  const groupCount = useMemo(
    () => photos.filter((p) => photoMatchesGroupFilter(p, "groups_only")).length,
    [photos],
  );
  const counts = useMemo(() => countByFilter(photos, time), [photos, time]);
  const indexById = useMemo(
    () => new Map(visible.map((photo, index) => [photo.id, index])),
    [visible],
  );

  const [metrics, setMetrics] = useState<GridMetrics | null>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [message, setMessage] = useState("");
  const [warning, setWarning] = useState("");
  const [cropPreview, setCropPreview] = useState(true);
  const lastActiveIndex = useRef(0);
  const focusWithin = useRef(false);
  const pendingFocus = useRef(false);

  const layout = useMemo(
    () => computeGridLayout(visible, metrics, cropPreview, list),
    [visible, metrics, cropPreview, list],
  );

  useLayoutEffect(() => {
    setChecked((current) => {
      if (!current.size) return current;
      const remaining = [...current].filter((id) => list && indexById.has(id));
      return remaining.length === current.size ? current : new Set(remaining);
    });
  }, [indexById, list]);

  const selectPhoto = useCallback((id: string) => {
    setChecked((current) => {
      const next = new Set(current);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }, []);

  const bulkEdit = (action: OperatorVerdict | number) => {
    const selected = visible.filter((photo) => checked.has(photo.id));
    const verb = typeof action === "number" ? `Rated ${action}/5` : VERDICT_LABELS[action];
    const label = `${verb} ${selected.length} ${selected.length === 1 ? "photo" : "photos"}`;
    onEdit(label, selected.map((photo) =>
      typeof action === "number" ? ratingEdit(photo, action, "gallery") : decisionEdit(photo, action),
    ));
    setChecked(new Set());
    setWarning("");
    setMessage(label);
  };

  const activeIndex =
    visible.length === 0
      ? -1
      : ((activeId !== null ? indexById.get(activeId) : undefined) ??
        Math.min(lastActiveIndex.current, visible.length - 1));
  const activeWasRemoved = activeId !== null && !indexById.has(activeId);

  const stride = list ? LIST_ROW_HEIGHT : metrics ? metrics.rowHeight + GAP : 1;

  useLayoutEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const update = () => setMetrics(measure(el));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const viewKey = `${list}|${filter}|${sort}|${reverse}|${time?.startMs}|${group}|${review?.join(",")}|${deferredQuery}`;
  const previousViewKey = useRef(viewKey);
  useLayoutEffect(() => {
    if (previousViewKey.current === viewKey) return;
    previousViewKey.current = viewKey;
    lastActiveIndex.current = 0;
    setActiveId(null);
    setScrollTop(0);
    scrollRef.current?.scrollTo({ top: 0 });
  }, [viewKey]);

  const scrollToIndex = (index: number) => {
    const el = scrollRef.current;
    const placed = layout.items[index];
    if (!el || !metrics || !placed) return;
    const top = placed.y;
    const padding = parseFloat(getComputedStyle(el).paddingTop);
    if (top < el.scrollTop) el.scrollTop = top;
    else if (top + placed.height + padding * 2 > el.scrollTop + el.clientHeight) {
      el.scrollTop = top + placed.height + padding * 2 - el.clientHeight;
    }
  };

  const focusActiveCard = () =>
    scrollRef.current
      ?.querySelector<HTMLElement>(
        document.activeElement instanceof HTMLInputElement && document.activeElement.type === "checkbox"
          ? 'input[type="checkbox"][tabindex="0"]'
          : '[data-card-open][tabindex="0"]',
      )
      ?.focus({ preventScroll: true });

  // The active card is always rendered, so it can take focus after any move. When
  // the focused card leaves the list (for example, excluded), its neighbor takes over.
  useLayoutEffect(() => {
    if (activeIndex >= 0) lastActiveIndex.current = activeIndex;
    const lostFocus =
      activeWasRemoved && focusWithin.current && document.activeElement === document.body;
    if (activeWasRemoved) setActiveId(visible[activeIndex]?.id ?? null);
    if (pendingFocus.current || lostFocus) {
      pendingFocus.current = false;
      if (activeIndex >= 0) focusActiveCard();
      else {
        focusWithin.current = false;
        document.getElementById("photo-gallery-main")?.focus();
      }
    }
  }, [activeIndex, activeWasRemoved, visible]);

  const moveTo = (index: number) => {
    const next = Math.max(0, Math.min(visible.length - 1, index));
    const target = visible[next];
    if (!target) return;
    scrollToIndex(next);
    if (next === activeIndex) return focusActiveCard();
    pendingFocus.current = true;
    setActiveId(target.id);
  };

  const pendingReveal = useRef<string | null>(null);
  const revealCount = reveal?.count ?? 0;
  const lastRevealCount = useRef(revealCount);
  const applyReveal = useLatestCallback(() => {
    const isNew = lastRevealCount.current !== revealCount;
    lastRevealCount.current = revealCount;
    if (isNew) pendingReveal.current = reveal?.photoId ?? null;
    if (pendingReveal.current === null) return;
    // The photo can come back into the list only after the ranking updates.
    const found = indexById.get(pendingReveal.current);
    if (found !== undefined) pendingReveal.current = null;
    else if (!isNew) return;
    const index = found ?? activeIndex;
    if (index < 0) return;
    const focused = document.activeElement;
    if (
      focusWithin.current ||
      focused === document.body ||
      focused?.id === "photo-gallery-main"
    ) {
      moveTo(index);
    } else {
      scrollToIndex(index);
      setActiveId(visible[index]!.id);
    }
  });
  useEffect(() => applyReveal(), [applyReveal, revealCount, indexById]);

  const decide = (photo: PhotoRecord, decision: OperatorVerdict) => {
    const verb = VERDICT_LABELS[decision];
    onEdit(`${verb} ${photo.fileName}`, [decisionEdit(photo, decision)]);
    setMessage(`${verb} ${photo.fileName}`);
    setWarning("");
  };
  const toggle = useLatestCallback((photo: PhotoRecord, decision: OperatorVerdict) =>
    decide(photo, operatorVerdict(photo) === decision ? "auto" : decision),
  );
  const toggleAutoCrop = useLatestCallback((photo: PhotoRecord) => {
    const nextDisabled = !photo.disableAutoCrop;
    const label = nextDisabled
      ? `Disabled auto-crop on ${photo.fileName}`
      : `Enabled auto-crop on ${photo.fileName}`;
    onEdit(label, [autoCropEdit(photo, nextDisabled)]);
    setMessage(label);
    setWarning("");
  });
  const stepCropAdjustment = useLatestCallback((photo: PhotoRecord, delta: number) => {
    if (!photo.layer2 || enhanceCropMode === "none") return;
    const current = photo.cropAdjustment ?? 0;
    const base = photo.disableAutoCrop
      ? delta > 0 && photo.autoCrop?.applied
        ? -20
        : 0
      : current;
    const next = normalizeCropAdjustment(base + delta);
    if (!photo.disableAutoCrop && next === current) return;
    const label =
      next === 0
        ? `Reset crop tightness on ${photo.fileName}`
        : next > 0
          ? `Cropped tighter (+${next}%) on ${photo.fileName}`
          : `Cropped looser (${next}%) on ${photo.fileName}`;
    onEdit(label, [cropAdjustmentEdit(photo, next)]);
    setCropPreview(true);
    setMessage(label);
    setWarning("");
  });
  const open = useLatestCallback((photo: PhotoRecord) => {
    setActiveId(photo.id);
    onOpenPhoto(
      photo.id,
      visible.map((p) => p.id),
    );
  });
  const activate = useCallback((photo: PhotoRecord) => {
    setActiveId(photo.id);
    setWarning("");
    decisionGuard.photoShown(photo.id, performance.now());
  }, []);
  const firstUndecided = visible.find((p) => p.operatorDecision === "auto") ?? visible[0];

  const findVerticalTarget = (rowDelta: number): number | null => {
    if (list) return activeIndex + rowDelta;
    const items = layout.items;
    const current = items[activeIndex];
    if (!current) return null;
    const rows: PlacedCard[][] = [];
    for (const item of items) {
      const prevRow = rows[rows.length - 1];
      if (!prevRow || Math.abs(prevRow[0]!.y - item.y) > 2) {
        rows.push([item]);
      } else {
        prevRow.push(item);
      }
    }
    const curRowIdx = rows.findIndex((row) => row.some((item) => item.index === activeIndex));
    if (curRowIdx < 0) return null;
    if (rowDelta < 0 && curRowIdx === 0) return null;
    const targetRowIdx = Math.max(0, Math.min(rows.length - 1, curRowIdx + rowDelta));
    const targetRow = rows[targetRowIdx]!;
    const currentCx = current.x + current.width * 0.5;
    let best = targetRow[0]!;
    let bestDist = Math.abs(best.x + best.width * 0.5 - currentCx);
    for (let i = 1; i < targetRow.length; i += 1) {
      const cand = targetRow[i]!;
      const dist = Math.abs(cand.x + cand.width * 0.5 - currentCx);
      if (dist < bestDist) {
        best = cand;
        bestDist = dist;
      }
    }
    return best.index;
  };

  const handleKeyDown = (event: KeyboardEvent) => {
    if (blocksButtonKey(event)) return event.preventDefault();
    if (!metrics || activeIndex < 0 || isTextEntry(event.target)) return;
    const action = shortcutAction(event, bindings);
    const pageRows = Math.max(1, Math.floor(metrics.viewportHeight / stride));
    let target: number | null | undefined;
    if (action === "previous") target = activeIndex - 1;
    else if (action === "next") target = activeIndex + 1;
    else if (action === "burstPrevious") target = findVerticalTarget(-1);
    else if (action === "burstNext") target = findVerticalTarget(1);
    else if (action === "pagePrevious") target = findVerticalTarget(-pageRows) ?? 0;
    else if (action === "pageNext") target = findVerticalTarget(pageRows) ?? visible.length - 1;
    else if (action === "first") target = 0;
    else if (action === "last") target = visible.length - 1;

    if (target !== undefined) {
      event.preventDefault();
      pendingReveal.current = null;
      if (target === null) return;
      moveTo(target);
      return;
    }
    const decisions: Record<string, OperatorVerdict> = {
      favorite: "pick", exclude: "reject", blurry: "blurry", wrongTeam: "wrong_team", clear: "auto",
    };
    const photo = visible[activeIndex];
    if (action === "crop" && photo && (photo.autoCrop?.applied || photo.disableAutoCrop)) {
      event.preventDefault();
      if (!event.repeat) toggleAutoCrop(photo);
      return;
    }
    if ((action === "cropLooser" || action === "cropTighter") && photo?.layer2 && enhanceCropMode !== "none") {
      event.preventDefault();
      if (!event.repeat) stepCropAdjustment(photo, action === "cropTighter" ? 20 : -20);
      return;
    }
    if ((action === "confirm" || action === "flag" || action?.startsWith("rating")) && photo) {
      event.preventDefault();
      const result = decisionGuard.check({
        photoId: photo.id, current: operatorVerdict(photo), next: operatorVerdict(photo),
        repeat: event.repeat, now: performance.now(),
      });
      if (!result.accepted) {
        if (result.reason !== "repeat") setWarning(result.message);
        return;
      }
      onEdit(`Reviewed ${photo.fileName}`, [
        action === "confirm" ? confirmReviewEdit(photo) : action === "flag"
          ? { photoId: photo.id, patch: { reviewReconsider: !photo.reviewReconsider } }
          : ratingEdit(photo, Number(action.slice(-1)), "gallery"),
      ]);
      return;
    }
    const decision = action ? decisions[action] : undefined;
    if (!decision || !photo) return;
    event.preventDefault();
    const verdict = decisionGuard.check({
      photoId: photo.id,
      current: operatorVerdict(photo),
      next: decision,
      repeat: event.repeat,
      now: performance.now(),
    });
    if (verdict.accepted) decide(photo, decision);
    else if (verdict.reason !== "repeat") {
      setWarning(verdict.message);
      setMessage(verdict.message);
    }
  };

  const rendered: PlacedCard[] = [];
  if (metrics) {
    const overscanPx = OVERSCAN_ROWS * stride;
    const minY = Math.max(0, scrollTop - overscanPx);
    const maxY = scrollTop + metrics.viewportHeight + overscanPx;
    let hasActive = false;
    for (const placed of layout.items) {
      if (placed.y + placed.height >= minY && placed.y <= maxY) {
        rendered.push(placed);
        if (placed.index === activeIndex) hasActive = true;
      }
    }
    if (activeIndex >= 0 && !hasActive && layout.items[activeIndex]) {
      rendered.push(layout.items[activeIndex]!);
    }
  }
  const totalHeight = layout.totalHeight;

  useEffect(() => {
    setMessage(`${visible.length} ${visible.length === 1 ? "photo" : "photos"} shown`);
  }, [visible.length, filter, time]);

  const filters: Array<{ value: GalleryTab; label: string }> = [
    {
      value: "selected",
      label: gameCount > 1
        ? `Best (~${targetCount.toLocaleString("en-US")}, ${gameCount} games)`
        : `Best (~${targetCount.toLocaleString("en-US")})`,
    },
    { value: "panoramic", label: "Panoramic" },
    { value: "off_balance", label: "Off balance" },
    { value: "all", label: "All Ranked" },
    { value: "assigned", label: "Assigned" },
    { value: "favorites", label: "Favorites" },
    { value: "rejected", label: "Blurry / Rejected" },
  ];
  const reviewStatus = reviewProgress(photos);
  const activeReviewFilterCount = review?.length ?? 0;

  return (
    <main id="photo-gallery-main" className="gallery" tabIndex={-1} aria-labelledby={`${id}-h`}>
      <h2 id={`${id}-h`} className="sr-only">
        Photo gallery
      </h2>
      <div className="gallery__toolbar">
        <div className="gallery__filters">
          <div className="segmented" role="group" aria-label="Show">
            {filters.map(({ value, label }) => (
              <Tooltip
                key={value}
                text={GALLERY_TAB_EXPLANATIONS[value]}
                align={value === "rejected" ? "end" : "start"}
              >
                {(tipId) => (
                  <button
                    type="button"
                    aria-pressed={filter === value}
                    aria-describedby={tipId}
                    onClick={() => onViewChange({ ...view, filter: value })}
                  >
                    {label}
                    <span className="num segmented__count">
                      <span className="sr-only">, </span>
                      {counts[value].toLocaleString("en-US")}
                      <span className="sr-only"> photos</span>
                    </span>
                  </button>
                )}
              </Tooltip>
            ))}
          </div>
          <details className="gallery__review">
            <summary>
              Review
              {activeReviewFilterCount > 0 && (
                <span className="num gallery__review-count">{activeReviewFilterCount}</span>
              )}
              <span className="num gallery__review-progress">
                {reviewStatus.reviewed}/{photos.length} reviewed
              </span>
            </summary>
            <div className="review-filters" role="group" aria-label="Human review filters">
              {([
                ["unreviewed", "AI-only / unreviewed"], ["reviewed", "Human-reviewed"],
                ["corrected", "Human-corrected"], ["flagged", "Flagged"],
              ] as const).map(([value, label]) => (
                <label key={value}><input type="checkbox" checked={review?.includes(value) ?? false} onChange={(event) =>
                  onViewChange({ ...view, review: event.target.checked
                    ? [...(review ?? []), value]
                    : review?.filter((item: ReviewFilter) => item !== value) })
                } />{label}</label>
              ))}
              {resumeReview && <ActionButton onClick={resumeReview}>{resumeLabel ?? "Resume review"}</ActionButton>}
            </div>
          </details>
          {filter === "off_balance" && (
            <span className="muted">
              Possible slips and falls. Check for injuries or fouls before sharing.
            </span>
          )}
          {FUNNEL_FILTER_LABELS[filter] && (
            <Tooltip text={FUNNEL_FILTER_EXPLANATIONS[filter]} align="end" wide>
              {(tipId) => (
                <button
                  type="button"
                  className="pill gallery__dropped"
                  aria-describedby={tipId}
                  onClick={() => {
                    onViewChange({ ...view, filter: "all" });
                    document.getElementById("photo-gallery-main")?.focus();
                  }}
                >
                  {FUNNEL_FILTER_LABELS[filter]}
                  <X size={14} />
                  <span className="sr-only">, remove this filter</span>
                </button>
              )}
            </Tooltip>
          )}
          {time && (
            <button
              type="button"
              className="pill gallery__dropped num"
              onClick={() => {
                onViewChange({ ...view, time: null });
                document.getElementById("photo-gallery-main")?.focus();
              }}
            >
              {formatTimeRange(time)}
              <X size={14} />
              <span className="sr-only">, remove this filter</span>
            </button>
          )}
          {learningControls}
        </div>
        <div className="gallery__tools">
          <ActionButton icon={<List size={15} />} aria-pressed={list} onClick={() => setList(!list)}>
            List view
          </ActionButton>
          <ActionButton
            variant="primary"
            icon={<ListChecks size={15} />}
            disabledReason={firstUndecided ? null : "No photos are shown."}
            title="Go through the shown photos one by one, starting at the first undecided one"
            onClick={() => firstUndecided && open(firstUndecided)}
          >
            Review
          </ActionButton>
          <ActionButton
            icon={<Crop size={15} />}
            aria-pressed={cropPreview}
            title="Show computed player auto-crops in gallery thumbnails"
            onClick={() => setCropPreview((v) => !v)}
          >
            Crop preview
          </ActionButton>
          {onEnhanceCropMode && (
            <ActionButton
              aria-pressed={enhanceCropMode === "adaptive"}
              disabledReason={
                enhanceCropMode === "none" ? "Auto-crop is turned off in Export Photos." : null
              }
              title="Allow cropping to the best Instagram-optimized ratio — landscape (3:2 / 4:3) or 4:5 portrait — with updated EXIF orientation and dimensions"
              onClick={() =>
                onEnhanceCropMode(enhanceCropMode === "adaptive" ? "original" : "adaptive")
              }
            >
              Portrait 4:5
            </ActionButton>
          )}
          {onCropAggressiveness && (
            <>
              <label htmlFor={`${id}-crop-agg`}>Crop</label>
              <select
                id={`${id}-crop-agg`}
                aria-label="Crop aggressiveness"
                value={cropAggressiveness}
                disabled={enhanceCropMode === "none"}
                title={
                  enhanceCropMode === "none"
                    ? "Auto-crop is turned off in Export Photos."
                    : `Crop aggressiveness: ${CROP_AGGRESSIVENESS_DESCRIPTIONS[cropAggressiveness]}`
                }
                onChange={(e) =>
                  onCropAggressiveness(e.target.value as CropAggressiveness)
                }
              >
                {CROP_AGGRESSIVENESS_LEVELS.map((level) => (
                  <option key={level} value={level}>
                    {CROP_AGGRESSIVENESS_LABELS[level]}
                  </option>
                ))}
              </select>
            </>
          )}
          {(groupCount > 0 || group !== "all") && (
            <>
              <label htmlFor={`${id}-group`}>Groups</label>
              <select
                id={`${id}-group`}
                value={group}
                onChange={(e) =>
                  onViewChange({ ...view, group: e.target.value as GroupFilter })
                }
              >
                {GROUP_FILTERS.map(({ value, label }) => (
                  <option key={value} value={value}>
                    {value === "groups_only" ? `${label} (${groupCount})` : label}
                  </option>
                ))}
              </select>
            </>
          )}
          <label htmlFor={`${id}-sort`}>Sort</label>
          <select
            id={`${id}-sort`}
            value={sort}
            onChange={(e) => onViewChange({ ...view, sort: e.target.value as GallerySort, reverse: false })}
          >
            {GALLERY_SORTS.map(({ value, label }) => (
              <option key={value} value={value}>
                {label}
              </option>
            ))}
          </select>
          <ActionButton
            icon={ascending ? <ArrowUp size={15} /> : <ArrowDown size={15} />}
            title="Reverse sort order"
            onClick={() => onViewChange({ ...view, reverse: !reverse })}
          >
            {ascending ? "Ascending" : "Descending"}
          </ActionButton>
          <label htmlFor={`${id}-search`} className="sr-only">
            Search photos
          </label>
          <input
            id={`${id}-search`}
            type="search"
            placeholder="Name, #14, action, or file"
            value={view.query}
            onChange={(e) => onViewChange({ ...view, query: e.target.value })}
          />
        </div>
      </div>

      <div className="gallery__status">
        {list && (
          <div className="gallery__bulk" role="group" aria-label="Bulk edit">
            <label className="check">
              <input
                type="checkbox"
                ref={(el) => {
                  if (el) el.indeterminate = checked.size > 0 && checked.size < visible.length;
                }}
                disabled={!visible.length}
                checked={visible.length > 0 && checked.size === visible.length}
                onChange={(e) => setChecked(e.target.checked ? new Set(indexById.keys()) : new Set())}
              />
              Select all {visible.length}
            </label>
            <span className="num" aria-live="polite">{checked.size} selected</span>
            {checked.size > 0 && (
              <>
                {Object.entries(DECISIONS).map(([action, label]) => (
                  <ActionButton key={action} onClick={() => bulkEdit(action as OperatorVerdict)}>
                    {label}
                  </ActionButton>
                ))}
                <select aria-label="Rate selected photos" value="" onChange={(e) => bulkEdit(Number(e.target.value))}>
                  <option value="" disabled>Set rating</option>
                  {[5, 4, 3, 2, 1, 0].map((n) => (
                    <option key={n} value={n}>{n === 0 ? "Clear rating" : `${n} / 5`}</option>
                  ))}
                </select>
                <ActionButton onClick={() => setChecked(new Set())}>Deselect</ActionButton>
              </>
            )}
          </div>
        )}
        <p id={`${id}-keys`} className={list ? "sr-only" : "gallery__keys"}>
          <span>
            <kbd>{keyLabel("previous")}</kbd> <kbd>{keyLabel("next")}</kbd> move
          </span>
          <span>
            <kbd>Space</kbd> open
          </span>
          <span>
            <kbd>{keyLabel("favorite")}</kbd> favorite
          </span>
          <span>
            <kbd>{keyLabel("exclude")}</kbd> exclude
          </span>
          <span>
            <kbd>{keyLabel("blurry")}</kbd> blurry
          </span>
          <span>
            <kbd>{keyLabel("wrongTeam")}</kbd> wrong team
          </span>
          <span>
            <kbd>{keyLabel("clear")}</kbd> clear
          </span>
          <span>
            <kbd>{keyLabel("crop")}</kbd> crop on/off
          </span>
          <span>
            <kbd>{keyLabel("confirm")}</kbd> confirm · <kbd>{keyLabel("flag")}</kbd> flag
          </span>
        </p>
        <HistoryControls {...history} warning={warning} />
        <ShortcutSettings />
      </div>

      <div
        ref={scrollRef}
        className="gallery__scroll"
        onScroll={(e) => setScrollTop(e.currentTarget.scrollTop)}
        onFocus={() => {
          focusWithin.current = true;
        }}
        onBlur={() => {
          focusWithin.current = false;
        }}
        onKeyDown={handleKeyDown}
      >
        {visible.length === 0 ? (
          <div className={sourcePreviews ? "empty empty--with-previews" : "empty"}>
            <p className="empty__title">
              {!hasPhotos
                ? "No photos yet"
                : hasRanking
                  ? "No photos match"
                  : "Ready to filter"}
            </p>
            <p className="muted">
              {!hasPhotos
                ? "Insert your Canon card. It appears in Finder as EOS_DIGITAL. Then choose Open SD Card / Folder."
                : !hasRanking
                  ? needsJersey
                    ? "Choose our jersey color above to start filtering."
                    : "Press Run. The best photos appear here while the filters work, and you can start choosing at once."
                  : filter === "favorites" && counts.favorites === 0 && !time
                  ? "Press F or click the heart on a photo. Favorites always count as Best."
                  : filter === "off_balance" && counts.off_balance === 0 && !time
                  ? "No clear slips or falls found. For older results, use Reset, then Run to check these photos."
                  : "Change the filter, time, or search."}
            </p>
            {sourcePreviews}
          </div>
        ) : (
          <ul
            role="list"
            aria-label="Photos"
            aria-describedby={`${id}-keys`}
            className="contact-sheet"
            style={{ blockSize: totalHeight }}
          >
            {metrics &&
              rendered.map((placed) => {
                const photo = visible[placed.index]!;
                return (
                  <PhotoCard
                    key={photo.id}
                    photo={photo}
                    rank={displayRank(photo, filter)}
                    position={placed.index + 1}
                    total={visible.length}
                    isActive={placed.index === activeIndex}
                    onSelectPhoto={list ? selectPhoto : undefined}
                    checked={checked.has(photo.id)}
                    x={placed.x}
                    y={placed.y}
                    width={placed.width}
                    height={placed.height}
                    isPanoramicWide={placed.isPanoramicWide}
                    frameRatio={placed.frameRatio}
                    cropPreview={cropPreview}
                    loadImage={loadImage}
                    onActivate={activate}
                    onOpen={open}
                    onToggle={toggle}
                    onToggleAutoCrop={toggleAutoCrop}
                  />
                );
              })}
          </ul>
        )}
      </div>
      <div className="sr-only" role="status">
        {message}
      </div>
    </main>
  );
});

interface PhotoCardProps {
  onSelectPhoto?: (id: string) => void;
  checked: boolean;
  photo: PhotoRecord;
  rank: number;
  position: number;
  total: number;
  isActive: boolean;
  x: number;
  y: number;
  width: number;
  height: number;
  isPanoramicWide: boolean;
  frameRatio: number;
  cropPreview: boolean;
  loadImage: LoadPhotoImage;
  onActivate: (photo: PhotoRecord) => void;
  onOpen: (photo: PhotoRecord) => void;
  onToggle: (photo: PhotoRecord, decision: OperatorVerdict) => void;
  onToggleAutoCrop: (photo: PhotoRecord) => void;
}

const PhotoCard = memo(function PhotoCard({
  onSelectPhoto,
  checked,
  photo,
  rank,
  position,
  total,
  isActive,
  x,
  y,
  width,
  height,
  isPanoramicWide,
  frameRatio,
  cropPreview,
  loadImage,
  onActivate,
  onOpen,
  onToggle,
  onToggleAutoCrop,
}: PhotoCardProps) {
  const { bindings, label } = useShortcuts();
  const player = resolvePhotoPlayer(photo);
  const verdict = operatorVerdict(photo);
  const activeCrop = effectivePhotoAutoCrop(photo);
  const tabIndex = isActive ? 0 : -1;
  if (onSelectPhoto) {
    return (
      <li
        className="card photo-row"
        aria-setsize={total}
        aria-posinset={position}
        data-checked={checked || undefined}
        data-rejected={isRejected(photo) || undefined}
        style={{ inlineSize: width, blockSize: height, transform: `translateY(${y}px)` }}
        onFocus={() => onActivate(photo)}
      >
        <input
          type="checkbox"
          aria-label={`Select ${photo.fileName}`}
          tabIndex={tabIndex}
          checked={checked}
          onChange={() => onSelectPhoto(photo.id)}
        />
        <button
          type="button"
          className="photo-row__open"
          data-card-open=""
          tabIndex={tabIndex}
          aria-haspopup="dialog"
          onClick={() => onOpen(photo)}
        >
          <span className="photo-row__preview">
            <PhotoImage photo={photo} variant="thumbnail" crop={cropPreview ? activeCrop : null} loadImage={loadImage} alt="" />
            <span className="gallery-score num" role="img" aria-label={`Score ${Math.round(photo.finalScore)}`}>
              {Math.round(photo.finalScore)}
            </span>
          </span>
          <span className="photo-row__rank num" aria-label={`Rank ${rank}`}>#{rank}</span>
          <span title={photo.relativePath}>{photo.fileName}</span>
          <span className="muted">{formatPlayer(player)}</span>
          <span className="num" aria-label={`${photo.starRating} stars`}>{photo.starRating} / 5</span>
          <span title={verdict === "auto" ? "Auto" : VERDICT_LABELS[verdict]}>
            {verdict === "auto" ? "Auto" : DECISIONS[verdict]}
          </span>
        </button>
      </li>
    );
  }
  const action = primaryAction(photo);
  const groupBadge = formatGroupBadge(photo);
  const balance = offBalanceLabel(photo);
  const exif = formatExif(photo.exif);
  const isPanoramic = isActivePanoramicPhoto(photo);
  const effectivePano = isPanoramic ? resolveEffectivePanoramicAction(photo) : null;
  const canToggleAutoCrop = Boolean(photo.autoCrop?.applied || photo.disableAutoCrop);
  const burstPosition = `${Math.max(
    0,
    Math.min(100, (photo.burstIndex / (photo.burstSize - 1)) * 100),
  )}%`;

  return (
    <li
      className={isPanoramicWide ? "card card--panoramic" : "card"}
      aria-setsize={total}
      aria-posinset={position}
      data-value={photo.operatorDecision}
      data-rejected={isRejected(photo) || undefined}
      style={{
        inlineSize: width,
        blockSize: height,
        transform: `translate(${x}px, ${y}px)`,
        ...(isPanoramicWide
          ? ({ "--pano-card-ratio": String(frameRatio) } as CSSProperties)
          : undefined),
      }}
      onFocus={() => onActivate(photo)}
    >
      <button
        type="button"
        className="card__open"
        data-card-open=""
        tabIndex={tabIndex}
        aria-haspopup="dialog"
        onClick={() => onOpen(photo)}
      >
        <span className="card__frame">
          <PhotoImage
            photo={photo}
            variant="thumbnail"
            crop={cropPreview ? activeCrop : null}
            loadImage={loadImage}
            alt=""
          />
          <span className="gallery-score num" role="img" aria-label={`Score ${Math.round(photo.finalScore)}`}>
            {Math.round(photo.finalScore)}
          </span>
          <span className="card__rank num">
            <span className="sr-only">Rank </span>#{rank}
          </span>
        </span>
        <span className="card__line">
          <span className="card__player">
            {formatPlayer(player)}
          </span>
        </span>
        <span className="card__details">
          <span className="card__chips">
            {balance && (
              <span
                className="chip"
                title="Possible slip, fall, or collision detected from player pose. Check for injuries or fouls before sharing."
              >
                Off balance · {balance}
              </span>
            )}
            {photo.layer2?.playerFocusQuality === "blurry" ||
            photo.layer2?.playerFocusQuality === "back_focused" ? (
              <span
                className="chip chip--fail"
                title={
                  photo.layer2.playerFocusQuality === "back_focused"
                    ? "Background is sharper than the player — camera focused behind the subject"
                    : "Player’s head and jersey fell below the minimum sharpness gate"
                }
              >
                {formatPlayerFocus(photo.layer2)}
              </span>
            ) : isPhotoBlurry(photo) || verdict === "blurry" ? (
              <span
                className="chip chip--fail"
                title="Player fell below the minimum sharpness gate or was marked blurry"
              >
                Blurry
              </span>
            ) : photo.layer2?.playerFocusQuality === "soft" ? (
              <span
                className="chip"
                title="Slightly soft focus measured on the player’s head and jersey"
              >
                {formatPlayerFocus(photo.layer2)}
              </span>
            ) : photo.layer2?.playerFocusQuality === "tack_sharp" ? (
              <span
                className="chip chip--eyes"
                title="Crisp focus measured directly on the player’s head and jersey"
              >
                {formatPlayerFocus(photo.layer2)}
              </span>
            ) : null}
            {verdict === "wrong_team" && (
              <span
                className="chip chip--fail"
                title="Flagged as opponent-dominant or wrong team (excluded from Best)"
              >
                Wrong team
              </span>
            )}
            {player?.isPoseInferred && (
              <span className="chip" title="Player inferred from learned pose">
                Pose ID
              </span>
            )}
            {photo.scoreboardAnchor && (
              <span
                className="chip chip--scoreboard"
                title={`Scoreboard bookmark (${photo.scoreboardAnchor.source}, ${Math.round(photo.scoreboardAnchor.confidence)}%) · backtracked ${photo.scoreboardAnchor.linkedPhotoCount} ${photo.scoreboardAnchor.linkedPhotoCount === 1 ? "frame" : "frames"}`}
              >
                Scoreboard
              </span>
            )}
            {photo.scoreboardBacktrack && (
              <span
                className="chip chip--event"
                title={`${SCOREBOARD_EVENT_LABELS[photo.scoreboardBacktrack.eventKind]} (${Math.round(photo.scoreboardBacktrack.confidence)}%)${photo.scoreboardBacktrack.secondsBeforeScoreboard !== null ? ` · ${formatScoreboardSecondsBefore(photo.scoreboardBacktrack.secondsBeforeScoreboard * 1000)} before ${photo.scoreboardBacktrack.anchorFileName}` : ` · before ${photo.scoreboardBacktrack.anchorFileName}`}${photo.scoreboardBacktrack.rankingBonus > 0 ? ` · +${photo.scoreboardBacktrack.rankingBonus.toFixed(1)}` : ""}`}
              >
                {SCOREBOARD_EVENT_LABELS[photo.scoreboardBacktrack.eventKind]}
              </span>
            )}
            {isPanoramic && effectivePano && (
              <span
                className="chip chip--panoramic"
                title={`Panoramic Action · ${PANORAMIC_TYPE_LABELS[effectivePano.type]} (${PANORAMIC_PHASE_LABELS[effectivePano.phase]}) · Score ${Math.round(effectivePano.scoreBreakdown?.panoramicScore ?? 0)}`}
              >
                Pano · {PANORAMIC_PHASE_LABELS[effectivePano.phase]}
                {activeCrop?.profile === "panoramic_action"
                  ? ` · ${formatCropAspectLabel(activeCrop.aspectRatio)}`
                  : ""}
              </span>
            )}
            {activeCrop && activeCrop.profile !== "panoramic_action" ? (
              <span
                className="chip chip--crop"
                title={`Auto-crop (${cropProfileLabel(activeCrop.profile)}, ${formatCropAspectLabel(activeCrop.aspectRatio)}, ${activeCrop.zoomFactor.toFixed(2)}×${photo.cropAdjustment ? `, ${photo.cropAdjustment > 0 ? "+" : ""}${photo.cropAdjustment}%` : ""})`}
              >
                {activeCrop.aspectRatio < 0.95
                  ? activeCrop.zoomFactor >= 1.05
                    ? `4:5 · ${activeCrop.zoomFactor.toFixed(1)}×`
                    : "4:5 portrait"
                  : `Crop ${activeCrop.zoomFactor.toFixed(1)}×`}
                {photo.cropAdjustment
                  ? ` (${photo.cropAdjustment > 0 ? "+" : ""}${photo.cropAdjustment}%)`
                  : ""}
              </span>
            ) : !isPanoramic && photo.autoCrop?.applied && photo.disableAutoCrop ? (
              <span className="chip" title="Auto-crop disabled on this photo">
                Crop off
              </span>
            ) : null}
            {groupBadge && (
              <span
                className="chip chip--group"
                title={`Multi-player interaction (${Math.round(photo.layer2?.groupInteraction?.groupInteractionScore ?? 0)}/100)`}
              >
                {groupBadge}
              </span>
            )}
            {photo.layer2 && (
              <span className="chip">{FRAMING_LABELS[photo.layer2.framingType]}</span>
            )}
            {!balance && photo.layer2?.poseArchetype &&
              photo.layer2.poseArchetype !== "unknown" &&
              !(
                photo.layer2.poseArchetype === "portrait_upper" &&
                photo.layer2.framingType === "portrait_closeup"
              ) && (
                <span className="chip">
                  {POSE_ARCHETYPE_LABELS[photo.layer2.poseArchetype]}
                </span>
              )}
            {photo.layer2?.eyesVisible && (
              <span className="chip chip--eyes">
                <Eye size={12} /> Eyes ✓
              </span>
            )}
            {action && <span className="chip">{action}</span>}
          </span>
          <span className="card__exif num">
            <span>{exif || photo.fileName}</span>
            {photo.burstSize > 1 && (
              <span
                className="card__burst"
                data-leader={photo.isBurstLeader || undefined}
                title={`Capture burst · frame ${photo.burstIndex + 1} of ${photo.burstSize}${photo.isBurstLeader ? " · lead frame" : ""}`}
              >
                <Layers size={12} />
                <span className="sr-only">Burst frame </span>
                {photo.burstIndex + 1}/{photo.burstSize}
                <span
                  className="card__burst-track"
                  aria-hidden="true"
                  style={{ "--burst-position": burstPosition } as CSSProperties}
                />
              </span>
            )}
          </span>
        </span>
      </button>
      <span className="card__actions" data-decision="">
        <button
          type="button"
          tabIndex={tabIndex}
          aria-pressed={verdict === "pick"}
          aria-keyshortcuts={bindings.favorite}
          aria-label={`Favorite ${photo.fileName}`}
          title={`Favorite (${label("favorite")}): always select this photo`}
          onClick={() => onToggle(photo, "pick")}
        >
          <Heart size={15} />
        </button>
        <button
          type="button"
          tabIndex={tabIndex}
          aria-pressed={verdict === "reject"}
          aria-keyshortcuts={bindings.exclude}
          aria-label={`Exclude ${photo.fileName}`}
          title={`Exclude (${label("exclude")})`}
          onClick={() => onToggle(photo, "reject")}
        >
          <Ban size={15} />
        </button>
        <button
          type="button"
          tabIndex={tabIndex}
          aria-pressed={verdict === "blurry"}
          aria-keyshortcuts={bindings.blurry}
          aria-label={`Flag ${photo.fileName} as blurry`}
          title={`Blurry (${label("blurry")})`}
          onClick={() => onToggle(photo, "blurry")}
        >
          <Droplet size={15} />
        </button>
        <button
          type="button"
          tabIndex={tabIndex}
          aria-pressed={verdict === "wrong_team"}
          aria-keyshortcuts={bindings.wrongTeam}
          aria-label={`Flag ${photo.fileName} as wrong team`}
          title={`Wrong team (${label("wrongTeam")})`}
          onClick={() => onToggle(photo, "wrong_team")}
        >
          <Shirt size={15} />
        </button>
        {canToggleAutoCrop && (
          <button
            type="button"
            data-crop-toggle=""
            tabIndex={tabIndex}
            aria-pressed={Boolean(photo.disableAutoCrop)}
            aria-keyshortcuts={bindings.crop}
            aria-label={
              photo.disableAutoCrop
                ? `Enable auto-crop for ${photo.fileName}`
                : `Disable auto-crop for ${photo.fileName}`
            }
            title={
              photo.disableAutoCrop
                ? `Auto-crop disabled (${label("crop")} to re-enable)`
                : `Disable auto-crop on this photo (${label("crop")})`
            }
            onClick={() => onToggleAutoCrop(photo)}
          >
            <Crop size={15} />
          </button>
        )}
      </span>
    </li>
  );
});
