import {
  useEffect,
  useEffectEvent,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
  type FormEvent,
  type KeyboardEvent,
  type PointerEvent,
} from "react";
import {
  ArrowLeftRight,
  Ban,
  ChevronLeft,
  ChevronRight,
  Crop,
  Droplet,
  Eraser,
  Hash,
  Heart,
  Maximize2,
  ScanEye,
  Shirt,
  SkipForward,
  Sparkles,
  SquareDashed,
  Star,
  UserCheck,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { resolveBlurSubject } from "../lib/backgroundBlur";
import { getPreviewEnhancementWorkerClient } from "../lib/computeWorkerClient";
import {
  formatWhiteBalanceSummary,
  shadowGuardEyeBox,
  type EnhancementMetrics,
} from "../lib/enhancePicks";
import {
  GROUP_CATEGORY_LABELS,
  groupCategoryLabel,
} from "../lib/groupInteraction";
import {
  autoCropEdit,
  burstEdits,
  cropAdjustmentEdit,
  cropModeOverrideEdit,
  confirmReviewEdit,
  decisionEdit,
  groupAutoCropEdit,
  groupCategoryEdit,
  groupExceptionalEdit,
  groupExcludeSubjectEdit,
  groupSetPrimaryEdit,
  operatorVerdict,
  panoramicOverrideEdit,
  playerAssignmentEdit,
  ratingEdit,
  resolvePlayerIdInput,
  scoreboardOverrideEdit,
  VERDICT_LABELS,
  type OperatorEdit,
  type OperatorVerdict,
} from "../lib/operatorEdits";
import {
  isActivePanoramicPhoto,
  resolveEffectivePanoramicAction,
} from "../lib/panoramicDetection";
import { measuredPlayerSharpness } from "../lib/photoAnalysis";
import { resolveCaptureTime } from "../lib/captureTime";
import {
  computePhotoAutoCrop,
  CROP_AGGRESSIVENESS_DESCRIPTIONS,
  cropProfileLabel,
  effectivePhotoAutoCrop,
  formatCropAspectLabel,
  normalizeCropAdjustment,
  normalizedRectToPixelRect,
  resolveOrientedFullDimensions,
} from "../lib/smartCrop";
import { loadPreference, savePreference } from "../lib/storage";
import {
  CROP_AGGRESSIVENESS_LABELS,
  CROP_AGGRESSIVENESS_LEVELS,
  DEFAULT_CROP_AGGRESSIVENESS,
  GROUP_INTERACTION_CATEGORIES,
  type AutoCropResult,
  type BackgroundBlurMode,
  type BlurSubject,
  type BoundingBoxNormalized,
  type CropAggressiveness,
  type EnhanceCropMode,
  type GroupConfirmationState,
  type GroupInteractionAnalysis,
  type GroupInteractionCategory,
  type Keypoint2D,
  type PanoramicActionAnalysis,
  type PanoramicOperatorOverride,
  type PhotoRecord,
  type SecondaryPlayerBox,
} from "../types";
import { ActionButton } from "./ActionButton";
import { BackgroundBlurSelect } from "./BackgroundBlurSelect";
import { blocksButtonKey, decisionGuard } from "./decisionGuard";
import { HistoryControls, type OperatorHistoryControls } from "./HistoryControls";
import { ModalDialog } from "./ModalDialog";
import { croppedImageStyles, PhotoImage, type ImageSize } from "./PhotoImage";
import {
  burstAlternatives,
  formatAction,
  formatExif,
  formatPlayer,
  formatScoreboardSecondsBefore,
  FRAMING_LABELS,
  offBalanceLabel,
  PANORAMIC_PERSPECTIVE_LABELS,
  PANORAMIC_PHASE_LABELS,
  PANORAMIC_TYPE_LABELS,
  formatPlayerFocus,
  POSE_ARCHETYPE_LABELS,
  POSE_SCORE_ENTRIES,
  resolvePhotoPlayer,
  SCOREBOARD_EVENT_LABELS,
  type DisplayPlayer,
  type LoadPhotoImage,
} from "./photoPresentation";
import { ReviewSummary } from "./ReviewSummary";
import { isHumanReviewed, nextUnreviewed, reviewProgress } from "../lib/review";
import { shortcutAction, useShortcuts } from "../lib/shortcuts";
import { ShortcutSettings } from "./ShortcutSettings";
import { ReviewFilmstrip } from "./ReviewFilmstrip";

export interface LoupeModalProps {
  /** Photos in navigation order, normally `orderedIds` from `PhotoGrid.onOpenPhoto`. */
  photos: readonly PhotoRecord[];
  /** Every photo in the game, for burst alternatives and replacements. */
  allPhotos: readonly PhotoRecord[];
  photoId: string;
  initialFrameId?: string;
  onPosition?: (queueId: string, activeFrameId: string) => void;
  /** Change it to show `photoId` even when the end-of-review summary is open. */
  revealCount?: number;
  history: OperatorHistoryControls;
  enhanceCropMode?: EnhanceCropMode;
  cropAggressiveness?: CropAggressiveness;
  onCropAggressiveness?: (aggressiveness: CropAggressiveness) => void;
  loadImage: LoadPhotoImage;
  loadOriginal: (photo: PhotoRecord) => Promise<Blob | null>;
  backgroundBlur?: BackgroundBlurMode;
  onBackgroundBlur?: (mode: BackgroundBlurMode) => void;
  onNavigate: (photoId: string) => void;
  /** Starts a new review queue at its first photo. */
  onReview: (photoIds: string[]) => void;
  isSaving: boolean;
  onClose: () => void;
  /** All edits in one call are undone together. */
  onEdit: (label: string, edits: OperatorEdit[]) => void;
  learningDetails?: (photo: PhotoRecord) => React.ReactNode;
}

const ADVANCE_KEY = "review-auto-advance";

const SKELETON: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];
const MIN_KEYPOINT_SCORE = 0.3;
const EYE_ZOOM = 4;
const MAX_SCROLL_ZOOM = 8;
const ORIGINAL_DELAY_MS = 80;
const DEFAULT_ENHANCE_SPLIT = 50;
const CROP_ADJUSTMENT_STEP = 20;

function formatCropAdjustmentLabel(adjustment: number, disabled: boolean): string {
  if (disabled) return "Off (full frame)";
  if (adjustment === 0) return "Auto";
  return adjustment > 0 ? `+${adjustment}% tighter` : `${adjustment}% looser`;
}

/**
 * Maps a visible before/after split percentage (`0..100`, left = Before/original,
 * right = After/enhanced) onto the `clip-path: inset(0 0 0 X%)` percentage of the
 * enhanced photo layer. In unzoomed views the compare frame matches the visible
 * photo bounds 1:1; when zoomed, the visible split is projected back into
 * normalized photo coordinates.
 */
export function computeEnhanceClipPercent(options: {
  splitPercent: number;
  zoomed: boolean;
  eyeBox: BoundingBoxNormalized | null;
  natural: ImageSize | null;
  stageSize: ImageSize | null;
  scrollZoom?: number;
}): number {
  const split = Math.max(0, Math.min(100, options.splitPercent));
  const scrollZoom = options.scrollZoom ?? 1;
  if (scrollZoom > 1 && options.natural && options.stageSize) {
    const { natural, stageSize } = options;
    const width = Math.min(stageSize.width, stageSize.height * natural.width / natural.height);
    if (width > 0) {
      const visibleFraction = Math.min(1, stageSize.width / (width * scrollZoom));
      return 50 + (split - 50) * visibleFraction;
    }
  }
  if (!options.zoomed || !options.eyeBox || !options.natural) {
    return split;
  }
  const { natural, stageSize, eyeBox } = options;
  if (natural.width <= 0 || natural.height <= 0) return split;
  const cx = (eyeBox.x1 + eyeBox.x2) / 2;
  const ratio = natural.width / natural.height;
  let stageToCanvasWidth = 1;
  if (stageSize && stageSize.width > 0 && stageSize.height > 0) {
    const canvasWidth = Math.min(stageSize.width, stageSize.height * ratio);
    if (canvasWidth > 0) stageToCanvasWidth = stageSize.width / canvasWidth;
  }
  const u = cx + (((split / 100) - 0.5) * stageToCanvasWidth) / EYE_ZOOM;
  return Math.max(0, Math.min(100, u * 100));
}

function photoAlt(photo: PhotoRecord) {
  return photo.layer3?.caption || `${formatPlayer(resolvePhotoPlayer(photo))}, photo ${photo.fileName}`;
}

function useLoupeOriginal(
  photo: PhotoRecord | undefined,
  loadOriginal: LoupeModalProps["loadOriginal"],
) {
  const [result, setResult] = useState<{
    photo: PhotoRecord;
    original: (ImageSize & { url: string; blob: Blob }) | null;
  } | null>(null);

  useEffect(() => {
    setResult(null);
    if (!photo) return;
    let cancelled = false;
    let url: string | undefined;
    const image = new Image();
    const release = () => {
      image.removeAttribute("src");
      if (url) URL.revokeObjectURL(url);
      url = undefined;
    };

    // Avoid starting full-size decodes for frames passed while holding an arrow key.
    const timer = window.setTimeout(async () => {
      try {
        const blob = await loadOriginal(photo);
        if (cancelled) return;
        if (!blob) return setResult({ photo, original: null });
        url = URL.createObjectURL(blob);
        image.src = url;
        await image.decode();
        if (cancelled) return;
        setResult({
          photo,
          original: { url, blob, width: image.naturalWidth, height: image.naturalHeight },
        });
      } catch {
        // The card may have been removed or the browser may not support this image.
        release();
        if (!cancelled) setResult({ photo, original: null });
      }
    }, ORIGINAL_DELAY_MS);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
      release();
    };
    // Reranking and operator edits replace the record but not the image.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [photo?.id, photo?.fingerprint, loadOriginal]);

  if (result && result.photo.id === photo?.id && result.photo.fingerprint === photo.fingerprint) {
    return result.original;
  }
  return undefined;
}

interface EnhancedLayerState {
  photoId: string;
  fingerprint: string;
  enhancementKey: string;
  source: "preview" | "original";
  bitmap: ImageBitmap;
  width: number;
  height: number;
  metrics: EnhancementMetrics;
}

function cropRectKey(rect: BoundingBoxNormalized | null): string {
  return rect
    ? `${rect.x1.toFixed(4)},${rect.y1.toFixed(4)},${rect.x2.toFixed(4)},${rect.y2.toFixed(4)}`
    : "full";
}

function useEnhancedPreview(
  photo: PhotoRecord | undefined,
  enabled: boolean,
  colorBalance: boolean,
  cropRect: BoundingBoxNormalized | null,
  blurSubject: BlurSubject | undefined,
  loadImage: LoadPhotoImage,
  originalBlob: Blob | null,
): EnhancedLayerState | null {
  const [state, setState] = useState<EnhancedLayerState | null>(null);
  const stateRef = useRef<EnhancedLayerState | null>(null);
  const eyeBox = shadowGuardEyeBox(photo?.layer2);
  const enhancementKey = JSON.stringify([colorBalance, cropRectKey(cropRect), cropRectKey(eyeBox), blurSubject]);
  const photoId = photo?.id ?? null;
  const fingerprint = photo?.fingerprint ?? null;

  useEffect(() => () => {
    stateRef.current?.bitmap.close();
    stateRef.current = null;
  }, []);

  useEffect(() => {
    const prev = stateRef.current;
    if (prev && (prev.photoId !== photoId || prev.fingerprint !== fingerprint)) {
      prev.bitmap.close();
      stateRef.current = null;
      setState(null);
    }
  }, [photoId, fingerprint]);

  useEffect(() => {
    if (!enabled || !photo || !photoId || !fingerprint) return;
    if (typeof createImageBitmap !== "function") return;

    const current = stateRef.current;
    const sameEnhancement =
      current !== null &&
      current.photoId === photoId &&
      current.fingerprint === fingerprint &&
      current.enhancementKey === enhancementKey;

    if (sameEnhancement && current.source === "original") return;
    if (sameEnhancement && current.source === "preview" && !originalBlob) return;

    let cancelled = false;
    const commit = (next: EnhancedLayerState) => {
      if (cancelled) {
        next.bitmap.close();
        return;
      }
      const prev = stateRef.current;
      stateRef.current = next;
      if (prev && prev !== next) prev.bitmap.close();
      setState(next);
    };

    const run = async () => {
      if (originalBlob) {
        try {
          const res = await getPreviewEnhancementWorkerClient().enhancePreviewLatest({
            blob: originalBlob,
            cropRect,
            blurSubject,
            colorBalance,
            eyeBox,
            maxDim: 2400,
          });
          if (!res) return;
          commit({
            photoId,
            fingerprint,
            enhancementKey,
            source: "original",
            ...res,
          });
          return;
        } catch {
          if (cancelled) return;
        }
      }

      if (sameEnhancement && current?.source === "preview") return;

      try {
        const previewBlob = await loadImage(photo, "preview");
        if (cancelled || !previewBlob) return;
        const res = await getPreviewEnhancementWorkerClient().enhancePreviewLatest({
          blob: previewBlob,
          cropRect,
          blurSubject,
          colorBalance,
          eyeBox,
          maxDim: 2048,
        });
        if (!res) return;
        commit({
          photoId,
          fingerprint,
          enhancementKey,
          source: "preview",
          ...res,
        });
      } catch {
        // Leave the un-enhanced preview visible if decoding fails.
      }
    };

    void run();
    return () => {
      cancelled = true;
    };
    // Reranking can replace `photo` without changing the pixels, crop, or focus geometry.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [enabled, photoId, fingerprint, enhancementKey, originalBlob, loadImage]);

  if (state && state.photoId === photoId && state.fingerprint === fingerprint &&
      state.enhancementKey === enhancementKey) {
    return state;
  }
  return null;
}

function EnhancedCanvas({
  bitmap,
  width,
  height,
  alt,
  crop,
  frameAspect,
  clipPercent,
}: {
  bitmap: ImageBitmap;
  width: number;
  height: number;
  alt: string;
  crop?: AutoCropResult | null;
  frameAspect?: number | null;
  clipPercent: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useLayoutEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || bitmap.width === 0 || bitmap.height === 0) return;
    // React can reuse the same canvas after effect cleanup (crop changes or Strict Mode).
    if (canvas.width !== width) canvas.width = width;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.drawImage(bitmap, 0, 0, width, height);
    return () => {
      canvas.width = 0;
    };
  }, [bitmap, width, height, crop?.applied]);

  const clipPath = clipPercent > 0 ? `inset(0 0 0 ${clipPercent.toFixed(4)}%)` : undefined;

  if (crop?.applied) {
    const { frameStyle, imageStyle } = croppedImageStyles(crop);
    return (
      <span className="photo-crop-stage">
        <span className="photo-crop" style={{ ...frameStyle, clipPath }}>
          <canvas
            ref={canvasRef}
            width={width}
            height={height}
            className="photo-image photo-image--cropped"
            style={imageStyle}
            role="img"
            aria-label={alt}
          />
        </span>
      </span>
    );
  }

  const ratio = frameAspect && frameAspect > 0 ? frameAspect : width / Math.max(1, height);
  return (
    <span className="photo-crop-stage">
      <span
        className="photo-crop loupe__enhance-frame"
        style={{ "--crop-ratio": String(ratio), clipPath } as CSSProperties}
      >
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          className="photo-image loupe__enhance-canvas"
          role="img"
          aria-label={alt}
        />
      </span>
    </span>
  );
}

function EnhanceCompareSlider({
  split,
  aspectRatio,
  scrollZoom,
  trackRef,
  onChange,
  onReset,
}: {
  split: number;
  aspectRatio: number | null;
  scrollZoom: number;
  trackRef: React.RefObject<HTMLDivElement | null>;
  onChange: (nextSplit: number) => void;
  onReset: () => void;
}) {
  const [dragging, setDragging] = useState(false);

  const updateFromClientX = (clientX: number) => {
    const el = trackRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const pct = ((clientX - rect.left) / rect.width) * 100;
    onChange(Math.max(0, Math.min(100, pct)));
  };

  const handlePointerDown = (event: PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    setDragging(true);
    updateFromClientX(event.clientX);
  };

  const handlePointerMove = (event: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    updateFromClientX(event.clientX);
  };

  const endDrag = (event: PointerEvent<HTMLDivElement>) => {
    if (!dragging) return;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
    setDragging(false);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const step = event.shiftKey ? 1 : 5;
    if (event.key === "ArrowLeft") {
      onChange(Math.max(0, split - step));
    } else if (event.key === "ArrowRight") {
      onChange(Math.min(100, split + step));
    } else if (event.key === "Home") {
      onChange(0);
    } else if (event.key === "End") {
      onChange(100);
    } else if (event.key === "Enter" || event.key === " ") {
      onReset();
    } else {
      return;
    }
    event.preventDefault();
    event.stopPropagation();
  };

  const rounded = Math.round(split);
  const frameStyle = aspectRatio
    ? ({
        "--compare-width": `${100 * aspectRatio * scrollZoom}cqb`,
        "--compare-height": `${100 * scrollZoom / aspectRatio}cqi`,
      } as CSSProperties)
    : undefined;

  return (
    <div
      ref={trackRef}
      className={`loupe__compare${aspectRatio ? " loupe__compare--framed" : ""}`}
      data-dragging={dragging || undefined}
      style={frameStyle}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      onDoubleClick={(event) => {
        event.preventDefault();
        onReset();
      }}
    >
      {split >= 8 && (
        <span className="loupe__compare-label loupe__compare-label--before" aria-hidden="true">
          Before
        </span>
      )}
      {split <= 92 && (
        <span className="loupe__compare-label loupe__compare-label--after" aria-hidden="true">
          After
        </span>
      )}
      <div
        className="loupe__compare-divider"
        style={{ left: `${split}%` }}
        role="slider"
        tabIndex={0}
        aria-label="Before and after enhancement split"
        aria-orientation="horizontal"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={rounded}
        aria-valuetext={`${rounded}% original, ${100 - rounded}% enhanced`}
        title="Drag or scroll left or right to compare Before (original) and After (enhanced). Double-click to reset to 50%."
        onKeyDown={handleKeyDown}
      >
        <span className="loupe__compare-line" aria-hidden="true" />
        <span className="loupe__compare-handle" aria-hidden="true">
          <ArrowLeftRight size={15} />
        </span>
      </div>
    </div>
  );
}

const FACE_LABELS = {
  frontal: "Facing the camera",
  three_quarter: "Three-quarter view",
  profile: "Profile",
  away: "Facing away",
  unknown: "Not detected",
} as const;

const GROUP_CONFIRMATION_LABELS: Record<GroupConfirmationState, string> = {
  provisional: "Provisional (pose only)",
  confirmed: "Confirmed (semantic + team)",
  operator_override: "Operator confirmed",
};

export function LoupeModal({
  photos,
  allPhotos,
  photoId,
  initialFrameId,
  onPosition,
  revealCount = 0,
  history,
  enhanceCropMode = "original",
  cropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS,
  onCropAggressiveness,
  loadImage,
  loadOriginal,
  backgroundBlur = "off",
  onBackgroundBlur,
  onNavigate,
  onReview,
  isSaving,
  onClose,
  onEdit,
  learningDetails,
}: LoupeModalProps) {
  const id = useId();
  const { bindings, label: keyLabel } = useShortcuts();
  const [controlsVisible, setControlsVisible] = useState(true);
  const [detailsExpanded, setDetailsExpanded] = useState(true);
  const detailsEdited = useRef(false);
  const [toolsExpanded, setToolsExpanded] = useState(false);
  const toolsEdited = useRef(false);
  const temporaryPlayerTools = useRef(false);
  const [extraControlsOpen, setExtraControlsOpen] = useState(false);
  const [annotationOpen, setAnnotationOpen] = useState(false);
  const [noteDraft, setNoteDraft] = useState<{ id: string; value: string } | null>(null);
  const annotationRef = useRef<HTMLInputElement>(null);
  const [comparisonId, setComparisonId] = useState<string | null>(null);
  const [comparisonView, setComparisonView] = useState({ scale: 1, x: 50, y: 50 });
  const [showOverlay, setShowOverlay] = useState(true);
  const [cropPreview, setCropPreview] = useState(true);
  const [cropAdjDraft, setCropAdjDraft] = useState<{ photoId: string; value: number } | null>(null);
  const [enhancePreview, setEnhancePreview] = useState(true);
  const [enhanceSplit, setEnhanceSplit] = useState(DEFAULT_ENHANCE_SPLIT);
  const [stageSize, setStageSize] = useState<ImageSize | null>(null);
  const [zoomed, setZoomed] = useState(false);
  const [scrollZoomState, setScrollZoom] = useState<{ photoId: string; scale: number } | null>(null);
  const [status, setStatus] = useState("");
  const [warning, setWarning] = useState("");
  const [sizes, setSizes] = useState<ReadonlyMap<string, ImageSize | null>>(new Map());
  const [alternative, setAlternative] = useState<{ queueId: string; photoId: string } | null>(
    () => initialFrameId ? { queueId: photoId, photoId: initialFrameId } : null,
  );
  const positionKey = useRef(`${photoId}:${revealCount}`);
  const [checked, setChecked] = useState<string[]>([]);
  const [finished, setFinished] = useState(false);
  const [autoAdvance, setAutoAdvance] = useState(true);
  useEffect(() => {
    let active = true;
    void loadPreference<boolean>("review-details-expanded").then((saved) => {
      if (active && !detailsEdited.current && typeof saved === "boolean") setDetailsExpanded(saved);
    }).catch(() => setStatus("Could not load details pane preference."));
    return () => { active = false; };
  }, []);
  useEffect(() => {
    let active = true;
    void loadPreference<boolean>("review-tools-expanded").then((saved) => {
      if (active && !toolsEdited.current && typeof saved === "boolean") setToolsExpanded(saved);
    }).catch(() => setStatus("Could not load review tools preference."));
    return () => { active = false; };
  }, []);
  useEffect(() => {
    let active = true;
    void loadPreference<boolean>(ADVANCE_KEY)
      .then((saved) => { if (active && saved === false) setAutoAdvance(false); })
      .catch(() => setStatus("Could not load auto-advance preference."));
    return () => { active = false; };
  }, []);
  const [playerDraftState, setPlayerDraftState] = useState<{ key: string; value: string } | null>(
    null,
  );
  const [playerErrorState, setPlayerErrorState] = useState<{ key: string; message: string } | null>(
    null,
  );
  const homeRef = useRef<HTMLDivElement>(null);
  const compareTrackRef = useRef<HTMLDivElement>(null);
  const playerInputRef = useRef<HTMLInputElement>(null);

  const index = photos.findIndex((p) => p.id === photoId);
  const queued = photos[index];
  const burst = useMemo(
    () => (queued ? burstAlternatives(allPhotos, queued) : []),
    [allPhotos, queued],
  );
  const queueIds = useMemo(() => new Set(photos.map((p) => p.id)), [photos]);
  const isAlternative = alternative?.queueId === photoId && alternative.photoId !== photoId;
  const photo =
    (isAlternative ? burst.find((p) => p.id === alternative.photoId) : undefined) ?? queued;
  const comparisonPhoto = comparisonId ? burst.find((p) => p.id === comparisonId) : undefined;
  const activeFrameId = photo?.id;
  const reportPosition = useEffectEvent((queueId: string, frameId: string) => onPosition?.(queueId, frameId));
  useEffect(() => {
    if (activeFrameId) reportPosition(photoId, activeFrameId);
  }, [photoId, activeFrameId]);

  // Neighbors stay decoded behind the current photo, so the next one appears at once.
  const at = burst.findIndex((p) => p.id === photo?.id);
  const stack = [
    ...new Map(
      [photo, queued, comparisonPhoto, photos[index + 1], photos[index + 2], photos[index - 1], burst[at - 1], burst[at + 1]]
        .filter((p): p is PhotoRecord => p !== undefined)
        .map((p) => [p.id, p]),
    ).values(),
  ];
  const stackKey = stack.map((p) => p.id).join("\n");

  // Slide the picture in from the side it came from; the parity flips the keyframes so each step replays.
  const [slide, setSlide] = useState({ queueId: photoId, photoId: photo?.id, index, at, step: 0, dir: "" });
  if (photo && (slide.queueId !== photoId || slide.photoId !== photo.id)) {
    const forward = slide.queueId !== photoId ? index > slide.index : at > slide.at;
    setSlide({
      queueId: photoId,
      photoId: photo.id,
      index,
      at,
      step: slide.step + 1,
      dir: forward ? "next" : "prev",
    });
  }
  const slideNav = slide.dir ? `${slide.dir}-${slide.step % 2}` : undefined;

  useEffect(() => {
    const key = `${photoId}:${revealCount}`;
    if (positionKey.current === key) return;
    positionKey.current = key;
    setFinished(false);
    setAlternative(null);
    setChecked([]);
    setComparisonId(null);
    setAnnotationOpen(false);
  }, [photoId, revealCount]);

  // An unmounted image has to decode again before it counts as seen.
  useEffect(() => {
    const mounted = new Set(stackKey.split("\n"));
    setSizes((prev) => new Map([...prev].filter(([key]) => mounted.has(key))));
  }, [stackKey]);

  const shownId = photo && !finished ? photo.id : null;
  const original = useLoupeOriginal(finished ? undefined : photo, loadOriginal);
  const committedActiveCrop = photo ? effectivePhotoAutoCrop(photo) : null;
  const isDraggingCropAdj = Boolean(photo && cropAdjDraft?.photoId === photo.id);
  const previewCropAdjustment = photo
    ? isDraggingCropAdj
      ? cropAdjDraft!.value
      : (photo.cropAdjustment ?? 0)
    : 0;
  const previewAutoCrop = useMemo(() => {
    if (!photo) return undefined;
    if (!isDraggingCropAdj) return photo.autoCrop;
    return computePhotoAutoCrop(
      {
        ...photo,
        cropAdjustment: previewCropAdjustment === 0 ? undefined : previewCropAdjustment,
      },
      enhanceCropMode,
      cropAggressiveness,
    );
  }, [photo, isDraggingCropAdj, previewCropAdjustment, enhanceCropMode, cropAggressiveness]);
  const activeCrop = isDraggingCropAdj
    ? (previewAutoCrop?.applied ? previewAutoCrop : null)
    : committedActiveCrop;
  const blurSubject = photo ? resolveBlurSubject(photo, backgroundBlur) : undefined;
  const previewActive = enhancePreview || Boolean(blurSubject);
  const enhanced = useEnhancedPreview(
    finished ? undefined : photo,
    previewActive,
    enhancePreview,
    committedActiveCrop?.rect ?? null,
    blurSubject,
    loadImage,
    original?.blob ?? null,
  );
  const enhancedMetrics = enhanced?.metrics ?? null;
  const isShown =
    shownId !== null && (original != null || sizes.get(shownId) != null || enhanced != null);
  const scrollZoom = scrollZoomState && scrollZoomState.photoId === shownId ? scrollZoomState.scale : 1;
  const eyeZoomActive = zoomed && Boolean(photo?.layer2?.eyeFocusBox);
  useEffect(() => setScrollZoom(null), [shownId]);
  useEffect(() => {
    decisionGuard.photoShown(isShown ? shownId : null, performance.now());
    setWarning("");
  }, [shownId, isShown]);

  useEffect(() => {
    if (shownId === null) return;
    const el = homeRef.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setStageSize((prev) =>
          prev && prev.width === rect.width && prev.height === rect.height
            ? prev
            : { width: rect.width, height: rect.height },
        );
      }
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [shownId]);

  const onPreviewWheel = useEffectEvent((event: WheelEvent) => {
    if (!isShown || !shownId || event.ctrlKey || event.metaKey) return;
    const stage = homeRef.current;
    if (!stage) return;
    const unit = event.deltaMode;
    const x = event.deltaX * (unit === 1 ? 16 : unit === 2 ? stage.clientWidth : 1);
    const y = event.deltaY * (unit === 1 ? 16 : unit === 2 ? stage.clientHeight : 1);
    if (Math.abs(x) > Math.abs(y)) {
      const width = compareTrackRef.current?.clientWidth;
      if (!width) return;
      event.preventDefault();
      setEnhanceSplit((split) => Math.max(0, Math.min(100, split + x * 100 / width)));
    } else if (y !== 0 && !event.shiftKey) {
      event.preventDefault();
      if (zoomed) setZoomed(false);
      setScrollZoom((previous) => {
        const current = previous?.photoId === shownId ? previous.scale : eyeZoomActive ? EYE_ZOOM : 1;
        const scale = Math.max(1, Math.min(MAX_SCROLL_ZOOM, current * Math.exp(-y / 500)));
        return { photoId: shownId, scale };
      });
    }
  });

  useEffect(() => {
    if (shownId === null) return;
    const stage = homeRef.current;
    const handleWheel = (event: WheelEvent) => onPreviewWheel(event);
    stage?.addEventListener("wheel", handleWheel, { passive: false });
    return () => stage?.removeEventListener("wheel", handleWheel);
  }, [shownId]);

  // Keys go to the focused element. When that element is gone, the keys must still work.
  useLayoutEffect(() => {
    if (document.activeElement === document.body) homeRef.current?.focus();
  });

  if (!queued || !photo) return null;

  const balance = offBalanceLabel(photo);
  const capture = resolveCaptureTime(photo);
  const { layer1, layer2, layer3 } = photo;
  const autoCrop = previewAutoCrop ?? photo.autoCrop;
  const committedCropAdjustment = photo.cropAdjustment ?? 0;
  const canAdjustCrop = Boolean(layer2 && enhanceCropMode !== "none");
  const canToggleAutoCrop = Boolean(autoCrop?.applied || photo.disableAutoCrop);
  const showCropped = cropPreview && !(zoomed && layer2?.eyeFocusBox) && activeCrop !== null;
  const showEnhanced = previewActive && enhanced !== null;
  const cropOutputDims = (() => {
    if (!autoCrop?.applied) return null;
    const full = resolveOrientedFullDimensions(photo.exif, layer1);
    if (full.width <= 0 || full.height <= 0) return null;
    return normalizedRectToPixelRect(autoCrop.rect, full.width, full.height);
  })();
  const playerSharpness = measuredPlayerSharpness(photo);
  const player = resolvePhotoPlayer(photo);
  const previous = photos[index - 1];
  const next = photos[index + 1];
  const eyeBox = layer2?.eyeFocusBox ?? null;
  const toggleEyeZoom = () => {
    setScrollZoom(null);
    setZoomed((value) => !value);
  };
  const verdict = operatorVerdict(photo);
  const surface = isAlternative ? "burst" : "loupe";
  const selectedFrames = burst.filter((p) => checked.includes(p.id));
  const decidedCount = reviewProgress(photos).reviewed;
  const gameProgress = reviewProgress(allPhotos);
  const nextUndecided = nextUnreviewed(photos, photoId);
  const recommendation = burst.find((p) => p.isBurstLeader) ?? queued;
  const operatorChoice = burst.find((p) => p.burstChoice === "replacement" && p.operatorDecision === "pick");

  const describe = (target: PhotoRecord) =>
    `Rank ${target.globalRank}, ${formatPlayer(resolvePhotoPlayer(target))}, score ${Math.round(target.finalScore)}` +
    (target.operatorDecision === "auto"
      ? ""
      : `, ${VERDICT_LABELS[operatorVerdict(target)].toLowerCase()}`);
  const go = (target: PhotoRecord | undefined, prefix = "") => {
    if (!target) return;
    setAlternative(null);
    setFinished(false);
    onNavigate(target.id);
    setStatus(`${prefix}${describe(target)}`);
  };
  const goForward = (prefix = "") => {
    if (next) return go(next, prefix);
    setFinished(true);
    setStatus(`${prefix}End of the list.`);
  };
  const stepBurst = (offset: number) => {
    const target = burst[at + offset];
    if (!target) return;
    setAlternative({ queueId: photoId, photoId: target.id });
    setStatus(`Burst photo ${at + offset + 1} of ${burst.length}. ${describe(target)}`);
  };

  const decide = (decision: OperatorVerdict) => {
    const verb = VERDICT_LABELS[decision];
    onEdit(`${verb} ${photo.fileName}`, [decisionEdit(photo, decision, surface)]);
    setWarning("");
    if (decision !== "auto" && autoAdvance && !isAlternative) goForward(`${verb}. `);
    else setStatus(verb);
  };
  const compare = (label: string, edits: OperatorEdit[]) => {
    onEdit(label, edits);
    setChecked([]);
    setWarning("");
    setStatus(label);
  };
  const swap = () => {
    if (operatorChoice?.id === photo.id) return;
    const other = operatorChoice?.id !== photo.id ? operatorChoice ?? recommendation : recommendation;
    if (other.id === photo.id) return;
    const edits = burstEdits("replace", [photo, other]);
    // A genuinely different moment remains a pick, even when another frame wins the comparison.
    if (other.burstChoice === "distinct") edits.splice(1);
    compare(`Replaced ${other.fileName} with ${photo.fileName}`, edits);
  };
  const confirm = () => {
    onEdit(`Confirmed ${photo.fileName}`, [confirmReviewEdit(photo)]);
    if (autoAdvance && !isAlternative) goForward("Confirmed. ");
  };
  const flag = () => onEdit(`Reconsider ${photo.fileName}`, [{
    photoId: photo.id, patch: { reviewReconsider: !photo.reviewReconsider },
  }]);
  const keepDistinct = () => compare(`Kept distinct moment ${photo.fileName}`, [{
    ...decisionEdit(photo, "pick", "burst"),
    patch: { ...decisionEdit(photo, "pick", "burst").patch, burstChoice: "distinct" },
  }]);
  const toggleComparison = () => {
    setComparisonView({ scale: 1, x: 50, y: 50 });
    setComparisonId(comparisonId ? null :
      (recommendation.id !== photo.id ? recommendation : burst.find((p) => p.id !== photo.id))?.id ?? null);
  };
  const rate = (rating: number) => {
    onEdit(
      rating === 0 ? `Cleared the stars on ${photo.fileName}` : `Rated ${photo.fileName} ${rating} of 5`,
      [ratingEdit(photo, rating, surface)],
    );
    setStatus(rating === 0 ? "Rating cleared" : `Rated ${rating} of 5`);
  };
  const toggleAdvance = () => {
    void savePreference(ADVANCE_KEY, !autoAdvance).catch(() => setStatus("Could not save auto-advance preference."));
    setAutoAdvance(!autoAdvance);
    setStatus(autoAdvance ? "Auto-advance off" : "Auto-advance on");
  };
  const toggleDetails = () => {
    detailsEdited.current = true;
    setDetailsExpanded(!detailsExpanded);
    void savePreference("review-details-expanded", !detailsExpanded).catch(() =>
      setStatus("Could not save details pane preference."),
    );
    if (detailsExpanded) homeRef.current?.focus();
  };
  const toggleTools = () => {
    toolsEdited.current = true;
    temporaryPlayerTools.current = false;
    setToolsExpanded(!toolsExpanded);
    void savePreference("review-tools-expanded", !toolsExpanded).catch(() =>
      setStatus("Could not save review tools preference."),
    );
    if (toolsExpanded) homeRef.current?.focus();
  };
  const setAutoCropDisabled = (disabled: boolean) => {
    setCropAdjDraft(null);
    if (Boolean(photo.disableAutoCrop) === disabled) return;
    onEdit(
      disabled
        ? `Disabled auto-crop on ${photo.fileName}`
        : `Enabled auto-crop on ${photo.fileName}`,
      [autoCropEdit(photo, disabled)],
    );
    setStatus(disabled ? "Auto-crop disabled on this photo" : "Auto-crop enabled on this photo");
  };
  const commitCropAdjustment = (rawAdjustment: number) => {
    const next = normalizeCropAdjustment(rawAdjustment);
    setCropAdjDraft(null);
    if (!photo.disableAutoCrop && next === committedCropAdjustment) return;
    const label =
      next === 0
        ? `Reset crop tightness on ${photo.fileName}`
        : next > 0
          ? `Cropped tighter (+${next}%) on ${photo.fileName}`
          : `Cropped looser (${next}%) on ${photo.fileName}`;
    onEdit(label, [cropAdjustmentEdit(photo, next)]);
    setCropPreview(true);
    setStatus(
      next === 0
        ? "Crop tightness reset to Auto"
        : next > 0
          ? `Crop tighter (+${next}%)`
          : `Crop looser (${next}%)`,
    );
  };
  const nudgeCrop = (delta: number) => {
    if (!canAdjustCrop) return;
    const base = photo.disableAutoCrop
      ? delta > 0 && photo.autoCrop?.applied
        ? -CROP_ADJUSTMENT_STEP
        : 0
      : committedCropAdjustment;
    commitCropAdjustment(base + delta);
  };
  const setCropModeOverride = (nextOverride: "original" | "adaptive" | null) => {
    if ((photo.cropModeOverride ?? null) === nextOverride) return;
    const label =
      nextOverride === null
        ? `Reset crop ratio on ${photo.fileName}`
        : nextOverride === "adaptive"
          ? `Allowed 4:5 portrait crop on ${photo.fileName}`
          : `Kept original ratio crop on ${photo.fileName}`;
    onEdit(label, [cropModeOverrideEdit(photo, nextOverride ?? undefined)]);
    setCropPreview(true);
    setStatus(
      nextOverride === null
        ? "Using global crop ratio"
        : nextOverride === "adaptive"
          ? "Allowing 4:5 portrait crop on this photo"
          : "Keeping original aspect ratio on this photo",
    );
  };

  const playerDraftKey = `${photo.id}::${photo.manualJerseyNumber ?? ""}::${photo.manualPlayerName ?? ""}`;
  const committedPlayerLabel =
    photo.manualJerseyNumber !== null
      ? photo.manualPlayerName
        ? `#${photo.manualJerseyNumber} ${photo.manualPlayerName}`
        : `#${photo.manualJerseyNumber}`
      : "";
  const playerDraft =
    playerDraftState?.key === playerDraftKey ? playerDraftState.value : committedPlayerLabel;
  const playerError = playerErrorState?.key === playerDraftKey ? playerErrorState.message : "";
  const isPlayerDraftDirty = playerDraft.trim() !== committedPlayerLabel.trim();

  const applyPlayerAssignment = (
    jerseyNumber: string | null,
    playerName: string | null,
  ) => {
    const edit = playerAssignmentEdit(photo, jerseyNumber, playerName);
    const assignedNum = edit.patch.manualJerseyNumber ?? null;
    const assignedName = edit.patch.manualPlayerName ?? null;
    onEdit(
      assignedNum
        ? `Assigned ${photo.fileName} to #${assignedNum}${assignedName ? ` ${assignedName}` : ""}`
        : `Cleared the player assignment on ${photo.fileName}`,
      [edit],
    );
    setPlayerDraftState(null);
    setPlayerErrorState(null);
    setStatus(
      assignedNum
        ? `Assigned main player to #${assignedNum}${assignedName ? ` ${assignedName}` : ""}`
        : "Cleared the manual player assignment",
    );
  };

  const handlePlayerDraftChange = (rawValue: string) => {
    setPlayerErrorState(null);
    setPlayerDraftState({ key: playerDraftKey, value: rawValue });
  };

  const finishPlayerEntry = () => {
    setExtraControlsOpen(false);
    if (temporaryPlayerTools.current) {
      setToolsExpanded(false);
      temporaryPlayerTools.current = false;
    }
    homeRef.current?.focus();
  };
  const handlePlayerIdSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const resolved = resolvePlayerIdInput(playerDraft);
    if (resolved.kind === "invalid") {
      setPlayerErrorState({ key: playerDraftKey, message: resolved.message });
      setStatus(resolved.message);
      return;
    }
    if (resolved.kind === "clear") {
      applyPlayerAssignment(null, null);
      finishPlayerEntry();
      return;
    }
    applyPlayerAssignment(resolved.jerseyNumber, resolved.playerName);
    finishPlayerEntry();
  };

  const playerPlaceholder =
    photo.manualJerseyNumber === null && player
      ? `Saved: #${player.jerseyNumber}${player.playerName ? ` ${player.playerName}` : ""}`
      : "# and optional name";
  const focusPlayer = () => {
    toolsEdited.current = true;
    temporaryPlayerTools.current = !toolsExpanded;
    setToolsExpanded(true);
    setExtraControlsOpen(true);
    requestAnimationFrame(() => { playerInputRef.current?.focus(); playerInputRef.current?.select(); });
  };

  const toggleEnhancePreview = () => {
    const nextEnabled = !enhancePreview;
    setEnhancePreview(nextEnabled);
    setStatus(
      nextEnabled ? "Enhancement preview on" : "Enhancement preview off (original)",
    );
  };

  /** Runs a decision key only when it was meant. */
  const guarded = (event: KeyboardEvent, decision: OperatorVerdict, run: () => void) => {
    const result = decisionGuard.check({
      photoId: photo.id,
      current: verdict,
      next: decision,
      repeat: event.repeat,
      now: performance.now(),
    });
    if (result.accepted) {
      setWarning("");
      run();
    }
    else if (result.reason !== "repeat") {
      setWarning(result.message);
      setStatus(result.message);
    }
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDialogElement>) => {
    if (blocksButtonKey(event)) return event.preventDefault();
    const target = event.target as HTMLElement;
    if (target.closest("select, input, textarea, [contenteditable=true]")) return;
    const action = shortcutAction(event, bindings);
    if (!action) return;
    if (action === "previous") {
      if (finished) setFinished(false);
      else go(previous);
    } else if (finished) {
      return;
    } else if (action === "next") {
      // Holding the key stops at the last photo.
      if (next || !event.repeat) goForward();
    } else if (action === "burstPrevious" || action === "burstNext") {
      stepBurst(action === "burstPrevious" ? -1 : 1);
    } else if (action === "favorite") {
      guarded(event, "pick", () => decide("pick"));
    } else if (action === "exclude") {
      guarded(event, "reject", () => decide("reject"));
    } else if (action === "blurry") {
      guarded(event, "blurry", () => decide("blurry"));
    } else if (action === "wrongTeam") {
      guarded(event, "wrong_team", () => decide("wrong_team"));
    } else if (action === "clear") {
      guarded(event, "auto", () => decide("auto"));
    } else if (action === "replace") {
      guarded(event, "pick", swap);
    } else if (action.startsWith("rating")) {
      guarded(event, verdict, () => rate(Number(action.slice(-1))));
    } else if (event.repeat) {
      return;
    } else if (action === "confirm") {
      guarded(event, verdict, confirm);
    } else if (action === "flag") {
      guarded(event, verdict, flag);
    } else if (action === "distinct") {
      guarded(event, "pick", keepDistinct);
    } else if (action === "compare") {
      toggleComparison();
    } else if (action === "select") {
      setChecked((ids) => ids.includes(photo.id) ? ids.filter((id) => id !== photo.id) : [...ids, photo.id]);
    } else if (action === "overlays") {
      setControlsVisible((v) => !v);
    } else if (action === "details") {
      toggleDetails();
    } else if (action === "tools") {
      toggleTools();
    } else if (action === "annotate") {
      setControlsVisible(true);
      setAnnotationOpen(true);
      requestAnimationFrame(() => annotationRef.current?.focus());
    } else if (action === "zoomIn" || action === "zoomOut" || action.startsWith("pan")) {
      setComparisonView((view) => ({
        scale: Math.max(1, Math.min(8, view.scale * (action === "zoomIn" ? 1.5 : action === "zoomOut" ? 1 / 1.5 : 1))),
        x: Math.max(0, Math.min(100, view.x + (action === "panRight" ? 10 : action === "panLeft" ? -10 : 0))),
        y: Math.max(0, Math.min(100, view.y + (action === "panDown" ? 10 : action === "panUp" ? -10 : 0))),
      }));
    } else if (action === "nextUnreviewed") {
      go(nextUndecided);
    } else if (action === "autoAdvance") {
      toggleAdvance();
    } else if (action === "enhance") {
      toggleEnhancePreview();
    } else if (action === "pose") {
      setShowOverlay((v) => !v);
    } else if (action === "crop" && canToggleAutoCrop) {
      setAutoCropDisabled(!photo.disableAutoCrop);
    } else if (action === "cropLooser" && canAdjustCrop) {
      nudgeCrop(-CROP_ADJUSTMENT_STEP);
    } else if (action === "cropTighter" && canAdjustCrop) {
      nudgeCrop(CROP_ADJUSTMENT_STEP);
    } else if (action === "cropPreview" && activeCrop) {
      setCropPreview((v) => !v);
    } else if (action === "zoom" && eyeBox) {
      toggleEyeZoom();
    } else if (action === "player") {
      focusPlayer();
    } else {
      return;
    }
    event.preventDefault();
  };

  if (finished) {
    return (
      <ModalDialog
        className="sheet--loupe"
        title="End of this review"
        onClose={onClose}
        onKeyDown={handleKeyDown}
        statusMessage={status}
        fallbackFocusId="photo-gallery-main"
      >
        <div ref={homeRef} tabIndex={-1} className="review-end">
          <ReviewSummary
            queue={photos}
            allPhotos={allPhotos}
            onReview={onReview}
            onReviewUndecided={() => go(photos.find((p) => !isHumanReviewed(p)))}
            onBack={() => setFinished(false)}
          />
          <HistoryControls {...history} />
        </div>
      </ModalDialog>
    );
  }

  const natural =
    original ??
    sizes.get(photo.id) ??
    (enhanced ? { width: enhanced.width, height: enhanced.height } : null);
  const isEyeZoomed = zoomed && eyeBox !== null && natural !== null;
  const compareAspectRatio = isEyeZoomed
    ? null
    : showCropped && activeCrop
      ? activeCrop.aspectRatio
      : natural && natural.height > 0
        ? natural.width / natural.height
        : null;
  const enhanceClipPercent = computeEnhanceClipPercent({
    splitPercent: enhanceSplit,
    zoomed: isEyeZoomed,
    eyeBox,
    natural: showCropped && activeCrop
      ? { width: activeCrop.aspectRatio, height: 1 }
      : natural,
    stageSize,
    scrollZoom,
  });

  return (
    <ModalDialog
      className={`sheet--loupe${detailsExpanded ? "" : " sheet--loupe-collapsed"}`}
      headerActions={
        <ActionButton
          action="details"
          icon={detailsExpanded ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          aria-expanded={detailsExpanded}
          aria-controls={`${id}-details`}
          onClick={toggleDetails}
        >
          {detailsExpanded ? "Collapse details" : "Expand details"}
        </ActionButton>
      }
      title={
        <>
          <span className="num">#{photo.globalRank}</span> {formatPlayer(player)}
        </>
      }
      description={
        <span className="num">
          {index + 1} of {photos.length} · {photo.fileName}
          {formatExif(photo.exif) && ` · ${formatExif(photo.exif)}`}
          {photo.exif.focalLengthMm ? ` · ${photo.exif.focalLengthMm} mm` : ""}
        </span>
      }
      onClose={onClose}
      onKeyDown={handleKeyDown}
      notice={
        isShown && !natural
          ? "Preview unavailable. Close the Loupe and open the original SD card or folder."
          : null
      }
      statusMessage={status}
      fallbackFocusId="photo-gallery-main"
    >
      <div className="loupe__stage" ref={homeRef} tabIndex={-1}>
        {warning && <p className="review-warning" role="alert">{warning}</p>}
        <div
          className="loupe__canvas"
          data-nav={slideNav}
          data-zoomed={(zoomed && eyeBox !== null) || undefined}
          style={
            zoomed && eyeBox && natural
              ? eyeZoomStyle(eyeBox, natural.width / natural.height)
              : { scale: scrollZoom > 1 ? scrollZoom : undefined }
          }
        >
          {stack.map((p) => (
            <div
              key={p.id}
              className="loupe__photo"
              data-current={(!original && p.id === photo.id) || undefined}
            >
              <PhotoImage
                photo={p}
                variant="preview"
                crop={p.id === photo.id && showCropped ? activeCrop : null}
                loadImage={loadImage}
                alt={photoAlt(p)}
                onReady={(readyId, size) =>
                  setSizes((prev) => new Map(prev).set(readyId, size))
                }
              />
            </div>
          ))}
          {original && (
            <div className="loupe__photo" data-current="">
              {showCropped && activeCrop ? (
                (() => {
                  const { frameStyle, imageStyle } = croppedImageStyles(activeCrop);
                  return (
                    <span className="photo-crop-stage">
                      <span className="photo-crop" style={frameStyle}>
                        <img
                          className="photo-image photo-image--cropped"
                          style={imageStyle}
                          src={original.url}
                          alt={photoAlt(photo)}
                          draggable={false}
                        />
                      </span>
                    </span>
                  );
                })()
              ) : (
                <img className="photo-image" src={original.url} alt={photoAlt(photo)} draggable={false} />
              )}
            </div>
          )}
          {enhanced && (
            <div className="loupe__photo" data-current={showEnhanced || undefined}>
              <EnhancedCanvas
                bitmap={enhanced.bitmap}
                width={enhanced.width}
                height={enhanced.height}
                alt={photoAlt(photo)}
                crop={showCropped ? activeCrop : null}
                frameAspect={natural && natural.height > 0 ? natural.width / natural.height : null}
                clipPercent={enhanceClipPercent}
              />
            </div>
          )}
          {controlsVisible && showOverlay && natural && layer2 && (
            <PoseOverlay
              width={natural.width}
              height={natural.height}
              subject={layer2.primarySubjectBox}
              eyes={layer2.eyeFocusBox}
              jersey={layer2.jerseyCropBox}
              keypoints={layer2.primaryKeypoints}
              primaryPlayer={player}
              groupInteraction={layer2.groupInteraction}
              excludedSubjectIds={photo.manualExcludedSubjectIds}
              primarySubjectId={photo.manualPrimarySubjectId}
              otherPlayerBoxes={layer2.otherPlayerBoxes}
              cropBox={autoCrop?.applied ? autoCrop.rect : null}
              cropDisabled={Boolean(photo.disableAutoCrop && !isDraggingCropAdj)}
              viewportBox={showCropped && activeCrop ? activeCrop.rect : null}
              hideScrim={zoomed && eyeBox !== null}
              panoramicAction={resolveEffectivePanoramicAction(photo)}
            />
          )}
        </div>
        {controlsVisible && showEnhanced && !comparisonPhoto && (
          <EnhanceCompareSlider
            split={enhanceSplit}
            aspectRatio={compareAspectRatio}
            scrollZoom={scrollZoom}
            trackRef={compareTrackRef}
            onChange={setEnhanceSplit}
            onReset={() => setEnhanceSplit(DEFAULT_ENHANCE_SPLIT)}
          />
        )}
        {comparisonPhoto && (
          <div className="review-comparison" role="group" aria-label="Synchronized burst comparison">
            {[comparisonPhoto, photo].map((frame, i) => (
              <div key={`${i}-${frame.id}`} className="review-comparison__frame">
                <div style={{ transform: `scale(${comparisonView.scale})`, transformOrigin: `${comparisonView.x}% ${comparisonView.y}%` }}>
                  <PhotoImage photo={frame} variant="preview" loadImage={loadImage} alt={`Comparison ${i + 1}: ${frame.fileName}`} />
                </div>
                <span>{i === 0 ? "Reference" : "Current"} · {frame.fileName}</span>
              </div>
            ))}
            <p>
              Sync zoom {comparisonView.scale.toFixed(1)}x <kbd>{keyLabel("zoomIn")}</kbd>/<kbd>{keyLabel("zoomOut")}</kbd>
              {" · "}Pan <kbd>{keyLabel("panLeft")}</kbd>/<kbd>{keyLabel("panRight")}</kbd>
              /<kbd>{keyLabel("panUp")}</kbd>/<kbd>{keyLabel("panDown")}</kbd>
              {" · "}Close <kbd>{keyLabel("compare")}</kbd>
            </p>
          </div>
        )}
        {controlsVisible && <div className="loupe__badges">
          {original === null && natural && <p>Preview only</p>}
          {previewActive && !(isShown && !natural) && (
            <p className="loupe__enhance-badge">
              <Sparkles size={13} aria-hidden="true" />
              {enhancePreview && blurSubject
                ? "Enhanced preview"
                : enhancePreview
                  ? "Color balance preview"
                  : "Background blur preview"}
            </p>
          )}
          {player?.isManual && (
            <p className="loupe__player-badge">
              <UserCheck size={14} aria-hidden="true" />
              Main player · {formatPlayer(player)}
            </p>
          )}
          {(() => {
            const effectivePano = resolveEffectivePanoramicAction(photo);
            return isActivePanoramicPhoto(photo) && effectivePano ? (
              <p className="chip--panoramic">
                Panoramic · {PANORAMIC_TYPE_LABELS[effectivePano.type]} ·{" "}
                {PANORAMIC_PHASE_LABELS[effectivePano.phase]}
              </p>
            ) : null;
          })()}
          {showCropped && activeCrop && (
            <p>
              Auto-crop · {cropProfileLabel(activeCrop.profile)} ·{" "}
              {formatCropAspectLabel(activeCrop.aspectRatio)} ·{" "}
              {activeCrop.zoomFactor.toFixed(2)}×
              {previewCropAdjustment !== 0 &&
                ` · ${previewCropAdjustment > 0 ? "+" : ""}${previewCropAdjustment}%`}
            </p>
          )}
          {autoCrop?.applied && photo.disableAutoCrop && !isDraggingCropAdj && (
            <p>Auto-crop disabled</p>
          )}
          {verdict !== "auto" && (
            <p className="loupe__decision" data-value={photo.operatorDecision}>
              <VerdictIcon verdict={verdict} size={14} />
              {VERDICT_LABELS[verdict]}
            </p>
          )}
          {isAlternative && (
            <p>
              Burst alternative. Press <kbd>{keyLabel("replace")}</kbd> to replace the recommendation.
            </p>
          )}
        </div>}
        {controlsVisible ? (
          <div className="review-overlay" aria-label="Photo review controls">
            <div className="review-overlay__row">
              <ActionButton action="previous" disabledReason={previous ? null : "First photo."} onClick={() => go(previous)}>Previous</ActionButton>
              <ActionButton action="next" onClick={() => goForward()}>{next ? "Next" : "Finish"}</ActionButton>
              <span className="review-overlay__ai">AI · {Math.round(photo.finalScore ?? 0)} · {photo.selectedForGame ? "Selected" : "Alternative"}{photo.isBurstLeader ? " · Recommended" : ""}</span>
              <ActionButton action="confirm" aria-pressed={isHumanReviewed(photo)} onClick={confirm}>
                {isHumanReviewed(photo) ? "Human reviewed" : "Confirm review"}
              </ActionButton>
              <ActionButton action="flag" aria-pressed={Boolean(photo.reviewReconsider)} onClick={flag}>
                {photo.reviewReconsider ? "Flagged for reconsideration" : "Flag"}
              </ActionButton>
              <ActionButton action="overlays" onClick={() => setControlsVisible(false)}>Hide controls</ActionButton>
            </div>
            <div className="review-overlay__row" data-decision="">
              <ActionButton action="select" aria-pressed={checked.includes(photo.id)} onClick={() => setChecked((ids) =>
                ids.includes(photo.id) ? ids.filter((id) => id !== photo.id) : [...ids, photo.id],
              )}>{checked.includes(photo.id) ? "Selected for comparison" : "Select frame"}</ActionButton>
              <ActionButton action="favorite" aria-pressed={verdict === "pick"} onClick={() => decide(verdict === "pick" ? "auto" : "pick")}>
                {verdict === "pick" ? "Human favorite" : "Favorite"}
              </ActionButton>
              <ActionButton action="exclude" aria-pressed={verdict === "reject"} onClick={() => decide(verdict === "reject" ? "auto" : "reject")}>Exclude</ActionButton>
              <span className="review-overlay__rating" role="group" aria-label="Human rating">
                {([0, 1, 2, 3, 4, 5] as const).map((rating) => (
                  <ActionButton key={rating} action={`rating${rating}`} aria-pressed={photo.starRating === rating} onClick={() => rate(rating)}>
                    {rating === 0 ? "No stars" : `${rating}*`}
                  </ActionButton>
                ))}
              </span>
            </div>
            <div className="review-overlay__row">
              <ActionButton action="player" onClick={focusPlayer}>
                {player?.isManual ? "Human" : "AI"} player · {formatPlayer(player)}
              </ActionButton>
              <ActionButton action="annotate" onClick={() => {
                setAnnotationOpen((value) => !value);
                requestAnimationFrame(() => annotationRef.current?.focus());
              }}>Note · {photo.reviewNote || "None"}</ActionButton>
              <span>Burst {at + 1}/{burst.length} <kbd>{keyLabel("burstPrevious")}</kbd>/<kbd>{keyLabel("burstNext")}</kbd></span>
              <span>Game {gameProgress.reviewed}/{gameProgress.total} reviewed <kbd>{keyLabel("nextUnreviewed")}</kbd> next unreviewed</span>
            </div>
            {annotationOpen && <form className="review-overlay__row" onSubmit={(event) => {
              event.preventDefault();
              const value = noteDraft?.id === photo.id ? noteDraft.value : photo.reviewNote ?? "";
              onEdit(`Annotated ${photo.fileName}`, [{ photoId: photo.id, patch: { reviewNote: value } }]);
              setAnnotationOpen(false);
              homeRef.current?.focus();
            }}>
              <label>Annotation <input
                ref={annotationRef}
                value={noteDraft?.id === photo.id ? noteDraft.value : photo.reviewNote ?? ""}
                onChange={(event) => setNoteDraft({ id: photo.id, value: event.target.value })}
                onKeyDown={(event) => {
                  if (event.key !== "Escape") return;
                  event.preventDefault();
                  event.stopPropagation();
                  setAnnotationOpen(false);
                  setNoteDraft(null);
                  homeRef.current?.focus();
                }}
              /></label>
              <button type="submit">Save note (Enter)</button>
              <button type="button" onClick={() => { setAnnotationOpen(false); homeRef.current?.focus(); }}>Cancel</button>
            </form>}
          </div>
        ) : <button type="button" className="review-overlay-restore" onClick={() => setControlsVisible(true)}>
          Show controls <kbd>{keyLabel("overlays")}</kbd>
        </button>}
      </div>

      <div className="loupe__controls">
        {burst.length > 1 && <>
          <div className="review-burst-actions" data-decision="">
            <span>Burst · {burst.length} frames, including filtered alternatives</span>
            <ActionButton action="replace" onClick={swap} disabledReason={
              photo.id === (operatorChoice ?? recommendation).id ? "Choose another frame first." : null
            }>Replace recommendation</ActionButton>
            <ActionButton action="distinct" aria-pressed={photo.burstChoice === "distinct"} onClick={keepDistinct}>Keep distinct moment</ActionButton>
            <ActionButton action="compare" aria-pressed={Boolean(comparisonId)} onClick={toggleComparison}>Compare / close</ActionButton>
          </div>
          <ReviewFilmstrip photos={burst} activeId={photo.id} loadImage={loadImage} burst queueIds={queueIds} onSelect={(p) =>
            setAlternative({ queueId: photoId, photoId: p.id })
          } />
        </>}
        <div className="review-tools-toggle">
          <ActionButton
            action="tools"
            className="button--small"
            icon={toolsExpanded ? <ChevronRight size={14} /> : <ChevronLeft size={14} />}
            aria-expanded={toolsExpanded}
            aria-controls={`${id}-review-tools`}
            onClick={toggleTools}
          >{toolsExpanded ? "Collapse review tools" : "Expand review tools"}</ActionButton>
        </div>
        <div id={`${id}-review-tools`} className="review-tools" hidden={!toolsExpanded}>
        <details className="review-queue" open={burst.length <= 1}>
          <summary>Review queue · {index + 1}/{photos.length}</summary>
          <ReviewFilmstrip photos={photos} activeId={photoId} loadImage={loadImage} onSelect={(p) => go(p)} />
        </details>

        <details className="review-extra-controls" open={extraControlsOpen}
          onToggle={(event) => setExtraControlsOpen(event.currentTarget.open)}>
          <summary>Photo controls and player assignment</summary>
        <div className="loupe__bar">
          <ActionButton
            icon={<ChevronLeft size={16} />}
            action="previous"
            disabledReason={previous ? null : "This is the first photo."}
            onClick={() => go(previous)}
          >
            Previous
          </ActionButton>
          <ActionButton
            icon={<ChevronRight size={16} />}
            action="next"
            onClick={() => goForward()}
          >
            {next ? "Next" : "Finish"}
          </ActionButton>
          <span className="loupe__group" data-decision="">
            <ActionButton
              icon={<Heart size={16} />}
              action="favorite"
              title="Always select this photo"
              aria-pressed={verdict === "pick"}
              onClick={() => decide(verdict === "pick" ? "auto" : "pick")}
            >
              Favorite
            </ActionButton>
            <ActionButton
              icon={<Ban size={16} />}
              action="exclude"
              aria-pressed={verdict === "reject"}
              onClick={() => decide(verdict === "reject" ? "auto" : "reject")}
            >
              Exclude
            </ActionButton>
            <ActionButton
              icon={<Droplet size={16} />}
              action="blurry"
              aria-pressed={verdict === "blurry"}
              onClick={() => decide(verdict === "blurry" ? "auto" : "blurry")}
            >
              Blurry
            </ActionButton>
            <ActionButton
              icon={<Shirt size={16} />}
              action="wrongTeam"
              title="Flag incorrect team or opponent-dominant photo"
              aria-pressed={verdict === "wrong_team"}
              onClick={() => decide(verdict === "wrong_team" ? "auto" : "wrong_team")}
            >
              Wrong team
            </ActionButton>
            <ActionButton
              icon={<Eraser size={16} />}
              action="clear"
              disabledReason={
                photo.operatorDecision === "auto" ? "This photo has no decision." : null
              }
              onClick={() => decide("auto")}
            >
              Clear
            </ActionButton>
            <ActionButton
              icon={<ArrowLeftRight size={16} />}
              action="replace"
              title="Replace the queued photo with this alternative"
              disabledReason={
                isAlternative
                  ? null
                  : burst.length > 1
                    ? "First press ↑ or ↓ to view another photo in this burst."
                    : "This photo has no burst alternatives."
              }
              onClick={swap}
            >
              Swap
            </ActionButton>
          </span>
          <ActionButton
            icon={<SkipForward size={16} />}
            action="nextUnreviewed"
            disabledReason={nextUndecided ? null : "Every other photo is human reviewed."}
            onClick={() => go(nextUndecided)}
          >
            Next Unreviewed
          </ActionButton>
          <ActionButton
            icon={<ScanEye size={16} />}
            action="zoom"
            aria-pressed={zoomed}
            disabledReason={eyeBox ? null : "No eyes were detected in this photo."}
            onClick={toggleEyeZoom}
          >
            Zoom to Eyes
          </ActionButton>
          <ActionButton
            icon={<Sparkles size={16} />}
            action="enhance"
            aria-pressed={enhancePreview}
            title="Preview export color balance and contrast"
            onClick={toggleEnhancePreview}
          >
            Enhance preview
          </ActionButton>
          {onBackgroundBlur && (
            <ActionButton
              icon={<Droplet size={16} />}
              aria-pressed={backgroundBlur !== "off"}
              disabledReason={isSaving ? "Wait for export to finish before changing background blur." : null}
              title="Cycle background blur mode (Off, Auto, On) for portrait face closeups"
              onClick={() => {
                const nextMode: BackgroundBlurMode =
                  backgroundBlur === "off" ? "auto" : backgroundBlur === "auto" ? "on" : "off";
                onBackgroundBlur(nextMode);
              }}
            >
              {backgroundBlur === "off"
                ? "Blur: Off"
                : backgroundBlur === "auto"
                  ? "Blur: Auto"
                  : "Blur: On"}
            </ActionButton>
          )}
          <ActionButton
            icon={<SquareDashed size={16} />}
            action="pose"
            aria-pressed={showOverlay}
            onClick={() => setShowOverlay((v) => !v)}
          >
            Overlay
          </ActionButton>
          <ActionButton
            icon={<ZoomOut size={16} />}
            action="cropLooser"
            disabledReason={
              !layer2
                ? "Analyze this photo before adjusting crop tightness."
                : enhanceCropMode === "none"
                  ? "Auto-crop is turned off in Export Photos."
                  : photo.disableAutoCrop || committedCropAdjustment <= -100
                    ? "Already at loosest crop."
                    : null
            }
            title="Crop less on this photo (wider framing)"
            onClick={() => nudgeCrop(-CROP_ADJUSTMENT_STEP)}
          >
            Crop less
          </ActionButton>
          <ActionButton
            icon={<ZoomIn size={16} />}
            action="cropTighter"
            disabledReason={
              !layer2
                ? "Analyze this photo before adjusting crop tightness."
                : enhanceCropMode === "none"
                  ? "Auto-crop is turned off in Export Photos."
                  : !photo.disableAutoCrop && committedCropAdjustment >= 100
                    ? "Already at tightest crop."
                    : null
            }
            title="Crop more on this photo (tighter framing)"
            onClick={() => nudgeCrop(CROP_ADJUSTMENT_STEP)}
          >
            Crop more
          </ActionButton>
          <ActionButton
            icon={<Maximize2 size={16} />}
            action="cropPreview"
            aria-pressed={cropPreview}
            disabledReason={activeCrop ? null : "No active auto-crop on this photo."}
            title="Compare cropped preview with full frame"
            onClick={() => setCropPreview((v) => !v)}
          >
            Crop preview
          </ActionButton>
          <ActionButton
            icon={<Crop size={16} />}
            action="crop"
            aria-pressed={Boolean(photo.disableAutoCrop)}
            disabledReason={
              canToggleAutoCrop ? null : "Auto-crop is already keeping the full frame on this photo."
            }
            title="Disable or re-enable auto-crop on this photo"
            onClick={() => setAutoCropDisabled(!photo.disableAutoCrop)}
          >
            {photo.disableAutoCrop ? "Auto-crop: Off" : "Disable auto-crop"}
          </ActionButton>
          <div className="stars" role="group" aria-label="Star rating" data-decision="">
            {[1, 2, 3, 4, 5].map((n) => (
              <button
                key={n}
                type="button"
                aria-pressed={photo.starRating === n}
                aria-keyshortcuts={bindings[`rating${n as 1 | 2 | 3 | 4 | 5}`]}
                aria-label={`${n} ${n === 1 ? "star" : "stars"}`}
                data-filled={n <= photo.starRating || undefined}
                onClick={() => rate(photo.starRating === n ? 0 : n)}
              >
                <Star size={17} />
              </button>
            ))}
          </div>
          <form
            className="loupe__player-assign"
            onSubmit={handlePlayerIdSubmit}
            aria-label="Assign player ID to main player"
          >
            <label htmlFor={`${id}-preview-player-id`} className="loupe__player-label">
              <Hash size={14} aria-hidden="true" />
              <span>Main player</span>
            </label>
            <span className="loupe__player-control">
              <input
                ref={playerInputRef}
                id={`${id}-preview-player-id`}
                type="text"
                inputMode="text"
                autoComplete="off"
                className="loupe__player-input num"
                value={playerDraft}
                placeholder={playerPlaceholder}
                aria-keyshortcuts={bindings.player}
                aria-invalid={Boolean(playerError) || undefined}
                aria-describedby={playerError ? `${id}-preview-player-error` : undefined}
                title={`Enter a jersey number and an optional name. Press ${keyLabel("player")} to edit.`}
                onChange={(e) => handlePlayerDraftChange(e.target.value)}
                onFocus={(e) => e.currentTarget.select()}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.preventDefault();
                    e.stopPropagation();
                    setPlayerDraftState(null);
                    setPlayerErrorState(null);
                    finishPlayerEntry();
                  } else if (e.key === "Enter" && !isPlayerDraftDirty) {
                    e.preventDefault();
                    finishPlayerEntry();
                  }
                }}
              />
              <kbd className="loupe__player-kbd" aria-hidden="true">
                {keyLabel("player")}
              </kbd>
            </span>
            <button
              type="submit"
              className="loupe__player-submit"
              disabled={!isPlayerDraftDirty}
            >
              Assign
            </button>
            {photo.manualJerseyNumber !== null && (
              <button
                type="button"
                className="loupe__player-clear"
                title="Clear the manual player assignment"
                aria-label="Clear the manual player assignment"
                onClick={() => {
                  applyPlayerAssignment(null, null);
                  homeRef.current?.focus();
                }}
              >
                <X size={14} aria-hidden="true" />
              </button>
            )}
            {playerError && (
              <span id={`${id}-preview-player-error`} className="loupe__player-error" role="alert">
                {playerError}
              </span>
            )}
          </form>
        </div>
        </details>

        <div className="loupe__bar loupe__bar--status">
          <div className="review-progress">
            <span id={`${id}-decided`} className="num">
              {decidedCount} of {photos.length} human reviewed
            </span>
            <div
              className="bar"
              role="progressbar"
              aria-labelledby={`${id}-decided`}
              aria-valuemin={0}
              aria-valuemax={photos.length}
              aria-valuenow={decidedCount}
            >
              <span style={{ inlineSize: `${(decidedCount / photos.length) * 100}%` }} />
            </div>
          </div>
          <label className="review-advance">
            <input
              type="checkbox"
              checked={autoAdvance}
              aria-keyshortcuts={bindings.autoAdvance}
              onChange={toggleAdvance}
            />
            Auto-advance <kbd aria-hidden="true">{keyLabel("autoAdvance")}</kbd>
          </label>
          <HistoryControls {...history} warning={warning} />
        </div>
        </div>
      </div>

      <div id={`${id}-details`} hidden={!detailsExpanded} className="loupe__inspector" role="region" aria-label="Photo details" tabIndex={0}>
        <ShortcutSettings />
        <section aria-label="Human review provenance">
          <h3>Human review</h3>
          <p>{isHumanReviewed(photo) ? `Reviewed ${new Date(photo.humanReview!.confirmedAt!).toLocaleString()}` : "AI only / unreviewed"}</p>
          {photo.humanReview?.corrected && <p>Human corrected</p>}
          {photo.reviewReconsider && <p>Flagged for reconsideration</p>}
          {photo.reviewNote && <p>{photo.reviewNote}</p>}
          <details>
            <summary>{photo.humanReview?.events.length ?? 0} provenance events</summary>
            {photo.humanReview?.events.map((event) => <p key={event.id}>
              {new Date(event.timestamp).toLocaleString()} · {event.kind} · {event.fields.join(", ") || "confirmed"} ·
              AI {Math.round(event.assessment.score)} · prompt {event.assessment.version.prompt ?? "unknown"} ·
              build {event.assessment.version.build?.slice(0, 7) ?? "unversioned"}
              {event.note && ` · ${event.note}`}
            </p>)}
          </details>
        </section>
        <p className="hint">
          Capture time: {capture.source.replaceAll("_", " ")} · precision{" "}
          {capture.precisionMs === null ? "unknown" : `${capture.precisionMs} ms`} ·
          capture burst {photo.burstIndex + 1} of {photo.burstSize}
        </p>
        {burst.length > 1 && (
          <section aria-labelledby={`${id}-burst`}>
            <h3 id={`${id}-burst`}>
              Same burst <kbd aria-hidden="true">{keyLabel("burstPrevious")}</kbd> <kbd aria-hidden="true">{keyLabel("burstNext")}</kbd>
            </h3>
            <ul className="burst" role="list">
              {burst.slice(Math.max(0, at - 2), at + 3).map((p) => (
                <li key={p.id}>
                  <button
                    type="button"
                    className="thumb"
                    aria-current={p.id === photo.id ? "true" : undefined}
                    aria-label={`${p.fileName}, ${describe(p)}`}
                    data-value={p.operatorDecision}
                    onClick={() => {
                      setAlternative({ queueId: photoId, photoId: p.id });
                      setStatus(describe(p));
                    }}
                  >
                    <PhotoImage photo={p} variant="thumbnail" loadImage={loadImage} alt="" />
                    <DecisionBadge verdict={operatorVerdict(p)} />
                    <span className="thumb__score num">{Math.round(p.finalScore)}</span>
                  </button>
                  {<label className="review-advance">
                    <input
                      type="checkbox"
                      aria-label={`Compare ${p.fileName}`}
                      checked={checked.includes(p.id)}
                      onChange={() => setChecked((ids) =>
                        ids.includes(p.id) ? ids.filter((key) => key !== p.id) : [...ids, p.id],
                      )}
                    />
                    #{p.globalRank}
                  </label>}
                </li>
              ))}
            </ul>
            {<>
            <p className="hint">
              Select frames with {keyLabel("select")} to keep several, record a preference, or record a tie.
            </p>
            <div className="loupe__group" data-decision="">
              <ActionButton
                title="Prefer the current frame over the explicitly selected frames"
                disabledReason={selectedFrames.some((p) => p.id !== photo.id) ? null : "Select another frame first."}
                onClick={() => compare(
                  `Preferred ${photo.fileName} over selected frames`,
                  burstEdits("best", [photo, ...selectedFrames.filter((p) => p.id !== photo.id)]),
                )}
              >
                Prefer over checked
              </ActionButton>
              <ActionButton
                disabledReason={selectedFrames.length < 2 ? "Check at least two frames." : null}
                onClick={() => compare(`Tied ${selectedFrames.length} frames`, burstEdits("tie", selectedFrames))}
              >
                Tie checked
              </ActionButton>
              <ActionButton
                disabledReason={!selectedFrames.length ? "Check one or more frames." : null}
                onClick={() => compare(`Kept ${selectedFrames.length} frames`, burstEdits("keep", selectedFrames))}
              >
                Keep checked
              </ActionButton>
              <ActionButton
                title="Exclude the current frame as a duplicate"
                onClick={() => compare(`Marked ${photo.fileName} as a duplicate`, burstEdits("duplicate", [photo]))}
              >
                Duplicate
              </ActionButton>
              <ActionButton
                title={`Exclude all ${burst.length} frames shown`}
                onClick={() => compare(`Excluded ${burst.length} frames`, burstEdits("none", burst))}
              >
                None usable
              </ActionButton>
            </div>
            </>}
          </section>
        )}

        {learningDetails?.(photo)}

        <section aria-labelledby={`${id}-player`}>
          <h3 id={`${id}-player`}>Player</h3>
          <p>{formatPlayer(player)}</p>
          {player?.isPoseInferred && photo.poseInference ? (
            <p className="hint hint--warn">
              Inferred from learned pose ({Math.round(photo.poseInference.confidence * 100)}% match,
              from {photo.poseInference.sampleCount} confirmed photos). Check or assign above.
            </p>
          ) : player?.source === "partial_deduction" && !player.isManual ? (
            <p className="hint hint--warn">
              Deduced from partial jersey/nameplate cues or teammate exclusion. Check or assign above.
            </p>
          ) : player?.source === "burst_propagation" && !player.isManual ? (
            <p className="hint hint--warn">
              Propagated from another frame in the same burst. Check or assign above.
            </p>
          ) : player?.source === "goalie_backfill" && !player.isManual ? (
            <p className="hint hint--warn">
              Saved attribution to the active goalie. Check or assign above.
            </p>
          ) : (
            layer3?.needsJerseyReview &&
            !player?.isManual && (
              <p className="hint hint--warn">The jersey number is uncertain. Check it.</p>
            )
          )}
        </section>

        {(photo.panoramicAction || layer2) && (() => {
          const effectivePano = resolveEffectivePanoramicAction(photo);
          const panoDisplay = effectivePano ?? photo.panoramicAction ?? null;
          const activePano = isActivePanoramicPhoto(photo);
          const validPlayerCount =
            layer2?.candidatePoses?.filter((c) => !c.isReferee).length ?? layer2?.playerCount ?? 0;
          const canConfirmPanoramic = Boolean(
            panoDisplay?.isCandidate ||
              (panoDisplay?.shooter && panoDisplay?.goalie) ||
              (photo.panoramicOverride?.shooterBox && photo.panoramicOverride?.goalieBox) ||
              validPlayerCount >= 2,
          );
          return (
          <section aria-labelledby={`${id}-panoramic`}>
            <h3 id={`${id}-panoramic`}>Panoramic action</h3>
            {panoDisplay && (
              <>
                {(panoDisplay.isCandidate || activePano) && (
                  <Meter
                    label="Panoramic score"
                    value={panoDisplay.scoreBreakdown?.panoramicScore ?? null}
                    strong={activePano}
                  />
                )}
                <dl className="facts">
                  <dt>Status</dt>
                  <dd>
                    {activePano
                      ? "Active panoramic"
                      : photo.panoramicOverride?.status === "rejected"
                        ? "Dismissed by operator"
                        : panoDisplay.isCandidate
                          ? "Candidate"
                          : "Standard frame"}
                  </dd>
                  {(panoDisplay.isCandidate || activePano) && (
                    <>
                      <dt>Play</dt>
                      <dd>{PANORAMIC_TYPE_LABELS[panoDisplay.type]}</dd>
                      <dt>Phase</dt>
                      <dd>{PANORAMIC_PHASE_LABELS[panoDisplay.phase]}</dd>
                      <dt>Perspective</dt>
                      <dd>{PANORAMIC_PERSPECTIVE_LABELS[panoDisplay.perspective]}</dd>
                    </>
                  )}
                  {panoDisplay.scoreBreakdown?.jointSharpness != null && (
                    <>
                      <dt>Joint focus</dt>
                      <dd className="num">
                        {Math.round(panoDisplay.scoreBreakdown.jointSharpness)}
                        {panoDisplay.hiResVerified ? " (hi-res)" : ""}
                      </dd>
                    </>
                  )}
                </dl>
              </>
            )}
            <div className="pano-controls">
              <div className="pano-presets" role="group" aria-label="Panoramic classification">
                <button
                  type="button"
                  aria-pressed={!photo.panoramicOverride?.status}
                  onClick={() => {
                    onEdit(`Reset panoramic classification on ${photo.fileName}`, [
                      panoramicOverrideEdit(photo, { status: undefined }),
                    ]);
                    setStatus("Panoramic classification set to Auto");
                  }}
                >
                  Auto
                </button>
                <button
                  type="button"
                  disabled={!canConfirmPanoramic}
                  title={
                    canConfirmPanoramic
                      ? "Promote this frame to active panoramic action"
                      : "Needs at least 2 detected players to frame a panoramic play."
                  }
                  aria-pressed={photo.panoramicOverride?.status === "confirmed"}
                  onClick={() => {
                    onEdit(`Confirmed panoramic on ${photo.fileName}`, [
                      panoramicOverrideEdit(photo, { status: "confirmed" }, "confirm_panoramic"),
                    ]);
                    setStatus("Confirmed as panoramic action");
                  }}
                >
                  Confirm panoramic
                </button>
                <button
                  type="button"
                  aria-pressed={photo.panoramicOverride?.status === "rejected"}
                  onClick={() => {
                    onEdit(`Marked ${photo.fileName} as not panoramic`, [
                      panoramicOverrideEdit(photo, { status: "rejected" }, "reject_panoramic"),
                    ]);
                    setStatus("Marked as not panoramic");
                  }}
                >
                  Not panoramic
                </button>
              </div>
              {activePano && (
                <>
                  <div className="pano-presets" role="group" aria-label="Panoramic aspect ratio">
                    {(
                      [
                        { label: "Auto", ratio: "auto" as const, disable: false },
                        { label: "32:9", ratio: 32 / 9, disable: false },
                        { label: "4:1", ratio: 4.0, disable: false },
                        { label: "40:9", ratio: 40 / 9, disable: false },
                        { label: "48:9", ratio: 48 / 9, disable: false },
                        { label: "Original", ratio: null, disable: true },
                      ] as Array<{
                        label: string;
                        ratio: number | "auto" | null;
                        disable: boolean;
                      }>
                    ).map((preset) => {
                      const active = preset.disable
                        ? Boolean(photo.panoramicOverride?.disablePanoramicCrop)
                        : !photo.panoramicOverride?.disablePanoramicCrop &&
                          (preset.ratio === "auto"
                            ? !photo.panoramicOverride?.preferredAspect ||
                              photo.panoramicOverride.preferredAspect === "auto"
                            : typeof photo.panoramicOverride?.preferredAspect === "number" &&
                              typeof preset.ratio === "number" &&
                              Math.abs(photo.panoramicOverride.preferredAspect - preset.ratio) < 0.05);
                      return (
                        <button
                          key={preset.label}
                          type="button"
                          aria-pressed={active}
                          onClick={() => {
                            const patch: Partial<PanoramicOperatorOverride> = preset.disable
                              ? { disablePanoramicCrop: true, preferredAspect: null }
                              : {
                                  disablePanoramicCrop: undefined,
                                  preferredAspect: preset.ratio === "auto" ? "auto" : preset.ratio,
                                };
                            onEdit(`Panoramic crop ${preset.label} on ${photo.fileName}`, [
                              panoramicOverrideEdit(
                                photo,
                                patch,
                                preset.disable ? "disable_panoramic_crop" : "adjust_panoramic_crop",
                              ),
                            ]);
                            setStatus(`Panoramic aspect set to ${preset.label}`);
                          }}
                        >
                          {preset.label}
                        </button>
                      );
                    })}
                  </div>
                  {!photo.panoramicOverride?.disablePanoramicCrop && (
                    <div className="pano-presets" role="group" aria-label="Panoramic vertical framing">
                      {(
                        [
                          { label: "Nudge up", delta: -0.05 },
                          { label: "Center Y", delta: 0 },
                          { label: "Nudge down", delta: 0.05 },
                        ] as const
                      ).map((nudge) => {
                        const currentOffset = photo.panoramicOverride?.verticalOffset ?? 0;
                        const nextOffset =
                          nudge.delta === 0
                            ? undefined
                            : Math.max(-0.2, Math.min(0.2, Number((currentOffset + nudge.delta).toFixed(2))));
                        return (
                          <button
                            key={nudge.label}
                            type="button"
                            aria-pressed={nudge.delta === 0 ? Math.abs(currentOffset) < 0.001 : false}
                            onClick={() => {
                              onEdit(`Adjusted panoramic framing (${nudge.label}) on ${photo.fileName}`, [
                                panoramicOverrideEdit(
                                  photo,
                                  { verticalOffset: nextOffset },
                                  "adjust_panoramic_crop",
                                ),
                              ]);
                              setStatus(`Panoramic vertical framing: ${nudge.label}`);
                            }}
                          >
                            {nudge.label}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </>
              )}
            </div>
          </section>
          );
        })()}

        {(photo.scoreboardAnchor ||
          photo.scoreboardBacktrack ||
          photo.scoreboardOverride ||
          (photo.layer1?.scoreboardLikelihood ?? 0) >= 35 ||
          photo.layer2?.playerCount === 0) && (
          <section aria-labelledby={`${id}-scoreboard`}>
            <h3 id={`${id}-scoreboard`}>Scoreboard event</h3>
            {photo.scoreboardBacktrack && (
              <dl className="facts">
                <dt>Event</dt>
                <dd>
                  {SCOREBOARD_EVENT_LABELS[photo.scoreboardBacktrack.eventKind]} (
                  {Math.round(photo.scoreboardBacktrack.confidence)}%)
                </dd>
                <dt>Timing</dt>
                <dd>
                  {photo.scoreboardBacktrack.secondsBeforeScoreboard !== null
                    ? `${formatScoreboardSecondsBefore(
                        photo.scoreboardBacktrack.secondsBeforeScoreboard * 1000,
                      )} before `
                    : "Before "}
                  {photo.scoreboardBacktrack.anchorFileName}
                </dd>
                <dt>Rank boost</dt>
                <dd className="num">
                  {photo.scoreboardBacktrack.rankingBonus > 0
                    ? `+${photo.scoreboardBacktrack.rankingBonus.toFixed(1)}`
                    : "0 (capped)"}
                </dd>
                {photo.scoreboardBacktrack.reasons.length > 0 && (
                  <>
                    <dt>Signals</dt>
                    <dd>{photo.scoreboardBacktrack.reasons.join(", ")}</dd>
                  </>
                )}
              </dl>
            )}
            {photo.scoreboardAnchor && (
              <dl className="facts">
                <dt>Bookmark</dt>
                <dd>
                  Scoreboard ({photo.scoreboardAnchor.source},{" "}
                  {Math.round(photo.scoreboardAnchor.confidence)}%)
                </dd>
                <dt>Backtracked</dt>
                <dd className="num">
                  {photo.scoreboardAnchor.linkedPhotoCount}{" "}
                  {photo.scoreboardAnchor.linkedPhotoCount === 1 ? "frame" : "frames"}
                </dd>
              </dl>
            )}
            {(photo.scoreboardAnchor ||
              photo.scoreboardOverride ||
              (photo.layer1?.scoreboardLikelihood ?? 0) >= 35 ||
              photo.layer2?.playerCount === 0) && (
              <div className="pano-controls">
                <div className="pano-presets" role="group" aria-label="Scoreboard classification">
                  <button
                    type="button"
                    aria-pressed={!photo.scoreboardOverride}
                    onClick={() => {
                      onEdit(`Reset scoreboard classification on ${photo.fileName}`, [
                        scoreboardOverrideEdit(photo, null),
                      ]);
                      setStatus("Scoreboard classification set to Auto");
                    }}
                  >
                    Auto
                  </button>
                  <button
                    type="button"
                    aria-pressed={photo.scoreboardOverride === "confirmed"}
                    onClick={() => {
                      onEdit(`Confirmed scoreboard bookmark on ${photo.fileName}`, [
                        scoreboardOverrideEdit(photo, "confirmed"),
                      ]);
                      setStatus("Confirmed as scoreboard bookmark — backtracking stream");
                    }}
                  >
                    Scoreboard
                  </button>
                  <button
                    type="button"
                    aria-pressed={photo.scoreboardOverride === "rejected"}
                    onClick={() => {
                      onEdit(`Dismissed scoreboard bookmark on ${photo.fileName}`, [
                        scoreboardOverrideEdit(photo, "rejected"),
                      ]);
                      setStatus("Marked as not a scoreboard");
                    }}
                  >
                    Not scoreboard
                  </button>
                </div>
              </div>
            )}
          </section>
        )}

        <section aria-labelledby={`${id}-enhance`}>
          <h3 id={`${id}-enhance`}>Enhancement preview</h3>
          <label className="review-advance">
            <input
              type="checkbox"
              checked={enhancePreview}
              onChange={toggleEnhancePreview}
            />
            Preview export enhancements <kbd aria-hidden="true">{keyLabel("enhance")}</kbd>
          </label>
          {onBackgroundBlur && (
            <BackgroundBlurSelect value={backgroundBlur} disabled={isSaving} onChange={onBackgroundBlur} />
          )}
          {backgroundBlur !== "off" && !blurSubject && (
            <p>Only single-player portrait face closeups support background blur. Skipped for this photo.</p>
          )}
          {previewActive && (
            <div className="loupe__compare-presets" role="group" aria-label="Before and after view">
              <button
                type="button"
                aria-pressed={enhanceSplit >= 99}
                onClick={() => setEnhanceSplit(100)}
              >
                Before
              </button>
              <button
                type="button"
                aria-pressed={enhanceSplit > 1 && enhanceSplit < 99}
                onClick={() => setEnhanceSplit(DEFAULT_ENHANCE_SPLIT)}
              >
                Split
              </button>
              <button
                type="button"
                aria-pressed={enhanceSplit <= 1}
                onClick={() => setEnhanceSplit(0)}
              >
                After
              </button>
            </div>
          )}
          {enhancedMetrics && (
            <dl className="facts">
              {backgroundBlur !== "off" && blurSubject && (
                <>
                  <dt>Background blur</dt>
                  <dd>{enhancedMetrics.backgroundBlurApplied ? "Applied" : "Skipped"}</dd>
                </>
              )}
              {enhancePreview && (
                <>
                  <dt>White balance</dt>
                  <dd className="num">{formatWhiteBalanceSummary(enhancedMetrics.whiteBalance)}</dd>
                  <dt>Contrast</dt>
                  <dd className="num">
                    {enhancedMetrics.contrastStretched
                      ? `${enhancedMetrics.low}–${enhancedMetrics.high} → ${Math.round(enhancedMetrics.black)}–${Math.round(enhancedMetrics.white)}`
                      : "Unchanged (flat range)"}
                  </dd>
                  <dt>Midtone lift</dt>
                  <dd className="num">
                    {enhancedMetrics.gamma < 0.995
                      ? `γ ${enhancedMetrics.gamma.toFixed(2)}`
                      : "None"}
                  </dd>
                  <dt>Tone region</dt>
                  <dd>{activeCrop ? "Active auto-crop" : "Full frame"}</dd>
                </>
              )}
            </dl>
          )}
        </section>

        {(layer2 || autoCrop || photo.disableAutoCrop) && (
          <section aria-labelledby={`${id}-crop`}>
            <h3 id={`${id}-crop`}>Auto-crop</h3>
            {canAdjustCrop && (
              <div className="loupe__crop-controls">
                <div className="range loupe__crop-range">
                  <label htmlFor={`${id}-crop-tightness`}>Crop tightness</label>
                  <output className="num" htmlFor={`${id}-crop-tightness`} aria-live="off">
                    {formatCropAdjustmentLabel(
                      previewCropAdjustment,
                      Boolean(photo.disableAutoCrop && !isDraggingCropAdj),
                    )}
                  </output>
                  <input
                    id={`${id}-crop-tightness`}
                    type="range"
                    min={-100}
                    max={100}
                    step={5}
                    value={photo.disableAutoCrop && !isDraggingCropAdj ? -100 : previewCropAdjustment}
                    style={{
                      "--fill": `${(((photo.disableAutoCrop && !isDraggingCropAdj ? -100 : previewCropAdjustment) + 100) / 200) * 100}%`,
                    } as CSSProperties}
                    aria-valuetext={formatCropAdjustmentLabel(
                      previewCropAdjustment,
                      Boolean(photo.disableAutoCrop && !isDraggingCropAdj),
                    )}
                    onChange={(event) => {
                      const next = Number(event.target.value);
                      setCropAdjDraft({ photoId: photo.id, value: next });
                      setCropPreview(true);
                    }}
                    onPointerUp={(event) => {
                      commitCropAdjustment(Number(event.currentTarget.value));
                    }}
                    onKeyUp={(event) => {
                      if (
                        event.key === "ArrowLeft" ||
                        event.key === "ArrowRight" ||
                        event.key === "ArrowUp" ||
                        event.key === "ArrowDown" ||
                        event.key === "Home" ||
                        event.key === "End" ||
                        event.key === "PageUp" ||
                        event.key === "PageDown"
                      ) {
                        commitCropAdjustment(Number(event.currentTarget.value));
                      }
                    }}
                    onBlur={(event) => {
                      if (isDraggingCropAdj) {
                        commitCropAdjustment(Number(event.currentTarget.value));
                      }
                    }}
                  />
                  <div className="range__ticks" aria-hidden="true">
                    <span>Looser</span>
                    <span>Auto</span>
                    <span>Tighter</span>
                  </div>
                </div>
                <div className="loupe__crop-presets" role="group" aria-label="Crop tightness presets">
                  <button
                    type="button"
                    className="button button--default"
                    aria-pressed={Boolean(photo.disableAutoCrop)}
                    onClick={() => setAutoCropDisabled(true)}
                  >
                    Full frame
                  </button>
                  <button
                    type="button"
                    className="button button--default"
                    disabled={Boolean(photo.disableAutoCrop) || committedCropAdjustment <= -100}
                    onClick={() => nudgeCrop(-CROP_ADJUSTMENT_STEP)}
                  >
                    − Less
                  </button>
                  <button
                    type="button"
                    className="button button--default"
                    aria-pressed={!photo.disableAutoCrop && committedCropAdjustment === 0}
                    onClick={() => commitCropAdjustment(0)}
                  >
                    Auto
                  </button>
                  <button
                    type="button"
                    className="button button--default"
                    disabled={!photo.disableAutoCrop && committedCropAdjustment >= 100}
                    onClick={() => nudgeCrop(CROP_ADJUSTMENT_STEP)}
                  >
                    + More
                  </button>
                  <button
                    type="button"
                    className="button button--default"
                    aria-pressed={!photo.disableAutoCrop && committedCropAdjustment >= 100}
                    onClick={() => commitCropAdjustment(100)}
                  >
                    Tightest
                  </button>
                </div>
                <div className="field">
                  <span className="loupe__crop-sublabel" id={`${id}-crop-ratio-label`}>
                    Framing ratio (this photo)
                  </span>
                  <div
                    className="segmented loupe__crop-ratio"
                    role="group"
                    aria-labelledby={`${id}-crop-ratio-label`}
                  >
                    <button
                      type="button"
                      aria-pressed={!photo.cropModeOverride}
                      onClick={() => setCropModeOverride(null)}
                    >
                      Default
                    </button>
                    <button
                      type="button"
                      aria-pressed={photo.cropModeOverride === "original"}
                      onClick={() => setCropModeOverride("original")}
                    >
                      Original
                    </button>
                    <button
                      type="button"
                      aria-pressed={photo.cropModeOverride === "adaptive"}
                      onClick={() => setCropModeOverride("adaptive")}
                    >
                      4:5 Portrait
                    </button>
                  </div>
                </div>
              </div>
            )}
            {onCropAggressiveness && (
              <div className="field loupe__crop-global">
                <label htmlFor={`${id}-crop-agg`}>General aggressiveness</label>
                <select
                  id={`${id}-crop-agg`}
                  value={cropAggressiveness}
                  disabled={enhanceCropMode === "none"}
                  onChange={(event) =>
                    onCropAggressiveness(event.target.value as CropAggressiveness)
                  }
                >
                  {CROP_AGGRESSIVENESS_LEVELS.map((level) => (
                    <option key={level} value={level}>
                      {CROP_AGGRESSIVENESS_LABELS[level]}
                    </option>
                  ))}
                </select>
                <p className="hint">
                  {enhanceCropMode === "none"
                    ? "Auto-crop is turned off in Export Photos."
                    : CROP_AGGRESSIVENESS_DESCRIPTIONS[cropAggressiveness]}
                </p>
              </div>
            )}
            <label className="review-advance">
              <input
                type="checkbox"
                checked={Boolean(photo.disableAutoCrop)}
                onChange={(event) => setAutoCropDisabled(event.target.checked)}
              />
              Disable auto-crop on this photo
            </label>
            {((layer2?.groupInteraction?.subjects.length ?? 0) >= 2 ||
              Boolean(photo.disableGroupAutoCrop)) && (
              <label className="review-advance">
                <input
                  type="checkbox"
                  checked={Boolean(photo.disableGroupAutoCrop)}
                  onChange={(event) => {
                    const disabled = event.target.checked;
                    onEdit(
                      disabled
                        ? `Disabled group auto-crop on ${photo.fileName}`
                        : `Enabled group auto-crop on ${photo.fileName}`,
                      [groupAutoCropEdit(photo, disabled)],
                    );
                    setStatus(
                      disabled
                        ? "Group auto-crop disabled (cropping P1 solo)"
                        : "Group auto-crop enabled",
                    );
                  }}
                />
                Disable group auto-crop (crop P1 solo)
              </label>
            )}
            {autoCrop && (
              <dl className="facts">
                <dt>Status</dt>
                <dd>
                  {autoCrop.applied
                    ? photo.disableAutoCrop && !isDraggingCropAdj
                      ? "Disabled by operator (full frame)"
                      : "Applied"
                    : `Full frame (${formatCropSkipReason(autoCrop.reason)})`}
                </dd>
                <dt>Aggressiveness</dt>
                <dd>
                  {CROP_AGGRESSIVENESS_LABELS[autoCrop.aggressiveness ?? cropAggressiveness]}
                  {previewCropAdjustment !== 0 &&
                    ` (${previewCropAdjustment > 0 ? "+" : ""}${previewCropAdjustment}%)`}
                </dd>
                <dt>Profile</dt>
                <dd>{cropProfileLabel(autoCrop.profile)}</dd>
                {autoCrop.applied && (
                  <>
                    <dt>Aspect</dt>
                    <dd>
                      {Math.abs(autoCrop.aspectRatio - 0.8) < 0.03
                        ? "4:5 portrait (Instagram)"
                        : formatCropAspectLabel(autoCrop.aspectRatio)}
                    </dd>
                    <dt>Zoom</dt>
                    <dd className="num">{autoCrop.zoomFactor.toFixed(2)}×</dd>
                    {cropOutputDims && (
                      <>
                        <dt>Output</dt>
                        <dd className="num">
                          {cropOutputDims.sw.toLocaleString("en-US")} ×{" "}
                          {cropOutputDims.sh.toLocaleString("en-US")} px
                        </dd>
                        <dt>EXIF</dt>
                        <dd>
                          {cropOutputDims.sw < cropOutputDims.sh
                            ? "Portrait (upright, Orientation 1)"
                            : "Landscape (upright, Orientation 1)"}
                        </dd>
                      </>
                    )}
                    <dt>Lead room</dt>
                    <dd>
                      {autoCrop.leadDirection > 0.15
                        ? "Right"
                        : autoCrop.leadDirection < -0.15
                          ? "Left"
                          : "Centered"}
                    </dd>
                  </>
                )}
              </dl>
            )}
          </section>
        )}

        {layer2?.groupInteraction && (
          <section aria-labelledby={`${id}-group`}>
            <h3 id={`${id}-group`}>Group interaction</h3>
            {(() => {
              const gi = layer2.groupInteraction;
              const activeCategory = photo.manualGroupCategory ?? gi.primaryCategory;
              const excludedSet = new Set(photo.manualExcludedSubjectIds ?? []);
              return (
                <>
                  <Meter label="Group interaction" value={gi.groupInteractionScore} />
                  <dl className="facts">
                    <dt>Category</dt>
                    <dd>
                      {groupCategoryLabel(activeCategory)}
                      {photo.exceptionalGroup ? " · Exceptional" : ""}
                    </dd>
                    <dt>Status</dt>
                    <dd>{GROUP_CONFIRMATION_LABELS[gi.confirmationState]}</dd>
                    <dt>Confidence</dt>
                    <dd className="num">{Math.round(gi.interactionConfidence * 100)}%</dd>
                    <dt>Ranking bonus</dt>
                    <dd className="num">
                      {gi.appliedRankingBonus > 0
                        ? `+${gi.appliedRankingBonus.toFixed(1)} pts`
                        : "0 pts (not boosted)"}
                    </dd>
                    {gi.sharpness.weightedSharpness !== null && (
                      <>
                        <dt>Group sharpness</dt>
                        <dd className="num">
                          {Math.round(gi.sharpness.weightedSharpness)}
                          {gi.sharpness.minSubjectSharpness !== null
                            ? ` (min ${Math.round(gi.sharpness.minSubjectSharpness)})`
                            : ""}
                        </dd>
                      </>
                    )}
                    <dt>Team mix</dt>
                    <dd>
                      {gi.sameTeamConfirmedCount} ours ·{" "}
                      {gi.opponentCount} opp ·{" "}
                      {gi.unknownTeamCount} unknown
                    </dd>
                  </dl>
                  <ul className="group-subjects" role="list" aria-label="Participating players">
                    {[...gi.subjects, ...(gi.excludedSubjects ?? [])].map((subj, idx) => {
                      const tag = `P${idx + 1}`;
                      const isExcluded = excludedSet.has(subj.subjectId);
                      const isPrimary =
                        !isExcluded &&
                        (photo.manualPrimarySubjectId ?? gi.subjects[0]?.subjectId) ===
                          subj.subjectId;
                      const teamLabel =
                        subj.team.affiliation === "target"
                          ? "Ours"
                          : subj.team.affiliation === "opponent"
                            ? "Opp"
                            : "Unknown";
                      return (
                        <li
                          key={subj.subjectId}
                          className="group-subject-row"
                          data-excluded={isExcluded || undefined}
                        >
                          <span className="group-subject-row__info">
                            <strong>{tag}</strong>
                            <span>
                              {subj.team.jerseyNumber ? `#${subj.team.jerseyNumber}` : teamLabel}
                              {subj.sharpness.playerSharpnessScore !== null
                                ? ` · ${Math.round(subj.sharpness.playerSharpnessScore)} sharp`
                                : ""}
                              {subj.visibility.eyesVisible ? " · Eyes" : ""}
                            </span>
                          </span>
                          <span className="group-subject-row__actions">
                            {!isPrimary && !isExcluded && (
                              <button
                                type="button"
                                className="pill"
                                onClick={() => {
                                  onEdit(`Set ${tag} as primary on ${photo.fileName}`, [
                                    groupSetPrimaryEdit(photo, subj.subjectId),
                                  ]);
                                  setStatus(`Set ${tag} as primary subject`);
                                }}
                              >
                                Make P1
                              </button>
                            )}
                            {(isExcluded || !isPrimary) && (
                              <button
                                type="button"
                                className="pill"
                                onClick={() => {
                                  onEdit(
                                    isExcluded
                                      ? `Restored ${tag} to group on ${photo.fileName}`
                                      : `Removed ${tag} from group on ${photo.fileName}`,
                                    [groupExcludeSubjectEdit(photo, subj.subjectId, !isExcluded)],
                                  );
                                  setStatus(
                                    isExcluded
                                      ? `Restored ${tag} to group`
                                      : `Excluded ${tag} from group`,
                                  );
                                }}
                              >
                                {isExcluded ? "Restore" : "Exclude"}
                              </button>
                            )}
                          </span>
                        </li>
                      );
                    })}
                  </ul>
                  <div className="field">
                    <label htmlFor={`${id}-group-cat`}>Group label</label>
                    <select
                      id={`${id}-group-cat`}
                      value={photo.manualGroupCategory ?? ""}
                      onChange={(e) => {
                        const raw = e.target.value;
                        const nextCat = raw ? (raw as GroupInteractionCategory) : null;
                        onEdit(
                          nextCat
                            ? `Relabeled group as ${groupCategoryLabel(nextCat)} on ${photo.fileName}`
                            : `Reset group label on ${photo.fileName}`,
                          [
                            groupCategoryEdit(
                              photo,
                              nextCat,
                              nextCat === "incidental_group" ? "group_reject" : "group_relabel",
                            ),
                          ],
                        );
                        setStatus(
                          nextCat
                            ? `Group relabeled as ${groupCategoryLabel(nextCat)}`
                            : "Using automatic group label",
                        );
                      }}
                    >
                      <option value="">
                        Automatic ({groupCategoryLabel(gi.primaryCategory)})
                      </option>
                      {GROUP_INTERACTION_CATEGORIES.map((cat) => (
                        <option key={cat} value={cat}>
                          {GROUP_CATEGORY_LABELS[cat]}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="group-actions">
                    <button
                      type="button"
                      className="pill"
                      onClick={() => {
                        const confirmedCat: GroupInteractionCategory =
                          activeCategory === "incidental_group" || activeCategory === "unknown"
                            ? "player_connection"
                            : activeCategory;
                        onEdit(`Confirmed group on ${photo.fileName}`, [
                          groupCategoryEdit(photo, confirmedCat, "group_confirm"),
                        ]);
                        setStatus(`Confirmed as ${groupCategoryLabel(confirmedCat)}`);
                      }}
                    >
                      Confirm group
                    </button>
                    <button
                      type="button"
                      className="pill"
                      onClick={() => {
                        onEdit(`Marked not a group on ${photo.fileName}`, [
                          groupCategoryEdit(photo, "incidental_group", "group_reject"),
                        ]);
                        setStatus("Marked as not a group");
                      }}
                    >
                      Not a group
                    </button>
                    <button
                      type="button"
                      className="pill"
                      aria-pressed={Boolean(photo.exceptionalGroup)}
                      onClick={() => {
                        const next = !photo.exceptionalGroup;
                        onEdit(
                          next
                            ? `Marked exceptional group on ${photo.fileName}`
                            : `Cleared exceptional group on ${photo.fileName}`,
                          [groupExceptionalEdit(photo, next)],
                        );
                        setStatus(next ? "Marked exceptional group" : "Cleared exceptional group");
                      }}
                    >
                      {photo.exceptionalGroup ? "Exceptional ★" : "Exceptional"}
                    </button>
                  </div>
                </>
              );
            })()}
          </section>
        )}

        <section aria-labelledby={`${id}-final`}>
          <h3 id={`${id}-final`}>Final score</h3>
          <Meter label="Score" value={photo.finalScore} strong />
          <Meter label="Face and eyes" value={photo.faceEyeSubScore} />
          {playerSharpness === null ? (
            <p className="muted">Player sharpness not measured.</p>
          ) : (
            <Meter label="Player sharpness" value={playerSharpness} />
          )}
          <Meter label="Motion" value={photo.movementSubScore} />
          <Meter label="Framing" value={photo.framingSubScore} />
          <Meter label="Semantic quality" value={photo.editorialSubScore} />
        </section>

        <section aria-labelledby={`${id}-l1`}>
          <h3 id={`${id}-l1`}>Layer 1: motion and exposure</h3>
          {layer1 ? (
            <>
              <Meter label="Panning and ice spray" value={layer1.opticalMotionScore} />
              <Meter label="Exposure" value={layer1.exposureScore} />
            </>
          ) : (
            <p className="muted">Not analyzed.</p>
          )}
        </section>

        <section aria-labelledby={`${id}-l2`}>
          <h3 id={`${id}-l2`}>Layer 2: pose and framing</h3>
          {layer2 ? (
            <>
              {layer2.headSharpnessScore !== undefined && (
                <Meter label="Head / eye sharpness" value={layer2.headSharpnessScore} />
              )}
              {layer2.eyeDetailScore !== undefined && (
                <Meter label="Eye area detail" value={layer2.eyeDetailScore} />
              )}
              {layer2.torsoSharpnessScore !== undefined && (
                <Meter label="Jersey / torso sharpness" value={layer2.torsoSharpnessScore} />
              )}
              {layer2.playerExposureScore != null && (
                <Meter label="Player exposure" value={layer2.playerExposureScore} />
              )}
              <Meter label="Face and eye visibility" value={layer2.faceEyeScore} />
              <Meter label="Pose movement" value={layer2.poseMovementScore} />
              {layer2.poseAestheticScore !== undefined && (
                <Meter label="Pose aesthetic" value={layer2.poseAestheticScore} />
              )}
              <Meter label="Framing" value={layer2.framingScore} />
              <dl className="facts">
                {layer2.playerFocusQuality && (
                  <>
                    <dt>Player focus</dt>
                    <dd>{formatPlayerFocus(layer2)}</dd>
                  </>
                )}
                {layer2.subjectFocusRatio !== undefined ? (
                  <>
                    <dt>Focus vs bg</dt>
                    <dd className="num">{layer2.subjectFocusRatio.toFixed(2)}×</dd>
                  </>
                ) : layer2.subjectBackgroundBlurRatio != null ? (
                  <>
                    <dt>Player / background</dt>
                    <dd className="num">{layer2.subjectBackgroundBlurRatio.toFixed(2)}×</dd>
                  </>
                ) : null}
                <dt>Eyes</dt>
                <dd>{layer2.eyesVisible ? "Visible" : "Not visible"}</dd>
                <dt>Face</dt>
                <dd>{FACE_LABELS[layer2.faceOrientation]}</dd>
                <dt>Framing</dt>
                <dd>{FRAMING_LABELS[layer2.framingType]}</dd>
                {layer2.poseArchetype && layer2.poseArchetype !== "unknown" && (
                  <>
                    <dt>Pose</dt>
                    <dd>{POSE_ARCHETYPE_LABELS[layer2.poseArchetype]}</dd>
                  </>
                )}
                <dt>Players</dt>
                <dd className="num">{layer2.playerCount}</dd>
                {layer2.jerseyColor && (
                  <>
                    <dt>Jersey</dt>
                    <dd>
                      {layer2.jerseyColor === "white" ? "White" : "Dark / color"}
                      {photo.teamJersey
                        ? layer2.jerseyColor === photo.teamJersey
                          ? " (ours)"
                          : " (opponent)"
                        : ""}
                    </dd>
                  </>
                )}
              </dl>
              {layer2.poseScores &&
                POSE_SCORE_ENTRIES.filter(
                  ({ key }) =>
                    key === "onSkates" || (layer2.poseScores?.[key] ?? 0) >= 15,
                ).map(({ key, label }) => (
                  <Meter
                    key={key}
                    label={label}
                    value={layer2.poseScores![key]}
                  />
                ))}
            </>
          ) : (
            <p className="muted">Not analyzed.</p>
          )}
        </section>

        <section aria-labelledby={`${id}-l3`}>
          <h3 id={`${id}-l3`}>Layer 3: Action</h3>
          {balance && <p>Off balance · {balance}. Check the full frame before sharing.</p>}
          {photo.selectionReason === "excluded_review" && (
            <p>Not automatically in Best. Check the full frame for possible injury or unsafe contact.</p>
          )}
          {layer3 ? (
            <>
              <Meter label="Hockey action" value={layer3.siglipActionScore} />
              <Meter label="Portrait appeal" value={layer3.siglipPortraitScore} />
              <Meter label="Clean framing" value={layer3.siglipFramingScore} />
              {layer3.vlmCoolnessScore != null && (
                <Meter label="Saved VLM impact" value={layer3.vlmCoolnessScore} />
              )}
              {layer3.actions.length > 0 && (
                <p>{layer3.actions.map(formatAction).join(", ")}</p>
              )}
              {layer3.caption && (
                <blockquote className="rationale">{layer3.caption}</blockquote>
              )}
              {layer3.modelUsed && <p className="hint mono">{layer3.modelUsed}</p>}
            </>
          ) : (
            <p className="muted">Not analyzed.</p>
          )}
        </section>
      </div>
    </ModalDialog>
  );
}

function VerdictIcon({ verdict, size }: { verdict: OperatorVerdict; size: number }) {
  const Icon =
    verdict === "pick"
      ? Heart
      : verdict === "blurry"
        ? Droplet
        : verdict === "wrong_team"
          ? Shirt
          : Ban;
  return <Icon size={size} />;
}

function DecisionBadge({ verdict }: { verdict: OperatorVerdict }) {
  if (verdict === "auto") return null;
  return (
    <span className="thumb__badge" data-value={verdict === "pick" ? "pick" : "reject"}>
      <VerdictIcon verdict={verdict} size={11} />
    </span>
  );
}

function Meter({
  label,
  value,
  strong = false,
}: {
  label: string;
  value: number | null;
  strong?: boolean;
}) {
  const id = useId();
  if (value === null) {
    return (
      <div className="meter">
        <span>{label}</span>
        <span className="muted">Not scored</span>
      </div>
    );
  }
  const rounded = Math.round(Math.min(100, Math.max(0, value)));
  return (
    <div className={`meter ${strong ? "meter--strong" : ""}`}>
      <span id={id}>{label}</span>
      <span className="num" aria-hidden="true">
        {rounded}
      </span>
      <div
        className="bar"
        role="meter"
        aria-labelledby={id}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={rounded}
        aria-valuetext={`${rounded} of 100`}
      >
        <span style={{ inlineSize: `${rounded}%` }} />
      </div>
    </div>
  );
}

/**
 * Centers the eye box. The canvas takes the aspect ratio of the photo, so box
 * percentages map directly to the element and no letterbox offset is needed.
 */
function eyeZoomStyle(box: BoundingBoxNormalized, ratio: number) {
  const cx = (box.x1 + box.x2) / 2;
  const cy = (box.y1 + box.y2) / 2;
  return {
    aspectRatio: String(ratio),
    inlineSize: `min(100cqi, ${100 * ratio}cqb)`,
    blockSize: "auto",
    transform: `scale(${EYE_ZOOM}) translate(${(0.5 - cx) * 100}%, ${(0.5 - cy) * 100}%)`,
  };
}

function formatCropSkipReason(reason?: string): string {
  switch (reason) {
    case "already_well_framed":
      return "already well framed";
    case "minimal_change":
      return "minimal trim";
    case "below_resolution_floor":
      return "resolution floor";
    case "missing_subject":
      return "no player box";
    case "disabled":
      return "off";
    case "safety_hull_full_frame":
      return "player fills frame";
    default:
      return "kept full frame";
  }
}

function PoseOverlay({
  width,
  height,
  subject,
  eyes,
  jersey,
  keypoints,
  primaryPlayer = null,
  groupInteraction,
  excludedSubjectIds,
  primarySubjectId,
  otherPlayerBoxes,
  cropBox,
  cropDisabled = false,
  viewportBox = null,
  hideScrim = false,
  panoramicAction = undefined,
}: {
  width: number;
  height: number;
  subject: BoundingBoxNormalized | null;
  eyes: BoundingBoxNormalized | null;
  jersey: BoundingBoxNormalized | null;
  keypoints: Keypoint2D[] | null;
  primaryPlayer?: DisplayPlayer | null;
  groupInteraction?: GroupInteractionAnalysis | null;
  excludedSubjectIds?: string[];
  primarySubjectId?: string | null;
  otherPlayerBoxes?: SecondaryPlayerBox[];
  cropBox?: BoundingBoxNormalized | null;
  cropDisabled?: boolean;
  viewportBox?: BoundingBoxNormalized | null;
  hideScrim?: boolean;
  panoramicAction?: PanoramicActionAnalysis | null;
}) {
  const vx = viewportBox ? viewportBox.x1 * width : 0;
  const vy = viewportBox ? viewportBox.y1 * height : 0;
  const vw = viewportBox ? (viewportBox.x2 - viewportBox.x1) * width : width;
  const vh = viewportBox ? (viewportBox.y2 - viewportBox.y1) * height : height;
  const unit = Math.max(vw, vh);
  const isVisible = (k: Keypoint2D | undefined): k is Keypoint2D =>
    k !== undefined && k.score >= MIN_KEYPOINT_SCORE;

  const box = (value: BoundingBoxNormalized | null, kind: string, label: string, key?: string) =>
    value && (
      <g key={key} className={`overlay__box overlay__box--${kind}`}>
        <rect
          x={value.x1 * width}
          y={value.y1 * height}
          width={(value.x2 - value.x1) * width}
          height={(value.y2 - value.y1) * height}
        />
        <text
          x={value.x1 * width}
          y={Math.max(vy + unit * 0.018, value.y1 * height - unit * 0.006)}
          fontSize={unit * 0.016}
        >
          {label}
        </text>
      </g>
    );

  const showCropGuide = Boolean(cropBox && !viewportBox);
  const cx1 = cropBox ? cropBox.x1 * width : 0;
  const cy1 = cropBox ? cropBox.y1 * height : 0;
  const cw = cropBox ? (cropBox.x2 - cropBox.x1) * width : 0;
  const ch = cropBox ? (cropBox.y2 - cropBox.y1) * height : 0;
  const excludedSet = new Set(excludedSubjectIds ?? []);
  const rawActiveSubjects = (groupInteraction?.subjects ?? []).filter(
    (s) => !excludedSet.has(s.subjectId),
  );
  const groupSubjects = primarySubjectId
    ? [
        ...rawActiveSubjects.filter((s) => s.subjectId === primarySubjectId),
        ...rawActiveSubjects.filter((s) => s.subjectId !== primarySubjectId),
      ]
    : rawActiveSubjects;
  const hasMultiGroup = groupSubjects.length >= 2;
  const referees = (otherPlayerBoxes ?? []).filter((b) => b.isReferee);

  return (
    <svg
      className="overlay"
      viewBox={`${vx} ${vy} ${vw} ${vh}`}
      preserveAspectRatio="xMidYMid meet"
      aria-hidden="true"
    >
      {showCropGuide && !hideScrim && !cropDisabled && (
        <path
          className="overlay__crop-scrim"
          d={`M0 0 H${width} V${height} H0 Z M${cx1} ${cy1} H${cx1 + cw} V${cy1 + ch} H${cx1} Z`}
        />
      )}
      {showCropGuide &&
        box(
          cropBox ?? null,
          cropDisabled ? "crop-disabled" : "crop",
          cropDisabled ? "Auto-crop (off)" : "Auto-crop",
        )}
      {panoramicAction?.isCandidate &&
        box(panoramicAction.corridor?.bounds ?? null, "corridor", "Corridor")}
      {panoramicAction?.isCandidate &&
        box(panoramicAction.goalStructure?.box ?? null, "goal", "Goal Frame")}
      {panoramicAction?.isCandidate &&
        box(
          panoramicAction.shooter?.box ?? null,
          "shooter",
          `Shooter (${Math.round(panoramicAction.shooter?.sharpnessHiRes ?? panoramicAction.shooter?.sharpnessPreview ?? 0)})`,
        )}
      {panoramicAction?.isCandidate &&
        box(
          panoramicAction.goalie?.box ?? null,
          "goalie",
          `Goalie (${Math.round(panoramicAction.goalie?.sharpnessHiRes ?? panoramicAction.goalie?.sharpnessPreview ?? 0)})`,
        )}
      {!panoramicAction?.isCandidate &&
        (hasMultiGroup
          ? groupSubjects.map((subj, idx) => {
              const kind = idx === 0 ? "subject" : idx === 1 ? "secondary" : "tertiary";
              const jerseyTag =
                idx === 0 && primaryPlayer?.jerseyNumber
                  ? ` · #${primaryPlayer.jerseyNumber}`
                  : subj.team.jerseyNumber
                    ? ` · #${subj.team.jerseyNumber}`
                    : "";
              const teamTag =
                subj.team.affiliation === "target"
                  ? " · Ours"
                  : subj.team.affiliation === "opponent"
                    ? " · Opp"
                    : "";
              const sharpTag =
                subj.sharpness.playerSharpnessScore !== null
                  ? ` · ${Math.round(subj.sharpness.playerSharpnessScore)}`
                  : "";
              return box(
                subj.box,
                kind,
                `P${idx + 1}${jerseyTag}${teamTag}${sharpTag}`,
                subj.subjectId,
              );
            })
          : box(
              subject,
              "subject",
              primaryPlayer?.jerseyNumber ? formatPlayer(primaryPlayer) : "Player",
            ))}
      {!panoramicAction?.isCandidate &&
        referees.map((ref, idx) => box(ref.box, "referee", "Ref", `ref-${idx}`))}
      {box(jersey, "jersey", "Jersey")}
      {box(eyes, "eyes", "Eyes")}
      {keypoints && (
        <g className="overlay__pose">
          {SKELETON.map(([a, b]) => {
            const from = keypoints[a];
            const to = keypoints[b];
            if (!isVisible(from) || !isVisible(to)) return null;
            return (
              <line
                key={`${a}-${b}`}
                x1={from.x * width}
                y1={from.y * height}
                x2={to.x * width}
                y2={to.y * height}
              />
            );
          })}
          {keypoints.map((k, i) =>
            isVisible(k) ? (
              <circle key={i} cx={k.x * width} cy={k.y * height} r={unit * 0.004} />
            ) : null,
          )}
        </g>
      )}
    </svg>
  );
}
