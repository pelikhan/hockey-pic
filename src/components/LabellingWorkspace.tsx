import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type MouseEvent,
} from "react";
import {
  Activity,
  ArrowLeft,
  Check,
  ChevronLeft,
  ChevronRight,
  Download,
  FolderOpen,
  HelpCircle,
  RotateCcw,
  SkipForward,
  Star,
  X,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  DEFAULT_PIPELINE_CONFIG,
  type BoundingBoxNormalized,
  type ExifMetadata,
  type Keypoint2D,
  type Layer2PoseAnalysis,
} from "../types";
import { inspectPhotoContainer } from "../lib/canonContainer";
import {
  applyRatingToLabel,
  applyVerdictToLabel,
  EVAL_LABEL_SCHEMA,
  EVAL_TAG_META,
  EVAL_VERDICT_META,
  EVAL_VERDICTS,
  normalizePrimaryPlayerNumber,
  readEvalLabelFromBlob,
  resolveEvalShortcut,
  summarizeEvalLabels,
  toggleTagOnLabel,
  updateLabelMetadata,
  writeEvalLabelToFileHandle,
  type EvalPhotoLabel,
  type EvalPrimaryBox,
  type EvalReasonTag,
  type EvalVerdict,
} from "../lib/evalLabels";
import { shouldSkipEntryName } from "../lib/sdScanner";
import { loadPreference, savePreference } from "../lib/storage";
import { InferenceWorkerClient } from "../pipeline/workerClient";
import { isTextEntry } from "./decisionGuard";
import { ModalDialog } from "./ModalDialog";
import { formatExif } from "./photoPresentation";
import { useLatestCallback } from "./useLatestCallback";
import "../styles/labelling.css";

const AUTO_ADVANCE_PREF_KEY = "labelling-auto-advance";
const SCAN_CONCURRENCY = 8;
const MAX_OBJECT_URLS = 24;
const FILMSTRIP_RADIUS = 8;
const POSE_DEBOUNCE_MS = 80;
const MIN_POSE_KEYPOINT_SCORE = 0.3;
const JPEG_EXT_RE = /\.(?:jpe?g)$/i;

const POSE_SKELETON: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [0, 2], [1, 3], [2, 4],
  [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
  [5, 11], [6, 12], [11, 12],
  [11, 13], [13, 15], [12, 14], [14, 16],
];

function toEvalPrimaryBox(
  box: BoundingBoxNormalized | null | undefined,
): EvalPrimaryBox | undefined {
  if (!box || box.x2 <= box.x1 || box.y2 <= box.y1) return undefined;
  const round = (v: number) => Math.round(Math.max(0, Math.min(1, v)) * 10000) / 10000;
  return [round(box.x1), round(box.y1), round(box.x2), round(box.y2)];
}

function fromEvalPrimaryBox(
  box: EvalPrimaryBox | undefined,
): BoundingBoxNormalized | null {
  if (!box) return null;
  return { x1: box[0], y1: box[1], x2: box[2], y2: box[3] };
}

function isVisibleKeypoint(k: Keypoint2D | undefined): k is Keypoint2D {
  return Boolean(k && k.score >= MIN_POSE_KEYPOINT_SCORE);
}

export type LabellingFilter = "all" | "unlabeled" | EvalVerdict;

export interface EvalPhotoItem {
  id: string;
  fileName: string;
  relativePath: string;
  folder: string;
  handle: FileSystemFileHandle;
  exif: ExifMetadata | null;
  label: EvalPhotoLabel | null;
}

interface UndoEntry {
  photoId: string;
  previousLabel: EvalPhotoLabel | null;
  description: string;
}

type SaveState = "idle" | "saving" | "saved" | "error";

export interface LabellingWorkspaceProps {
  dirHandle: FileSystemDirectoryHandle;
  onChangeFolder: () => void;
  onExit: () => void;
}

async function collectJpegHandles(
  dirHandle: FileSystemDirectoryHandle,
  prefix = "",
): Promise<Array<{ fileName: string; relativePath: string; folder: string; handle: FileSystemFileHandle }>> {
  const results: Array<{
    fileName: string;
    relativePath: string;
    folder: string;
    handle: FileSystemFileHandle;
  }> = [];

  for await (const [name, entry] of dirHandle.entries()) {
    if (shouldSkipEntryName(name)) continue;
    const relativePath = prefix ? `${prefix}/${name}` : name;
    if (entry.kind === "directory") {
      const sub = await collectJpegHandles(entry as FileSystemDirectoryHandle, relativePath);
      results.push(...sub);
    } else if (entry.kind === "file" && JPEG_EXT_RE.test(name)) {
      results.push({
        fileName: name,
        relativePath,
        folder: prefix || ".",
        handle: entry as FileSystemFileHandle,
      });
    }
  }

  return results;
}

export function LabellingWorkspace({
  dirHandle,
  onChangeFolder,
  onExit,
}: LabellingWorkspaceProps) {
  const [items, setItems] = useState<EvalPhotoItem[]>([]);
  const [scanning, setScanning] = useState(true);
  const [scanCount, setScanCount] = useState<{ done: number; total: number }>({
    done: 0,
    total: 0,
  });
  const [scanError, setScanError] = useState<string | null>(null);

  const [filter, setFilter] = useState<LabellingFilter>("all");
  const [folderFilter, setFolderFilter] = useState<string>("__all__");
  const [currentId, setCurrentId] = useState<string | null>(null);
  const [autoAdvance, setAutoAdvance] = useState<boolean>(true);
  useEffect(() => {
    let active = true;
    void loadPreference<boolean>(AUTO_ADVANCE_PREF_KEY)
      .then((saved) => {
        if (active && typeof saved === "boolean") setAutoAdvance(saved);
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, []);
  const [zoomed, setZoomed] = useState(false);
  const [zoomOrigin, setZoomOrigin] = useState<{ x: number; y: number }>({ x: 50, y: 50 });
  const [showHelp, setShowHelp] = useState(false);

  const [undoStack, setUndoStack] = useState<UndoEntry[]>([]);
  const [saveStates, setSaveStates] = useState<Record<string, SaveState>>({});
  const [saveErrors, setSaveErrors] = useState<Record<string, string>>({});
  const [inFlightCount, setInFlightCount] = useState(0);
  const [statusMessage, setStatusMessage] = useState<string>("");

  const [jerseyDraft, setJerseyDraft] = useState("");
  const [jerseyError, setJerseyError] = useState<string | null>(null);
  const [notesDraft, setNotesDraft] = useState("");

  const [showPoseOverlay, setShowPoseOverlay] = useState(true);
  const [currentPose, setCurrentPose] = useState<Layer2PoseAnalysis | null>(null);
  const [poseState, setPoseState] = useState<"idle" | "running" | "done" | "error">("idle");
  const [poseProgressText, setPoseProgressText] = useState("");
  const [imageSize, setImageSize] = useState<{ width: number; height: number } | null>(null);

  const jerseyInputRef = useRef<HTMLInputElement>(null);
  const notesInputRef = useRef<HTMLTextAreaElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const inferenceClientRef = useRef<InferenceWorkerClient | null>(null);
  const poseCacheRef = useRef<Map<string, Layer2PoseAnalysis>>(new Map());

  // Synchronous shadow map of latest labels so back-to-back updates in the same
  // tick (e.g. input onBlur followed immediately by clicking a verdict/tag)
  // never overwrite each other from a stale render closure.
  const latestLabelsRef = useRef<Map<string, EvalPhotoLabel | null>>(new Map());

  // Tracks the photo currently shown in the preview and its live Jersey/Notes
  // draft values so any uncommitted text is flushed to EXIF the instant the
  // image leaves the preview (navigation, filter change, tab hide, or exit).
  const activeDraftRef = useRef<{
    item: EvalPhotoItem;
    jersey: string;
    notes: string;
  } | null>(null);

  // Active EXIF write promises so Exit / Change Folder can await completion.
  const inFlightPromisesRef = useRef<Set<Promise<void>>>(new Set());

  // Per-file coalescing write queue so rapid keystrokes never race on disk.
  const writeQueuesRef = useRef<
    Map<
      string,
      {
        running: boolean;
        pending: { handle: FileSystemFileHandle; label: EvalPhotoLabel | null } | null;
      }
    >
  >(new Map());

  // Object URL cache for instant navigation.
  const urlCacheRef = useRef<Map<string, string>>(new Map());
  const [currentUrl, setCurrentUrl] = useState<string | null>(null);

  const releaseAllUrls = useCallback(() => {
    for (const url of urlCacheRef.current.values()) {
      URL.revokeObjectURL(url);
    }
    urlCacheRef.current.clear();
  }, []);

  useEffect(
    () => () => {
      releaseAllUrls();
      inferenceClientRef.current?.terminate();
      inferenceClientRef.current = null;
    },
    [releaseAllUrls],
  );

  const getInferenceClient = useCallback((): InferenceWorkerClient | null => {
    if (typeof Worker === "undefined") return null;
    if (!inferenceClientRef.current) {
      inferenceClientRef.current = new InferenceWorkerClient(
        undefined,
        (_modelId, percent, statusText) => {
          const pct = Number.isFinite(percent) ? ` ${Math.round(percent)}%` : "";
          setPoseProgressText(statusText ? `${statusText}${pct}` : `Loading pose model${pct}`);
        },
      );
    }
    return inferenceClientRef.current;
  }, []);

  // Warn before closing tab while EXIF writes are still flushing.
  useEffect(() => {
    if (inFlightCount === 0) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [inFlightCount]);

  // Scan the selected eval folder and hydrate existing EXIF labels.
  useEffect(() => {
    let cancelled = false;
    releaseAllUrls();
    poseCacheRef.current.clear();
    setCurrentPose(null);
    setPoseState("idle");
    setPoseProgressText("");
    setImageSize(null);
    setCurrentUrl(null);
    setItems([]);
    setCurrentId(null);
    setFilter("all");
    setFolderFilter("__all__");
    setUndoStack([]);
    setSaveStates({});
    setSaveErrors({});
    setScanError(null);
    setScanning(true);
    setScanCount({ done: 0, total: 0 });

    void (async () => {
      try {
        const discovered = await collectJpegHandles(dirHandle);
        discovered.sort((a, b) => a.relativePath.localeCompare(b.relativePath));
        if (cancelled) return;

        setScanCount({ done: 0, total: discovered.length });
        const hydrated = new Array<EvalPhotoItem>(discovered.length);
        let cursor = 0;
        let done = 0;

        const worker = async () => {
          while (!cancelled) {
            const idx = cursor++;
            if (idx >= discovered.length) break;
            const entry = discovered[idx]!;
            let label: EvalPhotoLabel | null = null;
            let exif: ExifMetadata | null = null;
            try {
              const file = await entry.handle.getFile();
              const [parsedLabel, container] = await Promise.all([
                readEvalLabelFromBlob(file),
                inspectPhotoContainer(file, entry.fileName).catch(() => null),
              ]);
              label = parsedLabel;
              exif = container?.exif ?? null;
            } catch {
              // Individual unreadable file stays visible with null metadata.
            }
            hydrated[idx] = {
              id: entry.relativePath,
              fileName: entry.fileName,
              relativePath: entry.relativePath,
              folder: entry.folder,
              handle: entry.handle,
              exif,
              label,
            };
            done += 1;
            if (!cancelled && (done % 12 === 0 || done === discovered.length)) {
              setScanCount({ done, total: discovered.length });
            }
          }
        };

        await Promise.all(
          Array.from(
            { length: Math.min(SCAN_CONCURRENCY, Math.max(1, discovered.length)) },
            () => worker(),
          ),
        );

        if (cancelled) return;
        const labelMap = new Map<string, EvalPhotoLabel | null>();
        for (const item of hydrated) labelMap.set(item.id, item.label);
        latestLabelsRef.current = labelMap;
        setItems(hydrated);
        const firstUnlabeled = hydrated.find((item) => item.label === null);
        setCurrentId((firstUnlabeled ?? hydrated[0])?.id ?? null);
        setScanning(false);
      } catch (err) {
        if (cancelled) return;
        setScanError(err instanceof Error ? err.message : String(err));
        setScanning(false);
      }
    })();

    return () => {
      cancelled = true;
    };
  }, [dirHandle, releaseAllUrls]);

  const folders = useMemo(() => {
    const set = new Set<string>();
    for (const item of items) set.add(item.folder);
    return [...set].sort((a, b) => a.localeCompare(b));
  }, [items]);

  const summary = useMemo(
    () => summarizeEvalLabels(items),
    [items],
  );

  const visibleItems = useMemo(() => {
    return items.filter((item) => {
      if (folderFilter !== "__all__" && item.folder !== folderFilter) return false;
      if (filter === "all") return true;
      if (filter === "unlabeled") return item.label === null;
      return item.label?.verdict === filter;
    });
  }, [items, filter, folderFilter]);

  const currentIndex = useMemo(() => {
    if (!currentId) return -1;
    const idx = visibleItems.findIndex((item) => item.id === currentId);
    return idx >= 0 ? idx : visibleItems.length > 0 ? 0 : -1;
  }, [visibleItems, currentId]);

  const currentItem = currentIndex >= 0 ? visibleItems[currentIndex]! : null;

  // Keep currentId synced when filters narrow the list.
  useEffect(() => {
    if (visibleItems.length === 0) {
      if (currentId !== null) setCurrentId(null);
      return;
    }
    if (!currentId || !visibleItems.some((item) => item.id === currentId)) {
      setCurrentId(visibleItems[0]!.id);
    }
  }, [visibleItems, currentId]);

  // Load current photo URL and preload immediate neighbors.
  const ensureObjectUrl = useCallback(async (item: EvalPhotoItem): Promise<string | null> => {
    const existing = urlCacheRef.current.get(item.id);
    if (existing) return existing;
    try {
      const file = await item.handle.getFile();
      const url = URL.createObjectURL(file);
      // Evict oldest cached URL if over budget.
      if (urlCacheRef.current.size >= MAX_OBJECT_URLS) {
        const oldestKey = urlCacheRef.current.keys().next().value;
        if (oldestKey && oldestKey !== item.id) {
          const oldestUrl = urlCacheRef.current.get(oldestKey);
          if (oldestUrl) URL.revokeObjectURL(oldestUrl);
          urlCacheRef.current.delete(oldestKey);
        }
      }
      urlCacheRef.current.set(item.id, url);
      return url;
    } catch {
      return null;
    }
  }, []);

  useEffect(() => {
    if (!currentItem) {
      setCurrentUrl(null);
      return;
    }
    let cancelled = false;
    const cached = urlCacheRef.current.get(currentItem.id);
    if (cached) {
      setCurrentUrl(cached);
    }
    void ensureObjectUrl(currentItem).then((url) => {
      if (!cancelled) setCurrentUrl(url);
    });
    // Preload immediate neighbors for snappy arrow navigation.
    const neighbors = [
      visibleItems[currentIndex + 1],
      visibleItems[currentIndex - 1],
    ];
    for (const neighbor of neighbors) {
      if (neighbor && !urlCacheRef.current.has(neighbor.id)) {
        void ensureObjectUrl(neighbor);
      }
    }
    return () => {
      cancelled = true;
    };
  }, [currentItem, currentIndex, visibleItems, ensureObjectUrl]);

  // Run Layer 2 pose inference on the active preview photo (cached per photo ID)
  // so the primary player is highlighted before the operator enters their number.
  useEffect(() => {
    if (!currentItem) {
      setCurrentPose(null);
      setPoseState("idle");
      setPoseProgressText("");
      return;
    }
    const cached = poseCacheRef.current.get(currentItem.id);
    if (cached) {
      setCurrentPose(cached);
      setPoseState(cached.fallbackReason ? "error" : "done");
      setPoseProgressText("");
      return;
    }
    const client = getInferenceClient();
    if (!client) {
      setCurrentPose(null);
      setPoseState("idle");
      return;
    }

    let cancelled = false;
    setCurrentPose(null);
    setPoseState("running");
    setPoseProgressText("");

    const timer = window.setTimeout(() => {
      void (async () => {
        try {
          const file = await currentItem.handle.getFile();
          if (cancelled) return;
          const analysis = await client.runLayer2Pose(
            currentItem.id,
            file,
            DEFAULT_PIPELINE_CONFIG.poseModelId,
            undefined,
            DEFAULT_PIPELINE_CONFIG.poseRefinementModelId,
          );
          poseCacheRef.current.set(currentItem.id, analysis);
          if (!cancelled) {
            setCurrentPose(analysis);
            setPoseState(analysis.fallbackReason ? "error" : "done");
            setPoseProgressText("");
          }
        } catch {
          if (!cancelled) {
            setPoseState("error");
            setPoseProgressText("");
          }
        }
      })();
    }, POSE_DEBOUNCE_MS);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [currentItem, getInferenceClient]);

  // Enqueue a serialized EXIF write for one photo.
  const enqueueExifWrite = useCallback(
    (photoId: string, handle: FileSystemFileHandle, label: EvalPhotoLabel | null) => {
      let queue = writeQueuesRef.current.get(photoId);
      if (!queue) {
        queue = { running: false, pending: null };
        writeQueuesRef.current.set(photoId, queue);
      }
      queue.pending = { handle, label };
      setSaveStates((prev) => ({ ...prev, [photoId]: "saving" }));
      setSaveErrors((prev) => {
        if (!(photoId in prev)) return prev;
        const next = { ...prev };
        delete next[photoId];
        return next;
      });

      if (queue.running) return;
      queue.running = true;
      setInFlightCount((c) => c + 1);

      const writePromise = (async () => {
        try {
          while (queue.pending) {
            const job = queue.pending;
            queue.pending = null;
            await writeEvalLabelToFileHandle(job.handle, job.label);
          }
          setSaveStates((prev) => ({ ...prev, [photoId]: "saved" }));
        } catch (err) {
          const message = err instanceof Error ? err.message : String(err);
          setSaveStates((prev) => ({ ...prev, [photoId]: "error" }));
          setSaveErrors((prev) => ({ ...prev, [photoId]: message }));
        } finally {
          queue.running = false;
          setInFlightCount((c) => Math.max(0, c - 1));
        }
      })();
      inFlightPromisesRef.current.add(writePromise);
      void writePromise.finally(() => {
        inFlightPromisesRef.current.delete(writePromise);
      });
    },
    [],
  );

  const waitForAllWrites = useCallback(async () => {
    while (inFlightPromisesRef.current.size > 0) {
      await Promise.allSettled([...inFlightPromisesRef.current]);
    }
  }, []);

  const getLatestLabel = useCallback((item: EvalPhotoItem): EvalPhotoLabel | null => {
    return latestLabelsRef.current.has(item.id)
      ? latestLabelsRef.current.get(item.id) ?? null
      : item.label;
  }, []);

  const commitLabel = useCallback(
    (
      item: EvalPhotoItem,
      nextLabel: EvalPhotoLabel | null,
      description: string,
      options?: { recordUndo?: boolean; advance?: boolean },
    ) => {
      const detectedPrimaryBox = toEvalPrimaryBox(
        poseCacheRef.current.get(item.id)?.primarySubjectBox,
      );
      const labelToCommit: EvalPhotoLabel | null =
        nextLabel && detectedPrimaryBox && !nextLabel.primaryBox
          ? { ...nextLabel, primaryBox: detectedPrimaryBox }
          : nextLabel;
      const previousLabel = getLatestLabel(item);
      latestLabelsRef.current.set(item.id, labelToCommit);
      const recordUndo = options?.recordUndo ?? true;
      if (recordUndo) {
        setUndoStack((prev) => [
          ...prev.slice(-49),
          { photoId: item.id, previousLabel, description },
        ]);
      }

      setItems((prev) =>
        prev.map((entry) =>
          entry.id === item.id ? { ...entry, label: labelToCommit } : entry,
        ),
      );
      setStatusMessage(description);
      enqueueExifWrite(item.id, item.handle, labelToCommit);

      if (options?.advance && autoAdvance) {
        const nextItem = visibleItems[currentIndex + 1];
        if (nextItem) {
          setCurrentId(nextItem.id);
        }
      }
    },
    [autoAdvance, currentIndex, enqueueExifWrite, getLatestLabel, visibleItems],
  );

  const flushActiveDraft = useCallback(() => {
    const draft = activeDraftRef.current;
    if (!draft) return;
    const latest = getLatestLabel(draft.item);
    const currentJersey = latest?.jersey ?? "";
    const currentNotes = latest?.notes ?? "";
    const normalizedJersey = normalizePrimaryPlayerNumber(draft.jersey);
    const nextJersey = normalizedJersey !== null ? normalizedJersey : currentJersey;
    const nextNotes = draft.notes.trim();
    const detectedPrimaryBox = toEvalPrimaryBox(
      poseCacheRef.current.get(draft.item.id)?.primarySubjectBox,
    );
    if (nextJersey === currentJersey && nextNotes === currentNotes) return;
    if (normalizedJersey !== null) {
      draft.jersey = normalizedJersey;
      if (currentItem?.id === draft.item.id) {
        setJerseyDraft(normalizedJersey);
        setJerseyError(null);
      }
    }
    const nextLabel = updateLabelMetadata(latest, {
      jersey: nextJersey,
      primaryBox: detectedPrimaryBox,
      notes: nextNotes,
    });
    commitLabel(
      draft.item,
      nextLabel,
      `Updated details on ${draft.item.fileName}`,
    );
  }, [commitLabel, currentItem?.id, getLatestLabel]);

  // Flush any pending draft the moment an image leaves the preview (navigation,
  // filter change, auto-advance, or unmount) and hydrate drafts for the next photo.
  const flushOnLeave = useLatestCallback(() => {
    flushActiveDraft();
  });

  useEffect(() => {
    const nextJersey = currentItem ? (getLatestLabel(currentItem)?.jersey ?? "") : "";
    const nextNotes = currentItem ? (getLatestLabel(currentItem)?.notes ?? "") : "";
    setJerseyDraft(nextJersey);
    setJerseyError(null);
    setNotesDraft(nextNotes);
    setImageSize(null);
    activeDraftRef.current = currentItem
      ? { item: currentItem, jersey: nextJersey, notes: nextNotes }
      : null;
    setZoomed(false);
    setZoomOrigin({ x: 50, y: 50 });

    return () => {
      flushOnLeave();
    };
  }, [currentItem?.id, flushOnLeave, getLatestLabel]);

  // Flush pending drafts if the user hides the tab or closes the page.
  useEffect(() => {
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") flushOnLeave();
    };
    const onPageHide = () => flushOnLeave();
    document.addEventListener("visibilitychange", onVisibilityChange);
    window.addEventListener("pagehide", onPageHide);
    return () => {
      document.removeEventListener("visibilitychange", onVisibilityChange);
      window.removeEventListener("pagehide", onPageHide);
    };
  }, [flushOnLeave]);

  const handleVerdict = useCallback(
    (verdict: EvalVerdict) => {
      if (!currentItem) return;
      flushActiveDraft();
      const nextLabel = applyVerdictToLabel(getLatestLabel(currentItem), verdict);
      commitLabel(
        currentItem,
        nextLabel,
        `Marked ${currentItem.fileName} as ${EVAL_VERDICT_META[verdict].label}`,
        { advance: true },
      );
    },
    [commitLabel, currentItem, flushActiveDraft, getLatestLabel],
  );

  const handleClearLabel = useCallback(() => {
    if (!currentItem) return;
    if (activeDraftRef.current?.item.id === currentItem.id) {
      activeDraftRef.current.jersey = "";
      activeDraftRef.current.notes = "";
    }
    setJerseyDraft("");
    setNotesDraft("");
    if (!getLatestLabel(currentItem)) return;
    commitLabel(currentItem, null, `Cleared label on ${currentItem.fileName}`);
  }, [commitLabel, currentItem, getLatestLabel]);

  const handleRating = useCallback(
    (rating: number) => {
      if (!currentItem) return;
      flushActiveDraft();
      const nextLabel = applyRatingToLabel(getLatestLabel(currentItem), rating);
      commitLabel(
        currentItem,
        nextLabel,
        `Rated ${currentItem.fileName} ${rating}★`,
      );
    },
    [commitLabel, currentItem, flushActiveDraft, getLatestLabel],
  );

  const handleToggleTag = useCallback(
    (tag: EvalReasonTag) => {
      if (!currentItem) return;
      flushActiveDraft();
      const nextLabel = toggleTagOnLabel(getLatestLabel(currentItem), tag);
      const added = nextLabel.tags.includes(tag);
      const meta = EVAL_TAG_META.find((m) => m.id === tag);
      commitLabel(
        currentItem,
        nextLabel,
        `${added ? "Added" : "Removed"} ${meta?.label ?? tag} on ${currentItem.fileName}`,
      );
    },
    [commitLabel, currentItem, flushActiveDraft, getLatestLabel],
  );

  const commitDraftFields = useCallback(
    (patch: { jersey?: string; notes?: string }) => {
      if (!currentItem) return;
      if (activeDraftRef.current?.item.id === currentItem.id) {
        if (patch.jersey !== undefined) activeDraftRef.current.jersey = patch.jersey;
        if (patch.notes !== undefined) activeDraftRef.current.notes = patch.notes;
      }
      flushActiveDraft();
    },
    [currentItem, flushActiveDraft],
  );

  const handleExit = useCallback(async () => {
    flushActiveDraft();
    await waitForAllWrites();
    onExit();
  }, [flushActiveDraft, onExit, waitForAllWrites]);

  const handleChangeFolder = useCallback(async () => {
    flushActiveDraft();
    await waitForAllWrites();
    onChangeFolder();
  }, [flushActiveDraft, onChangeFolder, waitForAllWrites]);

  const handleUndo = useCallback(() => {
    const last = undoStack[undoStack.length - 1];
    if (!last) return;
    const target = items.find((item) => item.id === last.photoId);
    if (!target) return;
    setUndoStack((prev) => prev.slice(0, -1));
    commitLabel(target, last.previousLabel, `Undid: ${last.description}`, {
      recordUndo: false,
      advance: false,
    });
    const prevJersey = last.previousLabel?.jersey ?? "";
    const prevNotes = last.previousLabel?.notes ?? "";
    if (activeDraftRef.current?.item.id === target.id) {
      activeDraftRef.current.jersey = prevJersey;
      activeDraftRef.current.notes = prevNotes;
    }
    setCurrentId(target.id);
    setJerseyDraft(prevJersey);
    setNotesDraft(prevNotes);
  }, [commitLabel, items, undoStack]);

  const navigateBy = useCallback(
    (delta: -1 | 1) => {
      if (visibleItems.length === 0) return;
      const nextIdx = Math.max(
        0,
        Math.min(visibleItems.length - 1, currentIndex + delta),
      );
      setCurrentId(visibleItems[nextIdx]!.id);
    },
    [currentIndex, visibleItems],
  );

  const jumpToNextUnlabeled = useCallback(() => {
    if (visibleItems.length === 0) return;
    for (let offset = 1; offset <= visibleItems.length; offset += 1) {
      const candidate = visibleItems[(currentIndex + offset) % visibleItems.length]!;
      if (candidate.label === null) {
        setCurrentId(candidate.id);
        return;
      }
    }
    setStatusMessage("All photos in this view are labeled.");
  }, [currentIndex, visibleItems]);

  const toggleAutoAdvance = useCallback(() => {
    setAutoAdvance((prev) => {
      const next = !prev;
      void savePreference(AUTO_ADVANCE_PREF_KEY, next).catch(() => {});
      return next;
    });
  }, []);

  const handleExportJson = useCallback(() => {
    flushActiveDraft();
    const labelsMap: Record<string, EvalPhotoLabel> = {};
    for (const item of items) {
      const latest = getLatestLabel(item);
      if (latest) labelsMap[item.relativePath] = latest;
    }
    const payload = {
      schema: EVAL_LABEL_SCHEMA,
      exportedAt: new Date().toISOString(),
      folderName: dirHandle.name,
      summary,
      labels: labelsMap,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `${dirHandle.name || "eval-suite"}-labels.json`;
    link.click();
    URL.revokeObjectURL(url);
  }, [dirHandle.name, flushActiveDraft, getLatestLabel, items, summary]);

  const handleStageClick = useCallback(
    (event: MouseEvent<HTMLDivElement>) => {
      if (!currentItem) return;
      if (zoomed) {
        setZoomed(false);
        return;
      }
      const rect = event.currentTarget.getBoundingClientRect();
      const x = ((event.clientX - rect.left) / Math.max(1, rect.width)) * 100;
      const y = ((event.clientY - rect.top) / Math.max(1, rect.height)) * 100;
      setZoomOrigin({
        x: Math.max(0, Math.min(100, x)),
        y: Math.max(0, Math.min(100, y)),
      });
      setZoomed(true);
    },
    [currentItem, zoomed],
  );

  // Global keyboard shortcuts for rapid labelling.
  const handleKeyDown = useLatestCallback((event: globalThis.KeyboardEvent) => {
    if (event.key === "Escape") {
      if (showHelp) {
        event.preventDefault();
        setShowHelp(false);
        return;
      }
      if (isTextEntry(event.target)) {
        (event.target as HTMLElement).blur();
        stageRef.current?.focus();
        return;
      }
      if (zoomed) {
        event.preventDefault();
        setZoomed(false);
      }
      return;
    }

    if ((event.metaKey || event.ctrlKey) && !event.altKey && !event.shiftKey) {
      if (event.key.toLowerCase() === "z" && !isTextEntry(event.target)) {
        event.preventDefault();
        if (!event.repeat) handleUndo();
      }
      return;
    }

    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (isTextEntry(event.target) || showHelp) return;

    const action = resolveEvalShortcut(event.key);
    if (!action) return;

    event.preventDefault();
    if (event.repeat && action.type !== "navigate") return;

    switch (action.type) {
      case "verdict":
        handleVerdict(action.verdict);
        break;
      case "clear":
        handleClearLabel();
        break;
      case "rating":
        handleRating(action.rating);
        break;
      case "tag":
        handleToggleTag(action.tag);
        break;
      case "navigate":
        navigateBy(action.delta);
        break;
      case "jump":
        if (action.target === "first" && visibleItems.length > 0) {
          setCurrentId(visibleItems[0]!.id);
        } else if (action.target === "last" && visibleItems.length > 0) {
          setCurrentId(visibleItems[visibleItems.length - 1]!.id);
        } else if (action.target === "next_unlabeled") {
          jumpToNextUnlabeled();
        }
        break;
      case "toggle_zoom":
        setZoomed((z) => !z);
        break;
      case "toggle_auto_advance":
        toggleAutoAdvance();
        break;
      case "toggle_pose_overlay":
        setShowPoseOverlay((v) => !v);
        break;
      case "focus":
        if (action.field === "jersey") jerseyInputRef.current?.focus();
        else notesInputRef.current?.focus();
        break;
      case "toggle_help":
        setShowHelp((h) => !h);
        break;
    }
  });

  useEffect(() => {
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [handleKeyDown]);

  const defectTags = useMemo(
    () => EVAL_TAG_META.filter((t) => t.group === "defect"),
    [],
  );
  const positiveTags = useMemo(
    () => EVAL_TAG_META.filter((t) => t.group === "positive"),
    [],
  );

  const filmstripItems = useMemo(() => {
    if (visibleItems.length === 0 || currentIndex < 0) return [];
    const start = Math.max(0, currentIndex - FILMSTRIP_RADIUS);
    const end = Math.min(visibleItems.length, currentIndex + FILMSTRIP_RADIUS + 1);
    return visibleItems.slice(start, end).map((item, offset) => ({
      item,
      index: start + offset,
    }));
  }, [visibleItems, currentIndex]);

  const currentSaveState = currentItem ? saveStates[currentItem.id] ?? "idle" : "idle";
  const currentSaveError = currentItem ? saveErrors[currentItem.id] ?? null : null;
  const progressPct =
    summary.total > 0 ? Math.round((summary.labeled / summary.total) * 100) : 0;

  return (
    <div className="labelling">
      <header className="labelling__header">
        <div className="labelling__title-group">
          <button
            type="button"
            className="button"
            onClick={() => {
              void handleExit();
            }}
            disabled={inFlightCount > 0}
            title={inFlightCount > 0 ? "Wait for EXIF writes to finish." : "Return to Studio"}
          >
            <ArrowLeft size={15} aria-hidden="true" />
            <span>Exit</span>
          </button>
          <div>
            <h1 className="labelling__title">
              Eval Labelling Mode <span className="labelling__folder">{dirHandle.name}</span>
            </h1>
            <p className="muted labelling__stats">
              <span className="num">
                {summary.labeled.toLocaleString("en-US")} / {summary.total.toLocaleString("en-US")}
              </span>{" "}
              labeled ({progressPct}%) ·{" "}
              <span className="labelling__stat labelling__stat--good">
                Good <span className="num">{summary.verdicts.good}</span>
              </span>{" "}
              ·{" "}
              <span className="labelling__stat labelling__stat--bad">
                Bad <span className="num">{summary.verdicts.bad}</span>
              </span>{" "}
              ·{" "}
              <span className="labelling__stat labelling__stat--maybe">
                Maybe <span className="num">{summary.verdicts.maybe}</span>
              </span>
            </p>
          </div>
        </div>

        <div className="labelling__toolbar">
          <div className="labelling__filters" role="group" aria-label="Filter photos">
            {(
              [
                ["all", `All (${summary.total})`],
                ["unlabeled", `Unlabeled (${summary.unlabeled})`],
                ["good", `Good (${summary.verdicts.good})`],
                ["bad", `Bad (${summary.verdicts.bad})`],
                ["maybe", `Maybe (${summary.verdicts.maybe})`],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`button labelling__filter-btn${filter === key ? " is-active" : ""}`}
                aria-pressed={filter === key}
                onClick={() => setFilter(key)}
              >
                {label}
              </button>
            ))}
          </div>

          {folders.length > 1 && (
            <select
              className="labelling__folder-select"
              aria-label="Filter by subfolder"
              value={folderFilter}
              onChange={(event) => setFolderFilter(event.target.value)}
            >
              <option value="__all__">All folders ({folders.length})</option>
              {folders.map((folder) => (
                <option key={folder} value={folder}>
                  {folder}
                </option>
              ))}
            </select>
          )}

          <div className="labelling__actions">
            <button
              type="button"
              className={`button${showPoseOverlay ? " button--primary" : ""}`}
              aria-pressed={showPoseOverlay}
              onClick={() => setShowPoseOverlay((v) => !v)}
              title="Toggle primary player pose overlay (Shortcut: K)"
            >
              <Activity size={14} aria-hidden="true" />
              <span>Pose</span>
              <kbd>K</kbd>
            </button>
            <button
              type="button"
              className={`button${autoAdvance ? " button--primary" : ""}`}
              aria-pressed={autoAdvance}
              onClick={toggleAutoAdvance}
              title="Automatically advance to the next photo after pressing G, B, or M (Shortcut: A)"
            >
              <SkipForward size={14} aria-hidden="true" />
              <span>Auto-next</span>
              <kbd>A</kbd>
            </button>
            <button
              type="button"
              className="button"
              disabled={undoStack.length === 0}
              onClick={handleUndo}
              title="Undo last EXIF label change (⌘Z / Ctrl+Z)"
            >
              <RotateCcw size={14} aria-hidden="true" />
              <span>Undo</span>
            </button>
            <button
              type="button"
              className="button"
              disabled={summary.labeled === 0}
              onClick={handleExportJson}
              title="Download a JSON snapshot of all EXIF labels"
            >
              <Download size={14} aria-hidden="true" />
              <span>Export JSON</span>
            </button>
            <button
              type="button"
              className="button"
              onClick={() => {
                void handleChangeFolder();
              }}
              disabled={inFlightCount > 0}
            >
              <FolderOpen size={14} aria-hidden="true" />
              <span>Folder</span>
            </button>
            <button
              type="button"
              className="button"
              onClick={() => setShowHelp(true)}
              aria-label="Keyboard shortcuts"
              title="Keyboard shortcuts (?)"
            >
              <HelpCircle size={15} aria-hidden="true" />
              <kbd>?</kbd>
            </button>
          </div>
        </div>

        <div className="labelling__progress-track" aria-hidden="true">
          <div
            className="labelling__progress-fill"
            style={{ width: `${progressPct}%` }}
          />
        </div>
      </header>

      {scanning ? (
        <main className="labelling__empty">
          <p>
            Scanning <strong>{dirHandle.name}</strong> and reading existing EXIF labels…
          </p>
          {scanCount.total > 0 && (
            <p className="muted num">
              {scanCount.done.toLocaleString("en-US")} / {scanCount.total.toLocaleString("en-US")} JPEGs
            </p>
          )}
        </main>
      ) : scanError ? (
        <main className="labelling__empty">
          <p className="text-fail">Could not open folder: {scanError}</p>
          <button type="button" className="button button--primary" onClick={onChangeFolder}>
            Choose another folder
          </button>
        </main>
      ) : items.length === 0 ? (
        <main className="labelling__empty">
          <p>No JPEG photos were found in <strong>{dirHandle.name}</strong>.</p>
          <p className="muted">Labelling mode stores eval annotations directly in JPEG EXIF UserComment metadata.</p>
          <button type="button" className="button button--primary" onClick={onChangeFolder}>
            Choose another folder
          </button>
        </main>
      ) : !currentItem ? (
        <main className="labelling__empty">
          <p>No photos match the current filter.</p>
          <button
            type="button"
            className="button"
            onClick={() => {
              setFilter("all");
              setFolderFilter("__all__");
            }}
          >
            Show all photos
          </button>
        </main>
      ) : (
        <div className="labelling__body">
          <section className="labelling__stage-column" aria-label="Photo preview">
            <div
              ref={stageRef}
              tabIndex={-1}
              className={`labelling__stage${zoomed ? " is-zoomed" : ""}`}
              onClick={handleStageClick}
            >
              {currentUrl ? (
                <div
                  className="labelling__media-frame"
                  style={
                    zoomed
                      ? {
                          transform: "scale(2.5)",
                          transformOrigin: `${zoomOrigin.x}% ${zoomOrigin.y}%`,
                        }
                      : undefined
                  }
                >
                  <img
                    src={currentUrl}
                    alt={currentItem.relativePath}
                    className="labelling__image"
                    draggable={false}
                    onLoad={(event) => {
                      const img = event.currentTarget;
                      if (img.naturalWidth > 0 && img.naturalHeight > 0) {
                        setImageSize({ width: img.naturalWidth, height: img.naturalHeight });
                      }
                    }}
                  />
                  {showPoseOverlay && imageSize && (() => {
                    const primaryBox =
                      currentPose?.primarySubjectBox ??
                      fromEvalPrimaryBox(currentItem.label?.primaryBox);
                    const keypoints = currentPose?.primaryKeypoints ?? null;
                    const jerseyBox = currentPose?.jerseyCropBox ?? null;
                    if (!primaryBox && !keypoints) return null;
                    const { width, height } = imageSize;
                    const unit = Math.max(width, height);
                    const strokeW = Math.max(2, unit * 0.0025);
                    const fontSize = Math.max(12, unit * 0.016);
                    const normalizedDraft = normalizePrimaryPlayerNumber(jerseyDraft);
                    const activeNumber =
                      normalizedDraft && normalizedDraft.length > 0
                        ? normalizedDraft
                        : currentItem.label?.jersey ?? "";
                    const badgeLabel = activeNumber
                      ? `Primary · #${activeNumber}`
                      : "Primary";
                    return (
                      <svg
                        className="labelling__pose-overlay"
                        viewBox={`0 0 ${width} ${height}`}
                        preserveAspectRatio="none"
                        aria-hidden="true"
                      >
                        {primaryBox && (() => {
                          const x = primaryBox.x1 * width;
                          const y = primaryBox.y1 * height;
                          const bw = (primaryBox.x2 - primaryBox.x1) * width;
                          const bh = (primaryBox.y2 - primaryBox.y1) * height;
                          const padX = fontSize * 0.55;
                          const tagH = fontSize * 1.55;
                          const tagW = badgeLabel.length * fontSize * 0.62 + padX * 2;
                          const tagY = Math.max(0, y - tagH - strokeW);
                          return (
                            <g className="labelling__pose-primary">
                              <rect
                                x={x}
                                y={y}
                                width={bw}
                                height={bh}
                                strokeWidth={strokeW}
                                rx={strokeW * 2}
                              />
                              <rect
                                className="labelling__pose-tag-bg"
                                x={x}
                                y={tagY}
                                width={tagW}
                                height={tagH}
                                rx={strokeW * 1.5}
                              />
                              <text
                                className="labelling__pose-tag-text"
                                x={x + padX}
                                y={tagY + tagH * 0.72}
                                fontSize={fontSize}
                              >
                                {badgeLabel}
                              </text>
                            </g>
                          );
                        })()}
                        {jerseyBox && (
                          <rect
                            className="labelling__pose-jersey"
                            x={jerseyBox.x1 * width}
                            y={jerseyBox.y1 * height}
                            width={(jerseyBox.x2 - jerseyBox.x1) * width}
                            height={(jerseyBox.y2 - jerseyBox.y1) * height}
                            strokeWidth={strokeW * 0.75}
                            strokeDasharray={`${strokeW * 3} ${strokeW * 2}`}
                          />
                        )}
                        {keypoints && (
                          <g className="labelling__pose-skeleton" strokeWidth={strokeW}>
                            {POSE_SKELETON.map(([a, b]) => {
                              const from = keypoints[a];
                              const to = keypoints[b];
                              if (!isVisibleKeypoint(from) || !isVisibleKeypoint(to)) return null;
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
                              isVisibleKeypoint(k) ? (
                                <circle
                                  key={i}
                                  cx={k.x * width}
                                  cy={k.y * height}
                                  r={Math.max(3, unit * 0.004)}
                                />
                              ) : null,
                            )}
                          </g>
                        )}
                      </svg>
                    );
                  })()}
                </div>
              ) : (
                <div className="muted">Loading photo…</div>
              )}

              {currentItem.label && (
                <div
                  className={`labelling__verdict-ribbon labelling__verdict-ribbon--${currentItem.label.verdict}`}
                >
                  <span>{EVAL_VERDICT_META[currentItem.label.verdict].label.toUpperCase()}</span>
                  {currentItem.label.rating && (
                    <span className="num">{"★".repeat(currentItem.label.rating)}</span>
                  )}
                </div>
              )}

              <div className="labelling__hud">
                <span className="mono">{currentItem.relativePath}</span>
                <span className="num">
                  {currentIndex + 1} / {visibleItems.length}
                </span>
                {currentItem.exif && (
                  <span className="muted">{formatExif(currentItem.exif)}</span>
                )}
                <span className={`labelling__pose-pill labelling__pose-pill--${poseState}`}>
                  {poseState === "running"
                    ? poseProgressText || "Running pose…"
                    : poseState === "done"
                      ? currentPose?.primarySubjectBox
                        ? currentPose.playerCount > 1
                          ? `Pose: Primary of ${currentPose.playerCount}`
                          : "Pose: Primary detected"
                        : "Pose: No player"
                      : poseState === "error"
                        ? "Pose unavailable"
                        : "Pose ready"}
                </span>
                <span
                  className={`labelling__save-pill labelling__save-pill--${currentSaveState}`}
                  role="status"
                >
                  {currentSaveState === "saving"
                    ? "Writing EXIF…"
                    : currentSaveState === "saved"
                      ? "Saved to EXIF"
                      : currentSaveState === "error"
                        ? "EXIF write failed"
                        : currentItem.label
                          ? "In EXIF"
                          : "Unlabeled"}
                </span>
              </div>
            </div>

            {currentSaveError && (
              <div className="labelling__error-banner" role="alert">
                <span>Could not write EXIF to {currentItem.fileName}: {currentSaveError}</span>
                <button
                  type="button"
                  className="button"
                  onClick={() =>
                    enqueueExifWrite(currentItem.id, currentItem.handle, currentItem.label)
                  }
                >
                  Retry
                </button>
              </div>
            )}

            <div className="labelling__nav-bar">
              <button
                type="button"
                className="button"
                disabled={currentIndex <= 0}
                onClick={() => navigateBy(-1)}
                title="Previous photo (←)"
              >
                <ChevronLeft size={16} aria-hidden="true" />
                <span>Prev</span>
                <kbd>←</kbd>
              </button>

              <div className="labelling__filmstrip" role="list" aria-label="Nearby photos">
                {filmstripItems.map(({ item, index }) => {
                  const verdictClass = item.label
                    ? ` labelling__dot--${item.label.verdict}`
                    : "";
                  return (
                    <button
                      key={item.id}
                      type="button"
                      className={`labelling__dot${verdictClass}${item.id === currentItem.id ? " is-current" : ""}`}
                      title={`${index + 1}. ${item.relativePath} (${item.label ? item.label.verdict : "unlabeled"})`}
                      aria-label={`Photo ${index + 1}: ${item.fileName}, ${item.label ? item.label.verdict : "unlabeled"}`}
                      aria-current={item.id === currentItem.id ? "true" : undefined}
                      onClick={() => setCurrentId(item.id)}
                    >
                      <span className="num">{index + 1}</span>
                    </button>
                  );
                })}
              </div>

              <div className="labelling__nav-right">
                <button
                  type="button"
                  className="button"
                  onClick={() => setZoomed((z) => !z)}
                  title="Toggle 2.5× zoom (Z)"
                >
                  {zoomed ? <ZoomOut size={15} aria-hidden="true" /> : <ZoomIn size={15} aria-hidden="true" />}
                  <kbd>Z</kbd>
                </button>
                <button
                  type="button"
                  className="button"
                  onClick={jumpToNextUnlabeled}
                  title="Jump to next unlabeled photo (N)"
                >
                  <span>Next unlabeled</span>
                  <kbd>N</kbd>
                </button>
                <button
                  type="button"
                  className="button"
                  disabled={currentIndex >= visibleItems.length - 1}
                  onClick={() => navigateBy(1)}
                  title="Next photo (→)"
                >
                  <span>Next</span>
                  <kbd>→</kbd>
                  <ChevronRight size={16} aria-hidden="true" />
                </button>
              </div>
            </div>
          </section>

          <aside className="labelling__panel" aria-label="Annotation controls">
            <section className="labelling__section">
              <h2>Verdict</h2>
              <div className="labelling__verdict-grid">
                {EVAL_VERDICTS.map((verdict) => {
                  const meta = EVAL_VERDICT_META[verdict];
                  const active = currentItem.label?.verdict === verdict;
                  return (
                    <button
                      key={verdict}
                      type="button"
                      className={`labelling__verdict-btn labelling__verdict-btn--${verdict}${active ? " is-active" : ""}`}
                      aria-pressed={active}
                      title={meta.description}
                      onClick={() => handleVerdict(verdict)}
                    >
                      <span>{meta.label}</span>
                      <kbd>{meta.shortcut}</kbd>
                    </button>
                  );
                })}
                <button
                  type="button"
                  className="labelling__verdict-btn labelling__verdict-btn--clear"
                  disabled={!currentItem.label}
                  title="Clear EXIF eval label (X or 0)"
                  onClick={handleClearLabel}
                >
                  <X size={14} aria-hidden="true" />
                  <span>Clear</span>
                  <kbd>X</kbd>
                </button>
              </div>
            </section>

            <section className="labelling__section">
              <h2>
                Quality rating <span className="muted">(keys 1–5)</span>
              </h2>
              <div className="labelling__stars" role="group" aria-label="Quality rating">
                {[1, 2, 3, 4, 5].map((star) => {
                  const active = (currentItem.label?.rating ?? 0) >= star;
                  return (
                    <button
                      key={star}
                      type="button"
                      className={`button labelling__star-btn${active ? " is-active" : ""}`}
                      aria-pressed={currentItem.label?.rating === star}
                      aria-label={`Rate ${star} out of 5`}
                      onClick={() => handleRating(star)}
                    >
                      <Star size={14} fill={active ? "currentColor" : "none"} aria-hidden="true" />
                      <span className="num">{star}</span>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="labelling__section">
              <h2>Bad / defect reasons</h2>
              <div className="labelling__tag-grid">
                {defectTags.map((tag) => {
                  const active = currentItem.label?.tags.includes(tag.id) ?? false;
                  return (
                    <button
                      key={tag.id}
                      type="button"
                      className={`labelling__tag-btn labelling__tag-btn--defect${active ? " is-active" : ""}`}
                      aria-pressed={active}
                      title={tag.description}
                      onClick={() => handleToggleTag(tag.id)}
                    >
                      {active && <Check size={12} aria-hidden="true" />}
                      <span>{tag.label}</span>
                      <kbd>{tag.shortcut}</kbd>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="labelling__section">
              <h2>Good / eval slices</h2>
              <div className="labelling__tag-grid">
                {positiveTags.map((tag) => {
                  const active = currentItem.label?.tags.includes(tag.id) ?? false;
                  return (
                    <button
                      key={tag.id}
                      type="button"
                      className={`labelling__tag-btn labelling__tag-btn--positive${active ? " is-active" : ""}`}
                      aria-pressed={active}
                      title={tag.description}
                      onClick={() => handleToggleTag(tag.id)}
                    >
                      {active && <Check size={12} aria-hidden="true" />}
                      <span>{tag.label}</span>
                      <kbd>{tag.shortcut}</kbd>
                    </button>
                  );
                })}
              </div>
            </section>

            <section className="labelling__section labelling__details">
              <div className="field">
                <label htmlFor="eval-jersey-input">
                  Primary player # <kbd>J</kbd>
                </label>
                <div className="labelling__jersey-row">
                  <input
                    id="eval-jersey-input"
                    ref={jerseyInputRef}
                    type="text"
                    inputMode="numeric"
                    autoComplete="off"
                    maxLength={4}
                    placeholder="Primary # (e.g. 17 or 00)"
                    aria-invalid={Boolean(jerseyError) || undefined}
                    aria-describedby={jerseyError ? "eval-jersey-error" : "eval-jersey-hint"}
                    value={jerseyDraft}
                    onChange={(event) => {
                      const value = event.target.value;
                      setJerseyDraft(value);
                      if (activeDraftRef.current?.item.id === currentItem.id) {
                        activeDraftRef.current.jersey = value;
                      }
                      if (normalizePrimaryPlayerNumber(value) !== null) {
                        setJerseyError(null);
                      }
                    }}
                    onFocus={(event) => event.currentTarget.select()}
                    onBlur={() => {
                      const normalized = normalizePrimaryPlayerNumber(jerseyDraft);
                      if (normalized === null) {
                        setJerseyError("Enter a single primary player number (0–99 or 00).");
                        return;
                      }
                      setJerseyError(null);
                      setJerseyDraft(normalized);
                      commitDraftFields({ jersey: normalized });
                    }}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        const normalized = normalizePrimaryPlayerNumber(jerseyDraft);
                        if (normalized === null) {
                          setJerseyError("Enter a single primary player number (0–99 or 00).");
                          return;
                        }
                        setJerseyError(null);
                        setJerseyDraft(normalized);
                        commitDraftFields({ jersey: normalized });
                        event.currentTarget.blur();
                        stageRef.current?.focus();
                      }
                    }}
                  />
                  {jerseyDraft && (
                    <button
                      type="button"
                      className="button labelling__jersey-clear"
                      title="Clear primary player number"
                      aria-label="Clear primary player number"
                      onClick={() => {
                        setJerseyError(null);
                        setJerseyDraft("");
                        commitDraftFields({ jersey: "" });
                      }}
                    >
                      <X size={13} aria-hidden="true" />
                    </button>
                  )}
                </div>
                {jerseyError ? (
                  <p id="eval-jersey-error" className="labelling__field-error" role="alert">
                    {jerseyError}
                  </p>
                ) : (
                  <p id="eval-jersey-hint" className="muted labelling__field-hint">
                    Primary player only (highlighted in pose overlay).
                  </p>
                )}
              </div>
              <div className="field">
                <label htmlFor="eval-notes-input">
                  Notes <kbd>/</kbd>
                </label>
                <textarea
                  id="eval-notes-input"
                  ref={notesInputRef}
                  rows={2}
                  maxLength={500}
                  placeholder="Optional ground-truth note stored in EXIF…"
                  value={notesDraft}
                  onChange={(event) => {
                    const value = event.target.value;
                    setNotesDraft(value);
                    if (activeDraftRef.current?.item.id === currentItem.id) {
                      activeDraftRef.current.notes = value;
                    }
                  }}
                  onBlur={() => commitDraftFields({ notes: notesDraft })}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
                      event.preventDefault();
                      commitDraftFields({ notes: notesDraft });
                      event.currentTarget.blur();
                      stageRef.current?.focus();
                    }
                  }}
                />
              </div>
            </section>

            <p className="sr-only" role="status" aria-live="polite">
              {statusMessage}
            </p>
          </aside>
        </div>
      )}

      {showHelp && (
        <ModalDialog title="Labelling keyboard shortcuts" onClose={() => setShowHelp(false)}>
          <div className="labelling__help-grid">
            <div>
              <h3>Verdict & rating</h3>
              <dl className="labelling__shortcut-list">
                <div><dt><kbd>G</kbd></dt><dd>Mark Good</dd></div>
                <div><dt><kbd>B</kbd></dt><dd>Mark Bad</dd></div>
                <div><dt><kbd>M</kbd></dt><dd>Mark Maybe / borderline</dd></div>
                <div><dt><kbd>X</kbd> / <kbd>0</kbd></dt><dd>Clear label</dd></div>
                <div><dt><kbd>1</kbd>–<kbd>5</kbd></dt><dd>Set star quality rating</dd></div>
              </dl>
              <h3>Navigation & view</h3>
              <dl className="labelling__shortcut-list">
                <div><dt><kbd>←</kbd> / <kbd>→</kbd></dt><dd>Previous / next photo</dd></div>
                <div><dt><kbd>N</kbd></dt><dd>Jump to next unlabeled</dd></div>
                <div><dt><kbd>Home</kbd> / <kbd>End</kbd></dt><dd>First / last photo</dd></div>
                <div><dt><kbd>Z</kbd></dt><dd>Toggle 2.5× zoom</dd></div>
                <div><dt><kbd>K</kbd></dt><dd>Toggle primary pose overlay</dd></div>
                <div><dt><kbd>A</kbd></dt><dd>Toggle auto-advance</dd></div>
                <div><dt><kbd>J</kbd> / <kbd>#</kbd></dt><dd>Focus Primary player # input</dd></div>
                <div><dt><kbd>/</kbd></dt><dd>Focus Notes input</dd></div>
                <div><dt><kbd>⌘Z</kbd></dt><dd>Undo last change</dd></div>
              </dl>
            </div>
            <div>
              <h3>Bad / defect tags</h3>
              <dl className="labelling__shortcut-list">
                {defectTags.map((t) => (
                  <div key={t.id}>
                    <dt><kbd>{t.shortcut}</kbd></dt>
                    <dd>{t.label}</dd>
                  </div>
                ))}
              </dl>
              <h3>Good / eval slice tags</h3>
              <dl className="labelling__shortcut-list">
                {positiveTags.map((t) => (
                  <div key={t.id}>
                    <dt><kbd>{t.shortcut}</kbd></dt>
                    <dd>{t.label}</dd>
                  </div>
                ))}
              </dl>
            </div>
          </div>
          <p className="hint" style={{ marginTop: "0.75rem" }}>
            Every change writes immediately to the JPEG’s EXIF UserComment tag without recompressing
            image pixels. Read labels from scripts with <code>node scripts/read-eval-labels.mjs --dir &lt;folder&gt;</code>.
          </p>
        </ModalDialog>
      )}
    </div>
  );
}
