import {
  lazy,
  Suspense,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from "react";
import "./styles/studio.css";
import {
  DEFAULT_CROP_AGGRESSIVENESS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  SNOKING_ORGANIZATION,
  type BackgroundBlurMode,
  type CropAggressiveness,
  type DiscoveredAsset,
  type EnhanceCropMode,
  type JerseyColor,
  type PhotoRecord,
  type PipelineConfig,
  type PipelineProgress,
  type PortfolioConfig,
  type RankedGameOutput,
  type SaveProgress,
  type SaveSummary,
  type ScoringWeights,
} from "./types";
import {
  DEFAULT_GALLERY_VIEW,
  filterAndSortPhotos,
  FunnelTelemetry,
  LabellingWorkspace,
  LiveAnnouncer,
  LoupeModal,
  PhotoGrid,
  PipelineActions,
  PipelineHeader,
  PlatformGateModal,
  ResetModal,
  SaveStatus,
  describeSave,
  isTextEntry,
  useKeyboardGuard,
  usePlatformGate,
  WeightControls,
  type DetectedGame,
  type GalleryView,
  type GameJerseyOption,
} from "./components";
import { linkedPhoto } from "./components/galleryLink";
import { useGalleryLink } from "./components/useGalleryLink";
import { useLatestCallback } from "./components/useLatestCallback";
import { LearningWorkspace, LearningDetails } from "./components/LearningWorkspace";
import { ModalDialog } from "./components/ModalDialog";
import { JerseySetup } from "./components/JerseySetup";
import { SourcePhotoPreviews } from "./components/SourcePhotoPreviews";
import { LearningSession } from "./learning/session";
import { shortcutAction, useShortcuts } from "./lib/shortcuts";
import type { ReviewPosition } from "./lib/review";
import { ComputeWorkerClient, getSharedComputeWorkerClient } from "./lib/computeWorkerClient";
import { getSharedBackgroundClient } from "./background/backgroundClient";
import { computePhotoAutoCrop } from "./lib/smartCrop";
import { evaluatePanoramicAction } from "./lib/panoramicDetection";
import {
  applyEdits,
  EMPTY_OPERATOR_HISTORY,
  livePhotoFields,
  operatorFields,
  recordEdits,
  redoEdits,
  undoEdits,
  type OperatorEdit,
  type OperatorHistory,
  type OperatorHistoryStep,
} from "./lib/operatorEdits";
import {
  clearAnalysis,
  hasPreview,
  hasResettableData,
  isPhotoBlurry,
  isProcessed,
  matchPhotoFiles,
  withLatestAnalysis,
} from "./lib/photoAnalysis";
import { syncMatchedPlayers, withTeamJersey } from "./lib/portfolioRanker";
import { missingTeamJersey, sharedTeamJersey } from "./lib/teamJersey";
import {
  loadDirectoryHandle,
  loadLatestSessionMeta,
  loadSessionMeta,
  loadSessionPhotos,
  loadUserSettings,
  loadPreference,
  saveDirectoryHandle,
  savePhotosBatch,
  saveSessionMeta,
  saveUserSettings,
  savePreference,
} from "./lib/storage";
import {
  forecastRun,
  forecastSave,
  parseStageSpeeds,
  SpeedMeter,
  timedStageOf,
  type StageSpeeds,
} from "./lib/timeForecast";
import { detectGameSessions, type DetectedGameSession } from "./pipeline/gameSessions";
import {
  createCancelledProgress,
  createInitialProgress,
  createPauseController,
  discoverAssetsFromDirectory,
  resolveLoupeOriginal,
  resolveLoupeFullResolution,
  resolvePhotoDisplayBlob,
  runLayeredPipeline,
} from "./pipeline/pipelineController";

const EMPTY_RANKED_OUTPUT: RankedGameOutput = {
  photos: [],
  selectedPhotos: [],
  rosterCoverage: [],
  underrepresentedPlayers: [],
};

const ALL_GAMES_ID = "__all_games__";
const RECENT_PHOTO_COUNT = 10;
const PROGRESS_INTERVAL_MS = 200;
const STAGE_SPEEDS_KEY = "stage-speeds";
const DoctorPage = lazy(() => import("./components/DoctorPage"));

function progressFromResults(photos: readonly PhotoRecord[]): PipelineProgress {
  const count = (has: (photo: PhotoRecord) => boolean) => photos.filter(has).length;
  const layer1Completed = count((p) => p.layer1 !== null);
  if (layer1Completed === 0) return createInitialProgress(photos.length);
  const poseSurvivors = count((p) => hasPreview(p) && p.layer2 !== null);
  const poseSkipped = count(
    (p) => p.stageStatus !== "discovered" && (!hasPreview(p) || p.layer2 === null),
  );
  const playerSharpCompleted = count((p) => p.layer2?.playerSharpnessChecked === true);
  const playerSharpSurvivors = count(
    (p) => hasPreview(p) && p.layer2 !== null && !isPhotoBlurry(p),
  );
  const distinctDuplicates = count(
    (p) =>
      hasPreview(p) &&
      p.layer2 !== null &&
      !isPhotoBlurry(p) &&
      p.stageStatus === "burst_duplicate",
  );
  const distinctSurvivors = Math.max(0, playerSharpSurvivors - distinctDuplicates);
  const distinctEvaluated = photos.some(
    (p) => p.stageStatus === "burst_duplicate" || p.burstSize > 1 || p.layer3 !== null || p.selectedForGame,
  );
  const layer3Survivors = count(
    (p) =>
      hasPreview(p) &&
      p.layer2 !== null &&
      !isPhotoBlurry(p) &&
      p.stageStatus !== "burst_duplicate" &&
      p.layer3 !== null,
  );
  return {
    ...createInitialProgress(photos.length),
    layer1Completed,
    layer2Completed: poseSurvivors,
    layer2Total: poseSurvivors,
    poseSurvivors,
    poseSkipped,
    playerSharpCompleted,
    playerSharpTotal: poseSurvivors,
    playerSharpSurvivors,
    distinctCompleted: distinctEvaluated ? playerSharpSurvivors : 0,
    distinctTotal: playerSharpSurvivors,
    distinctSurvivors: distinctEvaluated ? distinctSurvivors : 0,
    distinctDuplicates: distinctEvaluated ? distinctDuplicates : 0,
    layer3Completed: layer3Survivors,
    layer3Total: layer3Survivors,
    layer3Survivors,
    layer3Dropped: layer3Survivors > 0 ? Math.max(0, distinctSurvivors - layer3Survivors) : undefined,
    selectedCount: count((p) => p.selectedForGame),
  };
}

function photosInGameScope(
  photos: PhotoRecord[],
  games: readonly DetectedGameSession[],
  start: number | null,
  excludedGameIds: ReadonlySet<string>,
): PhotoRecord[] {
  if (start !== null) {
    const game = games.find((candidate) => candidate.startTimeMs === start);
    return game && !excludedGameIds.has(game.id)
      ? photos.filter((photo) => game.photoIds.has(photo.id))
      : [];
  }
  if (!excludedGameIds.size) return photos;
  const excludedPhotoIds = new Set(games
    .filter((game) => excludedGameIds.has(game.id))
    .flatMap((game) => [...game.photoIds]));
  return photos.filter((photo) => !excludedPhotoIds.has(photo.id));
}

function detectPhotoGames(photos: readonly PhotoRecord[]): DetectedGameSession[] {
  return detectGameSessions(
    photos.map((p) => ({
      id: p.id,
      fileName: p.fileName,
      relativePath: p.relativePath,
      lastModified: p.cameraLastModified ?? p.lastModified,
      sizeBytes: p.fileSize,
    })),
  );
}

export function App() {
  const [learning] = useState(() => new LearningSession());
  const { settings: learningSettings, results, corpus, writing, progress: learningProgress } = useSyncExternalStore(
    learning.subscribe, learning.snapshot,
  );
  useEffect(() => {
    void learning.initialize();
    return () => learning.cancel();
  }, [learning]);
  const { report: platformReport, isChecking: isCheckingPlatform, recheck } =
    usePlatformGate();
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);
  const [doctorOpen, setDoctorOpen] = useState(false);

  const [sessionId, setSessionId] = useState<string>(() => `session_${Date.now()}`);
  const [sourceName, setSourceName] = useState<string | null>(null);
  const [sourceDirHandle, setSourceDirHandle] =
    useState<FileSystemDirectoryHandle | null>(null);
  const [assetMap, setAssetMap] = useState<Map<string, DiscoveredAsset>>(
    () => new Map(),
  );
  const [detectedGames, setDetectedGames] = useState<DetectedGameSession[]>([]);
  const [gameStart, setGameStart] = useState<number | null>(null);
  const [excludedGameIds, setExcludedGameIds] = useState<Set<string>>(() => new Set());

  const [allPhotos, setAllPhotosState] = useState<PhotoRecord[]>([]);
  // The ref is always current, so quick key presses never act on an older render.
  const allPhotosRef = useRef(allPhotos);
  const updatePhotos = useCallback((photos: PhotoRecord[]) => {
    allPhotosRef.current = photos;
    setAllPhotosState(photos);
  }, []);
  const [recentPhotos, setRecentPhotos] = useState<PhotoRecord[]>([]);
  const [history, setHistoryState] = useState<OperatorHistory>(EMPTY_OPERATOR_HISTORY);
  const historyRef = useRef(history);
  const updateHistory = useCallback((next: OperatorHistory) => {
    historyRef.current = next;
    setHistoryState(next);
  }, []);
  const loadPhotos = useCallback(
    (photos: PhotoRecord[]) => {
      // A temporary identity lets decisions made before Layer 1 finishes be
      // resolved later, without treating a reused card path as a training ID.
      updatePhotos(photos.map((p) => p.learningKey ? p : { ...p, learningKey: crypto.randomUUID() }));
      updateHistory(EMPTY_OPERATOR_HISTORY);
      setRecentPhotos([]);
    },
    [updateHistory, updatePhotos],
  );
  const [pipelineConfig, setPipelineConfig] = useState<PipelineConfig>(
    DEFAULT_PIPELINE_CONFIG,
  );
  const [weights, setWeights] = useState<ScoringWeights>(DEFAULT_SCORING_WEIGHTS);
  const [portfolioConfig, setPortfolioConfig] = useState<PortfolioConfig>(
    DEFAULT_PORTFOLIO_CONFIG,
  );

  const [progress, setProgress] = useState<PipelineProgress>(() =>
    createInitialProgress(0),
  );
  const [runInFlight, setRunInFlight] = useState(false);
  const [captureResumeQueued, setCaptureResumeQueued] = useState(false);
  const [photosPerSecond, setPhotosPerSecond] = useState<number | undefined>(
    undefined,
  );

  // The forecast uses the speed of each stage, including speeds from earlier runs.
  const [stageSpeeds, setStageSpeeds] = useState<StageSpeeds>({});
  const [activePhase, setActivePhase] = useState<PipelineProgress["phase"]>("idle");
  useEffect(() => {
    let active = true;
    void loadPreference(STAGE_SPEEDS_KEY)
      .then((saved) => {
        // Speeds measured before loading finished take precedence.
        if (active) setStageSpeeds((current) => ({ ...parseStageSpeeds(saved), ...current }));
      })
      .catch(() => {});
    return () => { active = false; };
  }, []);
  useEffect(() => {
    if (Object.keys(stageSpeeds).length > 0) {
      void savePreference(STAGE_SPEEDS_KEY, stageSpeeds).catch(() => {});
    }
  }, [stageSpeeds]);

  const { bindings } = useShortcuts();
  const [galleryView, setGalleryView] = useState<GalleryView>(DEFAULT_GALLERY_VIEW);
  const [reviewPosition, setReviewPosition] = useState<{ key: string; position: ReviewPosition } | null>(null);
  const reviewPositionRevision = useRef(0);
  const pendingReviewWrites = useRef(0);
  const [linkedFingerprint, setLinkedFingerprint] = useState<string | null>(null);
  const [loupeState, setLoupeState] = useState<{
    photoId: string;
    activeFrameId?: string;
    orderedIds: string[];
    /** The latest results as they were when the operator opened one of them. */
    recent?: readonly PhotoRecord[];
  } | null>(null);
  const [reveal, setReveal] = useState<{ photoId: string; count: number } | null>(null);
  const revealPhoto = useCallback(
    (photoId: string) => setReveal((prev) => ({ photoId, count: (prev?.count ?? 0) + 1 })),
    [],
  );
  const [resetModalOpen, setResetModalOpen] = useState(false);
  const [labellingDirHandle, setLabellingDirHandle] =
    useState<FileSystemDirectoryHandle | null>(null);
  const [saveProgress, setSaveProgress] = useState<SaveProgress | null>(null);
  const [saveSummary, setSaveSummary] = useState<SaveSummary | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [enhancedFolder, setEnhancedFolder] = useState<FileSystemDirectoryHandle | null>(null);
  const [enhanceCropMode, setEnhanceCropMode] = useState<EnhanceCropMode>("original");
  const [cropAggressiveness, setCropAggressiveness] = useState<CropAggressiveness>(
    DEFAULT_CROP_AGGRESSIVENESS,
  );
  const [backgroundBlur, setBackgroundBlur] = useState<BackgroundBlurMode>("off");
  const saveAbortRef = useRef<AbortController | null>(null);
  const [politeAnnouncement, setPoliteAnnouncement] = useState("");
  const [assertiveAnnouncement, setAssertiveAnnouncement] = useState("");

  const abortRef = useRef<AbortController | null>(null);
  const pauseRef = useRef<ReturnType<typeof createPauseController> | null>(null);
  const runIdRef = useRef(0);
  const memoryBlobsRef = useRef({
    thumbnails: new Map<string, Blob>(),
    previews: new Map<string, Blob>(),
  });
  const [settingsReady, setSettingsReady] = useState(false);

  useEffect(() => () => {
    abortRef.current?.abort();
    saveAbortRef.current?.abort();
  }, []);

  useKeyboardGuard();

  // Load persisted repo-scoped settings & last session metadata on mount
  useEffect(() => {
    let active = true;
    void (async () => {
      let restoredCropMode: EnhanceCropMode = "original";
      let restoredCropAggressiveness: CropAggressiveness = DEFAULT_CROP_AGGRESSIVENESS;
      try {
        const settings = await loadUserSettings();
        if (!active) return;
        restoredCropMode = settings.enhanceCropMode ?? "original";
        restoredCropAggressiveness = settings.cropAggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS;
        setEnhanceCropMode(restoredCropMode);
        setCropAggressiveness(restoredCropAggressiveness);
        setBackgroundBlur(settings.backgroundBlur);
        setWeights(settings.scoringWeights);
        setPortfolioConfig(settings.portfolioConfig);
        setPipelineConfig(settings.pipelineConfig);
      } catch {
        // Ignore IndexedDB unavailability in restricted environments
      }

      try {
        const latestMeta = await loadLatestSessionMeta();
        if (!active || !latestMeta) return;
        const cachedPhotos = await loadSessionPhotos(latestMeta.id);
        if (!active || cachedPhotos.length === 0) return;
        const hydratedPhotos = cachedPhotos.map((photo) => {
          const expectedMode =
            restoredCropMode === "none" ? "none" : (photo.cropModeOverride ?? restoredCropMode);
          return photo.layer2 &&
            (!photo.autoCrop ||
              photo.autoCrop.mode !== expectedMode ||
              (photo.autoCrop.aggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS) !==
                restoredCropAggressiveness)
            ? {
                ...photo,
                autoCrop: computePhotoAutoCrop(photo, restoredCropMode, restoredCropAggressiveness),
              }
            : photo;
        });
        setSessionId(latestMeta.id);
        setSourceName(latestMeta.sourceFolderName || latestMeta.name);
        loadPhotos(hydratedPhotos);
        setDetectedGames(detectPhotoGames(hydratedPhotos));
        setProgress({
          ...progressFromResults(cachedPhotos),
          capturePaused: latestMeta.capturePaused,
          phase: latestMeta.phase === "complete" ? "complete" : "idle",
          message: `Restored ${cachedPhotos.length.toLocaleString()} cached photos from "${latestMeta.sourceFolderName || latestMeta.name}"`,
        });
      } catch {
        // Ignore restore errors
      } finally {
        if (active) setSettingsReady(true);
      }
    })();
    return () => {
      active = false;
    };
  }, [loadPhotos]);

  const [rankedOutput, setRankedOutput] = useState<RankedGameOutput>(EMPTY_RANKED_OUTPUT);
  const photoByIdMap = useMemo(() => {
    const map = new Map<string, PhotoRecord>();
    for (const p of rankedOutput.photos) map.set(p.id, p);
    return map;
  }, [rankedOutput.photos]);
  const selectedGame = detectedGames.find((game) => game.startTimeMs === gameStart);
  const missingGame = gameStart !== null && !selectedGame;
  const loupePhoto = loupeState && (
    loupeState.recent?.find((p) => p.id === loupeState.photoId) ?? photoByIdMap.get(loupeState.photoId)
  );
  const keepLinkedView = useRef(false);
  const changeGameScope = (start: number | null, exclusions = excludedGameIds) => {
    if (start === gameStart && exclusions === excludedGameIds) return;
    if (exclusions !== excludedGameIds) setExcludedGameIds(exclusions);
    // Toggling another game's inclusion doesn't change the current single-game view.
    if (start === gameStart && selectedGame) return;
    setGameStart(start);
    const scopedProgress = progressFromResults(photosInGameScope(allPhotosRef.current, detectedGames, start, exclusions));
    setProgress((previous) => ({
      ...scopedProgress,
      modelFailures: previous.modelFailures,
      modelLoads: previous.modelLoads,
    }));
    setCaptureResumeQueued(false);
    setRankedOutput(EMPTY_RANKED_OUTPUT);
    setRecentPhotos([]);
    setLoupeState(null);
  };
  const busy =
    !["idle", "complete", "error"].includes(progress.phase) ||
    !!saveProgress || resetModalOpen;
  useGalleryLink(
    {
      organization: SNOKING_ORGANIZATION.id,
      game: gameStart,
      filter: galleryView.filter,
      sort: galleryView.sort,
      reverse: galleryView.reverse,
      photo: linkedFingerprint ?? loupePhoto?.fingerprint ?? null,
    },
    settingsReady,
    busy,
    (link) => {
      // Restoring a view must not save preferences.
      keepLinkedView.current = allPhotos.length === 0;
      if (link.game && !detectedGames.length && allPhotos.length) {
        setDetectedGames(detectPhotoGames(allPhotos));
      }
      changeGameScope(link.game);
      setGalleryView({ ...DEFAULT_GALLERY_VIEW, filter: link.filter, sort: link.sort, reverse: link.reverse });
      setLoupeState(null);
      setLinkedFingerprint(link.photo);
    },
  );

  useEffect(() => {
    if (!linkedFingerprint || missingGame || !rankedOutput.photos.length) return;
    const photo = linkedPhoto(rankedOutput.photos, linkedFingerprint);
    if (!photo) return;
    const orderedIds = filterAndSortPhotos(rankedOutput.photos, galleryView).map((p) => p.id);
    // A photo may no longer be selected or a favorite in this browser.
    setLoupeState({
      photoId: photo.id,
      orderedIds: orderedIds.includes(photo.id) ? orderedIds : [photo.id],
    });
    setLinkedFingerprint(null);
  }, [galleryView, linkedFingerprint, missingGame, rankedOutput.photos]);

  // Never substitute the entire card for a linked game that is not present.
  const getActiveGamePhotos = useCallback((current = allPhotosRef.current) =>
    photosInGameScope(current, detectedGames, gameStart, excludedGameIds),
  [detectedGames, excludedGameIds, gameStart]);

  const activeGamePhotos = useMemo(
    () => getActiveGamePhotos(allPhotos),
    [allPhotos, getActiveGamePhotos],
  );
  const reviewPositionKey = `review-position:${sessionId}:${selectedGame?.id ?? "all"}`;
  useEffect(() => {
    let active = true;
    const revision = reviewPositionRevision.current;
    void loadPreference<ReviewPosition>(reviewPositionKey).then((position) => {
      if (active && revision === reviewPositionRevision.current) {
        setReviewPosition(position ? { key: reviewPositionKey, position } : null);
      }
    }).catch(() => setAssertiveAnnouncement("Could not load review resume position."));
    return () => { active = false; };
  }, [reviewPositionKey]);
  const learningIds = useMemo(() => activeGamePhotos.flatMap((p) => p.learningId && p.layer1
    ? [p.learningId] : []).join(","), [activeGamePhotos]);
  useEffect(() => {
    const controller = new AbortController();
    void learning.predict(new Set(learningIds ? learningIds.split(",") : []), controller.signal);
    return () => controller.abort();
  }, [learning, learningIds, learningSettings.mode, learningSettings.history, learningSettings.burst, corpus]);
  const rankInputs = useMemo(() => {
    const { mode, strength } = learningSettings;
    const photos = progress.capturePaused ? activeGamePhotos.filter(isProcessed) : activeGamePhotos;
    if (mode === "off" || !results.size) return photos;
    return photos.map((p) => {
      const result = p.layer1 && p.learningId && results.get(p.learningId);
      return result ? { ...p, personalization: { prediction: result.prediction, mode, strength } } : p;
    });
  }, [activeGamePhotos, learningSettings, progress.capturePaused, results]);

  // "All games" ranks each game on its own, so the target applies per game.
  const rankGameGroups = useMemo(() => {
    if (missingGame || selectedGame || detectedGames.length < 2) return undefined;
    return detectedGames.filter((game) => !excludedGameIds.has(game.id)).map((game) => [...game.photoIds]);
  }, [detectedGames, excludedGameIds, missingGame, selectedGame]);
  const rankedGameCount = rankGameGroups?.length ?? 1;

  const headerDetectedGames: DetectedGame[] = useMemo(() => {
    if (detectedGames.length <= 1) return [];
    const count = detectedGames.filter((game) => !excludedGameIds.has(game.id))
      .reduce((total, game) => total + game.photoCount, 0);
    const label = excludedGameIds.size ? "Selected games" : "All games";
    return [
      { id: ALL_GAMES_ID, label: `${label} (${count.toLocaleString("en-US")} photos)` },
      ...detectedGames,
    ];
  }, [detectedGames, excludedGameIds]);

  const gameJerseys: GameJerseyOption[] = useMemo(() => {
    if (detectedGames.length <= 1) return [];
    const photoById = new Map(allPhotos.map((p) => [p.id, p]));
    return detectedGames.filter((game) => !excludedGameIds.has(game.id)).map((game) => {
      const photos: PhotoRecord[] = [];
      for (const id of game.photoIds) {
        const photo = photoById.get(id);
        if (photo) photos.push(photo);
      }
      return {
        id: game.id,
        label: game.label,
        photoCount: game.photoCount,
        teamJersey: sharedTeamJersey(photos),
      };
    });
  }, [allPhotos, detectedGames, excludedGameIds]);
  const needsJersey = activeGamePhotos.some(missingTeamJersey);
  const jerseyRunBlocked = needsJersey
    ? !selectedGame && detectedGames.length > 1
      ? "Choose our jersey color for each game before running."
      : "Choose our jersey color before running."
    : null;
  const jerseySetupGame = useMemo(() => {
    if (!needsJersey || selectedGame || detectedGames.length < 2) return selectedGame;
    const unsetIds = new Set(activeGamePhotos.filter(missingTeamJersey).map((photo) => photo.id));
    return detectedGames.find((game) => [...game.photoIds].some((id) => unsetIds.has(id)));
  }, [activeGamePhotos, detectedGames, needsJersey, selectedGame]);
  const jerseySetupPhotos = useMemo(
    () => !needsJersey ? [] : jerseySetupGame
      ? activeGamePhotos.filter((photo) => jerseySetupGame.photoIds.has(photo.id))
      : activeGamePhotos,
    [activeGamePhotos, jerseySetupGame, needsJersey],
  );

  const reviewPhotos = useMemo(() => {
    const source = new Map(allPhotos.map((p) => [p.id, p]));
    return rankedOutput.photos.map((p) => ({ ...p, ...operatorFields(source.get(p.id) ?? p) }));
  }, [allPhotos, rankedOutput.photos]);

  // Export Photos writes exactly the photos that the gallery shows.
  const galleryPhotos = useMemo(
    () => filterAndSortPhotos(reviewPhotos, galleryView),
    [reviewPhotos, galleryView],
  );
  const exportGameCount = useMemo(() => {
    if (detectedGames.length < 2) return 1;
    const ids = new Set(galleryPhotos.map((photo) => photo.id));
    return detectedGames.filter((game) => [...game.photoIds].some((id) => ids.has(id))).length;
  }, [detectedGames, galleryPhotos]);

  const loupeOrderedIds = loupeState?.orderedIds;
  const loupeRecent = loupeState?.recent;
  const loupePhotos = useMemo(() => {
    if (!loupeOrderedIds) return [];
    // The ranking can be one key press behind, so the decisions come from the source.
    const latest = new Map(allPhotos.map((p) => [p.id, p]));
    const recent = new Map(loupeRecent?.map((p) => [p.id, p]));
    return loupeOrderedIds.flatMap((id) => {
      const ranked = photoByIdMap.get(id);
      const source = latest.get(id);
      return ranked && source
        ? [{ ...withLatestAnalysis(ranked, recent.get(id)), ...operatorFields(source) }]
        : [];
    });
  }, [allPhotos, loupeOrderedIds, loupeRecent, photoByIdMap]);

  const handleOpenFolder = useCallback(async () => {
    if (!platformReport?.allRequiredPassed || !window.showDirectoryPicker) {
      setDiagnosticsOpen(true);
      return;
    }
    setCaptureResumeQueued(false);
    try {
      const dirHandle = await window.showDirectoryPicker({
        id: "hockey-pic-source",
        mode: "read",
      });
      await saveDirectoryHandle("source_dir", dirHandle).catch(() => {});
      void getSharedBackgroundClient()
        .notifyMediaReinserted(sessionId, dirHandle, "source_dir")
        .catch(() => {});

      const known = allPhotosRef.current;
      const restoring = keepLinkedView.current || missingGame || !!linkedFingerprint;
      setSourceDirHandle(dirHandle);
      setSourceName(dirHandle.name);
      setProgress({
        ...createInitialProgress(0),
        phase: "scanning",
        message: `Scanning "${dirHandle.name}" for photos...`,
        startedAtMs: Date.now(),
      });

      const discovered = await discoverAssetsFromDirectory(
        dirHandle,
        sessionId,
        (count) => {
          setProgress((prev) => ({
            ...prev,
            totalDiscovered: count,
            message: `Scanning "${dirHandle.name}" — found ${count.toLocaleString()} photos...`,
          }));
        },
        new Map(known.map((p) => [p.id, p])),
      );
      // The same card or folder opened again continues its session.
      const isNewSession = matchPhotoFiles(known, discovered.assetMap).size === 0;
      if (isNewSession) {
        setExcludedGameIds(new Set());
        const nextSessionId = `card_${dirHandle.name}_${Date.now()}`;
        setSessionId(nextSessionId);
        memoryBlobsRef.current.thumbnails.clear();
        memoryBlobsRef.current.previews.clear();
        for (const photo of discovered.initialPhotos) photo.sessionId = nextSessionId;
      }
      const reused = discovered.initialPhotos.filter(isProcessed).length;
      const isFinished =
        progress.phase === "complete" && reused === discovered.initialPhotos.length;

      setAssetMap(discovered.assetMap);
      setDetectedGames(discovered.games);
      if (!isNewSession) {
        const gameIds = new Set(discovered.games.map((game) => game.id));
        setExcludedGameIds((previous) => new Set([...previous].filter((id) => gameIds.has(id))));
      }
      setRankedOutput(EMPTY_RANKED_OUTPUT);
      setLoupeState(null);
      if (!restoring) {
        setGameStart(discovered.games.length === 1 ? discovered.games[0].startTimeMs : null);
        setGalleryView(DEFAULT_GALLERY_VIEW);
      }
      keepLinkedView.current = false;
      loadPhotos(discovered.initialPhotos);
      const scopedPhotos = photosInGameScope(
        discovered.initialPhotos,
        discovered.games,
        restoring ? gameStart : null,
        isNewSession ? new Set() : excludedGameIds,
      );
      setProgress({
        ...progressFromResults(scopedPhotos),
        phase: isFinished && scopedPhotos.length > 0 ? "complete" : "idle",
        message:
          (reused > 0 ? `Kept the results of ${reused.toLocaleString()} photos. ` : "") +
          (discovered.games.length > 1
            ? `Found ${discovered.initialPhotos.length.toLocaleString()} photos across ${discovered.games.length} games on "${dirHandle.name}". Choose a game or run all.`
            : `Found ${discovered.initialPhotos.length.toLocaleString()} photos in "${dirHandle.name}".${isFinished || discovered.initialPhotos.some(missingTeamJersey) ? "" : " Press Run to rank them."}`),
      });
      setPoliteAnnouncement(
        `Opened ${dirHandle.name} with ${discovered.initialPhotos.length} photos.`,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      const message = err instanceof Error ? err.message : String(err);
      setProgress((prev) => ({
        ...prev,
        phase: "error",
        message: "Failed to open folder",
        errorDetail: message,
      }));
      setAssertiveAnnouncement(`Failed to open folder: ${message}`);
    }
  }, [
    excludedGameIds,
    gameStart,
    linkedFingerprint,
    loadPhotos,
    missingGame,
    platformReport,
    progress.phase,
    sessionId,
  ]);

  /**
   * Finds the original files of the given photos. After a page reload the app has only
   * its saved results, so it reads the card or folder again.
   */
  const connectSource = useCallback(
    async (
      photos: PhotoRecord[],
      showScanProgress = true,
    ) => {
      const isConnected = photos.every((p) => assetMap.has(p.id));
      if (isConnected) return { files: assetMap, dirHandle: sourceDirHandle };
      const options = { id: "hockey-pic-source", mode: "read" } as const;
      let dirHandle =
        sourceDirHandle ?? (await loadDirectoryHandle("source_dir").catch(() => null));
      const permission = await dirHandle?.requestPermission?.(options);
      if (!dirHandle || permission === "denied") {
        if (!window.showDirectoryPicker) throw new Error("This browser cannot open folders.");
        dirHandle = await window.showDirectoryPicker(options);
      }
      const { name } = dirHandle;
      if (showScanProgress) {
        setProgress((prev) => ({
          ...prev,
          phase: "scanning",
          message: `Looking for the original photos in "${name}"...`,
        }));
      }
      const discovered = await discoverAssetsFromDirectory(dirHandle, sessionId).catch(() => {
        throw new Error(`Cannot read "${name}". Insert the card, then try again.`);
      });
      const files = matchPhotoFiles(allPhotosRef.current, discovered.assetMap);
      if (!photos.some((p) => files.has(p.id))) {
        throw new Error(
          `The original photos are not in "${name}". Insert the card you used before, or open another one.`,
        );
      }
      await saveDirectoryHandle("source_dir", dirHandle).catch(() => {});
      void getSharedBackgroundClient()
        .notifyMediaReinserted(sessionId, dirHandle, "source_dir")
        .catch(() => {});
      setSourceDirHandle(dirHandle);
      setAssetMap(files);
      return { files, dirHandle };
    },
    [assetMap, sessionId, sourceDirHandle],
  );

  const reportSourceProblem = useCallback((err: unknown, before: PipelineProgress) => {
    if (err instanceof DOMException && err.name === "AbortError") {
      setProgress(before);
      return;
    }
    const detail = err instanceof Error ? err.message : String(err);
    setProgress({ ...before, phase: "error", message: detail, errorDetail: detail });
    setAssertiveAnnouncement(detail);
  }, []);

  const hasCustomScoring =
    JSON.stringify([weights, portfolioConfig]) !==
    JSON.stringify([DEFAULT_SCORING_WEIGHTS, DEFAULT_PORTFOLIO_CONFIG]);

  const handleRunPipeline = useCallback(async () => {
    const gamePhotos = getActiveGamePhotos();
    if (gamePhotos.length === 0) return;
    if (gamePhotos.some(missingTeamJersey)) {
      setCaptureResumeQueued(false);
      setAssertiveAnnouncement("Choose our jersey color before running.");
      return;
    }
    abortRef.current?.abort();

    setCaptureResumeQueued(false);
    const runId = ++runIdRef.current;
    const abortController = new AbortController();
    const pauseCtrl = createPauseController();
    abortRef.current = abortController;
    pauseRef.current = pauseCtrl;
    setRunInFlight(true);
    const isCurrentRun = () => !abortController.signal.aborted && runIdRef.current === runId;
    const clearRun = () => {
      abortRef.current = null;
      pauseRef.current = null;
      setRunInFlight(false);
    };

    let files = assetMap;
    if (gamePhotos.some((p) => !p.layer1 && !files.has(p.id))) {
      try {
        files = (await connectSource(gamePhotos)).files;
      } catch (err) {
        if (!isCurrentRun()) return;
        clearRun();
        reportSourceProblem(err, progress);
        return;
      }
      if (!isCurrentRun()) return;
    }

    const recent = new Map<string, PhotoRecord>();
    let recentChanged = false;
    const publishRecent = () => {
      if (!recentChanged) return;
      recentChanged = false;
      setRecentPhotos([...recent.values()].reverse());
    };
    let lastProgressUpdate = 0;
    let lastPhase: PipelineProgress["phase"] | null = null;
    let progressTimer: ReturnType<typeof setTimeout> | undefined;
    let editSource: PhotoRecord[] | null = null;
    let editsById = new Map<string, PhotoRecord>();
    setRecentPhotos([]);

    const mergePhotosIntoState = (incoming: readonly PhotoRecord[]) => {
      const updatedMap = new Map(incoming.map((p) => [p.id, p]));
      updatePhotos(
        allPhotosRef.current.map((photo) => {
          const updated = updatedMap.get(photo.id);
          return updated ? { ...updated, ...livePhotoFields(updated, photo) } : photo;
        }),
      );
    };

    const publishProgress = (nextProgress: PipelineProgress, pps?: number) => {
      if (!isCurrentRun()) return;
      const { phase } = nextProgress;
      const isSamePhase = phase === lastPhase;
      lastPhase = phase;
      lastProgressUpdate = performance.now();
      setProgress(nextProgress);
      if (phase !== "paused") setActivePhase(phase);
      if (pps !== undefined) setPhotosPerSecond(pps);
      else if (!isSamePhase) setPhotosPerSecond(undefined);
      const stage = timedStageOf(phase);
      if (stage && pps !== undefined) setStageSpeeds((prev) => ({ ...prev, [stage]: pps }));
    };

    try {
      const ranked = await runLayeredPipeline({
        collectIdentity: learningSettings.collect,
        sessionId,
        sourceName: sourceName ?? "Hockey Game",
        photos: gamePhotos,
        assetMap: files,
        roster: [],
        pipelineConfig,
        scoringWeights: weights,
        portfolioConfig,
        enhanceCropMode,
        cropAggressiveness,
        signal: abortController.signal,
        pauseController: pauseCtrl.controller,
        onProgress: (nextProgress, pps) => {
          if (!isCurrentRun()) return;
          clearTimeout(progressTimer);
          const remaining = PROGRESS_INTERVAL_MS - (performance.now() - lastProgressUpdate);
          if (nextProgress.phase !== lastPhase || remaining <= 0) {
            publishProgress(nextProgress, pps);
          } else {
            // Publish the trailing update even if this stage stops producing events.
            progressTimer = setTimeout(() => publishProgress(nextProgress, pps), remaining);
          }
        },
        onRankedSnapshot: (snapshot) => {
          if (!isCurrentRun()) return;
          mergePhotosIntoState(snapshot.photos);
          publishRecent();
        },
        onLivePhotos: (photos) => {
          if (!isCurrentRun()) return;
          mergePhotosIntoState(photos);
          publishRecent();
        },
        onCapturePaused: (captured) => {
          if (!isCurrentRun()) return;
          mergePhotosIntoState(captured);
          publishRecent();
        },
        onCancelPhotos: (partialPhotos) => {
          mergePhotosIntoState(partialPhotos);
          publishRecent();
        },
        onPhotoProcessed: (photo) => {
          if (!isCurrentRun()) return;
          recent.delete(photo.id);
          recent.set(photo.id, { ...photo });
          if (recent.size > RECENT_PHOTO_COUNT) recent.delete(recent.keys().next().value!);
          recentChanged = true;
        },
        getOperatorFields: (photoId) => {
          if (editSource !== allPhotosRef.current) {
            editSource = allPhotosRef.current;
            editsById = new Map(editSource.map((p) => [p.id, p]));
          }
          return editsById.get(photoId);
        },
        hooks: {
          memoryBlobs: memoryBlobsRef.current,
        },
      });
      if (!isCurrentRun()) return;
      clearRun();
      if (learningSettings.collect) {
        void learning.prepare(ranked.photos, pipelineConfig.targetTeamName, portfolioConfig.minSharpnessGate,
          (p) => resolvePhotoDisplayBlob(p, "preview", null, memoryBlobsRef.current), learningSettings.autoVisual);
      }
      setPoliteAnnouncement(
        `Ranking complete. Selected ${ranked.selectedPhotos.length} of ${ranked.photos.length} photos.`,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        // handleCancel already updated the UI synchronously on click.
        if (runIdRef.current === runId) {
          clearRun();
          setCaptureResumeQueued(false);
          setProgress(createCancelledProgress);
          setActivePhase("idle");
          setPhotosPerSecond(undefined);
          setPoliteAnnouncement("Pipeline cancelled.");
        }
        return;
      }
      if (!isCurrentRun()) return;
      clearRun();
      setCaptureResumeQueued(false);
      const detail = err instanceof Error ? err.message : String(err);
      setProgress((prev) => ({
        ...prev,
        phase: "error",
        message: "Pipeline stopped with an error",
        errorDetail: detail,
      }));
      setAssertiveAnnouncement(`Pipeline error: ${detail}`);
    } finally {
      clearTimeout(progressTimer);
    }
  }, [
    assetMap,
    connectSource,
    cropAggressiveness,
    enhanceCropMode,
    getActiveGamePhotos,
    learning,
    learningSettings.collect,
    learningSettings.autoVisual,
    pipelineConfig,
    portfolioConfig,
    progress,
    reportSourceProblem,
    sessionId,
    sourceName,
    updatePhotos,
    weights,
  ]);

  const handlePause = useCallback(() => {
    pauseRef.current?.pause();
    void getSharedBackgroundClient().pauseSessionJobs(sessionId).catch(() => {});
    setPoliteAnnouncement("Pausing pipeline after active frame.");
  }, [sessionId]);

  const handlePauseCapture = useCallback(() => {
    pauseRef.current?.pauseCapture();
    setPoliteAnnouncement("Finishing active reads. Analysis will continue on the captured photos.");
  }, []);

  const handleResume = useCallback(() => {
    pauseRef.current?.resume();
    void getSharedBackgroundClient().resumeSessionJobs(sessionId).catch(() => {});
    setPoliteAnnouncement("Resumed pipeline.");
  }, [sessionId]);

  const handleCancel = useCallback(() => {
    const controller = abortRef.current;
    if (!controller) return;

    runIdRef.current += 1;
    abortRef.current = null;
    pauseRef.current = null;

    // Abort terminates workers synchronously and flushes completed frames via onCancelPhotos.
    controller.abort();
    void getSharedBackgroundClient().cancelSessionJobs(sessionId).catch(() => {});

    setRunInFlight(false);
    setCaptureResumeQueued(false);
    setProgress(createCancelledProgress);
    setActivePhase("idle");
    setPhotosPerSecond(undefined);
    setPoliteAnnouncement("Pipeline cancelled.");
  }, [sessionId]);

  const handleWeightsChange = useCallback((next: ScoringWeights) => {
    setWeights(next);
    void saveUserSettings({ scoringWeights: next }).catch(() => {});
  }, []);

  const handlePortfolioChange = useCallback((next: PortfolioConfig) => {
    setPortfolioConfig(next);
    void saveUserSettings({ portfolioConfig: next }).catch(() => {});
  }, []);

  const recomputePhotoAutoCrops = useCallback(
    (nextMode: EnhanceCropMode, nextAggressiveness: CropAggressiveness) => {
      const changed: PhotoRecord[] = [];
      const nextPhotos = allPhotosRef.current.map((photo) => {
        if (!photo.layer2) return photo;
        const autoCrop = computePhotoAutoCrop(photo, nextMode, nextAggressiveness);
        const updated = { ...photo, autoCrop };
        changed.push(updated);
        return updated;
      });
      if (changed.length > 0) {
        updatePhotos(nextPhotos);
        void savePhotosBatch(changed).catch(() => {});
      }
    },
    [updatePhotos],
  );

  const handleResetControls = useCallback(() => {
    setWeights(DEFAULT_SCORING_WEIGHTS);
    setPortfolioConfig(DEFAULT_PORTFOLIO_CONFIG);
    setCropAggressiveness(DEFAULT_CROP_AGGRESSIVENESS);
    void saveUserSettings({
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: DEFAULT_PORTFOLIO_CONFIG,
      cropAggressiveness: DEFAULT_CROP_AGGRESSIVENESS,
    }).catch(() => {});
    recomputePhotoAutoCrops(enhanceCropMode, DEFAULT_CROP_AGGRESSIVENESS);
    setPoliteAnnouncement("Scoring weights, portfolio limits, and crop aggressiveness reset to defaults.");
  }, [enhanceCropMode, recomputePhotoAutoCrops]);

  const handleResetProcessing = useCallback(
    async ({ useDefaultScoring }: { useDefaultScoring: boolean }) => {
      setResetModalOpen(false);
      setCaptureResumeQueued(false);
      let files: Map<string, DiscoveredAsset>;
      try {
        // Checked first, because results without the original photos cannot be made again.
        files = (await connectSource(activeGamePhotos)).files;
      } catch (err) {
        reportSourceProblem(err, progress);
        return;
      }

      if (useDefaultScoring) handleResetControls();
      const config = DEFAULT_PIPELINE_CONFIG;
      setPipelineConfig(config);
      void saveUserSettings({ pipelineConfig: config }).catch(() => {});

      const ids = new Set(activeGamePhotos.map((p) => p.id).filter((id) => files.has(id)));
      for (const id of ids) {
        memoryBlobsRef.current.thumbnails.delete(id);
        memoryBlobsRef.current.previews.delete(id);
      }
      const photos = allPhotosRef.current.map((p) => (ids.has(p.id) ? clearAnalysis(p) : p));
      updatePhotos(photos);
      updateHistory(EMPTY_OPERATOR_HISTORY);
      setRecentPhotos([]);
      setGalleryView(DEFAULT_GALLERY_VIEW);
      const missing = activeGamePhotos.length - ids.size;
      const message =
        `Reset ${ids.size.toLocaleString()} photos. Press Run to check them again.` +
        (missing > 0
          ? ` ${missing.toLocaleString()} photos kept their results because their files were not found.`
          : "");
      setProgress({ ...createInitialProgress(activeGamePhotos.length), message });
      setPoliteAnnouncement(message);

      try {
        await savePhotosBatch(photos.filter((p) => ids.has(p.id)));
        const meta = await loadSessionMeta(sessionId);
        if (meta) {
          await saveSessionMeta({
            ...meta,
            phase: "idle",
            capturePaused: false,
            selectedCount: 0,
            poseCorpusVersion: undefined,
            learnedPosePlayers: undefined,
            poseInferredCount: undefined,
          });
        }
      } catch {
        setAssertiveAnnouncement("Could not save the reset in this browser.");
      }
    },
    [
      activeGamePhotos,
      connectSource,
      handleResetControls,
      progress,
      reportSourceProblem,
      sessionId,
      updateHistory,
      updatePhotos,
    ],
  );

  const applyTeamJerseyToPhotos = useCallback(
    (
      targetIds: ReadonlySet<string>,
      jersey: JerseyColor | null,
      gameLabel?: string,
    ) => {
      const photos = allPhotosRef.current.map((p) =>
        targetIds.has(p.id)
          ? withTeamJersey(p, jersey, [], pipelineConfig.targetTeamName)
          : p,
      );
      updatePhotos(photos);
      const changed = photos.filter((p) => targetIds.has(p.id));
      void (async () => {
        // Before the first Run there is no saved session, so save all of it.
        const isSaved = (await loadSessionMeta(sessionId)) !== null;
        await savePhotosBatch(isSaved ? changed : photos);
        if (isSaved || (await loadSessionMeta(sessionId))) return;
        await saveSessionMeta({
          id: sessionId,
          name: sourceName ?? "Photos",
          sourceFolderName: sourceName ?? "Photos",
          totalPhotos: photos.length,
          selectedCount: 0,
          phase: "idle",
          createdAtMs: Date.now(),
          updatedAtMs: Date.now(),
        });
      })().catch(() => {
        setAssertiveAnnouncement("Could not save the jersey setting in this browser.");
      });

      const setting = gameLabel
        ? jersey
          ? `${gameLabel}: our team wears ${jersey}.`
          : `${gameLabel}: jersey setting removed.`
        : jersey
          ? `Our team wears ${jersey}.`
          : "Jersey setting removed.";
      // Results from an older version of the filters have no measured jersey.
      const needsReset =
        jersey !== null && changed.some((p) => p.layer2 && p.layer2.jerseyColor === undefined);
      const message = needsReset
        ? `${setting} These photos were checked before jerseys were measured. Press Reset, then Run.`
        : setting;
      setProgress((prev) => ({ ...prev, message }));
      setPoliteAnnouncement(message);
    },
    [
      pipelineConfig.targetTeamName,
      sessionId,
      sourceName,
      updatePhotos,
    ],
  );

  const handleSelectTeamJersey = useCallback(
    (jersey: JerseyColor | null) => {
      applyTeamJerseyToPhotos(
        new Set(activeGamePhotos.map((p) => p.id)),
        jersey,
        selectedGame ? `Game ${selectedGame.index}` : undefined,
      );
    },
    [activeGamePhotos, applyTeamJerseyToPhotos, selectedGame],
  );

  const handleSelectGameTeamJersey = useCallback(
    (gameId: string, jersey: JerseyColor | null) => {
      const game = detectedGames.find((g) => g.id === gameId);
      if (!game) return;
      applyTeamJerseyToPhotos(game.photoIds, jersey, `Game ${game.index}`);
    },
    [applyTeamJerseyToPhotos, detectedGames],
  );

  const applyHistoryStep = useCallback(
    (step: OperatorHistoryStep, direction: "apply" | "undo" | "redo" = "apply") => {
      learning.capture(step, direction, photoByIdMap, allPhotosRef.current);
      updateHistory(step.history);
      const changedIds = new Set(step.edits.map((e) => e.photoId));
      const patched = applyEdits(allPhotosRef.current, step.edits, (photo) =>
        syncMatchedPlayers(photo, [], pipelineConfig.targetTeamName),
      );
      const photos = patched.map((photo) => {
        if (!changedIds.has(photo.id) || !photo.layer2) return photo;
        // Preserve objective photo.panoramicAction so Reject->Undo never drops hi-res
        // verification and hockey-3 learning features never leak operator overrides.
        const panoramicAction =
          photo.panoramicAction === undefined ? evaluatePanoramicAction(photo) : photo.panoramicAction;
        const nextPhoto: PhotoRecord = { ...photo, panoramicAction };
        return {
          ...nextPhoto,
          autoCrop: computePhotoAutoCrop(nextPhoto, enhanceCropMode, cropAggressiveness),
        };
      });
      updatePhotos(photos);
      pendingReviewWrites.current++;
      void savePhotosBatch(photos.filter((p) => changedIds.has(p.id))).catch(() => {
        setAssertiveAnnouncement("Could not save the last decision in this browser.");
      }).finally(() => { pendingReviewWrites.current--; });
    },
    [
      cropAggressiveness,
      enhanceCropMode,
      learning,
      photoByIdMap,
      pipelineConfig.targetTeamName,
      updateHistory,
      updatePhotos,
    ],
  );

  const handleEdit = useCallback(
    (label: string, edits: OperatorEdit[]) => {
      const batch = edits.length > 1 ? new Map(allPhotosRef.current.map((p) => [p.id, p])) : null;
      const step = recordEdits(
        historyRef.current,
        (id) => batch ? batch.get(id) : allPhotosRef.current.find((p) => p.id === id),
        label,
        edits,
      );
      if (step) applyHistoryStep(step);
    },
    [applyHistoryStep],
  );

  const stepHistory = useLatestCallback(
    (direction: "undo" | "redo") => {
      const step = (direction === "undo" ? undoEdits : redoEdits)(historyRef.current);
      if (!step) return;
      applyHistoryStep(step, direction);
      setPoliteAnnouncement(
        `${direction === "undo" ? "Undid" : "Redid"}: ${step.entry.label}.`,
      );
      // Show the photo that changed. For a swap, that is the one in the review list.
      const changedIds = step.edits.map((e) => e.photoId);
      const queued = changedIds.find((id) => loupeState?.orderedIds.includes(id));
      if (queued) setLoupeState((prev) => (prev ? { ...prev, photoId: queued } : null));
      revealPhoto(queued ?? changedIds[0]!);
    },
  );

  const historyControls = useMemo(
    () => ({
      undoLabel: history.past[history.past.length - 1]?.label ?? null,
      redoLabel: history.future[0]?.label ?? null,
      onUndo: () => stepHistory("undo"),
      onRedo: () => stepHistory("redo"),
    }),
    [history, stepHistory],
  );

  useEffect(() => {
    const handleUndoKeys = (event: KeyboardEvent) => {
      const action = shortcutAction(event, bindings);
      if ((action !== "undo" && action !== "redo") || isTextEntry(event.target)) return;
      if (document.querySelector("dialog[open]:not(.sheet--loupe)")) return;
      event.preventDefault();
      if (!event.repeat) stepHistory(action);
    };
    window.addEventListener("keydown", handleUndoKeys);
    return () => window.removeEventListener("keydown", handleUndoKeys);
  }, [stepHistory, bindings]);

  const handleLoadImage = useCallback(
    (photo: PhotoRecord, kind: "thumbnail" | "preview") =>
      resolvePhotoDisplayBlob(photo, kind, assetMap, memoryBlobsRef.current),
    [assetMap],
  );
  const handleLoadOriginal = useCallback(
    (photo: PhotoRecord, signal: AbortSignal) => resolveLoupeFullResolution(photo, assetMap, signal),
    [assetMap],
  );
  const handleLoadSourcePreview = useCallback(async (photo: PhotoRecord) => {
    const blob = await handleLoadImage(photo, "thumbnail")
      ?? (assetMap.size === 0 ? await resolveLoupeOriginal(photo, assetMap) : null);
    if (!blob) throw new Error("Source preview unavailable.");
    return blob;
  }, [assetMap, handleLoadImage]);

  const handleEnhanceCropModeChange = useCallback(
    (nextMode: EnhanceCropMode) => {
      setEnhanceCropMode(nextMode);
      void saveUserSettings({ enhanceCropMode: nextMode }).catch(() => {});
      recomputePhotoAutoCrops(nextMode, cropAggressiveness);
    },
    [cropAggressiveness, recomputePhotoAutoCrops],
  );

  const handleCropAggressivenessChange = useCallback(
    (nextAggressiveness: CropAggressiveness) => {
      setCropAggressiveness(nextAggressiveness);
      void saveUserSettings({ cropAggressiveness: nextAggressiveness }).catch(() => {});
      recomputePhotoAutoCrops(enhanceCropMode, nextAggressiveness);
    },
    [enhanceCropMode, recomputePhotoAutoCrops],
  );

  const handleBurstIdentityChange = useCallback((enabled: boolean) => {
    setPipelineConfig((current) => ({ ...current, burstIdentityEnabled: enabled }));
    void loadUserSettings()
      .then((settings) => saveUserSettings({
        pipelineConfig: { ...settings.pipelineConfig, burstIdentityEnabled: enabled },
      }))
      .catch(() => {
        setAssertiveAnnouncement("Could not save the jersey reading preference in this browser.");
      });
  }, []);

  const handleBackgroundBlurChange = (mode: BackgroundBlurMode) => {
    setBackgroundBlur(mode);
    void saveUserSettings({ backgroundBlur: mode }).catch(() => {
      setAssertiveAnnouncement("Could not save the background blur preference in this browser.");
    });
  };

  const chooseEnhancedFolder = async () => {
    try {
      if (!window.showDirectoryPicker) throw new Error("This browser cannot open folders.");
      const folder = await window.showDirectoryPicker({
        id: "hockey-pic-enhanced", mode: "readwrite", startIn: "pictures",
      });
      if (sourceDirHandle && (await sourceDirHandle.resolve(folder)) !== null) {
        throw new Error("Choose an output folder outside the source folder.");
      }
      setEnhancedFolder(folder);
      setSaveError(null);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setEnhancedFolder(null);
      const message = err instanceof Error ? err.message : String(err);
      setSaveError(message);
      setAssertiveAnnouncement(message);
    }
  };

  const handleExport = useLatestCallback(async (
    photos: PhotoRecord[],
    destination: FileSystemDirectoryHandle,
  ) => {
    if (
      saveAbortRef.current ||
      progress.phase === "scanning" ||
      photos.length === 0 ||
      !platformReport?.canReadWriteFilesystem
    ) {
      return;
    }
    const controller = new AbortController();
    saveAbortRef.current = controller;
    const total = photos.length;
    setSaveSummary(null);
    setSaveError(null);
    setSaveProgress({ completed: 0, total, enhancedFolder: destination.name });

    // Its own worker, because ranking must not wait for the card.
    const client = new ComputeWorkerClient();
    try {
      const { files, dirHandle } = await connectSource(photos, false);
      if (controller.signal.aborted) return;
      if (!dirHandle || (await dirHandle.resolve(destination)) !== null) {
        throw new Error("Choose an output folder outside the source folder.");
      }
      setPoliteAnnouncement(`Exporting ${total.toLocaleString()} photos.`);
      const meter = new SpeedMeter();
      meter.add(0, performance.now());
      let lastUpdate = -Infinity;
      const summary = await client.enhancePicks({
        photos,
        signal: controller.signal,
        onProgress: (next: SaveProgress) => {
          const now = performance.now();
          if (now - lastUpdate < PROGRESS_INTERVAL_MS) return;
          lastUpdate = now;
          setSaveProgress({ ...next, estimate: forecastSave(next, meter.add(next.completed, now)) });
        },
        assetMap: files,
        destination,
        games: detectedGames,
        sourceDirectory: dirHandle,
        cropMode: enhanceCropMode,
        cropAggressiveness,
        backgroundBlur,
      });
      setSaveSummary(summary);
      const { title, notes } = describeSave(summary);
      const announce = summary.failedFiles.length > 0
        ? setAssertiveAnnouncement : setPoliteAnnouncement;
      announce([title, ...notes].join(" "));
    } catch (err) {
      // The operator closed the folder picker.
      if (err instanceof DOMException && err.name === "AbortError") return;
      const message = err instanceof Error ? err.message : String(err);
      setSaveError(message);
      setAssertiveAnnouncement(message);
    } finally {
      client.terminate();
      saveAbortRef.current = null;
      setSaveProgress(null);
    }
  });

  // Rank with the live edits and learning, so the gallery and the export agree.
  const rankRequestSeqRef = useRef(0);
  useEffect(() => {
    const seq = ++rankRequestSeqRef.current;
    if (rankInputs.length === 0) {
      setRankedOutput(EMPTY_RANKED_OUTPUT);
      return;
    }
    let cancelled = false;
    void getSharedComputeWorkerClient()
      .scoreAndRankLatest({
        photos: rankInputs,
        weights,
        roster: [],
        portfolioConfig,
        targetTeamName: pipelineConfig.targetTeamName,
        gameGroups: rankGameGroups,
      })
      .then((result) => {
        if (!cancelled && seq === rankRequestSeqRef.current) {
          setRankedOutput(result);
        }
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [
    rankInputs,
    rankGameGroups,
    gameStart,
    weights,
    portfolioConfig,
    pipelineConfig.targetTeamName,
  ]);

  const isSaving = saveProgress !== null;
  const pipelineStopped = ["idle", "complete", "error"].includes(progress.phase);
  const showJerseySetup = needsJersey && pipelineStopped && !runInFlight && jerseySetupPhotos.length > 0;
  const hasCapturedPhotos = activeGamePhotos.some((photo) => photo.layer1);
  const isSaveBusy = isSaving;
  const captureResumeBlocked =
    progress.phase === "scanning" ? "Wait for the current scan to finish." :
    pipelineStopped && isSaveBusy ? "Wait for saving to finish." :
    pipelineStopped && runInFlight ? "Wait for the current run to finish." :
    activeGamePhotos.length === 0 ? "Open a card or folder first." : jerseyRunBlocked;
  const handleResumeCapture = () => {
    if (captureResumeBlocked || captureResumeQueued) return;
    if (pipelineStopped) {
      void handleRunPipeline();
    } else {
      setCaptureResumeQueued(true);
      setPoliteAnnouncement("Capture will resume after the current analysis finishes.");
    }
  };
  useEffect(() => {
    if (captureResumeQueued && progress.capturePaused && progress.phase === "complete" && !runInFlight && !isSaveBusy) {
      void handleRunPipeline();
    }
  }, [captureResumeQueued, progress.capturePaused, progress.phase, runInFlight, isSaveBusy, handleRunPipeline]);

  useEffect(() => {
    const warn = (event: BeforeUnloadEvent) => {
      if (isSaving || writing || pendingReviewWrites.current > 0) event.preventDefault();
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [isSaving, writing]);

  const forecast = useMemo(
    () =>
      forecastRun({
        progress,
        activePhase: progress.phase === "paused" ? activePhase : progress.phase,
        photos: rankedOutput.photos,
        config: pipelineConfig,
        speeds: stageSpeeds,
      }),
    [progress, activePhase, rankedOutput.photos, pipelineConfig, stageSpeeds],
  );

  const handleOpenLabelling = useCallback(async () => {
    if (!platformReport?.canReadWriteFilesystem || !window.showDirectoryPicker) {
      setDiagnosticsOpen(true);
      return;
    }
    try {
      const handle = await window.showDirectoryPicker({
        id: "hockey-pic-eval-suite",
        mode: "readwrite",
      });
      setLabellingDirHandle(handle);
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") return;
      setAssertiveAnnouncement(
        `Could not open eval folder: ${err instanceof Error ? err.message : String(err)}`,
      );
    }
  }, [platformReport]);

  const openPhoto = useLatestCallback((photoId: string, orderedIds: string[]) => {
    setLinkedFingerprint(null);
    setLoupeState({ photoId, orderedIds });
  });
  const resumeReview = useLatestCallback(() => {
    if (!reviewPosition) return;
    const ids = new Set(rankedOutput.photos.map((p) => p.id));
    setLoupeState({
      photoId: reviewPosition.position.photoId,
      activeFrameId: reviewPosition.position.activeFrameId,
      orderedIds: reviewPosition.position.orderedIds.filter((id) => ids.has(id)),
    });
  });
  const learningControls = useMemo(() => (
    <LearningWorkspace
      session={learning}
      comparison={rankedOutput.learningComparison}
      source={sourceDirHandle}
      team={pipelineConfig.targetTeamName}
      gate={portfolioConfig.minSharpnessGate}
      photos={rankedOutput.photos}
      busy={busy}
      loadImage={handleLoadImage}
      confirm={() => handleEdit("Confirm final selection", rankedOutput.selectedPhotos
        .filter((p) => p.operatorDecision === "auto")
        .map((p) => ({ photoId: p.id, patch: {}, intents: [{ surface: "gallery", action: "confirm" }] })))}
      review={(orderedIds) => setLoupeState({ photoId: orderedIds[0], orderedIds })}
    />
  ), [learning, rankedOutput, sourceDirHandle, pipelineConfig.targetTeamName, portfolioConfig.minSharpnessGate,
    busy, handleLoadImage, handleEdit]);

  if (labellingDirHandle) {
    return (
      <LabellingWorkspace
        dirHandle={labellingDirHandle}
        onChangeFolder={() => {
          void handleOpenLabelling();
        }}
        onExit={() => setLabellingDirHandle(null)}
      />
    );
  }

  return (
    <div className="studio">
      <PipelineHeader
        platformReport={platformReport}
        isCheckingPlatform={isCheckingPlatform}
        phase={progress.phase}
        modelFailures={progress.modelFailures}
        modelLoads={progress.modelLoads}
        isSaving={isSaveBusy}
        photoCount={activeGamePhotos.length}
        hasSelectedFolder={sourceName !== null}
        organization={SNOKING_ORGANIZATION}
        detectedGames={headerDetectedGames}
        selectedGameId={missingGame ? undefined : selectedGame?.id ?? ALL_GAMES_ID}
        onSelectGame={(id) => {
          setLinkedFingerprint(null);
          let exclusions = excludedGameIds;
          if (excludedGameIds.has(id)) {
            exclusions = new Set(excludedGameIds);
            exclusions.delete(id);
          }
          changeGameScope(detectedGames.find((game) => game.id === id)?.startTimeMs ?? null, exclusions);
          setGalleryView((prev) => ({ ...prev, time: null }));
        }}
        gamesForSelection={detectedGames}
        excludedGameIds={excludedGameIds}
        onToggleGameIncluded={(id, included) => {
          const next = new Set(excludedGameIds);
          if (included) next.delete(id);
          else next.add(id);
          changeGameScope(!included && selectedGame?.id === id ? null : gameStart, next);
          setLinkedFingerprint(null);
          setGalleryView((prev) => ({ ...prev, time: null }));
        }}
        gameJerseys={gameJerseys}
        onSelectGameTeamJersey={handleSelectGameTeamJersey}
        teamJersey={sharedTeamJersey(activeGamePhotos)}
        onSelectTeamJersey={handleSelectTeamJersey}
        onOpenFolder={() => {
          void handleOpenFolder();
        }}
        onOpenLabelling={() => {
          void handleOpenLabelling();
        }}
        onOpenDiagnostics={() => setDiagnosticsOpen(true)}
        onOpenDoctor={() => setDoctorOpen(true)}
        doctorBlocked={busy || runInFlight || isSaveBusy ? "Wait for Studio to finish its current operation." : null}
      />

      {missingGame || linkedFingerprint ? (
        <div className="link-notice" role="status">
          <span>
            {missingGame
              ? "Linked game not found. Open the same SD card or folder to show it."
              : "Looking for the linked photo. Open the same SD card or folder. If it hasn't been processed here, press Run to match it."}
          </span>
          <button
            type="button"
            className="button"
            onClick={() => {
              keepLinkedView.current = false;
              setLinkedFingerprint(null);
              if (missingGame) setGameStart(null);
            }}
          >
            Dismiss link
          </button>
        </div>
      ) : null}

      <SaveStatus
        progress={saveProgress}
        summary={saveSummary}
        error={saveError}
        onStop={() => saveAbortRef.current?.abort()}
        onDismiss={() => {
          setSaveSummary(null);
          setSaveError(null);
          document.getElementById("photo-gallery-main")?.focus();
        }}
      />

      {showJerseySetup && (
        <JerseySetup
          key={`${sessionId}:${assetMap.size > 0}`}
          photos={jerseySetupPhotos}
          gameLabel={jerseySetupGame ? `Game ${jerseySetupGame.index}` : undefined}
          loadImage={handleLoadSourcePreview}
          sourceConnected={assetMap.size > 0}
          isSaving={isSaveBusy}
          onSelect={(jersey) => {
            if (jerseySetupGame) handleSelectGameTeamJersey(jerseySetupGame.id, jersey);
            else handleSelectTeamJersey(jersey);
          }}
        />
      )}

      <FunnelTelemetry
        progress={progress}
        actions={
          <PipelineActions
            platformReport={platformReport}
            phase={progress.phase}
            isSaving={isSaveBusy}
            photoCount={activeGamePhotos.length}
            runBlocked={jerseyRunBlocked}
            exportCount={galleryPhotos.length}
            exportGameCount={exportGameCount}
            onRun={() => {
              void handleRunPipeline();
            }}
            onPause={handlePause}
            onResume={handleResume}
            onCancel={handleCancel}
            canReset={activeGamePhotos.some(hasResettableData)}
            onOpenReset={() => setResetModalOpen(true)}
            enhancedFolder={enhancedFolder?.name ?? null}
            enhanceCropMode={enhanceCropMode}
            cropAggressiveness={cropAggressiveness}
            backgroundBlur={backgroundBlur}
            onBackgroundBlur={handleBackgroundBlurChange}
            onChooseEnhancedFolder={() => void chooseEnhancedFolder()}
            onEnhanceCropMode={handleEnhanceCropModeChange}
            onCropAggressiveness={handleCropAggressivenessChange}
            burstIdentityEnabled={Boolean(pipelineConfig.burstIdentityEnabled)}
            onBurstIdentityChange={handleBurstIdentityChange}
            onEnhanceNow={() => {
              if (enhancedFolder) void handleExport(galleryPhotos, enhancedFolder);
            }}
          />
        }
        onPauseCapture={handlePauseCapture}
        onResumeCapture={handleResumeCapture}
        captureResumeQueued={captureResumeQueued}
        captureResumeBlocked={captureResumeBlocked}
        targetCount={portfolioConfig.targetCount * rankedGameCount}
        gameCount={rankedGameCount}
        photosPerSecond={photosPerSecond}
        forecast={forecast}
        photos={rankedOutput.photos}
        recentPhotos={recentPhotos}
        loadImage={handleLoadImage}
        onOpenRecent={(photoId, recent) => {
          setLinkedFingerprint(null);
          setLoupeState({ photoId, orderedIds: recent.map((p) => p.id), recent });
        }}
        filter={galleryView.filter}
        onFilterChange={(filter) => {
          setGalleryView({ ...DEFAULT_GALLERY_VIEW, sort: galleryView.sort, reverse: galleryView.reverse, filter });
          document.getElementById("photo-gallery-main")?.focus();
        }}
        timeRange={galleryView.time}
        onTimeRangeChange={(time) =>
          setGalleryView((prev) =>
            time
              ? { ...DEFAULT_GALLERY_VIEW, sort: prev.sort, filter: "all", time }
              : { ...prev, time },
          )
        }
      />

      <div className="studio__body">
        <WeightControls
          weights={weights}
          portfolio={portfolioConfig}
          enhanceCropMode={enhanceCropMode}
          cropAggressiveness={cropAggressiveness}
          onWeightsChange={handleWeightsChange}
          onPortfolioChange={handlePortfolioChange}
          onCropAggressivenessChange={handleCropAggressivenessChange}
          onReset={handleResetControls}
        />

        <PhotoGrid
          photos={reviewPhotos}
          resumeReview={reviewPosition?.key === reviewPositionKey &&
            rankedOutput.photos.some((p) => p.id === reviewPosition.position.photoId) ? resumeReview : undefined}
          view={galleryView}
          onViewChange={setGalleryView}
          targetCount={portfolioConfig.targetCount * rankedGameCount}
          gameCount={rankedGameCount}
          loadImage={handleLoadImage}
          onOpenPhoto={openPhoto}
          onEdit={handleEdit}
          history={historyControls}
          reveal={reveal}
          hasRanking={rankedOutput.photos.some((photo) => photo.layer1)}
          sourcePreviews={!hasCapturedPhotos && !showJerseySetup && activeGamePhotos.length > 0 ? (
            <SourcePhotoPreviews
              key={`${sessionId}:${assetMap.size > 0}`}
              photos={activeGamePhotos}
              loadImage={handleLoadSourcePreview}
            />
          ) : undefined}
          needsJersey={needsJersey}
          enhanceCropMode={enhanceCropMode}
          onEnhanceCropMode={handleEnhanceCropModeChange}
          cropAggressiveness={cropAggressiveness}
          onCropAggressiveness={handleCropAggressivenessChange}
          learningControls={learningControls}
        />
      </div>

      {loupeState ? (
        <LoupeModal
          backgroundBlur={backgroundBlur}
          onBackgroundBlur={handleBackgroundBlurChange}
          learningDetails={learningSettings.collect ? (p) =>
            <LearningDetails key={p.id} session={learning} photo={p} /> : undefined}
          photos={loupePhotos}
          allPhotos={reviewPhotos}
          photoId={loupeState.photoId}
          initialFrameId={loupeState.activeFrameId}
          onPosition={(photoId, activeFrameId) => {
            reviewPositionRevision.current++;
            const position: ReviewPosition = {
              photoId, activeFrameId, orderedIds: loupeState.orderedIds, updatedAt: Date.now(),
            };
            setReviewPosition({ key: reviewPositionKey, position });
            pendingReviewWrites.current++;
            void savePreference(reviewPositionKey, position).catch(() =>
              setAssertiveAnnouncement("Could not save review resume position."),
            ).finally(() => { pendingReviewWrites.current--; });
          }}
          revealCount={reveal?.count}
          history={historyControls}
          enhanceCropMode={enhanceCropMode}
          cropAggressiveness={cropAggressiveness}
          onCropAggressiveness={handleCropAggressivenessChange}
          loadImage={(photo, kind) =>
            resolvePhotoDisplayBlob(photo, kind, null, memoryBlobsRef.current)
          }
          loadOriginal={handleLoadOriginal}
          onNavigate={(nextId) =>
            setLoupeState((prev) => (prev ? { ...prev, photoId: nextId } : null))
          }
          onReview={(orderedIds) => setLoupeState({ photoId: orderedIds[0]!, orderedIds })}
          isSaving={isSaving}
          onClose={() => {
            learning.beginReview();
            // Focus returns to the latest results when the photo was opened there.
            if (!loupeState.recent) revealPhoto(loupeState.photoId);
            setLoupeState(null);
          }}
          onEdit={handleEdit}
        />
      ) : null}

      {resetModalOpen ? (
        <ResetModal
          processedCount={activeGamePhotos.filter(hasResettableData).length}
          hasCustomScoring={hasCustomScoring}
          onReset={(options) => {
            void handleResetProcessing(options);
          }}
          onClose={() => setResetModalOpen(false)}
        />
      ) : null}

      {doctorOpen ? (
        <ModalDialog title="Pipeline Doctor" className="sheet--doctor" onClose={() => setDoctorOpen(false)}>
          <Suspense fallback={<p role="status">Opening Doctor…</p>}>
            <DoctorPage studio={{
              handle: sourceDirHandle,
              assets: assetMap,
              settings: { pipelineConfig, scoringWeights: weights, portfolioConfig, enhanceCropMode, cropAggressiveness },
              platform: { report: platformReport, isChecking: isCheckingPlatform, recheck },
            }} />
          </Suspense>
        </ModalDialog>
      ) : platformReport ? (
        <PlatformGateModal
          report={platformReport}
          isChecking={isCheckingPlatform}
          onRecheck={recheck}
          diagnosticsOpen={diagnosticsOpen}
          storageBusy={!settingsReady || busy || isSaving || !!writing || !!learningProgress}
          onCloseDiagnostics={() => setDiagnosticsOpen(false)}
        />
      ) : null}

      <LiveAnnouncer
        politeMessage={politeAnnouncement}
        assertiveMessage={assertiveAnnouncement}
      />
    </div>
  );
}

export default App;
