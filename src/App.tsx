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
  type RosterPlayer,
  type SavedFile,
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
  PipelineHeader,
  PlatformGateModal,
  RosterCoverageBar,
  ResetModal,
  RosterEditorModal,
  SaveStatus,
  describeSave,
  isTextEntry,
  resolvePhotoPlayer,
  useKeyboardGuard,
  usePlatformGate,
  WeightControls,
  type DetectedGame,
  type GalleryView,
  type PlayerFilter,
} from "./components";
import { linkedPhoto } from "./components/galleryLink";
import { useGalleryLink } from "./components/useGalleryLink";
import { useLatestCallback } from "./components/useLatestCallback";
import { LearningWorkspace, LearningDetails } from "./components/LearningWorkspace";
import { ModalDialog } from "./components/ModalDialog";
import { LearningSession } from "./learning/session";
import { ComputeWorkerClient, getSharedComputeWorkerClient } from "./lib/computeWorkerClient";
import { computePhotoAutoCrop } from "./lib/smartCrop";
import { evaluatePanoramicAction } from "./lib/panoramicDetection";
import { propagateCrossFrameHockeyIdentities } from "./pipeline/identityPropagation";
import { photosToSave } from "./lib/metadataSave";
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
  assetAfterSave,
  clearAnalysis,
  hasPreview,
  hasResettableData,
  isPhotoBlurry,
  isProcessed,
  matchPhotoFiles,
  withLatestAnalysis,
  withSavedFile,
} from "./lib/photoAnalysis";
import {
  needsPoseLearningAndInference,
  POSE_IDENTITY_VERSION,
} from "./lib/poseIdentity";
import { withTeamJersey } from "./lib/portfolioRanker";
import { coverageNotice } from "./lib/roster";
import { matchPhotoPlayers, sharedTeamJersey } from "./lib/teamJersey";
import {
  findTeamRoster,
  playersForTeam,
  TEAM_ROSTERS,
  withRosterEdit,
  type RosterEdits,
} from "./lib/teamRosters";
import {
  loadDirectoryHandle,
  loadLatestSessionMeta,
  loadSessionMeta,
  loadSessionPhotos,
  loadUserSettings,
  loadPreference,
  saveDirectoryHandle,
  saveFileIdentity,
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
  const [rosterEdits, setRosterEdits] = useState<RosterEdits>({});
  const team = findTeamRoster(pipelineConfig.targetTeamName);
  const roster = useMemo(() => playersForTeam(team, rosterEdits), [team, rosterEdits]);
  const [weights, setWeights] = useState<ScoringWeights>(DEFAULT_SCORING_WEIGHTS);
  const [portfolioConfig, setPortfolioConfig] = useState<PortfolioConfig>(
    DEFAULT_PORTFOLIO_CONFIG,
  );

  const [progress, setProgress] = useState<PipelineProgress>(() =>
    createInitialProgress(0),
  );
  const [runInFlight, setRunInFlight] = useState(false);
  const [captureResumeQueued, setCaptureResumeQueued] = useState(false);
  const [captureLimitInput, setCaptureLimitInput] = useState<string | null>(null);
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

  const [galleryView, setGalleryView] = useState<GalleryView>(DEFAULT_GALLERY_VIEW);
  const [linkedFingerprint, setLinkedFingerprint] = useState<string | null>(null);
  const [loupeState, setLoupeState] = useState<{
    photoId: string;
    orderedIds: string[];
    /** The latest results as they were when the operator opened one of them. */
    recent?: readonly PhotoRecord[];
  } | null>(null);
  const [reveal, setReveal] = useState<{ photoId: string; count: number } | null>(null);
  const revealPhoto = useCallback(
    (photoId: string) => setReveal((prev) => ({ photoId, count: (prev?.count ?? 0) + 1 })),
    [],
  );
  const [rosterModalOpen, setRosterModalOpen] = useState(false);
  const [resetModalOpen, setResetModalOpen] = useState(false);
  const [labellingDirHandle, setLabellingDirHandle] =
    useState<FileSystemDirectoryHandle | null>(null);
  const [saveProgress, setSaveProgress] = useState<SaveProgress | null>(null);
  const [saveSummary, setSaveSummary] = useState<SaveSummary | null>(null);
  const [saveError, setSaveError] = useState<string | null>(null);
  const [enhancedFolder, setEnhancedFolder] = useState<FileSystemDirectoryHandle | null>(null);
  const [enhanceAfterRun, setEnhanceAfterRun] = useState(false);
  const [enhanceCropMode, setEnhanceCropMode] = useState<EnhanceCropMode>("original");
  const [cropAggressiveness, setCropAggressiveness] = useState<CropAggressiveness>(
    DEFAULT_CROP_AGGRESSIVENESS,
  );
  const [backgroundBlur, setBackgroundBlur] = useState<BackgroundBlurMode>("off");
  const [pendingEnhancement, setPendingEnhancement] = useState<FileSystemDirectoryHandle | null>(null);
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
  const [poseCorpusMeta, setPoseCorpusMeta] = useState<{
    poseCorpusVersion?: number;
    learnedPosePlayers?: number;
    poseInferredCount?: number;
  }>({});
  const poseRefilterInFlightRef = useRef(false);
  const poseRefilterCancelRef = useRef<(() => void) | null>(null);
  const suppressAutoPoseRefilterRef = useRef(false);
  /** What the last jersey choice did, shown together with the result of the pose pass. */
  const jerseyMessageRef = useRef("");

  useEffect(() => () => {
    abortRef.current?.abort();
    saveAbortRef.current?.abort();
    poseRefilterCancelRef.current?.();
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
        setPipelineConfig({
          ...settings.pipelineConfig,
          targetTeamName: findTeamRoster(settings.pipelineConfig.targetTeamName).teamName,
        });
        setRosterEdits(settings.rosterEdits);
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
        setPoseCorpusMeta({
          poseCorpusVersion: latestMeta.poseCorpusVersion,
          learnedPosePlayers: latestMeta.learnedPosePlayers,
          poseInferredCount: latestMeta.poseInferredCount,
        });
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
  const changeGame = (start: number | null) => {
    if (start !== gameStart) setCaptureLimitInput(null);
    if (progress.capturePaused && detectedGames.length > 1 && start !== gameStart) {
      const game = detectedGames.find((g) => g.startTimeMs === start);
      setCaptureResumeQueued(false);
      setProgress(createInitialProgress(game?.photoCount ?? allPhotos.length));
    }
    setGameStart(start);
  };
  const busy =
    !["idle", "complete", "error"].includes(progress.phase) ||
    !!saveProgress || rosterModalOpen || resetModalOpen;
  useGalleryLink(
    {
      team: team.id,
      game: gameStart,
      filter: galleryView.filter,
      sort: galleryView.sort,
      photo: linkedFingerprint ?? loupePhoto?.fingerprint ?? null,
    },
    settingsReady,
    busy,
    (link) => {
      // Restoring a view must not save preferences or start pose learning.
      suppressAutoPoseRefilterRef.current = true;
      keepLinkedView.current = allPhotos.length === 0;
      if (link.team !== team.id) {
        const targetTeamName = TEAM_ROSTERS.find((t) => t.id === link.team)!.teamName;
        setPipelineConfig((prev) => ({ ...prev, targetTeamName }));
        setPoseCorpusMeta({});
      }
      if (link.game && !detectedGames.length && allPhotos.length) {
        setDetectedGames(detectPhotoGames(allPhotos));
      }
      if (link.game !== gameStart || link.team !== team.id) setRankedOutput(EMPTY_RANKED_OUTPUT);
      changeGame(link.game);
      setGalleryView({ ...DEFAULT_GALLERY_VIEW, filter: link.filter, sort: link.sort });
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
  const getActiveGamePhotos = useCallback((current = allPhotosRef.current): PhotoRecord[] => {
    if (missingGame) return [];
    if (!selectedGame || detectedGames.length === 1) return current;
    return current.filter((p) => selectedGame.photoIds.has(p.id));
  }, [detectedGames.length, missingGame, selectedGame]);

  const activeGamePhotos = useMemo(
    () => getActiveGamePhotos(allPhotos),
    [allPhotos, getActiveGamePhotos],
  );
  const captureLimitMin = Math.max(1, activeGamePhotos.filter((p) => p.layer1 !== null).length);
  const captureLimitValue = captureLimitInput ?? String(activeGamePhotos.length);
  const captureLimit = Number(captureLimitValue);
  const captureLimitError = activeGamePhotos.length > 0 &&
    (!/^\d+$/.test(captureLimitValue) || !Number.isSafeInteger(captureLimit) ||
      captureLimit < captureLimitMin || captureLimit > activeGamePhotos.length)
    ? `Enter a whole number from ${captureLimitMin} to ${activeGamePhotos.length}. Already captured photos are included.`
    : null;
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

  // Automatic off-main-thread pose learning & re-filtering when a session ran
  // without learned player poses (e.g. restored from cache, reopened folder, or
  // team switch / newly tagged players).
  useEffect(() => {
    if (
      !settingsReady ||
      activeGamePhotos.length === 0 ||
      poseRefilterInFlightRef.current ||
      suppressAutoPoseRefilterRef.current
    ) {
      return;
    }
    const isPipelineIdle = progress.phase === "idle" || progress.phase === "complete";
    if (!isPipelineIdle) {
      return;
    }
    if (
      !needsPoseLearningAndInference(
        activeGamePhotos,
        poseCorpusMeta,
        pipelineConfig.targetTeamName,
        roster,
      )
    ) {
      jerseyMessageRef.current = "";
      return;
    }

    // No effect cleanup cancels this pass: it changes the phase itself, which runs this effect again.
    // Cancellation only happens via explicit handleCancel() or component unmount.
    let cancelled = false;
    poseRefilterInFlightRef.current = true;
    poseRefilterCancelRef.current = () => {
      cancelled = true;
      poseRefilterInFlightRef.current = false;
      poseRefilterCancelRef.current = null;
    };
    const previousPhase = progress.phase;
    setProgress((prev) => ({
      ...prev,
      phase: "layer4_ranking",
      message: "Learning player poses and re-filtering unnumbered photos...",
    }));

    void getSharedComputeWorkerClient()
      .learnAndInferPoses({
        photos: activeGamePhotos,
        targetTeamName: pipelineConfig.targetTeamName,
        roster,
      })
      .then(async (result) => {
        if (cancelled) return;
        const learnedPlayers = result.corpus.prototypes.length;
        const inferredCount = result.inferredCount;
        const nextPoseMeta = {
          poseCorpusVersion: POSE_IDENTITY_VERSION,
          learnedPosePlayers: learnedPlayers,
          poseInferredCount: inferredCount,
        };
        setPoseCorpusMeta(nextPoseMeta);

        const updatedById = new Map(result.photos.map((p) => [p.id, p]));
        const merged = allPhotosRef.current.map((photo) => {
          const updated = updatedById.get(photo.id);
          return updated ? { ...updated, ...livePhotoFields(updated, photo) } : photo;
        });
        updatePhotos(merged);

        const updatedIdSet = new Set(result.updatedPhotoIds);
        const changedBatch = merged.filter((p) => updatedIdSet.has(p.id));
        if (changedBatch.length > 0) {
          await savePhotosBatch(changedBatch).catch(() => {});
        }
        const existingMeta = await loadSessionMeta(sessionId).catch(() => null);
        if (existingMeta) {
          await saveSessionMeta({
            ...existingMeta,
            ...nextPoseMeta,
            updatedAtMs: Date.now(),
          }).catch(() => {});
        }

        if (cancelled) return;
        const refilterMessage =
          inferredCount > 0
            ? `Re-filtered ${activeGamePhotos.length.toLocaleString()} photos · Learned poses for ${learnedPlayers} players and inferred ${inferredCount} unnumbered photos`
            : `Re-filtered ${activeGamePhotos.length.toLocaleString()} photos · Learned poses for ${learnedPlayers} players`;
        const summaryMessage = [jerseyMessageRef.current, refilterMessage]
          .filter(Boolean)
          .join(" ");
        jerseyMessageRef.current = "";
        poseRefilterInFlightRef.current = false;
        poseRefilterCancelRef.current = null;
        setProgress((prev) => ({
          ...prev,
          phase: previousPhase,
          message: summaryMessage,
        }));
        setPoliteAnnouncement(summaryMessage);
      })
      .catch(() => {
        poseRefilterCancelRef.current = null;
        if (cancelled) return;
        // The pass stays marked as in flight, so that a failure does not repeat forever.
        setProgress((prev) => ({
          ...prev,
          phase: previousPhase,
          message: "Could not learn player poses. Press Run to try again.",
        }));
      });
  }, [
    activeGamePhotos,
    pipelineConfig.targetTeamName,
    poseCorpusMeta,
    progress.phase,
    roster,
    sessionId,
    settingsReady,
    updatePhotos,
  ]);

  const headerDetectedGames: DetectedGame[] = useMemo(() => {
    if (detectedGames.length <= 1) return [];
    return [
      {
        id: ALL_GAMES_ID,
        label: `All games (${allPhotos.length.toLocaleString()} photos)`,
        photoCount: allPhotos.length,
      },
      ...detectedGames.map((g) => ({
        id: g.id,
        label: g.label,
        photoCount: g.photoCount,
      })),
    ];
  }, [detectedGames, allPhotos.length]);

  const unassignedSelectedCount = useMemo(
    () => rankedOutput.selectedPhotos.filter((p) => !resolvePhotoPlayer(p)).length,
    [rankedOutput.selectedPhotos],
  );

  const loupePhotos = useMemo(() => {
    if (!loupeState) return [];
    // The ranking can be one key press behind, so the decisions come from the source.
    const latest = new Map(allPhotos.map((p) => [p.id, p]));
    const recent = new Map(loupeState.recent?.map((p) => [p.id, p]));
    return loupeState.orderedIds.flatMap((id) => {
      const ranked = photoByIdMap.get(id);
      const source = latest.get(id);
      return ranked && source
        ? [{ ...withLatestAnalysis(ranked, recent.get(id)), ...operatorFields(source) }]
        : [];
    });
  }, [allPhotos, loupeState, photoByIdMap]);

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
      if (sourceDirHandle) setEnhanceAfterRun(false);
      await saveDirectoryHandle("source_dir", dirHandle).catch(() => {});

      const known = allPhotosRef.current;
      const restoring = keepLinkedView.current || missingGame || !!linkedFingerprint;
      suppressAutoPoseRefilterRef.current = restoring;
      setSourceDirHandle(dirHandle);
      setSourceName(dirHandle.name);
      setProgress({
        ...createInitialProgress(0),
        phase: "scanning",
        message: `Scanning "${dirHandle.name}" for Canon JPG/CR3/CR2 files...`,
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
        const nextSessionId = `card_${dirHandle.name}_${Date.now()}`;
        setSessionId(nextSessionId);
        setPoseCorpusMeta({});
        memoryBlobsRef.current.thumbnails.clear();
        memoryBlobsRef.current.previews.clear();
        for (const photo of discovered.initialPhotos) photo.sessionId = nextSessionId;
      }
      const reused = discovered.initialPhotos.filter(isProcessed).length;
      const effectivePoseMeta = isNewSession ? {} : poseCorpusMeta;
      const isFinished =
        progress.phase === "complete" &&
        reused === discovered.initialPhotos.length &&
        !needsPoseLearningAndInference(
          discovered.initialPhotos,
          effectivePoseMeta,
          pipelineConfig.targetTeamName,
          roster,
        );

      setAssetMap(discovered.assetMap);
      setCaptureLimitInput(null);
      setDetectedGames(discovered.games);
      setRankedOutput(EMPTY_RANKED_OUTPUT);
      setLoupeState(null);
      if (!restoring) {
        setGameStart(discovered.games.length === 1 ? discovered.games[0].startTimeMs : null);
        setGalleryView(DEFAULT_GALLERY_VIEW);
      }
      keepLinkedView.current = false;
      loadPhotos(discovered.initialPhotos);
      setProgress({
        ...progressFromResults(discovered.initialPhotos),
        phase: isFinished ? "complete" : "idle",
        message:
          (reused > 0 ? `Kept the results of ${reused.toLocaleString()} photos. ` : "") +
          (discovered.games.length > 1
            ? `Found ${discovered.initialPhotos.length.toLocaleString()} photos across ${discovered.games.length} games on "${dirHandle.name}". Choose a game or run all.`
            : `Found ${discovered.initialPhotos.length.toLocaleString()} photos in "${dirHandle.name}".${isFinished ? "" : " Press Run to rank them."}`),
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
    linkedFingerprint,
    loadPhotos,
    missingGame,
    pipelineConfig.targetTeamName,
    platformReport,
    poseCorpusMeta,
    progress.phase,
    roster,
    sessionId,
    sourceDirHandle,
  ]);

  /**
   * Finds the original files of the given photos. After a page reload the app has only
   * its saved results, so it reads the card or folder again.
   */
  const connectSource = useCallback(
    async (
      photos: PhotoRecord[],
      mode: "read" | "readwrite" = "read",
      showScanProgress = true,
    ) => {
      const isConnected = photos.every((p) => assetMap.has(p.id));
      if (isConnected && mode === "read") return { files: assetMap, dirHandle: sourceDirHandle };
      const options = { id: "hockey-pic-source", mode };
      let dirHandle =
        sourceDirHandle ?? (await loadDirectoryHandle("source_dir").catch(() => null));
      const permission = await dirHandle?.requestPermission?.(options);
      if (mode === "readwrite" && permission && permission !== "granted") {
        throw new Error(
          "The browser needs your permission to change the photos. Press Update EXIF again, then allow the changes.",
        );
      }
      if (!dirHandle || permission === "denied") {
        if (!window.showDirectoryPicker) throw new Error("This browser cannot open folders.");
        dirHandle = await window.showDirectoryPicker(options);
      }
      if (isConnected && dirHandle === sourceDirHandle) return { files: assetMap, dirHandle };
      const { name } = dirHandle;
      if (mode === "read" && showScanProgress) {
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

  const handleRunPipeline = useCallback(async (resumeCapture = false) => {
    const gamePhotos = getActiveGamePhotos();
    if (gamePhotos.length === 0 || (!resumeCapture && captureLimitError)) return;
    abortRef.current?.abort();

    setCaptureResumeQueued(false);
    const runId = ++runIdRef.current;
    const abortController = new AbortController();
    const pauseCtrl = createPauseController();
    abortRef.current = abortController;
    pauseRef.current = pauseCtrl;
    setRunInFlight(true);
    suppressAutoPoseRefilterRef.current = false;
    const isCurrentRun = () => !abortController.signal.aborted && runIdRef.current === runId;
    const clearRun = () => {
      abortRef.current = null;
      pauseRef.current = null;
      setRunInFlight(false);
    };

    let files = assetMap;
    if (gamePhotos.some((p) => (enhanceAfterRun || !p.layer1) && !files.has(p.id))) {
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
      if (phase === "complete" && enhanceAfterRun) setPendingEnhancement(enhancedFolder);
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
        captureLimit: resumeCapture ? undefined : captureLimit,
        assetMap: files,
        roster,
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
      const updatedMeta = await loadSessionMeta(sessionId).catch(() => null);
      if (!isCurrentRun()) return;
      setPoseCorpusMeta({
        poseCorpusVersion: updatedMeta?.poseCorpusVersion ?? POSE_IDENTITY_VERSION,
        learnedPosePlayers: updatedMeta?.learnedPosePlayers,
        poseInferredCount: updatedMeta?.poseInferredCount,
      });
      setPoliteAnnouncement(
        `Ranking complete. Selected ${ranked.selectedPhotos.length} of ${ranked.photos.length} photos. ${coverageNotice(ranked.rosterCoverage)}`,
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
    captureLimit,
    captureLimitError,
    connectSource,
    cropAggressiveness,
    enhanceAfterRun,
    enhanceCropMode,
    enhancedFolder,
    getActiveGamePhotos,
    learning,
    learningSettings.collect,
    learningSettings.autoVisual,
    pipelineConfig,
    portfolioConfig,
    progress,
    reportSourceProblem,
    roster,
    sessionId,
    sourceName,
    updatePhotos,
    weights,
  ]);

  const handlePause = useCallback(() => {
    pauseRef.current?.pause();
    setPoliteAnnouncement("Pausing pipeline after active frame.");
  }, []);

  const handlePauseCapture = useCallback(() => {
    pauseRef.current?.pauseCapture();
    setPoliteAnnouncement("Finishing active reads. Analysis will continue on the captured photos.");
  }, []);

  const handleResume = useCallback(() => {
    pauseRef.current?.resume();
    setPoliteAnnouncement("Resumed pipeline.");
  }, []);

  const handleCancel = useCallback(() => {
    const controller = abortRef.current;
    const cancelPoseRefilter = poseRefilterCancelRef.current;
    if (!controller && !cancelPoseRefilter) return;

    runIdRef.current += 1;
    abortRef.current = null;
    pauseRef.current = null;
    suppressAutoPoseRefilterRef.current = true;

    cancelPoseRefilter?.();
    poseRefilterCancelRef.current = null;

    // Abort terminates workers synchronously and flushes completed frames via onCancelPhotos.
    controller?.abort();

    setRunInFlight(false);
    setCaptureResumeQueued(false);
    setProgress(createCancelledProgress);
    setActivePhase("idle");
    setPhotosPerSecond(undefined);
    setPoliteAnnouncement("Pipeline cancelled.");
  }, []);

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
    setPoliteAnnouncement("Scoring weights, player quotas, and crop aggressiveness reset to defaults.");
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
      // The operator sets only the team. Everything else is part of the filters.
      const config = { ...DEFAULT_PIPELINE_CONFIG, targetTeamName: team.teamName };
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
      setPoseCorpusMeta({});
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
      team.teamName,
      updateHistory,
      updatePhotos,
    ],
  );

  const repropagateActiveGameIdentities = useCallback(
    (
      sourcePhotos: PhotoRecord[],
      activeIds: ReadonlySet<string>,
      configForPass: PipelineConfig,
      rosterForPass: RosterPlayer[],
    ): { photos: PhotoRecord[]; propagatedIds: Set<string> } => {
      const subset = sourcePhotos
        .filter((p) => activeIds.has(p.id))
        .map((p) => ({
          ...p,
          matchedPlayers: matchPhotoPlayers(p, rosterForPass, configForPass.targetTeamName),
        }));
      const changed = propagateCrossFrameHockeyIdentities(subset, configForPass, rosterForPass);
      const propagatedIds = new Set(changed.map((p) => p.id));
      const byId = new Map(subset.map((p) => [p.id, p]));
      return {
        photos: sourcePhotos.map((p) => byId.get(p.id) ?? p),
        propagatedIds,
      };
    },
    [],
  );

  const handleSaveRoster = useCallback(
    (nextRoster: RosterPlayer[]) => {
      const nextEdits = withRosterEdit(rosterEdits, team, nextRoster);
      suppressAutoPoseRefilterRef.current = false;
      setRosterEdits(nextEdits);
      setPoseCorpusMeta({});
      const activeIds = new Set(activeGamePhotos.map((p) => p.id));
      const { photos: rematched } = repropagateActiveGameIdentities(
        allPhotosRef.current,
        activeIds,
        pipelineConfig,
        nextRoster,
      );
      updatePhotos(rematched);
      void savePhotosBatch(rematched.filter((p) => activeIds.has(p.id))).catch(() => {});
      setRosterModalOpen(false);
      void saveUserSettings({ rosterEdits: nextEdits }).catch(() => {});
      setPoliteAnnouncement(`Saved the ${team.label} roster with ${nextRoster.length} players.`);
    },
    [activeGamePhotos, pipelineConfig, repropagateActiveGameIdentities, rosterEdits, team, updatePhotos],
  );

  const handleSelectTeam = useCallback(
    (teamId: string) => {
      const next = TEAM_ROSTERS.find((t) => t.id === teamId);
      if (!next) return;
      const nextConfig = { ...pipelineConfig, targetTeamName: next.teamName };
      const nextRoster = playersForTeam(next, rosterEdits);
      suppressAutoPoseRefilterRef.current = false;
      setPipelineConfig(nextConfig);
      setPoseCorpusMeta({});
      const activeIds = new Set(activeGamePhotos.map((p) => p.id));
      if (activeIds.size > 0) {
        const { photos: rematched } = repropagateActiveGameIdentities(
          allPhotosRef.current,
          activeIds,
          nextConfig,
          nextRoster,
        );
        updatePhotos(rematched);
      }
      // The player filter names a player of the previous team.
      setGalleryView((prev) => ({ ...prev, player: DEFAULT_GALLERY_VIEW.player }));
      void saveUserSettings({ pipelineConfig: nextConfig }).catch(() => {});
      setPoliteAnnouncement(
        `Switched to ${next.label}, ${nextRoster.length} players.`,
      );
    },
    [activeGamePhotos, pipelineConfig, repropagateActiveGameIdentities, rosterEdits, updatePhotos],
  );

  const handleSelectTeamJersey = useCallback(
    (jersey: JerseyColor | null) => {
      suppressAutoPoseRefilterRef.current = false;
      setPoseCorpusMeta({});
      const ids = new Set(activeGamePhotos.map((p) => p.id));
      const jerseyUpdated = allPhotosRef.current.map((p) =>
        ids.has(p.id)
          ? withTeamJersey(p, jersey, roster, pipelineConfig.targetTeamName)
          : p,
      );
      const { photos } = repropagateActiveGameIdentities(
        jerseyUpdated,
        ids,
        pipelineConfig,
        roster,
      );
      updatePhotos(photos);
      const changed = photos.filter((p) => ids.has(p.id));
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

      const setting = jersey ? `Our team wears ${jersey}.` : "Jersey setting removed.";
      // Results from an older version of the filters have no measured jersey.
      const needsReset =
        jersey !== null && changed.some((p) => p.layer2 && p.layer2.jerseyColor === undefined);
      const message = needsReset
        ? `${setting} These photos were checked before jerseys were measured. Press Reset, then Run.`
        : setting;
      jerseyMessageRef.current = message;
      setProgress((prev) => ({ ...prev, message }));
      setPoliteAnnouncement(message);
    },
    [
      activeGamePhotos,
      pipelineConfig,
      repropagateActiveGameIdentities,
      roster,
      sessionId,
      sourceName,
      updatePhotos,
    ],
  );

  const applyHistoryStep = useCallback(
    (step: OperatorHistoryStep, direction: "apply" | "undo" | "redo" = "apply") => {
      learning.capture(step, direction, photoByIdMap, allPhotosRef.current);
      updateHistory(step.history);
      const changedIds = new Set(step.edits.map((e) => e.photoId));
      const patched = applyEdits(allPhotosRef.current, step.edits, (photo) =>
        matchPhotoPlayers(photo, roster, pipelineConfig.targetTeamName),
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
      void savePhotosBatch(photos.filter((p) => changedIds.has(p.id))).catch(() => {
        setAssertiveAnnouncement("Could not save the last decision in this browser.");
      });
    },
    [
      cropAggressiveness,
      enhanceCropMode,
      learning,
      photoByIdMap,
      pipelineConfig.targetTeamName,
      roster,
      updateHistory,
      updatePhotos,
    ],
  );

  const handleEdit = useCallback(
    (label: string, edits: OperatorEdit[]) => {
      const step = recordEdits(
        historyRef.current,
        (id) => allPhotosRef.current.find((p) => p.id === id),
        label,
        edits,
      );
      if (step) applyHistoryStep(step);
    },
    [applyHistoryStep],
  );

  const stepHistory = useCallback(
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
    [applyHistoryStep, loupeState, revealPhoto],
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
      if (!event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key.toLowerCase() !== "z" || isTextEntry(event.target)) return;
      if (document.querySelector("dialog[open]:not(.sheet--loupe)")) return;
      event.preventDefault();
      if (!event.repeat) stepHistory(event.shiftKey ? "redo" : "undo");
    };
    window.addEventListener("keydown", handleUndoKeys);
    return () => window.removeEventListener("keydown", handleUndoKeys);
  }, [stepHistory]);

  const handleLoadImage = useCallback(
    (photo: PhotoRecord, kind: "thumbnail" | "preview") =>
      resolvePhotoDisplayBlob(photo, kind, assetMap, memoryBlobsRef.current),
    [assetMap],
  );
  const handleLoadOriginal = useCallback(
    (photo: PhotoRecord) => resolveLoupeOriginal(photo, assetMap),
    [assetMap],
  );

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
      setEnhanceAfterRun(false);
      const message = err instanceof Error ? err.message : String(err);
      setSaveError(message);
      setAssertiveAnnouncement(message);
    }
  };

  const handleSave = useLatestCallback(async (enhance?: {
    photos: PhotoRecord[];
    destination: FileSystemDirectoryHandle;
  }) => {
    const photos = enhance ? enhance.photos : photosToSave(rankedOutput.photos);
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
    setSaveProgress({ completed: 0, total, enhancedFolder: enhance?.destination.name });

    const savedFiles = new Map<string, SavedFile>();
    const keepSavedFile = (file: SavedFile) => {
      savedFiles.set(file.photoId, file);
      const photo = allPhotosRef.current.find((p) => p.id === file.photoId);
      if (!photo) return;
      const next = withSavedFile(photo, file);
      // The page needs these values only after the save. Stored at once, so that
      // closing the tab does not lose the link between a photo and its changed file.
      allPhotosRef.current = allPhotosRef.current.map((p) => (p === photo ? next : p));
      void saveFileIdentity(photo, file).catch(() => {
        setSaveError("The photo was saved, but its file details could not be stored. Reopen the folder.");
      });
    };

    // Its own worker, because ranking must not wait for the card.
    const client = new ComputeWorkerClient();
    try {
      const { files, dirHandle } = await connectSource(photos, enhance ? "read" : "readwrite", false);
      if (controller.signal.aborted) return;
      if (enhance && (!dirHandle || (await dirHandle.resolve(enhance.destination)) !== null)) {
        throw new Error("Choose an output folder outside the source folder.");
      }
      setPoliteAnnouncement(`${enhance ? "Enhancing" : "Saving"} ${total.toLocaleString()} photos.`);
      const meter = new SpeedMeter();
      meter.add(0, performance.now());
      let lastUpdate = -Infinity;
      const options = {
        photos,
        signal: controller.signal,
        onProgress: (next: SaveProgress, savedFile: SavedFile | null) => {
          if (savedFile) keepSavedFile(savedFile);
          const now = performance.now();
          if (now - lastUpdate < PROGRESS_INTERVAL_MS) return;
          lastUpdate = now;
          setSaveProgress({ ...next, estimate: forecastSave(next, meter.add(next.completed, now)) });
        },
      };
      const summary = enhance
        ? await client.enhancePicks({
            ...options,
            assetMap: files,
            destination: enhance.destination,
            games: detectedGames,
            sourceDirectory: dirHandle ?? undefined,
            cropMode: enhanceCropMode,
            cropAggressiveness,
            backgroundBlur,
          })
        : await client.saveMetadata({
            ...options, assets: photos.flatMap((p) => files.get(p.id) ?? []),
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
      if (savedFiles.size > 0) {
        updatePhotos(allPhotosRef.current);
        setAssetMap((prev) => {
          const next = new Map(prev);
          for (const [id, file] of savedFiles) {
            const asset = next.get(id);
            if (asset) next.set(id, assetAfterSave(asset, file));
          }
          return next;
        });
      }
    }
  });

  // Export the same final ranking shown in the gallery, including live edits and learning.
  const rankRequestSeqRef = useRef(0);
  useEffect(() => {
    const seq = ++rankRequestSeqRef.current;
    if (rankInputs.length === 0) {
      setRankedOutput(EMPTY_RANKED_OUTPUT);
      setPendingEnhancement(null);
      return;
    }
    let cancelled = false;
    void getSharedComputeWorkerClient()
      .scoreAndRankLatest({
        photos: rankInputs,
        weights,
        roster,
        portfolioConfig,
        targetTeamName: pipelineConfig.targetTeamName,
      })
      .then((result) => {
        if (!cancelled && seq === rankRequestSeqRef.current) {
          setRankedOutput(result);
          if (pendingEnhancement) {
            setPendingEnhancement(null);
            if (result.selectedPhotos.length) {
              void handleSave({ photos: result.selectedPhotos, destination: pendingEnhancement });
            } else {
              setSaveSummary(null);
              setSaveError("No photos were selected for enhanced export.");
            }
          }
        }
      })
      .catch((err) => {
        if (!cancelled && pendingEnhancement) {
          setPendingEnhancement(null);
          setSaveError(`Could not rank picks for export: ${err instanceof Error ? err.message : String(err)}`);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [
    rankInputs,
    gameStart,
    weights,
    roster,
    portfolioConfig,
    pipelineConfig.targetTeamName,
    pendingEnhancement,
    handleSave,
  ]);

  const isSaving = saveProgress !== null;
  const pipelineStopped = ["idle", "complete", "error"].includes(progress.phase);
  const saveReserved = pendingEnhancement !== null ||
    (enhanceAfterRun && !pipelineStopped);
  const isSaveBusy = isSaving || saveReserved;
  const captureResumeBlocked =
    progress.phase === "scanning" ? "Wait for the current scan to finish." :
    pipelineStopped && isSaveBusy ? "Wait for saving to finish." :
    pipelineStopped && runInFlight ? "Wait for the current run to finish." :
    activeGamePhotos.length === 0 ? "Open a card or folder first." : null;
  const handleResumeCapture = () => {
    if (captureResumeBlocked || captureResumeQueued) return;
    setCaptureLimitInput(null);
    if (pipelineStopped) {
      void handleRunPipeline(true);
    } else {
      setCaptureResumeQueued(true);
      setPoliteAnnouncement("Capture will resume after the current analysis finishes.");
    }
  };
  useEffect(() => {
    if (captureResumeQueued && progress.capturePaused && progress.phase === "complete" && !runInFlight && !isSaveBusy) {
      void handleRunPipeline(true);
    }
  }, [captureResumeQueued, progress.capturePaused, progress.phase, runInFlight, isSaveBusy, handleRunPipeline]);

  useEffect(() => {
    if (!isSaving && !writing) return;
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [isSaving, writing]);

  const handlePlayerFilterChange = useCallback((playerFilter: PlayerFilter) => {
    setGalleryView((prev) => ({ ...prev, player: playerFilter }));
  }, []);

  const forecast = useMemo(
    () =>
      forecastRun({
        progress,
        activePhase: progress.phase === "paused" ? activePhase : progress.phase,
        photos: rankedOutput.photos,
        rosterSize: roster.length,
        config: pipelineConfig,
        portfolio: portfolioConfig,
        speeds: stageSpeeds,
      }),
    [progress, activePhase, rankedOutput.photos, roster.length, pipelineConfig, portfolioConfig, stageSpeeds],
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
        sourceName={sourceName}
        photoCount={activeGamePhotos.length}
        runBlocked={captureLimitError}
        selectedCount={rankedOutput.selectedPhotos.length}
        teams={TEAM_ROSTERS}
        selectedTeamId={team.id}
        onSelectTeam={handleSelectTeam}
        rosterCount={roster.length}
        detectedGames={headerDetectedGames}
        selectedGameId={missingGame ? undefined : selectedGame?.id ?? ALL_GAMES_ID}
        onSelectGame={(id) => {
          setLinkedFingerprint(null);
          changeGame(detectedGames.find((game) => game.id === id)?.startTimeMs ?? null);
          setGalleryView((prev) => ({ ...prev, time: null }));
        }}
        teamJersey={sharedTeamJersey(activeGamePhotos)}
        onSelectTeamJersey={handleSelectTeamJersey}
        onOpenFolder={() => {
          void handleOpenFolder();
        }}
        onOpenLabelling={() => {
          void handleOpenLabelling();
        }}
        onRun={() => {
          void handleRunPipeline();
        }}
        onPause={handlePause}
        onResume={handleResume}
        onCancel={handleCancel}
        canReset={activeGamePhotos.some(hasResettableData)}
        onOpenReset={() => setResetModalOpen(true)}
        onOpenRoster={() => setRosterModalOpen(true)}
        onSave={() => {
          void handleSave();
        }}
        enhancedFolder={enhancedFolder?.name ?? null}
        enhanceAfterRun={enhanceAfterRun}
        enhanceCropMode={enhanceCropMode}
        cropAggressiveness={cropAggressiveness}
        backgroundBlur={backgroundBlur}
        onBackgroundBlur={handleBackgroundBlurChange}
        onChooseEnhancedFolder={() => void chooseEnhancedFolder()}
        onEnhanceAfterRun={setEnhanceAfterRun}
        onEnhanceCropMode={handleEnhanceCropModeChange}
        onCropAggressiveness={handleCropAggressivenessChange}
        onEnhanceNow={() => {
          if (enhancedFolder) void handleSave({ photos: rankedOutput.selectedPhotos, destination: enhancedFolder });
        }}
        onOpenDiagnostics={() => setDiagnosticsOpen(true)}
        onOpenDoctor={() => setDoctorOpen(true)}
        doctorBlocked={busy || runInFlight || isSaveBusy ? "Wait for Studio to finish its current operation." : null}
        learningControls={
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
        }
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

      <FunnelTelemetry
        progress={progress}
        onPauseCapture={handlePauseCapture}
        onResumeCapture={handleResumeCapture}
        captureResumeQueued={captureResumeQueued}
        captureResumeBlocked={captureResumeBlocked}
        captureLimit={captureLimitValue}
        captureLimitMin={captureLimitMin}
        captureLimitMax={activeGamePhotos.length}
        captureLimitError={captureLimitError}
        captureLimitDisabled={!pipelineStopped || isSaveBusy || runInFlight}
        onCaptureLimitChange={setCaptureLimitInput}
        targetCount={portfolioConfig.targetCount}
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
          setGalleryView({ ...DEFAULT_GALLERY_VIEW, sort: galleryView.sort, filter });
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

      <RosterCoverageBar
        coverage={rankedOutput.rosterCoverage}
        totalCount={rankedOutput.selectedPhotos.length}
        unassignedCount={unassignedSelectedCount}
        preferredMinPerPlayer={portfolioConfig.preferredMinPerPlayer}
        activeFilter={galleryView.player}
        hasRoster={roster.length > 0}
        onFilterChange={handlePlayerFilterChange}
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
          photos={rankedOutput.photos}
          view={galleryView}
          onViewChange={setGalleryView}
          targetCount={portfolioConfig.targetCount}
          loadImage={handleLoadImage}
          onOpenPhoto={(photoId, orderedIds) => {
            setLinkedFingerprint(null);
            setLoupeState({ photoId, orderedIds });
          }}
          onEdit={handleEdit}
          history={historyControls}
          reveal={reveal}
          hasRanking={rankedOutput.photos.some((photo) => photo.layer1)}
          enhanceCropMode={enhanceCropMode}
          onEnhanceCropMode={handleEnhanceCropModeChange}
          cropAggressiveness={cropAggressiveness}
          onCropAggressiveness={handleCropAggressivenessChange}
        />
      </div>

      {loupeState ? (
        <LoupeModal
          backgroundBlur={backgroundBlur}
          onBackgroundBlur={handleBackgroundBlurChange}
          learningDetails={learningSettings.collect ? (p) =>
            <LearningDetails key={p.id} session={learning} photo={p} /> : undefined}
          photos={loupePhotos}
          allPhotos={rankedOutput.photos}
          photoId={loupeState.photoId}
          revealCount={reveal?.count}
          roster={roster}
          coverage={rankedOutput.rosterCoverage}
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
          isSaving={isSaving || saveReserved}
          onSave={() => {
            setLoupeState(null);
            void handleSave();
          }}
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

      {rosterModalOpen ? (
        <RosterEditorModal
          roster={roster}
          team={team}
          onSave={handleSaveRoster}
          onClose={() => setRosterModalOpen(false)}
        />
      ) : null}

      {doctorOpen ? (
        <ModalDialog title="Pipeline Doctor" className="sheet--doctor" onClose={() => setDoctorOpen(false)}>
          <Suspense fallback={<p role="status">Opening Doctor…</p>}>
            <DoctorPage studio={{
              handle: sourceDirHandle,
              assets: assetMap,
              settings: { pipelineConfig, scoringWeights: weights, portfolioConfig, enhanceCropMode, cropAggressiveness, roster },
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
          storageBusy={!settingsReady || busy || saveReserved || !!writing || !!learningProgress}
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
