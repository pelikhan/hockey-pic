import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import "./styles/studio.css";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type DiscoveredAsset,
  type ExportOptions,
  type ExportSummary,
  type PhotoRecord,
  type PipelineConfig,
  type PipelineProgress,
  type PortfolioConfig,
  type RankedGameOutput,
  type RosterPlayer,
  type ScoringWeights,
} from "./types";
import {
  DEFAULT_GALLERY_VIEW,
  ExportModal,
  FunnelTelemetry,
  LiveAnnouncer,
  LoupeModal,
  OneDriveUploadModal,
  PhotoGrid,
  PipelineHeader,
  PlatformGateModal,
  RosterCoverageBar,
  RosterEditorModal,
  isTextEntry,
  useKeyboardGuard,
  usePlatformGate,
  WeightControls,
  type DetectedGame,
  type ExportProgress,
  type GalleryView,
  type PlayerFilter,
} from "./components";
import { formatFinderFileName } from "./lib/exporter";
import {
  OneDriveUploadError,
  uploadPhotosToOneDrive,
  type OneDriveUploadOptions,
  type OneDriveUploadProgress,
  type OneDriveUploadSummary,
} from "./lib/onedriveUpload";
import { getSharedComputeWorkerClient } from "./lib/computeWorkerClient";
import {
  applyEdits,
  EMPTY_OPERATOR_HISTORY,
  operatorFields,
  recordEdits,
  redoEdits,
  undoEdits,
  type OperatorEdit,
  type OperatorHistory,
  type OperatorHistoryStep,
} from "./lib/operatorEdits";
import { resolvePhotoPlayers } from "./lib/roster";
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
  loadSessionPhotos,
  loadUserSettings,
  readScopedLocalStorage,
  saveDirectoryHandle,
  savePhotosBatch,
  saveUserSettings,
  writeScopedLocalStorage,
} from "./lib/storage";
import {
  forecastRun,
  parseStageSpeeds,
  timedStageOf,
  type StageSpeeds,
} from "./lib/timeForecast";
import type { DetectedGameSession } from "./pipeline/gameSessions";
import {
  createInitialProgress,
  createPauseController,
  discoverAssetsFromDirectory,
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
const RECENT_PHOTO_INTERVAL_MS = 400;
const PROGRESS_INTERVAL_MS = 200;
const STAGE_SPEEDS_KEY = "stage-speeds";

function buildFinderPreviewName(
  photo: PhotoRecord,
  options: ExportOptions,
): string {
  if (!options.renameWithRankAndPlayer) {
    return photo.fileName;
  }
  const extMatch = photo.fileName.match(/\.[^.]+$/);
  const ext = extMatch ? extMatch[0].toLowerCase() : ".jpg";
  const namingMode =
    options.writeMode === "in_place_rename" ? "bracket_prefix" : "rank_first";
  return formatFinderFileName(photo, ext, namingMode);
}

export function App() {
  const { report: platformReport, isChecking: isCheckingPlatform, recheck } =
    usePlatformGate();
  const [diagnosticsOpen, setDiagnosticsOpen] = useState(false);

  const [sessionId, setSessionId] = useState<string>(() => `session_${Date.now()}`);
  const [sourceName, setSourceName] = useState<string | null>(null);
  const [sourceDirHandle, setSourceDirHandle] =
    useState<FileSystemDirectoryHandle | null>(null);
  const [assetMap, setAssetMap] = useState<Map<string, DiscoveredAsset>>(
    () => new Map(),
  );
  const [detectedGames, setDetectedGames] = useState<DetectedGameSession[]>([]);
  const [selectedGameId, setSelectedGameId] = useState<string>(ALL_GAMES_ID);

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
      updatePhotos(photos);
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
  const [exportOptions, setExportOptions] = useState<ExportOptions>(
    DEFAULT_EXPORT_OPTIONS,
  );

  const [progress, setProgress] = useState<PipelineProgress>(() =>
    createInitialProgress(0),
  );
  const [photosPerSecond, setPhotosPerSecond] = useState<number | undefined>(
    undefined,
  );

  // The forecast uses the speed of each stage, including speeds from earlier runs.
  const [stageSpeeds, setStageSpeeds] = useState<StageSpeeds>(() =>
    parseStageSpeeds(readScopedLocalStorage(STAGE_SPEEDS_KEY)),
  );
  const [activePhase, setActivePhase] = useState<PipelineProgress["phase"]>("idle");
  useEffect(() => {
    if (Object.keys(stageSpeeds).length > 0) {
      writeScopedLocalStorage(STAGE_SPEEDS_KEY, JSON.stringify(stageSpeeds));
    }
  }, [stageSpeeds]);

  const [galleryView, setGalleryView] = useState<GalleryView>(DEFAULT_GALLERY_VIEW);
  const [loupeState, setLoupeState] = useState<{
    photoId: string;
    orderedIds: string[];
  } | null>(null);
  const [reveal, setReveal] = useState<{ photoId: string; count: number } | null>(null);
  const revealPhoto = useCallback(
    (photoId: string) => setReveal((prev) => ({ photoId, count: (prev?.count ?? 0) + 1 })),
    [],
  );
  const [rosterModalOpen, setRosterModalOpen] = useState(false);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [exportProgress, setExportProgress] = useState<ExportProgress | null>(null);
  const [exportSummary, setExportSummary] = useState<ExportSummary | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [oneDriveModalOpen, setOneDriveModalOpen] = useState(false);
  const [oneDriveProgress, setOneDriveProgress] =
    useState<OneDriveUploadProgress | null>(null);
  const [oneDriveSummary, setOneDriveSummary] =
    useState<OneDriveUploadSummary | null>(null);
  const [oneDriveError, setOneDriveError] = useState<string | null>(null);
  const [oneDriveErrorCode, setOneDriveErrorCode] = useState<string | null>(null);
  const oneDriveAbortRef = useRef<AbortController | null>(null);
  const [politeAnnouncement, setPoliteAnnouncement] = useState("");
  const [assertiveAnnouncement, setAssertiveAnnouncement] = useState("");

  const abortRef = useRef<AbortController | null>(null);
  const pauseRef = useRef<ReturnType<typeof createPauseController> | null>(null);
  const memoryBlobsRef = useRef({
    thumbnails: new Map<string, Blob>(),
    previews: new Map<string, Blob>(),
  });

  useKeyboardGuard();

  // Load persisted repo-scoped settings & last session metadata on mount
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const settings = await loadUserSettings();
        if (!active) return;
        setWeights(settings.scoringWeights);
        setPortfolioConfig(settings.portfolioConfig);
        setPipelineConfig({
          ...settings.pipelineConfig,
          targetTeamName: findTeamRoster(settings.pipelineConfig.targetTeamName).teamName,
        });
        setExportOptions(settings.exportOptions);
        setRosterEdits(settings.rosterEdits);
      } catch {
        // Ignore IndexedDB unavailability in restricted environments
      }

      try {
        const latestMeta = await loadLatestSessionMeta();
        if (!active || !latestMeta) return;
        const cachedPhotos = await loadSessionPhotos(latestMeta.id);
        if (!active || cachedPhotos.length === 0) return;
        setSessionId(latestMeta.id);
        setSourceName(latestMeta.sourceFolderName || latestMeta.name);
        loadPhotos(cachedPhotos);
        const l1Done = cachedPhotos.filter((p) => Boolean(p.layer1)).length;
        const l1Surv = cachedPhotos.filter(
          (p) => p.layer1 && !p.layer1.isBlurry,
        ).length;
        const l2Done = cachedPhotos.filter((p) => Boolean(p.layer2)).length;
        const l3Done = cachedPhotos.filter((p) => Boolean(p.layer3)).length;
        setProgress({
          ...createInitialProgress(),
          phase: latestMeta.phase === "complete" ? "complete" : "idle",
          totalDiscovered: cachedPhotos.length,
          layer1Completed: l1Done,
          layer1Survivors: l1Surv,
          burstDistinctCount: cachedPhotos.filter((p) => p.isBurstLeader)
            .length,
          layer2Completed: l2Done,
          layer2Total: l2Done,
          layer3Completed: l3Done,
          layer3Total: l3Done,
          selectedCount: cachedPhotos.filter((p) => p.selectedForGame).length,
          message: `Restored ${cachedPhotos.length.toLocaleString()} cached photos from "${latestMeta.sourceFolderName || latestMeta.name}"`,
        });
      } catch {
        // Ignore restore errors
      }
    })();
    return () => {
      active = false;
    };
  }, [loadPhotos]);

  // Filter photos to the selected Canon game session when an SD card spans multiple games
  const activeGamePhotos = useMemo(() => {
    if (selectedGameId === ALL_GAMES_ID || detectedGames.length <= 1) {
      return allPhotos;
    }
    const game = detectedGames.find((g) => g.id === selectedGameId);
    if (!game) return allPhotos;
    return allPhotos.filter((p) => game.photoIds.has(p.id));
  }, [allPhotos, detectedGames, selectedGameId]);

  // Off-main-thread Layer 4 re-ranking via ComputeWorker with latest-wins coalescing
  const [rankedOutput, setRankedOutput] = useState<RankedGameOutput>(EMPTY_RANKED_OUTPUT);
  const rankRequestSeqRef = useRef(0);

  useEffect(() => {
    const seq = ++rankRequestSeqRef.current;
    if (activeGamePhotos.length === 0) {
      setRankedOutput(EMPTY_RANKED_OUTPUT);
      return;
    }
    let cancelled = false;
    void getSharedComputeWorkerClient()
      .scoreAndRankLatest({
        photos: activeGamePhotos,
        weights,
        roster,
        portfolioConfig,
        targetTeamName: pipelineConfig.targetTeamName,
      })
      .then((result) => {
        if (!cancelled && seq === rankRequestSeqRef.current) {
          setRankedOutput(result);
        }
      })
      .catch(() => {
        // Ignore superseded/terminated compute worker requests
      });
    return () => {
      cancelled = true;
    };
  }, [
    activeGamePhotos,
    weights,
    roster,
    portfolioConfig,
    pipelineConfig.targetTeamName,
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
    () =>
      rankedOutput.selectedPhotos.filter(
        (p) =>
          !p.manualJerseyNumber &&
          !p.matchedPlayers.some((m) => m.isTargetTeam),
      ).length,
    [rankedOutput.selectedPhotos],
  );

  const photoByIdMap = useMemo(() => {
    const map = new Map<string, PhotoRecord>();
    for (const p of rankedOutput.photos) {
      map.set(p.id, p);
    }
    return map;
  }, [rankedOutput.photos]);

  const loupePhotos = useMemo(() => {
    if (!loupeState) return [];
    // The ranking can be one key press behind, so the decisions come from the source.
    const latest = new Map(allPhotos.map((p) => [p.id, p]));
    return loupeState.orderedIds.flatMap((id) => {
      const ranked = photoByIdMap.get(id);
      const source = latest.get(id);
      return ranked && source ? [{ ...ranked, ...operatorFields(source) }] : [];
    });
  }, [allPhotos, loupeState, photoByIdMap]);

  const handleOpenFolder = useCallback(async () => {
    if (!platformReport?.allRequiredPassed || !window.showDirectoryPicker) {
      setDiagnosticsOpen(true);
      return;
    }
    try {
      const dirHandle = await window.showDirectoryPicker({
        id: "hockey-pic-source",
        mode: "read",
      });
      await saveDirectoryHandle("source_dir", dirHandle).catch(() => {});

      const nextSessionId = `card_${dirHandle.name}_${Date.now()}`;
      setSourceDirHandle(dirHandle);
      setSourceName(dirHandle.name);
      setSessionId(nextSessionId);
      setProgress({
        ...createInitialProgress(0),
        phase: "scanning",
        message: `Scanning "${dirHandle.name}" for Canon JPG/CR3/CR2 files...`,
        startedAtMs: Date.now(),
      });

      const discovered = await discoverAssetsFromDirectory(
        dirHandle,
        nextSessionId,
        (count) => {
          setProgress((prev) => ({
            ...prev,
            totalDiscovered: count,
            message: `Scanning "${dirHandle.name}" — found ${count.toLocaleString()} photos...`,
          }));
        },
      );

      setAssetMap(discovered.assetMap);
      setDetectedGames(discovered.games);
      setSelectedGameId(
        discovered.games.length === 1 ? discovered.games[0].id : ALL_GAMES_ID,
      );
      loadPhotos(discovered.initialPhotos);
      setGalleryView(DEFAULT_GALLERY_VIEW);
      setProgress({
        ...createInitialProgress(discovered.initialPhotos.length),
        message:
          discovered.games.length > 1
            ? `Found ${discovered.initialPhotos.length.toLocaleString()} photos across ${discovered.games.length} games on "${dirHandle.name}". Choose a game or run all.`
            : `Found ${discovered.initialPhotos.length.toLocaleString()} photos in "${dirHandle.name}". Press Run pipeline to rank.`,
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
  }, [loadPhotos, platformReport]);

  const handleRunPipeline = useCallback(async () => {
    if (activeGamePhotos.length === 0) return;
    abortRef.current?.abort();
    const abortController = new AbortController();
    const pauseCtrl = createPauseController();
    abortRef.current = abortController;
    pauseRef.current = pauseCtrl;

    const recent: PhotoRecord[] = [];
    let lastRecentUpdate = 0;
    let lastProgressUpdate = 0;
    let lastPhase: PipelineProgress["phase"] | null = null;
    let editSource: PhotoRecord[] | null = null;
    let editsById = new Map<string, PhotoRecord>();
    setRecentPhotos([]);

    try {
      const ranked = await runLayeredPipeline({
        sessionId,
        sourceName: sourceName ?? "Hockey Game",
        photos: activeGamePhotos,
        assetMap,
        roster,
        pipelineConfig,
        scoringWeights: weights,
        portfolioConfig,
        signal: abortController.signal,
        pauseController: pauseCtrl.controller,
        onProgress: (nextProgress, pps) => {
          const { phase } = nextProgress;
          const now = performance.now();
          // Several updates per second would only slow down the page.
          const isSamePhase = phase === lastPhase;
          if (isSamePhase && now - lastProgressUpdate < PROGRESS_INTERVAL_MS) return;
          lastPhase = phase;
          lastProgressUpdate = now;
          setProgress(nextProgress);
          if (phase !== "paused") setActivePhase(phase);
          if (pps !== undefined) setPhotosPerSecond(pps);
          else if (!isSamePhase) setPhotosPerSecond(undefined);
          const stage = timedStageOf(phase);
          if (stage && pps !== undefined) setStageSpeeds((prev) => ({ ...prev, [stage]: pps }));
        },
        onRankedSnapshot: (snapshot) => {
          const updatedMap = new Map(snapshot.photos.map((p) => [p.id, p]));
          updatePhotos(
            allPhotosRef.current.map((photo) => {
              const updated = updatedMap.get(photo.id);
              return updated ? { ...updated, ...operatorFields(photo) } : photo;
            }),
          );
        },
        onPhotoProcessed: (photo) => {
          recent.unshift({ ...photo });
          recent.length = Math.min(recent.length, RECENT_PHOTO_COUNT);
          const now = performance.now();
          if (now - lastRecentUpdate < RECENT_PHOTO_INTERVAL_MS) return;
          lastRecentUpdate = now;
          const seen = new Set<string>();
          setRecentPhotos(recent.filter((p) => !seen.has(p.id) && seen.add(p.id)));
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
      setPoliteAnnouncement(
        `Ranking complete. Selected ${ranked.selectedPhotos.length} of ${ranked.photos.length} photos.`,
      );
    } catch (err) {
      if (err instanceof DOMException && err.name === "AbortError") {
        setProgress((prev) => ({
          ...prev,
          phase: "idle",
          message: "Pipeline cancelled. Partial progress is saved.",
        }));
        setPoliteAnnouncement("Pipeline cancelled.");
        return;
      }
      const detail = err instanceof Error ? err.message : String(err);
      setProgress((prev) => ({
        ...prev,
        phase: "error",
        message: "Pipeline stopped with an error",
        errorDetail: detail,
      }));
      setAssertiveAnnouncement(`Pipeline error: ${detail}`);
    }
  }, [
    activeGamePhotos,
    assetMap,
    pipelineConfig,
    portfolioConfig,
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

  const handleResume = useCallback(() => {
    pauseRef.current?.resume();
    setPoliteAnnouncement("Resumed pipeline.");
  }, []);

  const handleCancel = useCallback(() => {
    abortRef.current?.abort();
  }, []);

  const handleWeightsChange = useCallback((next: ScoringWeights) => {
    setWeights(next);
    void saveUserSettings({ scoringWeights: next }).catch(() => {});
  }, []);

  const handlePortfolioChange = useCallback((next: PortfolioConfig) => {
    setPortfolioConfig(next);
    void saveUserSettings({ portfolioConfig: next }).catch(() => {});
  }, []);

  const handleResetControls = useCallback(() => {
    setWeights(DEFAULT_SCORING_WEIGHTS);
    setPortfolioConfig(DEFAULT_PORTFOLIO_CONFIG);
    void saveUserSettings({
      scoringWeights: DEFAULT_SCORING_WEIGHTS,
      portfolioConfig: DEFAULT_PORTFOLIO_CONFIG,
    }).catch(() => {});
    setPoliteAnnouncement("Scoring weights and player quotas reset to defaults.");
  }, []);

  const handleSaveRoster = useCallback(
    (nextRoster: RosterPlayer[]) => {
      const nextEdits = withRosterEdit(rosterEdits, team, nextRoster);
      setRosterEdits(nextEdits);
      setRosterModalOpen(false);
      void saveUserSettings({ rosterEdits: nextEdits }).catch(() => {});
      setPoliteAnnouncement(`Saved the ${team.label} roster with ${nextRoster.length} players.`);
    },
    [rosterEdits, team],
  );

  const handleSelectTeam = useCallback(
    (teamId: string) => {
      const next = TEAM_ROSTERS.find((t) => t.id === teamId);
      if (!next) return;
      const nextConfig = { ...pipelineConfig, targetTeamName: next.teamName };
      setPipelineConfig(nextConfig);
      // The player filter names a player of the previous team.
      setGalleryView((prev) => ({ ...prev, player: DEFAULT_GALLERY_VIEW.player }));
      void saveUserSettings({ pipelineConfig: nextConfig }).catch(() => {});
      setPoliteAnnouncement(
        `Switched to ${next.label}, ${playersForTeam(next, rosterEdits).length} players.`,
      );
    },
    [pipelineConfig, rosterEdits],
  );

  const applyHistoryStep = useCallback(
    (step: OperatorHistoryStep) => {
      updateHistory(step.history);
      const photos = applyEdits(allPhotosRef.current, step.edits, (photo) =>
        resolvePhotoPlayers(
          photo.layer3?.detectedPlayers ?? [],
          roster,
          pipelineConfig.targetTeamName,
          photo.manualJerseyNumber,
          photo.manualPlayerName,
        ),
      );
      updatePhotos(photos);
      const changedIds = new Set(step.edits.map((e) => e.photoId));
      void savePhotosBatch(photos.filter((p) => changedIds.has(p.id))).catch(() => {
        setAssertiveAnnouncement("Could not save the last decision in this browser.");
      });
    },
    [pipelineConfig.targetTeamName, roster, updateHistory, updatePhotos],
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
      applyHistoryStep(step);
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

  const handleOpenExport = useCallback(() => {
    setExportSummary(null);
    setExportError(null);
    setExportModalOpen(true);
  }, []);

  const handleLoadImage = useCallback(
    (photo: PhotoRecord, kind: "thumbnail" | "preview") =>
      resolvePhotoDisplayBlob(photo, kind, assetMap, memoryBlobsRef.current),
    [assetMap],
  );

  const handleExport = useCallback(
    async (options: ExportOptions) => {
      if (!platformReport?.allRequiredPassed || !window.showDirectoryPicker) {
        setExportError(
          "Writing photos needs the File System Access API in Google Chrome or Microsoft Edge.",
        );
        return;
      }

      setExportOptions(options);
      void saveUserSettings({ exportOptions: options }).catch(() => {});
      setExportError(null);
      setExportSummary(null);

      try {
        let targetDirHandle: FileSystemDirectoryHandle;
        if (
          options.writeMode === "in_place_subfolder" ||
          options.writeMode === "in_place_rename"
        ) {
          const candidateInPlaceHandle =
            sourceDirHandle ??
            (await loadDirectoryHandle("source_dir").catch(() => null));
          let grantedInPlace: FileSystemDirectoryHandle | null = null;
          if (candidateInPlaceHandle) {
            try {
              const existingPerm =
                await candidateInPlaceHandle.queryPermission?.({
                  mode: "readwrite",
                });
              if (existingPerm === "granted") {
                grantedInPlace = candidateInPlaceHandle;
              } else if (candidateInPlaceHandle.requestPermission) {
                const requestedPerm =
                  await candidateInPlaceHandle.requestPermission({
                    mode: "readwrite",
                  });
                if (requestedPerm === "granted") {
                  grantedInPlace = candidateInPlaceHandle;
                }
              }
            } catch {
              grantedInPlace = null;
            }
          }
          targetDirHandle =
            grantedInPlace ??
            (await window.showDirectoryPicker({
              id: "hockey-pic-inplace",
              mode: "readwrite",
            }));
        } else {
          targetDirHandle = await window.showDirectoryPicker({
            id: "hockey-pic-export",
            mode: "readwrite",
          });
        }
        await saveDirectoryHandle("export_dir", targetDirHandle).catch(() => {});

        setExportProgress({
          completed: 0,
          total:
            options.exportScope === "selected_only"
              ? rankedOutput.selectedPhotos.length
              : rankedOutput.photos.length,
        });

        const summary = await getSharedComputeWorkerClient().exportFinder({
          targetDirHandle,
          sourceDirHandle,
          photos: rankedOutput.photos,
          assets: Array.from(assetMap.values()),
          options,
          onProgress: (completed, total, currentFile) => {
            setExportProgress({ completed, total, currentFile });
          },
        });

        setExportProgress(null);
        setExportSummary(summary);
        setPoliteAnnouncement(
          `Wrote ${summary.exportedPhotos} Finder-ranked photos to ${summary.destinationName}.`,
        );
      } catch (err) {
        setExportProgress(null);
        if (err instanceof DOMException && err.name === "AbortError") {
          return;
        }
        const message = err instanceof Error ? err.message : String(err);
        setExportError(message);
        setAssertiveAnnouncement(`Export failed: ${message}`);
      }
    },
    [assetMap, platformReport, rankedOutput, sourceDirHandle],
  );

  const handlePlayerFilterChange = useCallback((playerFilter: PlayerFilter) => {
    setGalleryView((prev) => ({ ...prev, player: playerFilter }));
  }, []);

  const handleOpenOneDriveUpload = useCallback(() => {
    setOneDriveError(null);
    setOneDriveErrorCode(null);
    setOneDriveSummary(null);
    setOneDriveModalOpen(true);
  }, []);

  const handleCancelOneDriveUpload = useCallback(() => {
    oneDriveAbortRef.current?.abort();
  }, []);

  const handleOneDriveUpload = useCallback(
    async (options: OneDriveUploadOptions) => {
      setOneDriveError(null);
      setOneDriveErrorCode(null);
      setOneDriveSummary(null);
      const controller = new AbortController();
      oneDriveAbortRef.current = controller;

      setOneDriveProgress({
        phase: "authenticating",
        completed: 0,
        total:
          options.exportScope === "selected_only"
            ? rankedOutput.selectedPhotos.length
            : rankedOutput.photos.length,
        currentFile: "Connecting to OneDrive…",
      });

      try {
        const summary = await uploadPhotosToOneDrive({
          photos: rankedOutput.photos,
          assetMap,
          sourceDirHandle,
          getFallbackPreviewBlob: async (photoId) => {
            const photo = rankedOutput.photos.find((p) => p.id === photoId);
            if (!photo) {
              return null;
            }
            return resolvePhotoDisplayBlob(
              photo,
              "preview",
              assetMap,
              memoryBlobsRef.current,
            );
          },
          options,
          signal: controller.signal,
          onProgress: (prog) => setOneDriveProgress(prog),
        });
        setOneDriveProgress(null);
        setOneDriveSummary(summary);
        setPoliteAnnouncement(
          `Uploaded ${summary.uploadedPhotos} photos to OneDrive folder ${summary.folderName}.`,
        );
      } catch (err) {
        setOneDriveProgress(null);
        if (err instanceof OneDriveUploadError) {
          if (err.code === "aborted") {
            setPoliteAnnouncement("OneDrive upload cancelled.");
            return;
          }
          setOneDriveError(err.message);
          setOneDriveErrorCode(err.code);
          setAssertiveAnnouncement(`OneDrive upload failed: ${err.message}`);
          return;
        }
        const message = err instanceof Error ? err.message : String(err);
        setOneDriveError(message);
        setAssertiveAnnouncement(`OneDrive upload failed: ${message}`);
      } finally {
        if (oneDriveAbortRef.current === controller) {
          oneDriveAbortRef.current = null;
        }
      }
    },
    [assetMap, rankedOutput, sourceDirHandle],
  );

  const canWriteFilesystem = Boolean(
    platformReport?.allRequiredPassed && platformReport?.canReadWriteFilesystem,
  );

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

  return (
    <div className="studio">
      <PipelineHeader
        platformReport={platformReport}
        isCheckingPlatform={isCheckingPlatform}
        phase={progress.phase}
        sourceName={sourceName}
        photoCount={rankedOutput.photos.length}
        selectedCount={rankedOutput.selectedPhotos.length}
        teams={TEAM_ROSTERS}
        selectedTeamId={team.id}
        onSelectTeam={handleSelectTeam}
        rosterCount={roster.length}
        detectedGames={headerDetectedGames}
        selectedGameId={selectedGameId}
        onSelectGame={setSelectedGameId}
        onOpenFolder={() => {
          void handleOpenFolder();
        }}
        onRun={() => {
          void handleRunPipeline();
        }}
        onPause={handlePause}
        onResume={handleResume}
        onCancel={handleCancel}
        onOpenRoster={() => setRosterModalOpen(true)}
        onOpenExport={handleOpenExport}
        onOpenOneDriveUpload={handleOpenOneDriveUpload}
        onOpenDiagnostics={() => setDiagnosticsOpen(true)}
      />

      <FunnelTelemetry
        progress={progress}
        targetCount={portfolioConfig.targetCount}
        photosPerSecond={photosPerSecond}
        forecast={forecast}
        photos={rankedOutput.photos}
        recentPhotos={recentPhotos}
        loadImage={handleLoadImage}
        onShowDropped={(step) => {
          setGalleryView({ ...DEFAULT_GALLERY_VIEW, filter: `dropped:${step}` });
          document.getElementById("photo-gallery-main")?.focus();
        }}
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
          onWeightsChange={handleWeightsChange}
          onPortfolioChange={handlePortfolioChange}
          onReset={handleResetControls}
        />

        <PhotoGrid
          photos={rankedOutput.photos}
          view={galleryView}
          onViewChange={setGalleryView}
          targetCount={portfolioConfig.targetCount}
          loadImage={handleLoadImage}
          onOpenPhoto={(photoId, orderedIds) =>
            setLoupeState({ photoId, orderedIds })
          }
          onEdit={handleEdit}
          history={historyControls}
          reveal={reveal}
          hasRanking={rankedOutput.photos.some((photo) => photo.layer1)}
        />
      </div>

      {loupeState ? (
        <LoupeModal
          photos={loupePhotos}
          allPhotos={rankedOutput.photos}
          photoId={loupeState.photoId}
          revealCount={reveal?.count}
          roster={roster}
          coverage={rankedOutput.rosterCoverage}
          history={historyControls}
          loadImage={handleLoadImage}
          onNavigate={(nextId) =>
            setLoupeState((prev) => (prev ? { ...prev, photoId: nextId } : null))
          }
          onReview={(orderedIds) => setLoupeState({ photoId: orderedIds[0]!, orderedIds })}
          onOpenExport={() => {
            setLoupeState(null);
            handleOpenExport();
          }}
          onClose={() => {
            revealPhoto(loupeState.photoId);
            setLoupeState(null);
          }}
          onEdit={handleEdit}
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

      {exportModalOpen ? (
        <ExportModal
          selectedCount={rankedOutput.selectedPhotos.length}
          rankedCount={
            rankedOutput.photos.filter(
              (p) => p.stageStatus !== "rejected_blur",
            ).length
          }
          samplePhoto={rankedOutput.selectedPhotos[0] ?? rankedOutput.photos[0] ?? null}
          buildFileName={buildFinderPreviewName}
          initialOptions={exportOptions}
          canWriteFilesystem={canWriteFilesystem}
          progress={exportProgress}
          summary={exportSummary}
          error={exportError}
          onExport={(opts) => {
            void handleExport(opts);
          }}
          onClose={() => setExportModalOpen(false)}
        />
      ) : null}

      {oneDriveModalOpen ? (
        <OneDriveUploadModal
          selectedCount={rankedOutput.selectedPhotos.length}
          rankedCount={
            rankedOutput.photos.filter(
              (p) => p.stageStatus !== "rejected_blur",
            ).length
          }
          defaultFolderHint={
            detectedGames.find((g) => g.id === selectedGameId)?.label ??
            sourceName
          }
          progress={oneDriveProgress}
          summary={oneDriveSummary}
          error={oneDriveError}
          errorCode={oneDriveErrorCode}
          onUpload={(opts) => {
            void handleOneDriveUpload(opts);
          }}
          onCancelUpload={handleCancelOneDriveUpload}
          onClose={() => setOneDriveModalOpen(false)}
        />
      ) : null}

      {platformReport ? (
        <PlatformGateModal
          report={platformReport}
          isChecking={isCheckingPlatform}
          onRecheck={recheck}
          diagnosticsOpen={diagnosticsOpen}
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
