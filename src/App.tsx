import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import "./styles/studio.css";
import {
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type DiscoveredAsset,
  type ExportOptions,
  type ExportSummary,
  type OperatorDecision,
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
  PhotoGrid,
  PipelineHeader,
  PlatformGateModal,
  RosterCoverageBar,
  RosterEditorModal,
  usePlatformGate,
  WeightControls,
  type DetectedGame,
  type ExportProgress,
  type GalleryView,
  type PlayerFilter,
} from "./components";
import { exportPhotosToFinder, formatFinderFileName } from "./lib/exporter";
import { scoreAndRankAllPhotos } from "./lib/portfolioRanker";
import {
  DEFAULT_14UAA_ROSTER_CSV,
  parseRosterCsv,
  resolvePhotoPlayers,
  serializeRosterCsv,
} from "./lib/roster";
import {
  loadLatestSessionMeta,
  loadSessionPhotos,
  loadUserSettings,
  saveDirectoryHandle,
  savePhotosBatch,
  saveUserSettings,
} from "./lib/storage";
import { generateSyntheticHockeyGame } from "./lib/syntheticDemo";
import type { DetectedGameSession } from "./pipeline/gameSessions";
import {
  createInitialProgress,
  createPauseController,
  discoverAssetsFromDirectory,
  discoverAssetsFromFiles,
  resolvePhotoDisplayBlob,
  runLayeredPipeline,
} from "./pipeline/pipelineController";

const ALL_GAMES_ID = "__all_games__";

function buildFinderPreviewName(
  photo: PhotoRecord,
  options: ExportOptions,
): string {
  const extMatch = photo.fileName.match(/\.[^.]+$/);
  const ext = extMatch ? extMatch[0].toLowerCase() : ".jpg";
  if (!options.renameWithRankAndPlayer && options.writeMode !== "in_place_rename") {
    return photo.fileName;
  }
  const namingMode =
    options.writeMode === "in_place_rename" ? "bracket_prefix" : "rank_first";
  return formatFinderFileName(photo, ext, namingMode);
}

export function App() {
  const { report: platformReport, isChecking: isCheckingPlatform, recheck } =
    usePlatformGate();
  const [gateBypassedForDemo, setGateBypassedForDemo] = useState(false);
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

  const [allPhotos, setAllPhotos] = useState<PhotoRecord[]>([]);
  const [roster, setRoster] = useState<RosterPlayer[]>(() =>
    parseRosterCsv(DEFAULT_14UAA_ROSTER_CSV),
  );
  const [pipelineConfig, setPipelineConfig] = useState<PipelineConfig>(
    DEFAULT_PIPELINE_CONFIG,
  );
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

  const [galleryView, setGalleryView] = useState<GalleryView>(DEFAULT_GALLERY_VIEW);
  const [loupeState, setLoupeState] = useState<{
    photoId: string;
    orderedIds: string[];
  } | null>(null);
  const [rosterModalOpen, setRosterModalOpen] = useState(false);
  const [exportModalOpen, setExportModalOpen] = useState(false);
  const [exportProgress, setExportProgress] = useState<ExportProgress | null>(null);
  const [exportSummary, setExportSummary] = useState<ExportSummary | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [politeAnnouncement, setPoliteAnnouncement] = useState("");
  const [assertiveAnnouncement, setAssertiveAnnouncement] = useState("");

  const abortRef = useRef<AbortController | null>(null);
  const pauseRef = useRef<ReturnType<typeof createPauseController> | null>(null);
  const memoryBlobsRef = useRef({
    thumbnails: new Map<string, Blob>(),
    previews: new Map<string, Blob>(),
  });

  // Load persisted repo-scoped settings & last session metadata on mount
  useEffect(() => {
    let active = true;
    void (async () => {
      try {
        const settings = await loadUserSettings();
        if (!active) return;
        setWeights(settings.scoringWeights);
        setPortfolioConfig(settings.portfolioConfig);
        setPipelineConfig(settings.pipelineConfig);
        setExportOptions(settings.exportOptions);
        const parsedRoster = parseRosterCsv(settings.rosterCsv);
        if (parsedRoster.length > 0) {
          setRoster(parsedRoster);
        }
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
        setAllPhotos(cachedPhotos);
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
  }, []);

  // Filter photos to the selected Canon game session when an SD card spans multiple games
  const activeGamePhotos = useMemo(() => {
    if (selectedGameId === ALL_GAMES_ID || detectedGames.length <= 1) {
      return allPhotos;
    }
    const game = detectedGames.find((g) => g.id === selectedGameId);
    if (!game) return allPhotos;
    return allPhotos.filter((p) => game.photoIds.has(p.id));
  }, [allPhotos, detectedGames, selectedGameId]);

  // Instant Layer 4 re-ranking whenever sliders, roster, game filter, or operator picks change
  const rankedOutput: RankedGameOutput = useMemo(
    () =>
      scoreAndRankAllPhotos(
        activeGamePhotos,
        weights,
        roster,
        portfolioConfig,
        pipelineConfig.targetTeamName,
      ),
    [
      activeGamePhotos,
      weights,
      roster,
      portfolioConfig,
      pipelineConfig.targetTeamName,
    ],
  );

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
    return loupeState.orderedIds
      .map((id) => photoByIdMap.get(id))
      .filter((p): p is PhotoRecord => p != null);
  }, [loupeState, photoByIdMap]);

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
      setAllPhotos(discovered.initialPhotos);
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
  }, [platformReport]);

  const handleLoadDemo = useCallback(async () => {
    try {
      setProgress({
        ...createInitialProgress(0),
        phase: "scanning",
        message: "Generating synthetic 14UAA hockey game demo...",
        startedAtMs: Date.now(),
      });
      const files = await generateSyntheticHockeyGame({
        photoCount: 48,
        rosterCsv: serializeRosterCsv(roster),
      });
      const demoSessionId = `demo_${Date.now()}`;
      const discovered = await discoverAssetsFromFiles(files, demoSessionId);

      setSourceDirHandle(null);
      setSourceName("14UAA Demo Game");
      setSessionId(demoSessionId);
      setAssetMap(discovered.assetMap);
      setDetectedGames(discovered.games);
      setSelectedGameId(ALL_GAMES_ID);
      setAllPhotos(discovered.initialPhotos);
      setGalleryView(DEFAULT_GALLERY_VIEW);
      setProgress({
        ...createInitialProgress(discovered.initialPhotos.length),
        message: `Loaded ${discovered.initialPhotos.length} synthetic 14UAA hockey photos. Press Run pipeline to analyze.`,
      });
      setPoliteAnnouncement(
        `Loaded synthetic demo with ${discovered.initialPhotos.length} hockey photos.`,
      );
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setProgress((prev) => ({
        ...prev,
        phase: "error",
        message: "Could not load demo game",
        errorDetail: message,
      }));
      setAssertiveAnnouncement(`Demo error: ${message}`);
    }
  }, [roster]);

  const handleRunPipeline = useCallback(async () => {
    if (activeGamePhotos.length === 0) return;
    abortRef.current?.abort();
    const abortController = new AbortController();
    const pauseCtrl = createPauseController();
    abortRef.current = abortController;
    pauseRef.current = pauseCtrl;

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
          setProgress(nextProgress);
          if (pps !== undefined) setPhotosPerSecond(pps);
        },
        onRankedSnapshot: (snapshot) => {
          const updatedMap = new Map(snapshot.photos.map((p) => [p.id, p]));
          setAllPhotos((prev) =>
            prev.map((photo) => updatedMap.get(photo.id) ?? photo),
          );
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

  const handlePipelineConfigChange = useCallback(
    (patch: Partial<PipelineConfig>) => {
      setPipelineConfig((prev) => {
        const next = { ...prev, ...patch };
        void saveUserSettings({ pipelineConfig: next }).catch(() => {});
        return next;
      });
    },
    [],
  );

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

  const handleSaveRoster = useCallback((nextRoster: RosterPlayer[]) => {
    setRoster(nextRoster);
    setRosterModalOpen(false);
    const csv = serializeRosterCsv(nextRoster);
    void saveUserSettings({ rosterCsv: csv }).catch(() => {});
    setPoliteAnnouncement(`Saved roster with ${nextRoster.length} players.`);
  }, []);

  const handleSetDecision = useCallback(
    (photoId: string, decision: OperatorDecision) => {
      setAllPhotos((prev) => {
        const updated = prev.map((photo) => {
          if (photo.id !== photoId) return photo;
          return {
            ...photo,
            operatorDecision: decision,
            starRating:
              decision === "pick"
                ? Math.max(photo.starRating, 4)
                : decision === "reject"
                  ? 0
                  : photo.starRating,
          };
        });
        const changed = updated.find((p) => p.id === photoId);
        if (changed) {
          void savePhotosBatch([changed]).catch(() => {});
        }
        return updated;
      });
    },
    [],
  );

  const handleAssignPlayer = useCallback(
    (photoId: string, player: RosterPlayer | null) => {
      setAllPhotos((prev) => {
        const updated = prev.map((photo) => {
          if (photo.id !== photoId) return photo;
          const manualJerseyNumber = player ? player.jerseyNumber : null;
          const manualPlayerName = player ? player.playerName : null;
          const matchedPlayers = resolvePhotoPlayers(
            photo.layer3?.detectedPlayers ?? [],
            roster,
            pipelineConfig.targetTeamName,
            manualJerseyNumber,
            manualPlayerName,
          );
          return {
            ...photo,
            manualJerseyNumber,
            manualPlayerName,
            matchedPlayers,
          };
        });
        const changed = updated.find((p) => p.id === photoId);
        if (changed) {
          void savePhotosBatch([changed]).catch(() => {});
        }
        return updated;
      });
    },
    [pipelineConfig.targetTeamName, roster],
  );

  const handleSetStarRating = useCallback((photoId: string, rating: number) => {
    setAllPhotos((prev) => {
      const updated = prev.map((photo) =>
        photo.id === photoId ? { ...photo, starRating: rating } : photo,
      );
      const changed = updated.find((p) => p.id === photoId);
      if (changed) {
        void savePhotosBatch([changed]).catch(() => {});
      }
      return updated;
    });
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
          "File System Access API in macOS Google Chrome is required to write photos.",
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
          targetDirHandle = await window.showDirectoryPicker({
            id: "hockey-pic-inplace",
            mode: "readwrite",
          });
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

        const summary = await exportPhotosToFinder({
          targetDirHandle,
          sourceDirHandle,
          photos: rankedOutput.photos,
          assetMap,
          getFallbackPreviewBlob: (photoId) => {
            const photo = photoByIdMap.get(photoId);
            return photo
              ? resolvePhotoDisplayBlob(
                  photo,
                  "preview",
                  assetMap,
                  memoryBlobsRef.current,
                )
              : Promise.resolve(null);
          },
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
    [assetMap, photoByIdMap, platformReport, rankedOutput, sourceDirHandle],
  );

  const handlePlayerFilterChange = useCallback((playerFilter: PlayerFilter) => {
    setGalleryView((prev) => ({ ...prev, player: playerFilter }));
  }, []);

  const canWriteFilesystem = Boolean(
    platformReport?.allRequiredPassed && platformReport?.canReadWriteFilesystem,
  );

  return (
    <div className="studio">
      <a className="skip-link" href="#photo-gallery-main">
        Skip to photo gallery
      </a>

      <PipelineHeader
        platformReport={platformReport}
        isCheckingPlatform={isCheckingPlatform}
        phase={progress.phase}
        sourceName={sourceName}
        photoCount={rankedOutput.photos.length}
        selectedCount={rankedOutput.selectedPhotos.length}
        rosterCount={roster.length}
        pipelineConfig={pipelineConfig}
        detectedGames={headerDetectedGames}
        selectedGameId={selectedGameId}
        onSelectGame={setSelectedGameId}
        onOpenFolder={() => {
          void handleOpenFolder();
        }}
        onLoadDemo={() => {
          void handleLoadDemo();
        }}
        onRun={() => {
          void handleRunPipeline();
        }}
        onPause={handlePause}
        onResume={handleResume}
        onCancel={handleCancel}
        onOpenRoster={() => setRosterModalOpen(true)}
        onOpenExport={() => {
          setExportSummary(null);
          setExportError(null);
          setExportModalOpen(true);
        }}
        onPipelineConfigChange={handlePipelineConfigChange}
        onOpenDiagnostics={() => setDiagnosticsOpen(true)}
      />

      <FunnelTelemetry
        progress={progress}
        targetCount={portfolioConfig.targetCount}
        photosPerSecond={photosPerSecond}
      />

      <RosterCoverageBar
        coverage={rankedOutput.rosterCoverage}
        totalCount={rankedOutput.selectedPhotos.length}
        unassignedCount={unassignedSelectedCount}
        preferredMinPerPlayer={portfolioConfig.preferredMinPerPlayer}
        activeFilter={galleryView.player}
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
          onSetDecision={handleSetDecision}
          emptyMessage="Open your Canon SD card (EOS_DIGITAL) or load the 14UAA demo game to start ranking."
        />
      </div>

      {loupeState ? (
        <LoupeModal
          photos={loupePhotos}
          photoId={loupeState.photoId}
          roster={roster}
          loadImage={handleLoadImage}
          onNavigate={(nextId) =>
            setLoupeState((prev) => (prev ? { ...prev, photoId: nextId } : null))
          }
          onClose={() => setLoupeState(null)}
          onSetDecision={handleSetDecision}
          onAssignPlayer={handleAssignPlayer}
          onSetStarRating={handleSetStarRating}
        />
      ) : null}

      {rosterModalOpen ? (
        <RosterEditorModal
          roster={roster}
          defaultTeam={pipelineConfig.targetTeamName}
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

      {platformReport ? (
        <PlatformGateModal
          report={platformReport}
          isChecking={isCheckingPlatform}
          onRecheck={recheck}
          onBypassForDemo={() => {
            setGateBypassedForDemo(true);
            void handleLoadDemo();
          }}
          bypassed={gateBypassedForDemo}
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
