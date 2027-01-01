import { useEffect, useRef, useState } from "react";
import { orderCapturePhotos, resolveCaptureTime } from "../lib/captureTime";
import { ComputeWorkerClient } from "../lib/computeWorkerClient";
import { comparePhotoPaths, scanDirectoryHandle } from "../lib/sdScanner";
import { loadDirectoryHandle, loadUserSettings, type UserSettingsRecord } from "../lib/storage";
import { findTeamRoster, playersForTeam } from "../lib/teamRosters";
import { runDoctorChecks, type DoctorCheck } from "../pipeline/doctorChecks";
import {
  buildDiscoveryResult,
  createInitialProgress,
  createPauseController,
  runLayeredPipeline,
} from "../pipeline/pipelineController";
import type { DiscoveredAsset, PhotoRecord, PipelineProgress, RankedGameOutput, RosterPlayer } from "../types";
import { ActionButton } from "./ActionButton";
import { PlatformChecklist } from "./PlatformGateModal";
import { usePlatformGate, type PlatformGateState } from "./usePlatformGate";
import "./doctor.css";

const MAX_PHOTOS = 24;
const MAX_MODEL_CANDIDATES = 4;
const PHASES = [
  ["capture", "Capture"],
  ["pose", "Pose & Eyes"],
  ["sharp", "Player Sharp"],
  ["distinct", "Distinct / bursts"],
  ["action", "Action (SigLIP)"],
  ["panoramic_verify", "Panoramic verification"],
  ["jersey_ocr", "Jersey OCR (Florence-2)"],
  ["jersey_finalists", "Finalist jerseys (Qwen3-VL)"],
  ["jersey_recovery", "Roster recovery"],
  ["ranking", "Portfolio ranking"],
] as const;
type PhaseCounts = Partial<Record<(typeof PHASES)[number][0], number>>;
type StudioSource = { handle: FileSystemDirectoryHandle | null; error?: string };
type DoctorSettings = Pick<UserSettingsRecord, "pipelineConfig" | "scoringWeights" | "portfolioConfig" | "enhanceCropMode" | "cropAggressiveness"> & { roster: RosterPlayer[] };
interface DoctorStudio {
  handle: FileSystemDirectoryHandle | null;
  assets: ReadonlyMap<string, DiscoveredAsset>;
  settings: DoctorSettings;
  platform: PlatformGateState;
}

async function loadDoctorSettings(): Promise<DoctorSettings> {
  const stored = await loadUserSettings();
  const team = findTeamRoster(stored.pipelineConfig.targetTeamName);
  return {
    ...stored,
    pipelineConfig: { ...stored.pipelineConfig, targetTeamName: team.teamName },
    roster: playersForTeam(team, stored.rosterEdits),
  };
}

function phaseCounts(previous: PhaseCounts, progress: PipelineProgress): PhaseCounts {
  const next = {
    ...previous,
    capture: progress.layer1Completed,
    pose: progress.layer2Completed,
    sharp: progress.playerSharpCompleted,
    distinct: progress.distinctCompleted,
  };
  switch (progress.phase) {
    case "layer3_siglip":
    case "layer3_jersey_ocr":
    case "layer3_vlm":
    case "roster_recovery":
      if (progress.semanticPass) {
        next[progress.semanticPass] = progress.semanticPass === "jersey_ocr"
          ? progress.jerseyOcrCompleted
          : progress.layer3Completed;
      }
      break;
    case "complete":
      next.ranking = progress.totalDiscovered;
  }
  return next;
}

function BurstResults({ result }: { result: RankedGameOutput }) {
  const groups = new Map<string, PhotoRecord[]>();
  for (const photo of orderCapturePhotos(result.photos)) {
    const frames = groups.get(photo.burstId) ?? [];
    frames.push(photo);
    groups.set(photo.burstId, frames);
  }
  const multiFrameCount = [...groups.values()].filter(frames => frames.length > 1).length;
  return (
    <section className="doctor__panel" aria-labelledby="doctor-bursts">
      <h2 id="doctor-bursts">Burst results</h2>
      <p>{multiFrameCount} multi-frame {multiFrameCount === 1 ? "burst" : "bursts"} · {groups.size} groups · {result.selectedPhotos.length} portfolio picks</p>
      {multiFrameCount === 0 && <p className="muted">Try consecutive originals from the same burst. Copies with identical file dates and no camera timestamps may be split into separate groups.</p>}
      <div className="doctor__table">
        <table>
          <thead><tr><th scope="col">Group</th><th scope="col">Photo</th><th scope="col">Timing</th><th scope="col">Outcome</th></tr></thead>
          <tbody>
            {[...groups.values()].flatMap((frames, index) => {
              const start = resolveCaptureTime(frames[0]!).timestampMs;
              return frames.map((photo, frame) => {
                const { timestampMs, source } = resolveCaptureTime(photo);
                return (
                  <tr key={photo.id}>
                    <td>{index + 1} · {frame + 1}/{frames.length}</td>
                    <th scope="row">{photo.fileName}</th>
                    <td>{start !== null && timestampMs !== null ? `+${timestampMs - start} ms` : "Unknown"} ({source.replaceAll("_", " ")})</td>
                    <td>{photo.stageStatus.replaceAll("_", " ")}{photo.selectedForGame ? " · portfolio pick" : ""}</td>
                  </tr>
                );
              });
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}

function StandaloneDoctor() {
  const platform = usePlatformGate();
  return <DoctorContent platform={platform} />;
}

export default function DoctorPage({ studio }: { studio?: DoctorStudio }) {
  if (!studio) return <StandaloneDoctor />;
  return <DoctorContent studio={studio} platform={studio.platform} />;
}

function DoctorContent({ studio, platform: { report, isChecking, recheck } }: { studio?: DoctorStudio; platform: PlatformGateState }) {
  const checks = report?.checks.map(check => check.id === "filesystem" ? {
    ...check,
    required: false,
    status: check.status === "fail" ? "warn" as const : check.status,
    detail: `${check.detail} Doctor only uses read access to Studio's existing folder.`,
  } : check);
  const preflightBlocked = checks?.some(check => check.required && check.status === "fail");
  const preflightStatus = isChecking || !checks ? "Checking…"
    : preflightBlocked ? "Required checks failed"
    : checks.some(check => check.status === "warn") ? "Passed with warnings"
    : "All required checks passed";
  const noFolderReason = !report?.canReadWriteFilesystem
    ? "No Studio folder is available here. Open Studio in Chrome or Edge and choose your folder there."
    : studio ? "Close Doctor and open a photo folder in Studio." : "Open a photo folder in Studio on this site, then return here.";
  const [source, setSource] = useState<StudioSource | null>(null);
  const [sourceRevision, setSourceRevision] = useState(0);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [cancelled, setCancelled] = useState(false);
  const [progress, setProgress] = useState<PipelineProgress | null>(null);
  const [counts, setCounts] = useState<PhaseCounts>({});
  const [result, setResult] = useState<RankedGameOutput | null>(null);
  const [workerChecks, setWorkerChecks] = useState<Record<string, DoctorCheck>>({});
  const [workerMessage, setWorkerMessage] = useState("");
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);
  const connectedFolder = studio?.handle;
  useEffect(() => {
    if (connectedFolder) return;
    let latest = 0;
    const refresh = async () => {
      const request = ++latest;
      try {
        const handle = await loadDirectoryHandle("source_dir");
        if (latest === request) setSource({ handle });
      } catch {
        if (latest === request) {
          setSource({ handle: null, error: "Could not read Studio's saved folder. Reopen it in Studio and try again." });
        }
      }
    };
    const onFocus = () => { void refresh(); };
    onFocus();
    window.addEventListener("focus", onFocus);
    return () => {
      latest += 1;
      window.removeEventListener("focus", onFocus);
    };
  }, [connectedFolder, sourceRevision]);

  const folder = connectedFolder ?? source?.handle;
  const runBlocked = running ? "A pipeline run is in progress."
    : isChecking || !report ? "Checking browser prerequisites."
    : preflightBlocked ? "A required browser check failed. See Prerequisite checks below."
    : folder ? null
    : !source ? "Looking up Studio's photo folder."
    : source.error ?? noFolderReason;

  const resetResults = () => {
    setError("");
    setCancelled(false);
    setProgress(null);
    setCounts({});
    setResult(null);
    setWorkerChecks({});
    setWorkerMessage("");
  };

  const run = async () => {
    if (active.current || runBlocked || !folder) return;
    const controller = new AbortController();
    active.current = controller;
    const computeClient = new ComputeWorkerClient();
    controller.signal.addEventListener("abort", () => computeClient.terminate(), { once: true });
    resetResults();
    setRunning(true);
    try {
      const connectedAssets = studio?.handle === folder && studio.assets.size
        ? [...studio.assets.values()].sort((a, b) => comparePhotoPaths(a.relativePath, b.relativePath)).slice(0, MAX_PHOTOS)
        : null;
      if (!connectedAssets && folder.requestPermission && await folder.requestPermission({ mode: "read" }) !== "granted") {
        throw new Error("Folder read access was not granted. Reopen the folder in Studio and try again.");
      }
      controller.signal.throwIfAborted();
      const assets = connectedAssets ?? await scanDirectoryHandle(folder, undefined, { maxPhotos: MAX_PHOTOS, signal: controller.signal });
      controller.signal.throwIfAborted();
      if (!assets.some(asset => asset.primaryFile || asset.rawFile)) {
        throw new Error("No readable photos were found in the Studio folder. Check that the folder is still connected and contains supported photos.");
      }
      const settings = studio ? studio.settings : await loadDoctorSettings();
      controller.signal.throwIfAborted();
      const sessionId = `doctor-${crypto.randomUUID()}`;
      const { initialPhotos, assetMap } = buildDiscoveryResult(assets, sessionId);
      const memoryBlobs = { thumbnails: new Map<string, Blob>(), previews: new Map<string, Blob>() };
      const roster = settings.roster;
      const config = {
        ...settings.pipelineConfig,
        maxVlmCandidates: Math.min(settings.pipelineConfig.maxVlmCandidates, MAX_MODEL_CANDIDATES),
      };
      let runCounts: PhaseCounts = {};
      setProgress({ ...createInitialProgress(initialPhotos.length), message: `Starting analysis of ${initialPhotos.length} photos…` });
      const ranked = await runLayeredPipeline({
        sessionId,
        sourceName: folder.name,
        photos: initialPhotos,
        assetMap,
        roster,
        pipelineConfig: config,
        scoringWeights: settings.scoringWeights,
        portfolioConfig: settings.portfolioConfig,
        enhanceCropMode: settings.enhanceCropMode,
        cropAggressiveness: settings.cropAggressiveness,
        signal: controller.signal,
        pauseController: createPauseController().controller,
        onProgress: (next) => {
          setProgress(next);
          runCounts = phaseCounts(runCounts, next);
          setCounts(runCounts);
        },
        onRankedSnapshot: () => {},
        onCancelPhotos: () => {},
        hooks: { computeClient, memoryBlobs, persistToIndexedDb: false },
      });
      setResult(ranked);
      setWorkerMessage("Checking remaining phases on one preview…");
      await runDoctorChecks({
        result: ranked, previews: memoryBlobs.previews, config, portfolio: settings.portfolioConfig, roster, phases: runCounts, signal: controller.signal,
        onCheck: check => setWorkerChecks(current => ({ ...current, [check.id]: check })),
        onProgress: (model, percent, message, load) => {
          setWorkerMessage(`${model} (${message}) · ${Math.round(percent)}%`);
          if (load) setProgress(current => current && { ...current, modelLoads: { ...current.modelLoads, [load.stage]: load } });
        },
      });
      setWorkerMessage("Diagnostics finished. See the result under each phase.");
    } catch (cause) {
      if (controller.signal.aborted) setCancelled(true);
      else setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      computeClient.terminate();
      active.current = null;
      setRunning(false);
    }
  };

  return (
    <div className={studio ? "doctor doctor--embedded" : "doctor"}>
      {!studio && <header>
        <a href="./">Hockey Pic Studio</a>
        <h1>Pipeline Doctor</h1>
      </header>}
      <p>Run the studio pipeline on a small batch without saving a game or modifying your photos. The first run may need to download models.</p>
      <section className="doctor__panel" aria-labelledby="doctor-inputs">
        <h2 id="doctor-inputs">Test batch</h2>
        <p>Studio folder: {folder?.name || (folder ? "Connected folder" : "None")}</p>
        <p className="muted">Doctor uses up to {MAX_PHOTOS} photos in filename order and limits model-heavy phases to {MAX_MODEL_CANDIDATES} candidates. RAW + JPEG pairs count as one photo.</p>
        <div className="button-row doctor__actions">
          <ActionButton variant="primary" disabledReason={runBlocked} onClick={() => void run()}>Run pipeline</ActionButton>
          {running && <ActionButton onClick={() => active.current?.abort()}>Cancel run</ActionButton>}
        </div>
        {runBlocked && <p className="muted" role="status">{runBlocked}</p>}
        {error && <p role="alert">{error}</p>}
      </section>
      <section className="doctor__panel" aria-labelledby="doctor-preflight">
        <details>
          <summary className="doctor__disclosure">
            <span id="doctor-preflight">Prerequisite checks</span>
            <span className="doctor__check-status" role="status">{preflightStatus}</span>
          </summary>
          <div className="doctor__prerequisites">
            {!isChecking && checks && <PlatformChecklist checks={checks} />}
            <ActionButton className="button--small"
              disabledReason={isChecking ? "The checks are running." : running ? "Wait for the pipeline run to finish." : null}
              onClick={() => { recheck(); setSourceRevision(revision => revision + 1); }}>
              Recheck prerequisites
            </ActionButton>
          </div>
        </details>
      </section>
      <section className="doctor__panel" aria-labelledby="doctor-phases">
        <h2 id="doctor-phases">Pipeline phases</h2>
        <p role="status">{cancelled ? "Run cancelled."
          : running ? workerMessage || progress?.message || "Reading the Studio folder…"
          : workerMessage || progress?.message || "No run yet."}</p>
        {running && progress?.activeModelLabel && <p>{progress.activeModelLabel} · {progress.modelDownloadPercent}%</p>}
        <ol className="doctor__phases">
          {PHASES.map(([id, label]) => (
            <li key={id}>
              <span>{label}</span>
              <span>{counts[id] ? `${counts[id]} processed` : result ? "No photos processed" : "—"}</span>
              {workerChecks[id] && (
                <p><strong className={`status-text--${workerChecks[id].state === "passed" ? "pass" : workerChecks[id].state === "failed" ? "fail" : "warn"}`}>{workerChecks[id].state}</strong>{workerChecks[id].detail ? ` · ${workerChecks[id].detail}` : ""}</p>
              )}
            </li>
          ))}
        </ol>
        <p className="muted">Counts show the normal pipeline, including attempts. Checks below each count say whether the pipeline or a separate worker probe exercised that phase.</p>
        {Object.values(progress?.modelLoads ?? {}).map(load => (
          <p key={load.stage}>{load.stage === "jersey_ocr" ? "Florence-2" : "SigLIP"}: {load.state} · {load.precision} · {load.filesLoaded}/{load.filesStarted} files · {(load.elapsedMs / 1000).toFixed(1)} s</p>
        ))}
      </section>
      {result && <BurstResults result={result} />}
    </div>
  );
}
