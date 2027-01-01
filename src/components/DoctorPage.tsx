import { useEffect, useRef, useState } from "react";
import { orderCapturePhotos, resolveCaptureTime } from "../lib/captureTime";
import { ComputeWorkerClient } from "../lib/computeWorkerClient";
import {
  createInitialProgress,
  createPauseController,
  discoverAssetsFromFiles,
  runLayeredPipeline,
} from "../pipeline/pipelineController";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type PhotoRecord,
  type PipelineProgress,
  type RankedGameOutput,
} from "../types";
import { parseRosterCsv } from "./rosterCsv";
import "./doctor.css";

const MAX_FILES = 24;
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

export default function DoctorPage() {
  const [files, setFiles] = useState<File[]>([]);
  const [rosterFile, setRosterFile] = useState<File | null>(null);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState("");
  const [cancelled, setCancelled] = useState(false);
  const [progress, setProgress] = useState<PipelineProgress | null>(null);
  const [counts, setCounts] = useState<PhaseCounts>({});
  const [result, setResult] = useState<RankedGameOutput | null>(null);
  const active = useRef<AbortController | null>(null);
  useEffect(() => () => active.current?.abort(), []);

  const resetResults = () => {
    setError("");
    setCancelled(false);
    setProgress(null);
    setCounts({});
    setResult(null);
  };

  const run = async () => {
    if (active.current || !files.length || files.length > MAX_FILES) return;
    const controller = new AbortController();
    active.current = controller;
    const computeClient = new ComputeWorkerClient();
    controller.signal.addEventListener("abort", () => computeClient.terminate(), { once: true });
    resetResults();
    setRunning(true);
    try {
      const config = { ...DEFAULT_PIPELINE_CONFIG };
      const parsed = rosterFile ? parseRosterCsv(await rosterFile.text(), config.targetTeamName) : null;
      if (parsed?.errors.length) throw new Error(parsed.errors.join(" "));
      const roster = parsed?.players ?? [];
      const rosterTeam = roster[0]?.team;
      if (roster.some(player => player.team.toLowerCase() !== rosterTeam?.toLowerCase())) {
        throw new Error("Choose a roster CSV for a single team.");
      }
      if (rosterTeam && rosterTeam !== config.targetTeamName) {
        config.targetTeamName = rosterTeam;
        config.teamDescriptions = [];
      }
      const sessionId = `doctor-${crypto.randomUUID()}`;
      const { initialPhotos, assetMap } = await discoverAssetsFromFiles(files, sessionId);
      controller.signal.throwIfAborted();
      if (!initialPhotos.length) throw new Error("No supported photos were found in the selected files.");
      setProgress({ ...createInitialProgress(initialPhotos.length), message: `Starting analysis of ${initialPhotos.length} photos…` });
      const ranked = await runLayeredPipeline({
        sessionId,
        sourceName: "Doctor",
        photos: initialPhotos,
        assetMap,
        roster,
        pipelineConfig: config,
        scoringWeights: DEFAULT_SCORING_WEIGHTS,
        portfolioConfig: DEFAULT_PORTFOLIO_CONFIG,
        signal: controller.signal,
        pauseController: createPauseController().controller,
        onProgress: (next) => {
          setProgress(next);
          setCounts(previous => phaseCounts(previous, next));
        },
        onRankedSnapshot: () => {},
        onCancelPhotos: () => {},
        hooks: { computeClient, persistToIndexedDb: false },
      });
      setResult(ranked);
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
    <main className="doctor">
      <header>
        <a href="./">Hockey Pic Studio</a>
        <h1>Pipeline Doctor</h1>
        <p>Run the studio pipeline on a small batch without saving a game, changing your studio session, or writing to your photos. Model downloads may be cached.</p>
      </header>
      <section className="doctor__panel" aria-labelledby="doctor-inputs">
        <h2 id="doctor-inputs">Test batch</h2>
        <div className="field">
          <label htmlFor="doctor-photos">Photos (up to {MAX_FILES} files)</label>
          <input id="doctor-photos" type="file" multiple disabled={running}
            accept=".cr2,.cr3,.jpg,.jpeg,.png,.webp,.heic,.heif"
            aria-describedby="doctor-photo-hint"
            onChange={event => {
              const selected = Array.from(event.currentTarget.files ?? []);
              setFiles(selected);
              resetResults();
              if (selected.length > MAX_FILES) setError(`Choose at most ${MAX_FILES} files.`);
            }}
          />
          <p id="doctor-photo-hint" className="muted">For burst detection, choose 6–12 consecutive originals spanning two or more bursts, with camera timestamps intact. RAW + JPEG pairs count as one photo.</p>
        </div>
        <div className="field">
          <label htmlFor="doctor-roster">Roster CSV (optional)</label>
          <input id="doctor-roster" type="file" accept=".csv,text/csv" disabled={running}
            aria-describedby="doctor-roster-hint"
            onChange={event => {
              setRosterFile(event.currentTarget.files?.[0] ?? null);
              if (files.length <= MAX_FILES) resetResults();
            }}
          />
          <p id="doctor-roster-hint" className="muted">Use a single-team roster with <code>team,jersey_number,player_name</code> to exercise roster-dependent jersey phases.</p>
        </div>
        <div className="button-row">
          <button className="button button--primary" type="button" onClick={() => void run()}
            disabled={running || !files.length || files.length > MAX_FILES}>Run pipeline</button>
          {running && <button className="button" type="button" onClick={() => active.current?.abort()}>Cancel run</button>}
        </div>
      </section>
      {error && <p role="alert">{error}</p>}
      <section className="doctor__panel" aria-labelledby="doctor-phases">
        <h2 id="doctor-phases">Pipeline phases</h2>
        <p role="status">{cancelled ? "Run cancelled." : progress?.message ?? "Choose photos to start."}</p>
        {running && progress?.activeModelLabel && <p>{progress.activeModelLabel} · {progress.modelDownloadPercent}%</p>}
        <ol className="doctor__phases">
          {PHASES.map(([id, label]) => (
            <li key={id}><span>{label}</span><span>{counts[id]
              ? `${counts[id]} processed`
              : result ? "No photos processed" : "—"}</span></li>
          ))}
        </ol>
        <p className="muted">Counts include attempts. The normal pipeline skips phases when no photos qualify; a completed run does not mean every model ran.</p>
        {Object.values(progress?.modelLoads ?? {}).map(load => (
          <p key={load.stage}>{load.stage === "jersey_ocr" ? "Florence-2" : "SigLIP"}: {load.state} · {load.precision} · {load.filesLoaded}/{load.filesStarted} files · {(load.elapsedMs / 1000).toFixed(1)} s</p>
        ))}
      </section>
      {result && <BurstResults result={result} />}
    </main>
  );
}
