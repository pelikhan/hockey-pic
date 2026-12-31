import { useEffect, useMemo, useState, useSyncExternalStore } from "react";
import type { PhotoRecord, RankedGameOutput } from "../types";
import type { HistoricalObservation, TrainingSample } from "../learning/contracts";
import type { Corpus, Keeper } from "../learning/corpus";
import type { Variant } from "../learning/engine";
import type { EvaluationReport, EvaluationSplit } from "../learning/evaluate";
import { predictGame } from "../learning/predictions";
import { DEFAULT_BUDGET, type ReviewItem } from "../learning/ranking";
import type { PersonalModel } from "../learning/registry";
import type { LearningSession, Settings } from "../learning/session";
import { ModalDialog } from "./ModalDialog";
import { PhotoImage } from "./PhotoImage";
import type { LoadPhotoImage } from "./photoPresentation";
import "../styles/learning.css";

interface Props {
  session: LearningSession;
  comparison?: RankedGameOutput["learningComparison"];
  photos: PhotoRecord[];
  source: FileSystemDirectoryHandle | null;
  team: string;
  gate: number;
  loadImage: LoadPhotoImage;
  busy: boolean;
  confirm: () => void;
  review: (ids: string[]) => void;
}

const percent = (n?: number) => n == null ? "—" : `${(n * 100).toFixed(1)}%`;
const short = (id: string) => id.slice(0, 8);

function Example({ keeper }: { keeper: Keeper }) {
  const [src, setSrc] = useState("");
  useEffect(() => {
    const url = URL.createObjectURL(new Blob([new Uint8Array(keeper.thumbnail)], { type: "image/jpeg" }));
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [keeper]);
  return src ? <img className="learning-example" src={src} alt={`Retained in ${keeper.gameId}`} /> : null;
}

export function LearningDetails({ session, photo }: { session: LearningSession; photo: PhotoRecord }) {
  const [visit] = useState(() => ({ photo, started: Date.now() }));
  useEffect(() => () => session.visit(visit.photo, visit.started), [session, visit]);
  const { results, corpus } = session.snapshot();
  const info = photo.learningId && results.get(photo.learningId);
  const ranks = photo.personalization;
  return <details>
    <summary>Learning {ranks && `· ${ranks.mode} · #${ranks.baselineRank} → #${ranks.personalizedRank}`}</summary>
    {info && <>
      <p>Model {short(info.prediction.modelId)} · keeper {percent(info.prediction.editorialPreference)}
        {" · "}confidence {percent(info.prediction.confidence)} · burst {percent(info.prediction.burstPreference)}</p>
      {info.history && <>
        <p>Similar keepers · frame {percent(info.history.fullFrameSimilarity)}
          {" · "}player {percent(info.history.playerSimilarity)}</p>
        {info.history.nearestExamples.map((id) => {
          const keeper = corpus.keepers.get(id);
          return keeper && <Example key={id} keeper={keeper} />;
        })}
      </>}
    </>}
    <div className="mono">{photo.learningId ?? "Pending identity"}</div>
  </details>;
}

const tabs = ["Library", "Review", "Models", "Progress"] as const;

export function LearningWorkspace(props: Props) {
  const { session, busy } = props;
  const state = useSyncExternalStore(session.subscribe, session.snapshot);
  const [open, setOpen] = useState(false);
  const [tab, setTab] = useState<typeof tabs[number]>("Library");
  const { settings, pending, progress, error, folder, writing, status } = state;
  const notice = error || progress || (writing ? "Saving locally…" :
    `${folder || "Browser only"} · ${pending.toLocaleString()} pending`);
  return <>
    <div className="learning-bar">
      <button className="button" onClick={() => { setOpen(true); void session.reload(); }}>Learning</button>
      <span>{settings.collect ? `Recording · ${settings.mode}` : "Off"}</span>
      {settings.collect && <button className="button" onClick={() => {
        setTab("Review"); setOpen(true); void session.reload();
      }}>Worth another look</button>}
      {(settings.collect || error || pending > 0) &&
        <span className={error ? "text-fail" : "muted"} role="status">{notice}</span>}
    </div>
    {open && <ModalDialog title="Learning" className="sheet--learning" onClose={() => setOpen(false)}
      description="Local to this browser and your chosen library. Saving photos never confirms a label."
      notice={<div className="learning-row">
        <span role="status" className={error ? "text-fail" : ""}>{notice} {status}</span>
        {/^(Train|Evaluating|Import album|Import \d|Index|Visual features)/.test(progress) &&
          <button className="button" onClick={session.cancel}>Stop</button>}
        {error && <button className="button" onClick={session.reload}>Refresh</button>}
      </div>}>
      <div className="learning-row">
        {tabs.map((name) => <button className="button" key={name} aria-pressed={name === tab}
          onClick={() => setTab(name)}>{name}</button>)}
      </div>
      <fieldset className="stack" disabled={!!progress}>
        <label><input type="checkbox" checked={settings.collect} disabled={busy}
          onChange={(e) => session.configure({ collect: e.target.checked })} /> Record decisions and game features</label>
        {tab === "Library" && <Library {...props} />}
        {tab === "Review" && <Review {...props} review={(ids) => { setOpen(false); props.review(ids); }} />}
        {tab === "Models" && <Models {...props} />}
        {tab === "Progress" && <Progress corpus={state.corpus} report={state.reports.get(state.corpus.models[0]?.id)} />}
      </fieldset>
    </ModalDialog>}
  </>;
}

function Library({ session, source, photos, loadImage, gate, team, busy }: Props) {
  const { corpus, settings, folder, bytes } = session.snapshot();
  const [origin, setOrigin] = useState<HistoricalObservation["source"]>("unknown_retained");
  const [group, setGroup] = useState("");
  const [original, setOriginal] = useState("");
  const [rink, setRink] = useState("");
  const [remove, setRemove] = useState("");
  const samples = useMemo(() => corpus.samples(), [corpus]);
  const games = new Set([...samples.map((s) => s.gameId), ...corpus.events.map((e) => e.gameId)]);
  const embedded = [...corpus.features.values()].filter((f) => f.fullFrameEmbedding).length;
  const keepers = [...corpus.keepers.values()];
  const edited = keepers.filter((k) => k.source === "edited_export" || k.source === "published_export").length;
  const derivative = origin === "edited_export" || origin === "published_export";
  const positives = samples.filter((s) => s.editorial === 1).length;
  const negatives = samples.filter((s) => s.editorial === 0).length;
  const unresolved = corpus.decisions().filter((e) => !corpus.features.has(e.photoId)).length;
  return <>
    <div>
      <h3>{games.size} games · {corpus.features.size} unique photos · {corpus.events.length} decisions</h3>
      <p>{keepers.length} historical ({keepers.filter((k) => k.source === "retained_original").length} originals,
        {" "}{edited} edited/published) · {corpus.duplicates} duplicates skipped</p>
      <p>{positives} positive · {negatives} negative · {samples.filter((s) => s.technical === 0).length} technical rejects
        {" · "}{samples.reduce((n, s) => n + (s.pairs?.length ?? 0), 0)} comparisons</p>
      <p>{embedded}/{corpus.features.size} embedded · {(bytes / 1048576).toFixed(1)} MiB local data</p>
      {unresolved > 0 && <p className="hint--warn">{unresolved} observations not yet linked. Run analysis with recording on.</p>}
      <p className="muted">{positives && negatives ? "Ready for supervised ranking." :
        keepers.length ? "Historical similarity available. No invented rejections." : "Collect favorites and rejects or import retained albums."}</p>
    </div>
    <div className="learning-row">
      <button className="button" onClick={() => session.storage("choose", source)}>Choose / merge library</button>
      <button className="button" disabled={!folder} onClick={() => session.storage("sync", source)}>Sync now</button>
      <button className="button" disabled={!folder} onClick={() => session.storage("check", source)}>Check integrity</button>
      <button className="button" onClick={() => session.storage("backup", source)}>Back up to folder</button>
      <button className="button" onClick={() => {
        if (window.confirm("Replace all local learning data, including pending changes, with a backup? Sync afterwards to replace the library.")) {
          void session.storage("restore", source);
        }
      }}>Restore backup</button>
    </div>
    <p className="hint">Choose a dedicated folder outside the card. Sync before clearing browser storage.
      The library includes local previews of historical keepers, not originals.</p>
    <fieldset className="stack" disabled={busy}>
      <legend>Historical keepers only</legend>
      <div className="learning-row">
        <select aria-label="Album source" value={origin} onChange={(e) => setOrigin(e.target.value as typeof origin)}>
          <option value="unknown_retained">Unknown retained</option>
          <option value="retained_original">Camera originals</option>
          <option value="edited_export">Edited exports</option>
          <option value="published_export">Published exports</option>
        </select>
        <input aria-label="Game override" placeholder="Game ID (default: folder)" value={group} onChange={(e) => setGroup(e.target.value)} />
        {derivative && <input aria-label="Original photo ID" placeholder="Original ID for one export" value={original}
          onChange={(e) => setOriginal(e.target.value)} />}
        <button className="button" onClick={() => session.import(origin, group.trim() || undefined,
          derivative && original.trim() || undefined)}>Import historical album</button>
      </div>
      <p className="hint">Includes nested folders. Repeat for additional albums or to resume an interrupted import.</p>
      <label><input type="checkbox" checked={settings.autoVisual} disabled={!settings.collect}
        onChange={(e) => session.configure({ autoVisual: e.target.checked })} />
        Extract visual features automatically after Run (extra GPU time)</label>
      <div className="learning-row">
        <input aria-label="Rink" placeholder="Rink for current game" value={rink} onChange={(e) => setRink(e.target.value)} />
        <button className="button" disabled={!settings.collect || !photos.some((p) => p.layer1)}
          onClick={() => session.prepare(photos, team, gate, (p) => loadImage(p, "preview"), true, rink.trim())}>
          Extract game embeddings
        </button>
      </div>
      <p className="hint">Turn recording on before Run. For older results, reset analysis and run again.
        Visual extraction is optional and can resume from cached features.</p>
    </fieldset>
    <div className="learning-row">
      <select aria-label="Game to remove" value={remove} onChange={(e) => setRemove(e.target.value)}>
        <option value="">Choose game…</option>
        {[...games].map((g) => <option key={g}>{g}</option>)}
      </select>
      <button className="button" disabled={!remove || busy} onClick={() => {
        if (window.confirm("Delete this game's observations and invalidate all models, evaluations and training snapshots?")) {
          void session.remove(remove);
          setRemove("");
        }
      }}>Remove game</button>
    </div>
  </>;
}

function Review({ session, photos, busy, confirm, review, loadImage, comparison }: Props) {
  const { settings, corpus } = session.snapshot();
  const [filter, setFilter] = useState("Worth another look");
  const byId = new Map(photos.map((p) => [p.learningId, p]));
  const queue = [...corpus.reviews.values()].flat().filter((item) => byId.has(item.photoId));
  const items = new Map(queue.map((item) => [item.photoId, item]));
  const recovery = new Set(corpus.samples().filter((s) => s.editorial === 1 &&
    corpus.frames.get(s.photoId)?.suggested === false).map((s) => s.photoId));
  const rank = (p: PhotoRecord) => p.personalization?.personalizedRank ?? p.globalRank;
  const original = (p: PhotoRecord) => p.personalization?.baselineRank ?? p.globalRank;
  const selected = filter === "Worth another look" || filter === "Random audit" ?
    queue.filter((item) => (item.strategy === "audit") === (filter === "Random audit")).map((item) => byId.get(item.photoId)!) :
    photos.filter((p) => filter === "Promoted" ? rank(p) < original(p) :
      filter === "Demoted" ? rank(p) > original(p) : filter === "Recovered" ? recovery.has(p.learningId ?? "") : true)
      .sort((a, b) => filter === "Original" ? original(a) - original(b) : rank(a) - rank(b));
  const sampled = filter === "Worth another look" || filter === "Random audit";
  const open = (first: PhotoRecord) => {
    const list = selected.slice(selected.indexOf(first));
    session.beginReview(sampled ? list.map((p) => items.get(p.learningId!)!) : []);
    review(list.map((p) => p.id));
  };
  return <>
    {comparison && <p>Confirmed player coverage: {comparison.baselineCovered} → {comparison.personalizedCovered}
      {" "}of {comparison.eligiblePlayers}. Extra portfolio pass: {comparison.comparisonMs.toFixed(1)} ms.
      {comparison.preservedBaseline && " Original portfolio retained to avoid losing player coverage."}</p>}
    <fieldset disabled={!settings.collect || busy} className="stack">
      <legend>Optional reviews per game</legend>
      <div className="learning-row">
        {(Object.keys(DEFAULT_BUDGET) as ReviewItem["strategy"][]).map((strategy) =>
          <label key={strategy}>{strategy} <input type="number" min={0} max={500} value={settings.budget[strategy]}
            onChange={(e) => session.configure({ budget: { ...settings.budget,
              [strategy]: Math.max(0, Math.min(500, Math.floor(Number(e.target.value)))) } })} /></label>)}
      </div>
      <div className="learning-row">
        <button className="button" disabled={!photos.some((p) => p.learningId)}
          onClick={() => session.review(photos)}>Draw once per game</button>
        <button className="button" disabled={!photos.some((p) => p.selectedForGame && p.operatorDecision === "auto")}
          onClick={() => { confirm(); void session.reload(); }}>Confirm suggested selections</button>
        <button className="button" disabled={!photos.some((p) => p.learningId)}
          onClick={() => session.finish(photos)}>Complete review</button>
      </div>
      <p className="hint">Complete review adds the open game(s) to the next training run without labeling untouched photos.
        Confirming suggestions is optional and records weak positives.</p>
    </fieldset>
    <div className="learning-row">
      <select aria-label="Review list" value={filter} onChange={(e) => setFilter(e.target.value)}>
        {["Worth another look", "Random audit", "Original", "Personalized", "Promoted", "Demoted", "Recovered"]
          .map((name) => <option key={name}>{name}</option>)}
      </select>
      <button className="button" disabled={!selected.length} onClick={() => open(selected[0])}>Review {selected.length} in Loupe</button>
    </div>
    <div className="learning-grid">
      {selected.slice(0, 70).map((p) => <button key={p.id} onClick={() => open(p)}>
        <PhotoImage photo={p} loadImage={loadImage} variant="thumbnail" alt={p.fileName} />
        {sampled ? items.get(p.learningId!)?.strategy : p.fileName} · #{original(p)} → #{rank(p)}
      </button>)}
    </div>
  </>;
}

function exportModel(model: PersonalModel) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([JSON.stringify(model)], { type: "application/json" }));
  link.download = `hockey-pic-model-${model.id}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function Models({ session, photos, loadImage }: Props) {
  const { settings, corpus, reports } = session.snapshot();
  const [algorithm, setAlgorithm] = useState<Variant>("combined");
  const [split, setSplit] = useState<EvaluationSplit>("game");
  const [chosen, setChosen] = useState("");
  const model = corpus.models.find((m) => m.id === chosen) ?? corpus.models[0];
  const report = model && reports.get(model.id);
  const active = corpus.models.find((m) => m.status === "active");
  const burstReady = (active?.metrics.burstWinnerAgreement ?? 0) > 0;
  return <>
    <div className="learning-row">
      <label>Mode <select value={settings.mode} disabled={!settings.collect}
        onChange={(e) => session.configure({ mode: e.target.value as Settings["mode"] })}>
        <option value="off">Off</option><option value="shadow">Shadow</option><option value="assisted">Assisted</option>
      </select></label>
      <label>Strength {percent(settings.strength)} <input type="range" min={0} max={1} step={0.05} value={settings.strength}
        onChange={(e) => session.configure({ strength: Number(e.target.value) })} /></label>
      <label><input type="checkbox" checked={settings.history} onChange={(e) => session.configure({ history: e.target.checked })} />
        Historical bonus</label>
      <label><input type="checkbox" disabled={!burstReady} checked={settings.burst && burstReady}
        onChange={(e) => session.configure({ burst: e.target.checked })} /> Use evaluated burst preferences</label>
    </div>
    <p>Active model: {active ? short(active.id) : "none"}. Shadow never changes selections. Assisted adjusts eligible scores by at most eight points.</p>
    <p className="hint">Training uses retained albums and {corpus.completed.size} completed games.
      Choose Complete review on the Review tab after culling. Promotion is always manual.</p>
    <div className="learning-row">
      <select aria-label="Training features" value={algorithm} onChange={(e) => setAlgorithm(e.target.value as Variant)}>
        <option value="combined">Combined</option><option value="numerical">Numerical</option><option value="visual">Visual</option>
      </select>
      <select aria-label="Validation split" value={split} onChange={(e) => setSplit(e.target.value as EvaluationSplit)}>
        <option value="game">Leave one game out</option><option value="chronological">Chronological</option>
        <option value="rink">Leave one rink out</option><option value="team">Leave one team out</option>
      </select>
      <button className="button" onClick={() => { setChosen(""); void session.train(algorithm, split); }}>Train candidate</button>
    </div>
    <label>Import model <input type="file" accept=".json" onChange={(e) => {
      const file = e.target.files?.[0];
      if (file) void session.importModel(file);
      e.target.value = "";
    }} /></label>
    {model && <>
      <select aria-label="Model version" value={model.id} onChange={(e) => setChosen(e.target.value)}>
        {corpus.models.map((m) => <option key={m.id} value={m.id}>
          {short(m.id)} · {m.status} · {m.algorithm} · {new Date(m.createdAt).toLocaleString()}
        </option>)}
      </select>
      <p>{model.positiveCount} positive · {model.negativeCount} negative · {model.pairwiseCount} pairs · {model.evaluationGames.length} evaluated games</p>
      <p className="hint">Final weighted log loss: {Object.entries(model.model.heads)
        .map(([name, head]) => `${name} ${head.loss.toFixed(3)}`).join(" · ")}</p>
      <div className="learning-row">
        <button className="button" onClick={() => session.lifecycle(model.id, "shadow")}>Set as shadow</button>
        <button className="button" onClick={() => session.lifecycle(model.id, "active")}>{model.status === "retired" ? "Roll back" : "Promote"}</button>
        <button className="button" onClick={() => session.lifecycle(model.id, "retired")}>Retire</button>
        <button className="button" onClick={() => session.train(model.algorithm, model.split, model)}>Reproduce</button>
        <button className="button" onClick={() => exportModel(model)}>Export model</button>
      </div>
      {corpus.models.length > 1 && photos.length > 0 && <CompareVersions key={model.id}
        model={model} corpus={corpus} photos={photos} loadImage={loadImage} />}
      {report && <Evaluation session={session} report={report} photos={photos} loadImage={loadImage} />}
    </>}
  </>;
}

function CompareVersions({ model, corpus, photos, loadImage }: Pick<Props, "photos" | "loadImage"> & {
  model: PersonalModel; corpus: Corpus;
}) {
  const [against, setAgainst] = useState("");
  const [changes, setChanges] = useState<{ photo: PhotoRecord; from: number; to: number; outcome: string }[]>([]);
  const [status, setStatus] = useState("");
  useEffect(() => {
    const previous = corpus.models.find((m) => m.id === against);
    if (!previous) return;
    const controller = new AbortController();
    const ids = new Map(photos.map((p) => [p.learningId, p]));
    const samples = corpus.samples().filter((s) => ids.has(s.photoId));
    const score = (model: PersonalModel) => predictGame({ model, samples, burst: false, history: [] }, controller.signal);
    setStatus("Comparing keeper predictions…");
    setChanges([]);
    void Promise.all([score(previous), score(model)]).then(([before, after]) => {
      if (controller.signal.aborted) return;
      const differences = samples.flatMap(({ photoId, editorial }) => {
        const from = before.get(photoId)?.prediction.editorialPreference;
        const to = after.get(photoId)?.prediction.editorialPreference;
        if (from == null || to == null || from === to) return [];
        const outcome = editorial == null ? "Unknown" :
          Math.abs(to - editorial) < Math.abs(from - editorial) ? "Improved" : "Regressed";
        return [{ photo: ids.get(photoId)!, from, to, outcome }];
      }).sort((a, b) => Math.abs(b.to - b.from) - Math.abs(a.to - a.from));
      setChanges(differences.slice(0, 12));
      setStatus(differences.length ? "Largest changes on this game (may include training examples)." :
        "No differences with comparable editorial scores.");
    }).catch((error) => { if (!controller.signal.aborted) setStatus(String(error)); });
    return () => controller.abort();
  }, [against, corpus, model, photos]);
  return <div className="stack">
    <label>Compare {short(model.id)} with <select value={against} onChange={(e) => setAgainst(e.target.value)}>
      <option value="">Choose version…</option>
      {corpus.models.filter((m) => m.id !== model.id).map((m) =>
        <option key={m.id} value={m.id}>{short(m.id)} · {m.algorithm} · {m.status}</option>)}
    </select></label>
    {against && <><p role="status">{status}</p>
      <div className="learning-grid">{changes.map(({ photo, outcome, from, to }) =>
        <div key={photo.id}><PhotoImage photo={photo} loadImage={loadImage} variant="thumbnail" alt={photo.fileName} />
          {outcome} · {percent(from)} → {percent(to)}</div>)}</div></>}
  </div>;
}

function Evaluation({ session, report, photos, loadImage }: Pick<Props, "session" | "photos" | "loadImage"> & { report: EvaluationReport }) {
  const byId = new Map(photos.map((p) => [p.learningId, p]));
  const { targets } = session.snapshot().settings;
  return <>
    {report.warnings.map((warning) => <p key={warning} className="hint--warn">{warning}</p>)}
    <table><caption>Game averages · only observed labels count</caption>
      <thead><tr><th>Method</th><th>Reviewed</th><th>Recall@500</th><th>Recall@1000</th><th>Precision@200</th><th>Burst #1</th><th>Top 3</th><th>Exceptional@200</th></tr></thead>
      <tfoot><tr><th>Targets (%)</th><td>—</td>
        {Object.entries(targets).map(([key, value]) => <td key={key}><input type="number" min="0" max="100"
          aria-label={`${key} target`} value={value} onChange={(e) => session.configure({
            targets: { ...targets, [key]: Math.min(100, Math.max(0, Number(e.target.value))) },
          })} /></td>)}
      </tr></tfoot>
      <tbody>{Object.entries(report.comparisons).map(([name, m]) => <tr key={name}>
        <th>{name}</th>{[m.reviewCoverage, m.recallAt500, m.recallAt1000, m.precisionAt200, m.burstWinnerAgreement,
          m.burstTop3Agreement, m.exceptionalRecallAt200].map((n, i) => <td key={i}>{percent(n)}</td>)}
      </tr>)}</tbody>
    </table>
    <div className="learning-grid">{report.examples.map((example) => {
      const p = byId.get(example.photoId);
      return p && <div key={p.id}><PhotoImage photo={p} loadImage={loadImage} variant="thumbnail" alt={p.fileName} />
        {example.reason} #{example.baselineRank} → #{example.combinedRank}</div>;
    })}</div>
    <details><summary>95% intervals, stages, games and editing provenance</summary>
      <pre>{JSON.stringify({ intervals: report.uncertainty, stages: report.byStage,
        sources: report.bySource, games: report.byGame }, null, 2)}</pre>
    </details>
  </>;
}

function Progress({ corpus, report }: { corpus: Corpus; report?: EvaluationReport }) {
  const groups = new Map<string, TrainingSample[]>();
  for (const row of corpus.samples()) {
    if (!groups.has(row.gameId)) groups.set(row.gameId, []);
    groups.get(row.gameId)!.push(row);
  }
  const ordered = [...groups].sort(([, a], [, b]) => (a[0].capturedAt ?? 0) - (b[0].capturedAt ?? 0));
  return <>
    <table><caption>Observed outcomes · Loupe time excludes gallery browsing</caption>
      <thead><tr><th>Game / rink</th><th>Time</th><th>Inspected</th><th>Suggested kept</th><th>Corrections</th><th>Recovered</th><th>Audit keepers</th></tr></thead>
      <tbody>{ordered.map(([id, rows]) => {
        const visits = corpus.visits.filter((v) => v.gameId === id);
        const judged = rows.filter((r) => r.editorial != null && corpus.frames.has(r.photoId));
        const suggested = judged.filter((r) => corpus.frames.get(r.photoId)?.suggested);
        const removed = suggested.filter((r) => r.editorial === 0).length;
        const recovered = judged.filter((r) => !corpus.frames.get(r.photoId)?.suggested && r.editorial === 1).length;
        const audit = new Set(corpus.reviews.get(id)?.filter((r) => r.strategy === "audit").map((r) => r.photoId));
        const observed = judged.filter((r) => audit.has(r.photoId));
        return <tr key={id}>
          <th>{id} {rows[0]?.rink}</th>
          <td>{Math.round(visits.reduce((n, v) => n + v.duration, 0) / 1000)}s</td>
          <td>{new Set(visits.map((v) => corpus.resolve(v.photoId))).size}/{rows.length}</td>
          <td>{suggested.length ? percent(1 - removed / suggested.length) : "—"}</td>
          <td>{removed + recovered}</td><td>{recovered}</td>
          <td>{observed.filter((r) => r.editorial === 1).length}/{observed.length} judged</td>
        </tr>;
      })}</tbody>
    </table>
    <p className="hint">Corrections are rejected suggestions plus recovered keepers. Unreviewed photographs are unknown.
      Audit examples are sampled before uncertainty and disagreement reviews.</p>
    {report && <table><caption>Latest evaluation · average precision on judged frames</caption>
      <thead><tr><th>Game</th><th>Deterministic</th><th>Frozen</th><th>Combined</th><th>Burst agreement</th></tr></thead>
      <tbody>{ordered.map(([id]) => {
        const scores = report.byGame[id];
        return scores && <tr key={id}>
          <th>{id}</th><td>{percent(scores.deterministic.averagePrecision)}</td>
          <td>{percent(scores.frozen.averagePrecision)}</td><td>{percent(scores.combined.averagePrecision)}</td>
          <td>{percent(scores.combined.burstWinnerAgreement)}</td>
        </tr>;
      })}</tbody>
    </table>}
  </>;
}
