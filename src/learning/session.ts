import type { OperatorHistoryStep } from "../lib/operatorEdits";
import { LEARNING_SETTINGS_KEY, loadDirectoryHandle, loadPreference, saveDirectoryHandle, savePreference } from "../lib/storage";
import type { PhotoRecord } from "../types";
import type { HistoricalObservation } from "./contracts";
import { burstKey, Corpus, extractionQueue, frameEntries, gameKey, pendingKey, type Frame, type Visit } from "./corpus";
import { captureDecisions } from "./decisions";
import type { Variant } from "./engine";
import type { EvaluationSplit } from "./evaluate";
import { FeatureExtractor } from "./features";
import { importAlbum } from "./importAlbum";
import {
  backupLibrary, checkLibrary, libraryStatus, putEntries, readEntries, removeGame, restoreLibrary,
  syncLibrary, type LibraryEntry,
} from "./library";
import { predictGame, type Results } from "./predictions";
import { adjustedScore, BLEND_VERSION, DEFAULT_BUDGET, reviewQueue, type ReviewItem } from "./ranking";
import { candidate, changeStatus, compatible, fingerprint, modelEntry, reports, type PersonalModel } from "./registry";

export interface Settings {
  collect: boolean;
  mode: "off" | "shadow" | "assisted";
  strength: number;
  history: boolean;
  autoVisual: boolean;
  burst: boolean;
  budget: typeof DEFAULT_BUDGET;
  targets: Record<string, number>;
}

const defaults: Settings = {
  collect: false, mode: "off", strength: 0.5, history: true, autoVisual: false, burst: false, budget: DEFAULT_BUDGET,
  targets: {
    recallAt500: 90, recallAt1000: 98, precisionAt200: 75, burstWinnerAgreement: 70, burstTop3Agreement: 95,
    exceptionalRecallAt200: 99,
  },
};

async function preferences(): Promise<Settings> {
  const options = await loadPreference<Partial<Settings>>(LEARNING_SETTINGS_KEY);
  if (!options) return defaults;
  if (!["off", "shadow", "assisted"].includes(options.mode as string) || typeof options.collect !== "boolean") {
    throw new Error("Unrecognized learning settings.");
  }
  return { ...defaults, ...options };
}

async function directory(id: string, mode: "read" | "readwrite" = "readwrite") {
  if (!window.showDirectoryPicker) throw new Error("Directory picker unavailable.");
  return window.showDirectoryPicker({ id, mode });
}

const message = (error: unknown) => error instanceof Error ? error.message : String(error);

const libraryActions = {
  choose: ["Opening library", "Library folder connected"],
  sync: ["Syncing library", "Library synced"],
  backup: ["Backing up library", "Library backed up"],
  restore: ["Restoring backup", "Backup restored"],
  check: ["Checking library", "Library check complete"],
} as const;

export class LearningSession {
  private listeners = new Set<() => void>();
  private job?: AbortController;
  private writes = new Set<Promise<void>>();
  private failed: LibraryEntry[] = [];
  private dir?: FileSystemDirectoryHandle;
  private sampling = new Map<string, ReviewItem>();
  private state = {
    settings: defaults, corpus: new Corpus(), reports: reports([]),
    pending: 0, bytes: 0, writing: 0, folder: "", error: "", progress: "", status: "",
    results: new Map() as Results,
  };


  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => { this.listeners.delete(fn); };
  };
  snapshot = () => this.state;
  private update(patch: Partial<typeof this.state>) {
    this.state = { ...this.state, ...patch };
    this.listeners.forEach((fn) => fn());
  }

  /** Changes made before the saved settings finished loading. */
  private configured: Partial<Settings> = {};

  configure(patch: Partial<Settings>) {
    Object.assign(this.configured, patch);
    const settings = { ...this.state.settings, ...patch };
    if (!settings.collect) settings.mode = "off";
    void savePreference(LEARNING_SETTINGS_KEY, settings).catch(() => {});
    const invalidate = settings.mode !== this.state.settings.mode || settings.history !== this.state.settings.history ||
      settings.burst !== this.state.settings.burst;
    this.update({ settings, ...(invalidate && { results: new Map() }) });
  }

  private async refresh() {
    await Promise.all(this.writes);
    const entries = await readEntries(true);
    this.update({ corpus: new Corpus(entries), reports: reports(entries), ...await libraryStatus() });
  }

  async initialize() {
    try {
      this.update({ settings: { ...await preferences(), ...this.configured } });
    } catch (error) {
      this.update({ error: `Recording disabled: ${message(error)}` });
    }
    try {
      this.dir = await loadDirectoryHandle("learning_dir") ?? undefined;
      this.update({ folder: this.dir?.name ?? "" });
      if (this.state.settings.collect) await this.refresh();
    } catch (error) {
      this.update({ error: message(error) });
    }
  }

  private async run(label: string, action: (signal: AbortSignal) => Promise<void>, done = `${label} complete`): Promise<void> {
    if (this.job) {
      if (label === "Refresh") return;
      await new Promise<void>((resolve) => {
        const stop = this.subscribe(() => {
          if (this.job) return;
          stop();
          resolve();
        });
      });
      return this.run(label, action, done);
    }
    const controller = this.job = new AbortController();
    this.update({ progress: label, error: "", status: "" });
    try {
      if (this.failed.length) {
        const entries = this.failed.slice();
        await putEntries(entries);
        this.failed.splice(0, entries.length);
      }
      await action(controller.signal);
      this.update({ status: done });
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") this.update({ status: "Stopped" });
      else this.update({ error: message(error) });
    } finally {
      try {
        await this.refresh();
      } catch (error) {
        this.update({ error: message(error) });
      }
      this.job = undefined;
      this.update({ progress: "", writing: this.writes.size + this.failed.length });
    }
  }

  cancel = () => this.job?.abort();
  reload = () => this.run("Refresh", async () => { await Promise.all(this.writes); });

  private record(entries: LibraryEntry[]) {
    if (!entries.length) return;
    const write = putEntries(entries).then(() => {
      this.update({ pending: this.state.pending + entries.length });
    }, (error) => {
      this.failed.push(...entries);
      this.update({ error: `Learning write failed. Refresh to retry before leaving. ${message(error)}` });
    }).finally(() => {
      this.writes.delete(write);
      this.update({ writing: this.writes.size + this.failed.length });
    });
    this.writes.add(write);
    this.update({ writing: this.writes.size + this.failed.length });
  }

  capture(step: OperatorHistoryStep, direction: "apply" | "undo" | "redo", photos: Map<string, PhotoRecord>,
    source: PhotoRecord[]) {
    if (!this.state.settings.collect) return;
    const events = captureDecisions(step, direction, (id) => {
      const p = photos.get(id) ?? source.find((row) => row.id === id);
      if (!p) return;
      const photoId = p.learningId ?? pendingKey(p);
      const frame = this.state.corpus.frames.get(photoId);
      return {
        photoId, gameId: frame?.gameId ?? gameKey(p), burstId: frame?.burstId ?? burstKey(p),
        context: {
          surface: "gallery", pipelineVersion: `studio-2/${BLEND_VERSION}`,
          modelVersion: p.personalization?.prediction.modelId,
          suggestedScore: p.finalScore, suggestedRank: p.globalRank,
          automaticallySelected: p.selectedForGame && p.selectionReason !== "manual_pick",
          selectionReason: p.selectionReason, sampling: this.sampling.get(photoId),
        },
      };
    });
    this.state.corpus.events.push(...events);
    this.record(events.map((data) => ({ kind: "decisions", id: data.id, gameId: data.gameId, data })));
  }

  beginReview(items: ReviewItem[] = []) {
    this.sampling = new Map(items.map((item, i) => [item.photoId, { ...item, order: i + 1 }]));
  }

  visit(p: PhotoRecord, started: number) {
    if (!this.state.settings.collect || Date.now() - started < 50) return;
    const photoId = p.learningId ?? pendingKey(p);
    const gameId = this.state.corpus.frames.get(photoId)?.gameId ?? gameKey(p);
    const data: Visit = {
      gameId, photoId, started, duration: Math.max(0, Date.now() - started),
      sampling: this.sampling.get(photoId),
    };
    this.record([{ kind: "snapshots", id: `visit:${crypto.randomUUID()}`, gameId, data }]);
  }

  storage(action: keyof typeof libraryActions, source: FileSystemDirectoryHandle | null) {
    const [label, done] = libraryActions[action];
    return this.run(label, async () => {
      const pick = action === "backup" || action === "restore" || action === "choose";
      const dir = pick ? await directory(`learning-${action}`, action === "restore" ? "read" : "readwrite") : this.dir;
      if (!dir) throw new Error("Choose a Learning Library first.");
      if (!pick && await dir.requestPermission?.({ mode: "readwrite" }) === "denied") {
        throw new Error("Allow access to the Learning Library.");
      }
      const card = source ?? await loadDirectoryHandle("source_dir");
      if (card && (await card.resolve(dir) !== null || await dir.resolve(card) !== null)) {
        throw new Error("Choose a separate library outside the camera folder.");
      }
      await Promise.all(this.writes);
      if (action === "check") return checkLibrary(dir);
      if (action === "backup") return backupLibrary(dir);
      if (action === "restore") return restoreLibrary(dir);
      await syncLibrary(dir);
      if (action === "choose") {
        await saveDirectoryHandle("learning_dir", dir);
        this.dir = dir;
        this.update({ folder: dir.name });
      }
    }, done);
  }

  remove(game: string) {
    return this.run("Remove game", async () => {
      await Promise.all(this.writes);
      await removeGame(game);
      this.update({ results: new Map() });
    });
  }

  import(source: HistoricalObservation["source"], gameId?: string, originalPhotoId?: string) {
    return this.run("Import album", async (signal) => {
      const dir = await directory("historical-album", "read");
      const corpus = this.state.corpus;
      if (originalPhotoId && !corpus.features.has(originalPhotoId)) throw new Error("Original not in the library.");
      const extractor = new FeatureExtractor();
      let duplicates = 0;
      try {
        await importAlbum(dir, {
          source, gameId, originalPhotoId, signal, known: new Set(corpus.keepers.keys()),
          extract: (image, edited) => extractor.extract(image, undefined, edited),
          save: async (keeper, features, thumbnail) => {
            const { photoId: id, gameId } = keeper;
            const bytes = new Uint8Array(await thumbnail.arrayBuffer());
            const frame = corpus.frames.get(id);
            const original = corpus.features.get(id);
            const data = original && frame ? { ...original, fullFrameEmbedding: features.fullFrameEmbedding,
              playerEmbedding: features.playerEmbedding } : features;
            await putEntries([
              { kind: "historical", id, gameId, data: { ...keeper, thumbnail: bytes } },
              { kind: "features", id, gameId: frame?.gameId ?? gameId, data },
            ]);
          },
          progress: (done, total, skipped) => {
            duplicates = skipped;
            this.update({ progress: `Import ${done}/${total} · ${skipped} duplicates` });
          },
        });
      } finally {
        extractor.terminate();
        if (duplicates) await putEntries([{ kind: "snapshots", id: "duplicates", data: corpus.duplicates + duplicates }]);
      }
    });
  }

  prepare(photos: PhotoRecord[], team: string, gate: number, load: (p: PhotoRecord) => Promise<Blob | null>,
    visual: boolean, rink?: string) {
    return this.run("Index game", async (signal) => {
      const missing = photos.filter((p) => p.layer1 && !p.learningId);
      const frames = photos.filter((p) => p.learningId && p.layer1);
      if (new Set(frames.map((p) => p.learningId)).size !== frames.length) {
        throw new Error("Ambiguous repeated image payloads. Remove duplicate copies from this game before indexing.");
      }
      const current = this.state.corpus;
      for (let i = 0; i < frames.length; i += 128) {
        signal.throwIfAborted();
        await putEntries(frames.slice(i, i + 128).flatMap((p) => frameEntries(p, team, current, rink)));
        this.update({ progress: `Index ${Math.min(i + 128, frames.length)}/${frames.length}` });
      }
      if (visual) {
        await this.refresh();
        const queue = extractionQueue(frames, this.state.corpus, gate);
        const extractor = new FeatureExtractor();
        try {
          for (const [i, p] of queue.entries()) {
            signal.throwIfAborted();
            this.update({ progress: `Visual features ${i + 1}/${queue.length}` });
            const preview = await load(p);
            if (!preview) throw new Error(`Missing preview for ${p.fileName}. Reset and run analysis.`);
            const features = await extractor.extract(preview, p);
            const id = p.learningId!;
            features.photoId = id;
            await putEntries([{ kind: "features", id, gameId: this.state.corpus.frames.get(id)!.gameId, data: features }]);
          }
        } finally {
          extractor.terminate();
        }
      }
      if (missing.length) throw new Error(`${missing.length} frames need identity. Reset and run with collection enabled. ${missing[0].identityError ?? ""}`);
    });
  }

  async predict(ids: Set<string>, signal: AbortSignal) {
    const { settings, corpus } = this.state;
    const model = (settings.mode === "shadow" && corpus.models.find((m) => m.status === "shadow")) ||
      corpus.models.find((m) => m.status === "active");
    if (settings.mode === "off" || !ids.size) {
      if (this.state.results.size) this.update({ results: new Map() });
      return;
    }
    try {
      if (model && !compatible(model)) throw new Error("Incompatible model. Retire it or train a new one.");
      const all = corpus.samples();
      const samples = all.filter((s) => ids.has(s.photoId));
      const games = new Set(samples.map((s) => s.gameId));
      const history = settings.history ? all.filter((s) => s.historical && s.editorial === 1 && !games.has(s.gameId)) : [];
      const burst = settings.burst && (model?.metrics.burstWinnerAgreement ?? 0) > 0;
      const results: Results = model || history.length ?
        await predictGame({ model, samples, history, burst }, signal) : new Map();
      signal.throwIfAborted();
      const reviewed = new Set(corpus.decisions().map((d) => d.photoId));
      const frozenGames = new Set([...corpus.frames.values()].filter((f) => f.frozenAt).map((f) => f.gameId));
      const freeze: LibraryEntry[] = [];
      const frozenAt = new Date().toISOString();
      for (const [id, { prediction }] of results) {
        const frame = corpus.frames.get(id);
        if (!frame || frozenGames.has(frame.gameId) || reviewed.has(id) || model?.trainingGames.includes(frame.gameId)) continue;
        const data = { ...frame, frozenAt, frozenModel: prediction.modelId,
          frozenBlend: BLEND_VERSION, frozenStrength: settings.strength,
          frozenScore: adjustedScore(frame.baseline, prediction.contribution, settings.strength) };
        freeze.push({ kind: "games", id, gameId: frame.gameId, data });
      }
      if (freeze.length) {
        await putEntries(freeze);
        for (const entry of freeze) corpus.frames.set(entry.id, entry.data as Frame);
      }
      if (!signal.aborted) this.update({ results, ...await libraryStatus() });
    } catch (error) {
      if (!signal.aborted) this.update({ results: new Map(), error: message(error) });
    }
  }

  review(photos: PhotoRecord[]) {
    return this.run("Sample", async () => {
      const groups = new Map<string, PhotoRecord[]>();
      for (const p of photos) {
        const gameId = this.state.corpus.frames.get(p.learningId ?? "")?.gameId;
        if (!gameId || this.state.corpus.reviews.has(gameId)) continue;
        if (!groups.has(gameId)) groups.set(gameId, []);
        groups.get(gameId)!.push(p);
      }

      await putEntries([...groups].map(([gameId, group]) => ({
        kind: "snapshots", gameId, id: `review:${gameId}`, data: reviewQueue(group, this.state.settings.budget,
          Math.random, (id) => this.state.results.get(id)?.history?.nearestCluster),
      })));
    });
  }

  finish(photos: PhotoRecord[]) {
    return this.run("Complete review", async () => {
      const games = new Set(photos.flatMap((p) => this.state.corpus.frames.get(p.learningId ?? "")?.gameId ?? []));
      if (!games.size) throw new Error("Index the current game before completing review.");
      await Promise.all(this.writes);
      await putEntries([...games].map((gameId) => ({
        kind: "snapshots", gameId, id: `completed:${gameId}`, data: new Date().toISOString(),
      })));
    });
  }

  train(algorithm: Variant, split: EvaluationSplit, repeat?: PersonalModel) {
    return this.run("Train", async (signal) => {
      await this.refresh();
      const { corpus } = this.state;
      let samples = corpus.trainingSet();
      if (!repeat && !samples.length) throw new Error("Complete a game in Review before training.");
      if (repeat) {
        const entry = (await readEntries()).find((e) =>
          e.kind === "snapshots" && e.id === `training:${repeat.datasetFingerprint}`);
        if (!entry) throw new Error("Training snapshot not found in this library.");
        samples = entry.data as typeof samples;
        if (await fingerprint(samples, signal) !== repeat.datasetFingerprint) throw new Error("Training snapshot changed.");
      }
      const entries = await candidate(samples, algorithm, split, corpus.models.find((m) => m.status === "active")?.id,
        signal, (n) => this.update({ progress: n ? `Training ${Math.round(n * 100)}%` : "Evaluating held-out games" }),
        repeat?.parameters.seed);
      await putEntries(entries);
    });
  }

  lifecycle(id: string, status: PersonalModel["status"]) {
    return this.run("Change model", async () => {
      await putEntries(changeStatus(this.state.corpus.models, id, status).map(modelEntry));
    });
  }

  importModel(file: File) {
    return this.run("Import model", async () => {
      const model: unknown = JSON.parse(await file.text());
      if (!compatible(model)) throw new Error("Incompatible model or feature version.");
      if (this.state.corpus.models.some((m) => m.id === model.id)) throw new Error("Model already registered.");
      await putEntries([modelEntry({ ...model, status: "candidate" })]);
    });
  }
}
