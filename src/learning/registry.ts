import type { TrainingSample } from "./contracts";
import { isLinearModel, trainAsync, type LinearModel, type Variant } from "./engine";
import type { EvaluationReport, EvaluationSplit } from "./evaluate";
import { ENCODER_ID, FEATURE_VERSION, NUMERICAL_FEATURE_NAMES, PREPROCESSING_VERSION } from "./features";
import type { LibraryEntry } from "./library";
import { BLEND_VERSION } from "./ranking";

export interface PersonalModel {
  id: string;
  createdAt: string;
  parentModelId?: string;
  algorithm: Variant;
  algorithmVersion: string;
  featureVersion: string;
  encoderId: string;
  datasetFingerprint: string;
  trainingGames: string[];
  evaluationGames: string[];
  positiveCount: number;
  negativeCount: number;
  pairwiseCount: number;
  parameters: Record<string, number>;
  metrics: Record<string, number>;
  status: "candidate" | "shadow" | "active" | "retired";
  split: EvaluationSplit;
  model: LinearModel;
}

const VERSION = `linear-v1/${BLEND_VERSION}`;

export function compatible(value: unknown): value is PersonalModel {
  if (!value || typeof value !== "object") return false;
  const m = value as Partial<PersonalModel>;
  return m.algorithmVersion === VERSION && m.featureVersion === FEATURE_VERSION &&
    m.encoderId === ENCODER_ID && typeof m.id === "string" && !!m.id &&
    typeof m.createdAt === "string" && typeof m.datasetFingerprint === "string" &&
    Array.isArray(m.trainingGames) && Array.isArray(m.evaluationGames) &&
    m.trainingGames.every((id) => typeof id === "string") &&
    m.evaluationGames.every((id) => typeof id === "string") &&
    ["numerical", "visual", "combined"].includes(m.algorithm ?? "") &&
    ["game", "rink", "team", "chronological"].includes(m.split ?? "") &&
    !!m.metrics && Number.isFinite(m.parameters?.seed) && isLinearModel(m.model) &&
    m.algorithm === m.model.variant && m.model.seed === m.parameters?.seed &&
    m.model.layout.space === JSON.stringify([FEATURE_VERSION, ENCODER_ID, PREPROCESSING_VERSION]) &&
    (m.algorithm === "visual" || m.model.layout.mean.length === NUMERICAL_FEATURE_NAMES.length) &&
    [m.model.layout.frame, m.model.layout.player].every((n) => n === 0 || n === 768) &&
    !!Object.keys(m.model.heads).length;
}

export function modelEntry(model: PersonalModel): LibraryEntry {
  return { kind: "models", id: model.id, data: model };
}

export function changeStatus(
  models: PersonalModel[], id: string, status: PersonalModel["status"],
): PersonalModel[] {
  if (status !== "retired" && !compatible(models.find((m) => m.id === id))) throw new Error("Missing or incompatible model.");
  return models.map((m) => {
    if (m.id === id) return { ...m, status };
    if (m.status === status && (status === "active" || status === "shadow")) {
      return { ...m, status: "retired" };
    }
    return m;
  });
}

async function digest(value: unknown) {
  const bytes = new TextEncoder().encode(JSON.stringify(value, (_, field) => {
    if (ArrayBuffer.isView(field)) return Array.from(new Uint8Array(field.buffer, field.byteOffset, field.byteLength));
    if (!field || typeof field !== "object" || Array.isArray(field)) return field;
    return Object.fromEntries(Object.keys(field).sort().map((k) => [k, field[k]]));
  }));
  const hash = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(hash), (n) => n.toString(16).padStart(2, "0")).join("");
}

/** Hash in bounded batches so a large game never needs one giant JSON string. */
export async function fingerprint(samples: TrainingSample[], signal: AbortSignal) {
  const chunks: string[] = [];
  for (let i = 0; i < samples.length; i += 64) {
    signal.throwIfAborted();
    chunks.push(await digest(samples.slice(i, i + 64)));
  }
  return digest(chunks);
}

export async function candidate(
  samples: TrainingSample[], algorithm: Variant, split: EvaluationSplit,
  parentModelId: string | undefined, signal: AbortSignal, progress: (fraction: number) => void,
  seed = 731,
): Promise<LibraryEntry[]> {
  const datasetFingerprint = await fingerprint(samples, signal);
  const { model, evaluation } = await trainAsync(samples, algorithm, seed, split, signal, progress);
  signal.throwIfAborted();
  const id = crypto.randomUUID();
  const manifest: PersonalModel = {
    createdAt: new Date().toISOString(), id, parentModelId, algorithm, algorithmVersion: VERSION,
    featureVersion: FEATURE_VERSION, encoderId: ENCODER_ID, datasetFingerprint,
    trainingGames: [...new Set(samples.filter((s) => s.editorial != null || s.technical != null ||
      s.exceptional != null || s.pairs?.length).map((s) => s.gameId))].sort(),
    evaluationGames: evaluation.evaluationGames,
    positiveCount: samples.filter((s) => s.editorial === 1).length,
    negativeCount: samples.filter((s) => s.editorial === 0).length,
    pairwiseCount: samples.reduce((n, s) => n + (s.pairs?.length ?? 0), 0),
    parameters: { seed }, metrics: evaluation.comparisons[algorithm], split, status: "candidate", model,
  };
  if (!compatible(manifest)) throw new Error("Need contrasting labels or burst comparisons with compatible features.");
  return [
    { kind: "snapshots", id: `training:${datasetFingerprint}`, data: samples },
    { kind: "evaluations", id, data: evaluation },
    modelEntry(manifest),
  ];
}

export function reports(entries: LibraryEntry[]) {
  const results = new Map<string, EvaluationReport>();
  for (const e of entries) if (e.kind === "evaluations") results.set(e.id, e.data as EvaluationReport);
  return results;
}
