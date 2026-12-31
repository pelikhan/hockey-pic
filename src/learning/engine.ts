import type { PhotoFeatures, TrainingSample } from "./contracts";
import type { evaluate } from "./evaluate";
import { dot, featureSpace, unit } from "./learningVectors";

export { affinity, buildIndex } from "./historicalIndex";

export type Variant = "numerical" | "visual" | "combined";
const HEADS = ["technicalQuality", "editorialPreference", "exceptionalProbability", "burstPreference"] as const;
type Head = typeof HEADS[number];
type Prediction = Partial<Record<Head, number>> & { confidence: number };

interface Layout {
  space: string;
  mean: number[];
  scale: number[];
  frame: number;
  player: number;
}

export interface LinearModel {
  variant: Variant;
  seed: number;
  layout: Layout;
  heads: Partial<Record<Head, { bias: number; weights: number[]; support: number; loss: number }>>;
}

function record(value: unknown): value is Record<string, unknown> {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function coefficients(values: unknown): values is number[] {
  if (!Array.isArray(values)) return false;
  for (const value of values) if (!Number.isFinite(value)) return false;
  return true;
}

export function isLinearModel(value: unknown): value is LinearModel {
  if (!record(value) || !record(value.layout) || !record(value.heads)) return false;
  const { variant, seed, layout, heads } = value;
  if (variant !== "numerical" && variant !== "visual" && variant !== "combined") return false;
  if (!Number.isSafeInteger(seed)) return false;
  const { frame, player, mean, scale, space } = layout;
  const dimension = (n: unknown): n is number =>
    typeof n === "number" && Number.isInteger(n) && n >= 0 && n <= 16384;
  if (!dimension(frame) || !dimension(player) || !coefficients(mean) || !dimension(mean.length) ||
      !coefficients(scale) || scale.length !== mean.length || !scale.every(positive)) return false;
  if ((variant === "numerical" && (frame || player)) || (variant === "visual" && mean.length)) return false;
  const width = frame + player + 2 * mean.length;
  if (typeof space !== "string" || (width && !space)) return false;
  if (space) {
    try {
      const versions: unknown = JSON.parse(space);
      if (!Array.isArray(versions) || versions.length !== 3 || !versions.every(v => typeof v === "string" && v)) return false;
    } catch {
      return false;
    }
  }
  return Object.entries(heads).every(([name, head]) =>
    HEADS.some(key => name === key) && record(head) && Number.isFinite(head.bias) &&
    (name !== "burstPreference" || head.bias === 0) &&
    typeof head.support === "number" && positive(head.support) && Number.isFinite(head.loss) &&
    width > 0 && coefficients(head.weights) && head.weights.length === width);
}

function mode<T>(values: T[]) {
  const counts = new Map<T, number>();
  let largest = 0;
  let best: T | undefined;
  for (const value of values) {
    const count = (counts.get(value) ?? 0) + 1;
    counts.set(value, count);
    if (count > largest) {
      best = value;
      largest = count;
    }
  }
  return best;
}

function observed(features: PhotoFeatures, i: number) {
  return !features.missingFeatures[i] && Number.isFinite(features.numericalFeatures[i]);
}

function fitLayout(rows: PhotoFeatures[], variant: Variant): Layout {
  const space = mode(rows.map(featureSpace)) ?? "";
  const compatible = rows.filter((row) => featureSpace(row) === space);
  const n = variant === "visual" ? 0 : mode(compatible.map((row) => row.numericalFeatures.length)) ?? 0;
  const mean = new Array<number>(n).fill(0);
  const count = new Array<number>(n).fill(0);
  const variance = new Array<number>(n).fill(0);
  for (const row of compatible) {
    if (row.provenance.editedDerivative || row.numericalFeatures.length !== n) continue;
    for (let i = 0; i < n; i++) {
      if (!observed(row, i)) continue;
      const delta = row.numericalFeatures[i] - mean[i];
      mean[i] += delta / ++count[i];
      variance[i] += delta * (row.numericalFeatures[i] - mean[i]);
    }
  }
  const scale = variance.map((sum, i) => sum > 0 ? Math.sqrt(sum / count[i]) : 1);
  const dimension = (key: "fullFrameEmbedding" | "playerEmbedding") => variant === "numerical" ? 0
    : mode(compatible.map((row) => row[key]?.length ?? 0).filter(Boolean)) ?? 0;
  return { space, mean, scale, frame: dimension("fullFrameEmbedding"), player: dimension("playerEmbedding") };
}

function encode(layout: Layout, features: PhotoFeatures, visualOnly = false) {
  if (featureSpace(features) !== layout.space) return;
  const { mean, scale, frame, player } = layout;
  const n = mean.length;
  const vector = new Float32Array(2 * n + frame + player);
  let measurements = 0;
  // Mean-impute missing measurements and keep their masks. Scale the numerical
  // block so that its typical length is comparable to a unit embedding.
  for (let i = 0; !visualOnly && i < n; i++) {
    if (features.numericalFeatures.length === n && observed(features, i)) {
      const z = (features.numericalFeatures[i] - mean[i]) / scale[i];
      vector[i] = Math.max(-4, Math.min(4, z)) / Math.sqrt(n);
      measurements++;
    } else {
      vector[n + i] = 1 / Math.sqrt(n);
    }
  }
  const full = frame && features.fullFrameEmbedding?.length === frame && unit(features.fullFrameEmbedding);
  const crop = player && features.playerEmbedding?.length === player && unit(features.playerEmbedding);
  if (full) vector.set(full, 2 * n);
  if (crop) vector.set(crop, 2 * n + frame);
  const available = (n ? measurements / n : 0) + Number(!!full) + Number(!!crop);
  if (!available) return;
  return { vector, coverage: available / (Number(!!n) + Number(!!frame) + Number(!!player)) };
}

interface Example {
  x: Float32Array;
  y: number;
  weight: number;
}

function positive(weight: number) {
  return Number.isFinite(weight) && weight > 0;
}

function makeExamples(samples: TrainingSample[], layout: Layout) {
  const rows: Record<Head, Example[]> = {
    technicalQuality: [], editorialPreference: [], exceptionalProbability: [], burstPreference: [],
  };
  const vectors = new Map<string, Float32Array>();
  const key = (row: TrainingSample, photoId = row.photoId) => JSON.stringify([row.gameId, row.burstId, photoId]);
  for (const row of samples) {
    // Don't let edits or missing camera metadata identify historical positives.
    const x = encode(layout, row.features, row.historical && row.features.provenance.editedDerivative)?.vector;
    if (!x) continue;
    vectors.set(key(row), x);
    if (!positive(row.weight)) continue;
    const add = (head: Head, y?: number) => {
      if (y != null && y >= 0 && y <= 1) rows[head].push({ x, y, weight: row.weight });
    };
    add("editorialPreference", row.editorial);
    add("technicalQuality", row.technical);
    add("exceptionalProbability", row.exceptional);
  }

  const bursts = new Map<string, Example[]>();
  for (const row of samples) {
    if (!row.burstId || !row.pairs?.length) continue;
    const winner = vectors.get(key(row));
    if (!winner) continue;
    const burst = JSON.stringify([row.gameId, row.burstId]);
    for (const pair of row.pairs) {
      const loser = vectors.get(key(row, pair.alternativePhotoId));
      if (!loser || loser === winner || !positive(pair.weight)) continue;
      const x = winner.map((value, i) => value - loser[i]);
      const group = bursts.get(burst) ?? [];
      group.push({ x, y: pair.tie ? 0.5 : 1, weight: pair.weight });
      bursts.set(burst, group);
    }
  }
  // Each play has one vote, regardless of how many alternatives it contains.
  for (const group of bursts.values()) {
    const total = group.reduce((sum, row) => sum + row.weight, 0);
    for (const row of group) rows.burstPreference.push({ ...row, weight: row.weight / total });
  }
  return rows;
}

function sigmoid(value: number) {
  return 1 / (1 + Math.exp(-value));
}

const EPOCHS = 24;

// Weighted logistic loss, with L2 on slopes only. On pair differences the
// intercept cancels; scoring a single photo returns its relative utility.
function fit(examples: Example[], pairwise: boolean, seed: number, step: () => void) {
  if (!examples.length || (!pairwise && examples.every(({ y }) => y === examples[0].y))) return;
  const support = examples.reduce((sum, row) => sum + row.weight, 0);
  if (!positive(support)) return;
  if (!pairwise) {
    // Balance observed classes without changing their total support or treating
    // a missing label as a negative. Preserve relative trust within each class.
    const positives = examples.reduce((sum, row) => sum + row.weight * row.y, 0);
    if (positives > 0 && positives < support) {
      for (const row of examples) {
        row.weight *= 0.5 * support * (row.y / positives + (1 - row.y) / (support - positives));
      }
    }
  }
  const weights = new Array<number>(examples[0].x.length).fill(0);
  const gradient = new Float64Array(weights.length);
  let bias = 0;
  // Keep a complete weighted batch for pairs: splitting one long burst over
  // independent updates can otherwise overwhelm a contradictory short one.
  const batchSize = pairwise ? examples.length : Math.min(32, examples.length);
  for (let epoch = 0; epoch < EPOCHS; epoch++) {
    for (let i = examples.length - 1; i > 0; i--) {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      const j = Math.floor((seed / 2 ** 32) * (i + 1));
      [examples[i], examples[j]] = [examples[j], examples[i]];
    }
    const rate = 1 / (1 + epoch / 8);
    for (let start = 0; start < examples.length; start += batchSize) {
      gradient.fill(0);
      let intercept = 0;
      const end = Math.min(start + batchSize, examples.length);
      for (let i = start; i < end; i++) {
        const { x, y, weight } = examples[i];
        const error = (sigmoid(dot(weights, x) + bias) - y) * (weight / support) * examples.length / batchSize;
        intercept += error;
        for (let j = 0; j < x.length; j++) gradient[j] += error * x[j];
      }
      for (let j = 0; j < weights.length; j++) weights[j] -= rate * (gradient[j] + 0.01 * weights[j]);
      if (!pairwise) bias -= rate * intercept;
    }
    step();
  }
  const loss = examples.reduce((sum, { x, weight, y }) => {
    const z = dot(weights, x) + bias;
    return sum + weight * (Math.max(0, z) - z * y + Math.log1p(Math.exp(-Math.abs(z))));
  }, 0) / support;
  return { bias, weights, support, loss };
}

export function train(
  samples: TrainingSample[], variant: Variant, seed: number, onProgress?: (progress: number) => void,
): LinearModel {
  onProgress?.(0);
  const alternatives = new Set(samples.flatMap(row => row.pairs?.map(pair => pair.alternativePhotoId) ?? []));
  const labeled = samples.filter(row => row.pairs?.length || alternatives.has(row.photoId) ||
    (positive(row.weight) && [row.editorial, row.technical, row.exceptional].some(Number.isFinite)));
  const layout = fitLayout(labeled.map((row) => row.features), variant);
  const examples = makeExamples(labeled, layout);
  const heads: LinearModel["heads"] = {};
  HEADS.forEach((name, i) => {
    let epoch = 0;
    const head = fit(examples[name], name === "burstPreference", seed,
      () => onProgress?.((i + ++epoch / EPOCHS) / HEADS.length));
    if (head) heads[name] = head;
    else onProgress?.((i + 1) / HEADS.length);
  });
  return { variant, seed, layout, heads };
}

export function predict(model: LinearModel, features: PhotoFeatures): Prediction {
  const prediction: Prediction = { confidence: 0 };
  const encoded = encode(model.layout, features);
  if (!encoded) return prediction;
  for (const name of HEADS) {
    const head = model.heads[name];
    if (!head || head.weights.length !== encoded.vector.length) continue;
    const score = dot(head.weights, encoded.vector) + head.bias;
    if (!Number.isFinite(score)) continue;
    prediction[name] = sigmoid(score);
    prediction.confidence = Math.max(prediction.confidence, encoded.coverage * head.support / (head.support + 20));
  }
  return prediction;
}

export interface TrainingRequest {
  samples: TrainingSample[];
  variant: Variant;
  seed: number;
  split: "game" | "chronological" | "rink" | "team";
}

type Result = { model: LinearModel; evaluation: ReturnType<typeof evaluate> };

export async function trainAsync(
  samples: TrainingSample[], variant: Variant, seed: number, split: TrainingRequest["split"],
  signal: AbortSignal, onProgress: (progress: number) => void,
): Promise<Result> {
  signal.throwIfAborted();
  const worker = new Worker(new URL("../workers/trainingWorker.ts", import.meta.url), { type: "module" });
  let abort: (() => void) | undefined;
  try {
    return await new Promise<Result>((resolve, reject) => {
      abort = () => reject(signal.reason);
      signal.addEventListener("abort", abort, { once: true });
      worker.onerror = (event) => reject(new Error(event.message || "Training worker failed"));
      worker.onmessageerror = () => reject(new Error("Cannot read training result"));
      worker.onmessage = ({ data }: MessageEvent<Result | { progress: number } | { error: string }>) => {
        try {
          if ("error" in data) reject(new Error(data.error));
          else if ("progress" in data) onProgress(data.progress);
          else resolve(data);
        } catch (error) {
          reject(error);
        }
      };
      worker.postMessage({ samples, variant, seed, split } satisfies TrainingRequest);
    });
  } finally {
    if (abort) signal.removeEventListener("abort", abort);
    worker.terminate();
  }
}
