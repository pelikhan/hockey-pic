import type { TrainingSample } from "./contracts";
import { affinity, buildIndex, predict, train } from "./engine";

export type EvaluationSplit = "game" | "chronological" | "rink" | "team";
const methods = ["deterministic", "historical", "numerical", "visual", "combined", "frozen"] as const;
type Method = typeof methods[number];
type Metrics = Record<string, number>;
type Comparisons = Record<Method, Metrics>;
type Scores = Partial<ReturnType<typeof predict>>;
type Row = { sample: TrainingSample; scores: Record<Method, Scores> };
type Fold = { trainingGames: string[]; evaluationGames: string[] };

export interface EvaluationReport {
  split: EvaluationSplit;
  seed: number;
  folds: Fold[];
  evaluationGames: string[];
  excludedGames: string[];
  metrics: Metrics;
  comparisons: Comparisons;
  byGame: Record<string, Comparisons>;
  byStage: Record<string, Comparisons>;
  bySource: Record<string, Comparisons>;
  /** Combined minus deterministic, paired bootstrap over held-out games (95%). */
  uncertainty: Record<string, { games: number; delta: number; lower: number; upper: number }>;
  examples: { gameId: string; photoId: string; reason: string; baselineRank: number; combinedRank: number }[];
  warnings: string[];
}

function group<T>(items: T[], key: (item: T) => string) {
  const groups = new Map<string, T[]>();
  for (const item of items) {
    const id = key(item);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id)!.push(item);
  }
  return groups;
}

function random(seed: number) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 2 ** 32;
  };
}

function partition(samples: TrainingSample[], split: EvaluationSplit) {
  const games = group(samples, sample => sample.gameId);
  const excludedGames: string[] = [];
  const eligible: { gameId: string; key: string; start: number; end: number }[] = [];
  for (const gameId of [...games.keys()].sort()) {
    const rows = games.get(gameId)!;
    let key = gameId;
    let start = Infinity, end = -Infinity;
    if (split === "chronological") {
      for (const { capturedAt } of rows) {
        if (capturedAt !== undefined && Number.isFinite(capturedAt)) {
          start = Math.min(start, capturedAt);
          end = Math.max(end, capturedAt);
        }
      }
      if (start === Infinity) key = "";
    } else if (split !== "game") {
      const values = new Set(rows.map(row => row[split]?.trim().toLowerCase()).filter(Boolean));
      key = values.size === 1 ? [...values][0]! : "";
    }
    if (!key || !gameId) excludedGames.push(gameId);
    else eligible.push({ gameId, key, start, end });
  }

  const folds: Fold[] = [];
  if (split === "chronological") {
    // Never cut through games with overlapping capture intervals.
    eligible.sort((a, b) => a.start - b.start);
    let end = -Infinity, cut = 0;
    const target = Math.floor(eligible.length * 0.8);
    for (let i = 1; i < eligible.length; i++) {
      end = Math.max(end, eligible[i - 1].end);
      if (end < eligible[i].start && (!cut || Math.abs(i - target) < Math.abs(cut - target))) cut = i;
    }
    if (cut) {
      folds.push({
        trainingGames: eligible.slice(0, cut).map(game => game.gameId),
        evaluationGames: eligible.slice(cut).map(game => game.gameId),
      });
    }
  } else {
    const groups = group(eligible, game => game.key);
    if (groups.size >= 2) {
      for (const [key, heldOut] of groups) folds.push({
        trainingGames: eligible.filter(game => game.key !== key).map(game => game.gameId),
        evaluationGames: heldOut.map(game => game.gameId),
      });
    }
  }
  const evaluationGames = folds.flatMap(fold => fold.evaluationGames);
  if (!evaluationGames.length) excludedGames.push(...eligible.map(game => game.gameId));
  return { folds, evaluationGames, excludedGames };
}

const scaled = (score?: number) => score === undefined ? {} : { editorialPreference: score / 100 };

function scoreRows(training: TrainingSample[], evaluation: TrainingSample[], seed: number): Row[] {
  const index = buildIndex(training);
  const numerical = train(training, "numerical", seed);
  const visual = train(training, "visual", seed);
  const combined = train(training, "combined", seed);
  return evaluation.map(sample => {
    const { features } = sample;
    const match = affinity(index, features);
    const similarity = match?.playerSimilarity === undefined ? match?.fullFrameSimilarity
      : (match.playerSimilarity + match.fullFrameSimilarity) / 2;
    return {
      sample,
      scores: {
        deterministic: scaled(sample.baseline),
        frozen: scaled(sample.frozenScore),
        historical: { editorialPreference: similarity },
        numerical: predict(numerical, features),
        visual: predict(visual, features),
        combined: predict(combined, features),
      },
    };
  });
}

function rank(rows: Row[], method: Method) {
  const score = (row: Row) => row.scores[method].editorialPreference!;
  return rows.filter(row => Number.isFinite(score(row)))
    .sort((a, b) => score(b) - score(a) || a.sample.photoId.localeCompare(b.sample.photoId));
}

function burstMetrics(rows: Row[], method: Method, result: Metrics) {
  const score = (row: Row) => row.scores[method].burstPreference ?? row.scores[method].editorialPreference;
  let wins = 0, topThree = 0, total = 0, pairs = 0, correct = 0;
  for (const [id, burst] of group(rows, row => row.sample.burstId ?? "")) {
    if (!id || burst.length < 2) continue;
    const photos = new Map(burst.map(row => [row.sample.photoId, row]));
    const preferred = new Set<Row>(), alternatives = new Set<Row>();
    for (const row of burst) {
      for (const pair of row.sample.pairs ?? []) {
        const other = photos.get(pair.alternativePhotoId);
        if (!other || other === row || pair.tie || pair.weight <= 0) continue;
        preferred.add(row);
        alternatives.add(other);
        const a = score(row), b = score(other);
        if (a === undefined || b === undefined) continue;
        pairs += pair.weight;
        correct += pair.weight * (a === b ? 0.5 : Number(a > b));
      }
    }
    const candidates = [...new Set([...preferred, ...alternatives])];
    const winners = candidates.filter(row => preferred.has(row) && !alternatives.has(row));
    if (!winners.length || candidates.some(row => score(row) === undefined)) continue;
    const best = Math.max(...candidates.map(row => score(row)!));
    const top = candidates.filter(row => score(row) === best);
    wins += top.filter(row => winners.includes(row)).length / top.length;
    const winnerScore = Math.max(...winners.map(row => score(row)!));
    const higher = candidates.filter(row => score(row)! > winnerScore).length;
    const tied = candidates.filter(row => score(row) === winnerScore).length;
    topThree += Math.max(0, Math.min(1, (3 - higher) / tied));
    total++;
  }
  result.judgedBursts = total;
  if (total) result.burstWinnerAgreement = wins / total;
  if (total) result.burstTop3Agreement = topThree / total;
  if (pairs) result.pairwiseAccuracy = correct / pairs;
}

function measure(rows: Row[], method: Method): Metrics {
  const ranked = rank(rows, method);
  const known = (row: Row) => row.sample.editorial !== undefined;
  const keep = (row: Row) => row.sample.editorial !== undefined && row.sample.editorial >= 0.5;
  const exceptional = (row: Row) => row.sample.exceptional === 1;
  const reviewed = rows.filter(known);
  const positives = reviewed.filter(keep).length;
  const exceptionalCount = rows.filter(exceptional).length;
  const result: Metrics = {
    photos: rows.length, reviewed: reviewed.length, unknown: rows.length - reviewed.length,
    positives, scored: ranked.length, coverage: ranked.length / rows.length,
    reviewCoverage: reviewed.length / rows.length,
    embeddingCoverage: rows.filter(row => row.sample.features.fullFrameEmbedding?.length).length / rows.length,
  };
  for (const k of [10, 50, 100, 200, 500, 1000]) {
    const top = ranked.slice(0, k);
    if (!top.length) break;
    const labeled = top.filter(known);
    const hits = labeled.filter(keep).length;
    result[`unknownRateAt${k}`] = 1 - labeled.length / top.length;
    if (positives) result[`recallAt${k}`] = hits / positives;
    if (labeled.length && reviewed.length > positives) result[`precisionAt${k}`] = hits / labeled.length;
    if (k === 200) {
      if (exceptionalCount) result.exceptionalRecallAt200 = top.filter(exceptional).length / exceptionalCount;
      const bursts = top.flatMap(row => row.sample.burstId ? [row.sample.burstId] : []);
      if (bursts.length) result.duplicateRate = 1 - new Set(bursts).size / bursts.length;
    }
  }
  // Rank discrimination is only identifiable among explicitly judged alternatives.
  const labeled = ranked.filter(known);
  const hits = labeled.filter(keep).length;
  if (hits && hits < labeled.length) {
    let found = 0, precision = 0, gain = 0, ideal = 0;
    labeled.forEach((row, i) => {
      if (keep(row)) {
        precision += ++found / (i + 1);
        gain += 1 / Math.log2(i + 2);
        ideal += 1 / Math.log2(found + 1);
      }
    });
    result.averagePrecision = precision / hits;
    result.ndcg = gain / ideal;
  }
  for (const [target, head] of [
    ["technical", "technicalQuality"], ["editorial", "editorialPreference"], ["exceptional", "exceptionalProbability"],
  ] as const) {
    // Similarities and pipeline scores are not probabilities.
    if (method === "historical" || method === "deterministic" || method === "frozen") break;
    let error = 0, count = 0;
    for (const row of rows) {
      const actual = row.sample[target], predicted = row.scores[method][head];
      if (actual !== undefined && predicted !== undefined) {
        error += (actual - predicted) ** 2;
        count++;
      }
    }
    if (count) result[`${target}Brier`] = error / count;
  }
  burstMetrics(rows, method, result);
  return result;
}

function compare(rows: Row[]): Comparisons {
  return Object.fromEntries(methods.map(method => [method, measure(rows, method)])) as Comparisons;
}

// Pool raw support, but give each game with an observable metric one vote.
function aggregate(games: Comparisons[]): Comparisons {
  const counts = new Set(["photos", "reviewed", "unknown", "positives", "scored", "judgedBursts"]);
  return Object.fromEntries(methods.map(method => {
    const result: Metrics = {}, support: Metrics = {};
    for (const game of games) {
      for (const [metric, value] of Object.entries(game[method])) {
        result[metric] = (result[metric] ?? 0) + value;
        support[metric] = (support[metric] ?? 0) + 1;
      }
    }
    for (const key of Object.keys(result)) if (!counts.has(key)) result[key] /= support[key];
    return [method, result];
  })) as Comparisons;
}

function intervals(games: Comparisons[], seed: number): EvaluationReport["uncertainty"] {
  const result: EvaluationReport["uncertainty"] = {};
  for (const metric of ["precisionAt200", "recallAt200", "recallAt500", "recallAt1000",
    "exceptionalRecallAt200", "averagePrecision", "ndcg", "burstWinnerAgreement", "burstTop3Agreement"]) {
    const deltas = games.map(game => game.combined[metric] - game.deterministic[metric]).filter(Number.isFinite);
    const n = deltas.length;
    if (n < 3) continue;
    const next = random(seed);
    const means = Array.from({ length: 1000 }, () => {
      let sum = 0;
      for (let i = 0; i < n; i++) sum += deltas[Math.floor(next() * n)];
      return sum / n;
    }).sort((a, b) => a - b);
    result[metric] = { games: n, delta: deltas.reduce((a, b) => a + b) / n, lower: means[24], upper: means[974] };
  }
  return result;
}

/** Hold out whole groups before fitting any model, scaler or historical index. */
export function evaluate(samples: TrainingSample[], split: EvaluationSplit, seed: number): EvaluationReport {
  const partitioned = partition(samples, split);
  const { folds, evaluationGames, excludedGames } = partitioned;
  const samplesByGame = group(samples, sample => sample.gameId);
  const gameRows = (id: string) => samplesByGame.get(id)!;
  const warnings: string[] = [];
  if (!evaluationGames.length) warnings.push("Insufficient independent groups for this split. No held-out evaluation.");
  else if (excludedGames.length) warnings.push("Games with missing or conflicting split metadata were excluded.");
  const rows = folds.flatMap(fold => {
    const test = fold.evaluationGames.flatMap(gameRows);
    const heldOut = new Set(test.map(row => row.photoId));
    const training = fold.trainingGames.flatMap(gameRows).filter(row => !heldOut.has(row.photoId));
    return scoreRows(training, test, seed);
  });
  const grouped = (items: Row[]) => group(items, row => row.sample.gameId);
  const byGame = Object.fromEntries([...grouped(rows)].map(([id, items]) => [id, compare(items)]));
  const games = Object.values(byGame);
  const comparisons = aggregate(games);
  if (!games.length && samples.some(row => Number.isFinite(row.frozenScore))) {
    const observed: Row[] = samples.map(sample => ({
      sample,
      scores: { numerical: {}, visual: {}, combined: {}, historical: {}, deterministic: {}, frozen: scaled(sample.frozenScore) },
    }));
    comparisons.frozen = aggregate([...grouped(observed).values()].map(compare)).frozen;
    warnings.push("Frozen scores are compared with observed decisions only, not held-out predictions.");
  }
  const metrics = comparisons.combined;
  if (games.length && games.length < 3) warnings.push("Too few held-out games for paired uncertainty intervals.");
  if (games.length && !metrics.scored) warnings.push("No supported combined editorial predictions for the held-out games.");
  if (games.length && !games.some(({ combined }) => combined.positives && combined.positives < combined.reviewed)) {
    warnings.push("No two-class editorial evaluation. Unknowns are not rejects.");
  }
  const slices = (key: (row: Row) => string) => Object.fromEntries(
    [...group(rows, key)].map(([id, items]) => [id, aggregate([...grouped(items).values()].map(compare))]),
  );
  const examples: EvaluationReport["examples"] = [];
  for (const items of grouped(rows).values()) {
    const ranks = new Map(rank(items, "deterministic").map((row, i) => [row, i + 1]));
    rank(items, "combined").forEach((row, i) => {
      const baselineRank = ranks.get(row), combinedRank = i + 1;
      const { gameId, photoId, editorial } = row.sample;
      if (!baselineRank || baselineRank === combinedRank || editorial === undefined) return;
      const movedUp = combinedRank < baselineRank;
      const reason = `${editorial >= 0.5 ? "Keep" : "Reject"} moved ${movedUp ? "up" : "down"}`;
      examples.push({ gameId, photoId, reason, baselineRank, combinedRank });
    });
  }
  const magnitude = (example: EvaluationReport["examples"][number]) => Math.abs(example.baselineRank - example.combinedRank);
  return {
    split, seed, ...partitioned, metrics, comparisons, byGame, warnings,
    byStage: slices(row => row.sample.stage ?? "unknown"),
    bySource: slices(row => row.sample.features.provenance.editedDerivative ? "edited" : "original"),
    uncertainty: intervals(games, seed),
    examples: examples.sort((a, b) => magnitude(b) - magnitude(a)).slice(0, 20),
  };
}
