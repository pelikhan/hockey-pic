import type { PhotoRecord } from "../types";
import type { HistoricalAffinity, PersonalizedPrediction } from "./contracts";

export const BLEND_VERSION = "quality-v1";
export const MAX_ADJUSTMENT = 8;

export function combinePrediction(
  modelId: string,
  learned: Pick<PersonalizedPrediction, "technicalQuality" | "editorialPreference" |
    "exceptionalProbability" | "burstPreference" | "confidence"> | undefined,
  history: HistoricalAffinity | undefined,
  useBurst: boolean,
): PersonalizedPrediction {
  const similarity = history && (history.fullFrameSimilarity +
    (history.playerSimilarity ?? history.fullFrameSimilarity)) / 2;
  const bonus = 4 * Math.max(0, similarity ?? 0) * (history?.confidence ?? 0);
  const confidence = learned?.confidence ?? 0;
  const adjustment = confidence * (
    10 * ((learned?.editorialPreference ?? 0.5) - 0.5) +
    3 * ((learned?.technicalQuality ?? 0.5) - 0.5) +
    2 * (learned?.exceptionalProbability ?? 0) +
    (useBurst ? 3 * ((learned?.burstPreference ?? 0.5) - 0.5) : 0)
  );
  return {
    modelId, ...learned, historicalAffinity: similarity,
    confidence: Math.max(confidence, history?.confidence ?? 0),
    novelty: history?.novelty ?? 0,
    contribution: Math.min(MAX_ADJUSTMENT, Math.max(-MAX_ADJUSTMENT, adjustment + bonus)),
  };
}

export function adjustedScore(score: number, contribution: number, strength: number) {
  if (score < 25 || !Number.isFinite(contribution) || !Number.isFinite(strength)) return score;
  const delta = Math.max(0, Math.min(1, strength)) *
    Math.min(MAX_ADJUSTMENT, Math.max(-MAX_ADJUSTMENT, contribution));
  return Math.round(100 * Math.max(25, Math.min(100, score + delta))) / 100;
}

export interface ReviewItem {
  photoId: string;
  strategy: "audit" | "uncertain" | "disagreement" | "burst" | "novel";
  probability?: number;
  order: number;
  modelVersion?: string;
}

export const DEFAULT_BUDGET = { audit: 10, uncertain: 20, disagreement: 15, burst: 15, novel: 10 };

/** Draw the audit first, independently of the model, without replacement. */
export function reviewQueue(
  photos: PhotoRecord[], budget: typeof DEFAULT_BUDGET, random = Math.random,
  cluster?: (id: string) => string | undefined,
): ReviewItem[] {
  const pool = photos.filter((p) => p.learningId && p.operatorDecision === "auto" && p.layer1);
  const used = new Set<string>();
  const result: ReviewItem[] = [];
  const take = (strategy: ReviewItem["strategy"], candidates: PhotoRecord[], probability?: number) => {
    let remaining = budget[strategy];
    for (const p of candidates) {
      if (remaining <= 0) break;
      if (used.has(p.learningId!)) continue;
      used.add(p.learningId!);
      result.push({ photoId: p.learningId!, strategy, probability, order: result.length + 1,
        modelVersion: p.personalization?.prediction.modelId });
      remaining--;
    }
  };
  const rejected = pool.filter((p) => !p.selectedForGame);
  for (let i = rejected.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [rejected[i], rejected[j]] = [rejected[j], rejected[i]];
  }
  if (rejected.length) take("audit", rejected, Math.min(1, budget.audit / rejected.length));
  const predicted = pool.filter((p) => p.personalization);
  const uncertainty = (p: PhotoRecord) => Math.abs(p.personalization!.prediction.editorialPreference! - 0.5);
  take("uncertain", predicted.filter((p) => p.personalization!.prediction.editorialPreference != null)
    .sort((a, b) => uncertainty(a) - uncertainty(b)));
  const difference = (p: PhotoRecord) =>
    Math.abs((p.personalization?.baselineRank ?? 0) - (p.personalization?.personalizedRank ?? 0));
  take("disagreement", predicted.filter(difference).sort((a, b) => difference(b) - difference(a)));
  const alternatives = new Map<string, PhotoRecord>();
  for (const p of pool) {
    if (!p.isBurstLeader && p.burstSize > 1 && !used.has(p.learningId!)) alternatives.set(p.burstId, p);
  }
  take("burst", [...alternatives.values()]);
  const novel = predicted.filter((p) => !used.has(p.learningId!) && p.personalization!.prediction.novelty > 0)
    .sort((a, b) => b.personalization!.prediction.novelty - a.personalization!.prediction.novelty);
  const frequencies = new Map<string, number>();
  const key = (p: PhotoRecord) => cluster?.(p.learningId!) ?? p.burstId;
  for (const photo of predicted) frequencies.set(key(photo), (frequencies.get(key(photo)) ?? 0) + 1);
  const representatives = new Map<string, PhotoRecord>();
  for (const photo of novel) if (!representatives.has(key(photo))) representatives.set(key(photo), photo);
  const rare = [...representatives.values()].sort((a, b) => frequencies.get(key(a))! - frequencies.get(key(b))!);
  take("novel", [...rare, ...novel]);
  return result;
}
