/**
 * Evaluation, stratification, paired game-level bootstrap confidence intervals,
 * Pareto frontier, representative failure analysis, and promotion-criteria
 * reporting for SigLIP-2 burst inference strategies.
 */

import {
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type PhotoRecord,
  type PortfolioConfig,
  type RosterPlayer,
  type ScoringWeights,
} from "../types";
import { describeCaptureBursts, reconstructBursts, type BurstConfig } from "./burstReconstruction";
import { hasOperatorPin } from "./burstSelection";
import { evaluateOffBalance } from "./offBalance";
import { computePeakMomentScore, scoreAndRankAllPhotos } from "./portfolioRanker";
import {
  applyStrategyOutcomesToPhotos,
  type BurstInferenceStrategyConfig,
  type FrameInferenceOutcome,
  type StrategyExecutionResult,
} from "./burstInferenceStrategy";

export const PROMOTION_CRITERIA = {
  minSpeedupVsIndividual: 2.0,
  minExceptionalBurstRecall: 0.98,
  maxKeeperRecallDegradation: 0.01,
  maxSafetyExclusionRegressions: 0,
  maxOperatorProtectionRegressions: 0,
  maxPeakMemoryMb: 256,
} as const;

export const EXCEPTIONAL_MOMENT_THRESHOLD = 72;
export const ACTIVE_MOMENT_THRESHOLD = 55;
export const ROUTINE_MOMENT_THRESHOLD = 46;

export type KeeperEvidenceMode =
  | "labeled_keepers"
  | "positive_only_historical"
  | "reference_proxy";

export interface GameEvaluationDataset {
  /** Anonymized game identifier (e.g. "game_01"), never a raw local path. */
  gameId: string;
  photos: PhotoRecord[];
  /** Optional explicit human keeper photo IDs (or positive-only historical retained photo IDs). */
  keeperPhotoIds?: ReadonlySet<string>;
  keeperEvidenceMode?: KeeperEvidenceMode;
  /** Optional explicit exceptional burst IDs (otherwise derived from `individual` reference). */
  exceptionalBurstIds?: ReadonlySet<string>;
  roster?: RosterPlayer[];
  targetTeamName?: string;
}

export interface ConfidenceInterval95 {
  games: number;
  mean: number;
  lower: number;
  upper: number;
}

export interface StrategyQualityMetrics {
  exceptionalBurstCount: number;
  exceptionalBurstRecall: number;
  keeperCount: number;
  keeperEvidenceMode: KeeperEvidenceMode;
  humanKeeperRecall: number;
  keeperRecallDeltaVsIndividual: number;
  peakMomentBurstCount: number;
  peakMomentRecallExact: number;
  peakMomentRecallWithin1: number;
  peakMomentMeanFrameError: number;
  distinctMomentCoverage: number;
  falseRoutineRate: number;
  portfolioApprovedCount: number;
  referencePortfolioApprovedCount: number;
  portfolioApprovedYield: number;
  agreementPearsonR: number | null;
  agreementSpearmanRho: number | null;
  agreementMae: number | null;
  agreementTopKOverlap: number;
  safetyExclusionCount: number;
  safetyExclusionRegressions: number;
  operatorProtectedCount: number;
  operatorProtectionRegressions: number;
  /** Informational diagnostic only (non-gating; off-balance classifier needs further work). */
  offBalanceReviewCount: number;
  offBalanceDisagreements: number;
}

export interface StrategyLatencyMetrics {
  eligiblePhotoCount: number;
  modelExecutions: number;
  modelExecutionsPer1000Photos: number;
  gpuInferenceMsPerPhoto: number;
  mosaicAndDecodeMsPerPhoto: number;
  totalProcessingMsPerPhoto: number;
  totalWallSecPer1000Photos: number;
  speedupVsIndividual: number;
  peakMemoryMb: number;
  fallbackRate: number;
  refinedPhotoRate: number;
  mandatorySafetyRefinementRate: number;
}

export interface StratumSummary {
  stratum: string;
  photoCount: number;
  burstCount: number;
  exceptionalBurstRecall: number | null;
  humanKeeperRecall: number | null;
  falseRoutineRate: number | null;
  agreementMae: number | null;
}

export interface RepresentativeFailure {
  gameId: string;
  burstId: string;
  category:
    | "missed_exceptional_burst"
    | "peak_moment_localization_miss"
    | "false_routine_classification"
    | "safety_exclusion_regression";
  burstLength: number;
  framing: string;
  actionCategory: string;
  referenceScore: number;
  candidateScore: number | null;
  source: FrameInferenceOutcome["source"];
  dominantTrigger: string | null;
}

export interface PromotionGateResult {
  passed: boolean;
  speedupPass: boolean;
  exceptionalBurstRecallPass: boolean;
  keeperRecallPass: boolean;
  safetyAndOperatorPass: boolean;
  memoryPass: boolean;
  reasons: string[];
}

export interface StrategyEvaluationSummary {
  strategy: BurstInferenceStrategyConfig;
  quality: StrategyQualityMetrics;
  performance: StrategyLatencyMetrics;
  pairedDeltaCi95: {
    exceptionalBurstRecall: ConfidenceInterval95 | null;
    humanKeeperRecall: ConfidenceInterval95 | null;
    portfolioApprovedYield: ConfidenceInterval95 | null;
    falseRoutineRate: ConfidenceInterval95 | null;
    speedupVsIndividual: ConfidenceInterval95 | null;
  };
  strata: {
    burstLength: StratumSummary[];
    framing: StratumSummary[];
    playerCount: StratumSummary[];
    shootingCadence: StratumSummary[];
    actionCategory: StratumSummary[];
    subjectSize: StratumSummary[];
  };
  failures: RepresentativeFailure[];
  promotion: PromotionGateResult;
  onParetoFrontier: boolean;
}

export interface BurstInferenceEvaluationReport {
  generatedAt: string;
  seed: number;
  gameCount: number;
  totalPhotos: number;
  totalBursts: number;
  keeperEvidenceMode: KeeperEvidenceMode;
  promotionCriteria: typeof PROMOTION_CRITERIA;
  strategies: StrategyEvaluationSummary[];
  paretoFrontierStrategyIds: string[];
  recommendation: {
    strategyId: string;
    retainIndividualInProduction: boolean;
    bestPromotableStrategyId: string | null;
    bestBatchedStrategyId: string | null;
    bestMosaicStrategyId: string | null;
    rationale: string;
  };
}

function round(value: number, digits = 4): number {
  if (!Number.isFinite(value)) return 0;
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}

function createPrng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
}

export function pairedBootstrapCi95(
  values: readonly number[],
  seed = 42,
  iterations = 1000,
): ConfidenceInterval95 | null {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return null;
  const mean = finite.reduce((sum, v) => sum + v, 0) / finite.length;
  if (finite.length === 1) {
    return { games: 1, mean: round(mean, 4), lower: round(mean, 4), upper: round(mean, 4) };
  }
  const rand = createPrng(seed);
  const means: number[] = [];
  for (let i = 0; i < iterations; i += 1) {
    let sum = 0;
    for (let j = 0; j < finite.length; j += 1) {
      sum += finite[Math.floor(rand() * finite.length)]!;
    }
    means.push(sum / finite.length);
  }
  means.sort((a, b) => a - b);
  const lower = means[Math.floor(0.025 * (means.length - 1))]!;
  const upper = means[Math.ceil(0.975 * (means.length - 1))]!;
  return {
    games: finite.length,
    mean: round(mean, 4),
    lower: round(lower, 4),
    upper: round(upper, 4),
  };
}

function pearsonCorrelation(xs: readonly number[], ys: readonly number[]): number | null {
  if (xs.length < 2 || xs.length !== ys.length) return null;
  let sumX = 0;
  let sumY = 0;
  for (let i = 0; i < xs.length; i += 1) {
    sumX += xs[i]!;
    sumY += ys[i]!;
  }
  const meanX = sumX / xs.length;
  const meanY = sumY / ys.length;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < xs.length; i += 1) {
    const dx = xs[i]! - meanX;
    const dy = ys[i]! - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const den = Math.sqrt(denX * denY);
  return den > 1e-9 ? num / den : null;
}

function rankValues(values: readonly number[]): number[] {
  const indexed = values.map((v, i) => ({ v, i })).sort((a, b) => a.v - b.v);
  const ranks = new Array<number>(values.length);
  let i = 0;
  while (i < indexed.length) {
    let j = i;
    while (j + 1 < indexed.length && indexed[j + 1]!.v === indexed[i]!.v) {
      j += 1;
    }
    const avgRank = (i + j) / 2 + 1;
    for (let k = i; k <= j; k += 1) {
      ranks[indexed[k]!.i] = avgRank;
    }
    i = j + 1;
  }
  return ranks;
}

function spearmanCorrelation(xs: readonly number[], ys: readonly number[]): number | null {
  if (xs.length < 2 || xs.length !== ys.length) return null;
  return pearsonCorrelation(rankValues(xs), rankValues(ys));
}

function frameMomentScore(outcome: FrameInferenceOutcome | undefined, photo: PhotoRecord): number {
  if (outcome?.individualScores) {
    const s = outcome.individualScores;
    const momentPeak = s.siglipMoments ? computePeakMomentScore(s.siglipMoments) : 0;
    const groupPeak = s.siglipGroup
      ? Math.max(s.siglipGroup.celebrationGroupScore, s.siglipGroup.duelGroupScore)
      : 0;
    return Math.max(s.siglipActionScore, momentPeak, groupPeak);
  }
  // Window-only frames never copy the global mosaic score directly as a frame score;
  // per-frame ranking signal comes from Layer 2 pose evidence.
  const l2 = photo.layer2;
  if (!l2 || l2.fallbackReason || !l2.poseScores) return 35;
  return Math.max(
    l2.poseMovementScore,
    l2.poseScores.shootingReach,
    l2.poseScores.goalieSave,
    l2.poseScores.celebration,
    l2.poseScores.flying,
    l2.poseScores.collision,
  );
}

function burstScreeningPeakScore(
  burstPhotos: readonly PhotoRecord[],
  result: StrategyExecutionResult,
): number {
  let peak = 0;
  for (const photo of burstPhotos) {
    const outcome = result.outcomesByPhotoId.get(photo.id);
    if (!outcome) continue;
    if (outcome.individualScores) {
      peak = Math.max(peak, frameMomentScore(outcome, photo));
    } else if (outcome.windowPeakMomentHint !== null) {
      // Window-level evidence is explicitly valid for burst/window-level screening!
      peak = Math.max(peak, outcome.windowPeakMomentHint);
    }
  }
  return peak;
}

function classifyBurstLengthStratum(length: number): string {
  if (length <= 1) return "single";
  if (length <= 3) return "short_2_3";
  if (length <= 8) return "medium_4_8";
  return "long_9_plus";
}

function classifyPlayerCountStratum(photo: PhotoRecord): string {
  const n = photo.layer2?.playerCount ?? 0;
  if (n <= 0) return "0";
  if (n === 1) return "1";
  if (n === 2) return "2";
  return "3_plus";
}

function classifyCadenceStratum(estimatedFps: number | null): string {
  if (estimatedFps === null || !Number.isFinite(estimatedFps)) return "unknown";
  if (estimatedFps >= 8) return "high_fps_8plus";
  if (estimatedFps >= 4) return "medium_fps_4_8";
  return "low_fps_under_4";
}

function classifySubjectSizeStratum(photo: PhotoRecord): string {
  const box = photo.layer2?.primarySubjectBox;
  if (!box || (photo.layer2?.playerCount ?? 0) === 0) return "none";
  const h = Math.max(0, box.y2 - box.y1);
  if (h < 0.25) return "small";
  if (h < 0.55) return "medium";
  return "large";
}

function classifyActionCategoryStratum(
  photo: PhotoRecord,
  refOutcome: FrameInferenceOutcome | undefined,
): string {
  if (photo.panoramicAction && photo.panoramicAction.isCandidate && photo.panoramicAction.confidence >= 0.55) {
    return "panoramic";
  }
  const l2 = photo.layer2;
  const moments = refOutcome?.individualScores?.siglipMoments;
  const group = refOutcome?.individualScores?.siglipGroup;

  if (
    l2?.poseArchetype === "goalie_save" ||
    (moments?.goalieSaveScore ?? 0) >= 68
  ) {
    return "goalie_save";
  }
  if (
    l2?.poseArchetype === "celebration" ||
    (moments?.reactionScore ?? 0) >= 68 ||
    (group?.celebrationGroupScore ?? 0) >= 68
  ) {
    return "celebration";
  }
  if (
    (moments?.offBalance?.lossOfControl ?? 0) >= 60 ||
    l2?.poseArchetype === "falling" ||
    l2?.poseArchetype === "flying"
  ) {
    return "off_balance";
  }
  if (
    l2?.poseArchetype === "shooting_reach" ||
    (moments?.effortScore ?? 0) >= 66
  ) {
    return "shooting";
  }
  if (
    l2?.poseArchetype === "collision" ||
    (group?.duelGroupScore ?? 0) >= 66
  ) {
    return "battle";
  }
  if (
    l2?.framingType === "portrait_closeup" ||
    (refOutcome?.individualScores?.siglipPortraitScore ?? 0) >= 72
  ) {
    return "portrait";
  }
  if (frameMomentScore(refOutcome, photo) >= ACTIVE_MOMENT_THRESHOLD) {
    return "skating";
  }
  return "routine";
}

interface GameRunInputs {
  dataset: GameEvaluationDataset;
  referenceResult: StrategyExecutionResult;
  candidateResult: StrategyExecutionResult;
}

interface SingleGameEvalResult {
  gameId: string;
  exceptionalBurstCount: number;
  exceptionalBurstsRecalled: number;
  keeperCount: number;
  keepersRecalled: number;
  refKeepersRecalled: number;
  peakMomentBursts: number;
  peakMomentExact: number;
  peakMomentWithin1: number;
  peakMomentFrameErrorSum: number;
  distinctMomentsTotal: number;
  distinctMomentsCovered: number;
  activeReferenceFrames: number;
  falseRoutineFrames: number;
  portfolioApprovedCount: number;
  referencePortfolioApprovedCount: number;
  portfolioOverlapCount: number;
  refScores: number[];
  candScores: number[];
  topKOverlap: number;
  safetyExclusionCount: number;
  safetyExclusionRegressions: number;
  operatorProtectedCount: number;
  operatorProtectionRegressions: number;
  offBalanceReviewCount: number;
  offBalanceDisagreements: number;
  speedupVsIndividual: number;
  failures: RepresentativeFailure[];
  stratumBuckets: Record<
    keyof StrategyEvaluationSummary["strata"],
    Map<
      string,
      {
        photoCount: number;
        burstIds: Set<string>;
        exceptionalTotal: number;
        exceptionalHit: number;
        keeperTotal: number;
        keeperHit: number;
        activeTotal: number;
        falseRoutine: number;
        absErrSum: number;
        absErrCount: number;
      }
    >
  >;
}

function createStratumAccumulator() {
  return {
    photoCount: 0,
    burstIds: new Set<string>(),
    exceptionalTotal: 0,
    exceptionalHit: 0,
    keeperTotal: 0,
    keeperHit: 0,
    activeTotal: 0,
    falseRoutine: 0,
    absErrSum: 0,
    absErrCount: 0,
  };
}

function evaluateSingleGame(
  input: GameRunInputs,
  options: {
    weights: ScoringWeights;
    portfolioConfig: PortfolioConfig;
    burstConfig: BurstConfig;
  },
): SingleGameEvalResult {
  const { dataset, referenceResult, candidateResult } = input;
  const refPhotos = applyStrategyOutcomesToPhotos(dataset.photos, referenceResult);
  const candPhotos = applyStrategyOutcomesToPhotos(dataset.photos, candidateResult);

  const roster = dataset.roster ?? [];
  const team = dataset.targetTeamName ?? "Target Team";

  const refRanked = scoreAndRankAllPhotos(
    refPhotos,
    options.weights,
    roster,
    options.portfolioConfig,
    team,
  );
  const candRanked = scoreAndRankAllPhotos(
    candPhotos,
    options.weights,
    roster,
    options.portfolioConfig,
    team,
  );

  const refSelectedIds = new Set(refRanked.selectedPhotos.map((p) => p.id));
  const candSelectedIds = new Set(candRanked.selectedPhotos.map((p) => p.id));
  const refFinalScoreById = new Map<string, number>(
    refRanked.photos.map((p) => [p.id, p.finalScore]),
  );
  const candFinalScoreById = new Map<string, number>(
    candRanked.photos.map((p) => [p.id, p.finalScore]),
  );

  let portfolioOverlapCount = 0;
  for (const id of refSelectedIds) {
    if (candSelectedIds.has(id)) portfolioOverlapCount += 1;
  }

  // Reconstruct bursts deterministically for burst-level & cadence metrics.
  const bursts = reconstructBursts(dataset.photos, options.burstConfig);
  const burstMeta = describeCaptureBursts(dataset.photos, options.burstConfig);

  const keeperIds = dataset.keeperPhotoIds ?? refSelectedIds;
  let keeperCount = 0;
  let keepersRecalled = 0;
  let refKeepersRecalled = 0;
  for (const id of keeperIds) {
    keeperCount += 1;
    if (candSelectedIds.has(id)) keepersRecalled += 1;
    if (refSelectedIds.has(id)) refKeepersRecalled += 1;
  }

  // Critical safety exclusions, operator protections, and non-gating off-balance diagnostics.
  let safetyExclusionCount = 0;
  let safetyExclusionRegressions = 0;
  let operatorProtectedCount = 0;
  let operatorProtectionRegressions = 0;
  let offBalanceReviewCount = 0;
  let offBalanceDisagreements = 0;
  const failures: RepresentativeFailure[] = [];

  for (let i = 0; i < refPhotos.length; i += 1) {
    const rp = refPhotos[i]!;
    const cp = candPhotos[i]!;
    const isCriticalSafetyExcluded =
      rp.operatorDecision === "reject" || rp.stageStatus === "rejected_blur";
    if (isCriticalSafetyExcluded && !refSelectedIds.has(rp.id)) {
      safetyExclusionCount += 1;
      if (candSelectedIds.has(cp.id)) {
        safetyExclusionRegressions += 1;
        failures.push({
          gameId: dataset.gameId,
          burstId: rp.burstId,
          category: "safety_exclusion_regression",
          burstLength: rp.burstSize,
          framing: rp.layer2?.framingType ?? "unknown",
          actionCategory: classifyActionCategoryStratum(
            rp,
            referenceResult.outcomesByPhotoId.get(rp.id),
          ),
          referenceScore: frameMomentScore(referenceResult.outcomesByPhotoId.get(rp.id), rp),
          candidateScore: candidateResult.outcomesByPhotoId.get(cp.id)?.individualScores
            ? frameMomentScore(candidateResult.outcomesByPhotoId.get(cp.id), cp)
            : null,
          source: candidateResult.outcomesByPhotoId.get(cp.id)?.source ?? "window_only",
          dominantTrigger:
            candidateResult.outcomesByPhotoId.get(cp.id)?.refinementTrigger?.dominantTrigger ??
            null,
        });
      }
    }
    const refOff = evaluateOffBalance(rp);
    const candOff = evaluateOffBalance(cp);
    if (refOff === "review") {
      offBalanceReviewCount += 1;
      if (candOff !== "review") {
        offBalanceDisagreements += 1;
      }
    }
    if (hasOperatorPin(rp)) {
      operatorProtectedCount += 1;
      if (refSelectedIds.has(rp.id) && !candSelectedIds.has(cp.id)) {
        operatorProtectionRegressions += 1;
      }
    }
  }

  const stratumBuckets: SingleGameEvalResult["stratumBuckets"] = {
    burstLength: new Map(),
    framing: new Map(),
    playerCount: new Map(),
    shootingCadence: new Map(),
    actionCategory: new Map(),
    subjectSize: new Map(),
  };

  const getBucket = (
    dim: keyof SingleGameEvalResult["stratumBuckets"],
    key: string,
  ) => {
    let b = stratumBuckets[dim].get(key);
    if (!b) {
      b = createStratumAccumulator();
      stratumBuckets[dim].set(key, b);
    }
    return b;
  };

  let exceptionalBurstCount = 0;
  let exceptionalBurstsRecalled = 0;
  let peakMomentBursts = 0;
  let peakMomentExact = 0;
  let peakMomentWithin1 = 0;
  let peakMomentFrameErrorSum = 0;
  let distinctMomentsTotal = 0;
  let distinctMomentsCovered = 0;
  let activeReferenceFrames = 0;
  let falseRoutineFrames = 0;

  const refScores: number[] = [];
  const candScores: number[] = [];

  for (let bIdx = 0; bIdx < bursts.length; bIdx += 1) {
    const group = bursts[bIdx]!;
    const meta = burstMeta[bIdx]!;
    const burstId = group[0]?.burstId || meta.id;
    const lenStratum = classifyBurstLengthStratum(group.length);
    const cadenceStratum = classifyCadenceStratum(meta.estimatedFps);

    const refPeak = burstScreeningPeakScore(group, referenceResult);
    const candPeak = burstScreeningPeakScore(group, candidateResult);

    const isExceptionalBurst = dataset.exceptionalBurstIds
      ? dataset.exceptionalBurstIds.has(burstId)
      : refPeak >= EXCEPTIONAL_MOMENT_THRESHOLD;

    let burstRecalled = true;
    if (isExceptionalBurst) {
      exceptionalBurstCount += 1;
      burstRecalled = candPeak >= EXCEPTIONAL_MOMENT_THRESHOLD - 6;
      if (burstRecalled) {
        exceptionalBurstsRecalled += 1;
      } else {
        const peakPhoto = group[0]!;
        const refOut = referenceResult.outcomesByPhotoId.get(peakPhoto.id);
        const candOut = candidateResult.outcomesByPhotoId.get(peakPhoto.id);
        failures.push({
          gameId: dataset.gameId,
          burstId,
          category: "missed_exceptional_burst",
          burstLength: group.length,
          framing: peakPhoto.layer2?.framingType ?? "unknown",
          actionCategory: classifyActionCategoryStratum(peakPhoto, refOut),
          referenceScore: round(refPeak, 1),
          candidateScore: round(candPeak, 1),
          source: candOut?.source ?? "window_only",
          dominantTrigger: candOut?.refinementTrigger?.dominantTrigger ?? null,
        });
      }
    }

    // Peak moment localization within multi-frame bursts.
    if (group.length >= 2) {
      let refBestIdx = 0;
      let refBestScore = -Infinity;
      let candBestIdx = 0;
      let candBestScore = -Infinity;
      for (let i = 0; i < group.length; i += 1) {
        const p = group[i]!;
        const rScore =
          frameMomentScore(referenceResult.outcomesByPhotoId.get(p.id), p) * 0.7 +
          (refFinalScoreById.get(p.id) ?? 0) * 0.3;
        const cScore =
          frameMomentScore(candidateResult.outcomesByPhotoId.get(p.id), p) * 0.7 +
          (candFinalScoreById.get(p.id) ?? 0) * 0.3;
        if (rScore > refBestScore) {
          refBestScore = rScore;
          refBestIdx = i;
        }
        if (cScore > candBestScore) {
          candBestScore = cScore;
          candBestIdx = i;
        }
      }
      if (refPeak >= ACTIVE_MOMENT_THRESHOLD) {
        peakMomentBursts += 1;
        const err = Math.abs(candBestIdx - refBestIdx);
        peakMomentFrameErrorSum += err;
        if (err === 0) peakMomentExact += 1;
        if (err <= 1) {
          peakMomentWithin1 += 1;
        } else {
          const missedPhoto = group[refBestIdx]!;
          const refOut = referenceResult.outcomesByPhotoId.get(missedPhoto.id);
          const candOut = candidateResult.outcomesByPhotoId.get(missedPhoto.id);
          failures.push({
            gameId: dataset.gameId,
            burstId,
            category: "peak_moment_localization_miss",
            burstLength: group.length,
            framing: missedPhoto.layer2?.framingType ?? "unknown",
            actionCategory: classifyActionCategoryStratum(missedPhoto, refOut),
            referenceScore: round(frameMomentScore(refOut, missedPhoto), 1),
            candidateScore: candOut?.individualScores
              ? round(frameMomentScore(candOut, missedPhoto), 1)
              : null,
            source: candOut?.source ?? "window_only",
            dominantTrigger: candOut?.refinementTrigger?.dominantTrigger ?? null,
          });
        }
      }
    }

    // Distinct moment coverage within burst (distinct action categories with active moments).
    const refBurstCategories = new Set<string>();
    const candBurstCategories = new Set<string>();

    for (const p of group) {
      const refOut = referenceResult.outcomesByPhotoId.get(p.id);
      const candOut = candidateResult.outcomesByPhotoId.get(p.id);
      const rMoment = frameMomentScore(refOut, p);
      const cMoment = frameMomentScore(candOut, p);
      const cEffectiveScreening = candOut?.individualScores
        ? cMoment
        : Math.max(cMoment, candOut?.windowPeakMomentHint ?? 0);

      refScores.push(rMoment);
      candScores.push(cMoment);

      const actionCat = classifyActionCategoryStratum(p, refOut);
      if (rMoment >= ACTIVE_MOMENT_THRESHOLD) {
        refBurstCategories.add(actionCat);
        activeReferenceFrames += 1;
        if (cEffectiveScreening < ROUTINE_MOMENT_THRESHOLD) {
          falseRoutineFrames += 1;
          failures.push({
            gameId: dataset.gameId,
            burstId,
            category: "false_routine_classification",
            burstLength: group.length,
            framing: p.layer2?.framingType ?? "unknown",
            actionCategory: actionCat,
            referenceScore: round(rMoment, 1),
            candidateScore: round(cEffectiveScreening, 1),
            source: candOut?.source ?? "window_only",
            dominantTrigger: candOut?.refinementTrigger?.dominantTrigger ?? null,
          });
        }
      }
      if (cEffectiveScreening >= ACTIVE_MOMENT_THRESHOLD) {
        candBurstCategories.add(actionCat);
      }

      const dims: Array<[keyof SingleGameEvalResult["stratumBuckets"], string]> = [
        ["burstLength", lenStratum],
        ["framing", p.layer2?.framingType ?? "no_subject"],
        ["playerCount", classifyPlayerCountStratum(p)],
        ["shootingCadence", cadenceStratum],
        ["actionCategory", actionCat],
        ["subjectSize", classifySubjectSizeStratum(p)],
      ];

      const isKeeper = keeperIds.has(p.id);
      const keeperHit = isKeeper && candSelectedIds.has(p.id);
      const isActive = rMoment >= ACTIVE_MOMENT_THRESHOLD;
      const isFalseRoutine = isActive && cEffectiveScreening < ROUTINE_MOMENT_THRESHOLD;

      for (const [dim, key] of dims) {
        const b = getBucket(dim, key);
        b.photoCount += 1;
        if (!b.burstIds.has(burstId)) {
          b.burstIds.add(burstId);
          if (isExceptionalBurst) {
            b.exceptionalTotal += 1;
            if (burstRecalled) b.exceptionalHit += 1;
          }
        }
        if (isKeeper) {
          b.keeperTotal += 1;
          if (keeperHit) b.keeperHit += 1;
        }
        if (isActive) {
          b.activeTotal += 1;
          if (isFalseRoutine) b.falseRoutine += 1;
        }
        b.absErrSum += Math.abs(rMoment - cMoment);
        b.absErrCount += 1;
      }
    }

    for (const cat of refBurstCategories) {
      distinctMomentsTotal += 1;
      if (candBurstCategories.has(cat)) distinctMomentsCovered += 1;
    }
  }

  // Top-K agreement (K = 20% of eligible photos, min 1).
  const k = Math.max(1, Math.round(dataset.photos.length * 0.2));
  const refTopK = new Set(
    dataset.photos
      .map((p) => ({
        id: p.id,
        score: frameMomentScore(referenceResult.outcomesByPhotoId.get(p.id), p),
      }))
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, k)
      .map((x) => x.id),
  );
  const candTopK = new Set(
    dataset.photos
      .map((p) => ({
        id: p.id,
        score: frameMomentScore(candidateResult.outcomesByPhotoId.get(p.id), p),
      }))
      .sort((a, b) => b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, k)
      .map((x) => x.id),
  );
  let topKHits = 0;
  for (const id of refTopK) {
    if (candTopK.has(id)) topKHits += 1;
  }

  const refTime = Math.max(
    1e-3,
    referenceResult.performance.gpuInferenceMs + referenceResult.performance.mosaicAndDecodeMs,
  );
  const candTime = Math.max(
    1e-3,
    candidateResult.performance.gpuInferenceMs + candidateResult.performance.mosaicAndDecodeMs,
  );

  return {
    gameId: dataset.gameId,
    exceptionalBurstCount,
    exceptionalBurstsRecalled,
    keeperCount,
    keepersRecalled,
    refKeepersRecalled,
    peakMomentBursts,
    peakMomentExact,
    peakMomentWithin1,
    peakMomentFrameErrorSum,
    distinctMomentsTotal,
    distinctMomentsCovered,
    activeReferenceFrames,
    falseRoutineFrames,
    portfolioApprovedCount: candSelectedIds.size,
    referencePortfolioApprovedCount: refSelectedIds.size,
    portfolioOverlapCount,
    refScores,
    candScores,
    topKOverlap: topKHits / refTopK.size,
    safetyExclusionCount,
    safetyExclusionRegressions,
    operatorProtectedCount,
    operatorProtectionRegressions,
    offBalanceReviewCount,
    offBalanceDisagreements,
    speedupVsIndividual: refTime / candTime,
    failures,
    stratumBuckets,
  };
}

export function evaluatePromotionGates(
  quality: StrategyQualityMetrics,
  performance: StrategyLatencyMetrics,
): PromotionGateResult {
  const speedupPass = performance.speedupVsIndividual >= PROMOTION_CRITERIA.minSpeedupVsIndividual;
  const exceptionalBurstRecallPass =
    quality.exceptionalBurstRecall >= PROMOTION_CRITERIA.minExceptionalBurstRecall;
  const keeperRecallPass =
    quality.keeperRecallDeltaVsIndividual >= -PROMOTION_CRITERIA.maxKeeperRecallDegradation;
  const safetyAndOperatorPass =
    quality.safetyExclusionRegressions <= PROMOTION_CRITERIA.maxSafetyExclusionRegressions &&
    quality.operatorProtectionRegressions <= PROMOTION_CRITERIA.maxOperatorProtectionRegressions;
  const memoryPass = performance.peakMemoryMb <= PROMOTION_CRITERIA.maxPeakMemoryMb;

  const reasons: string[] = [];
  if (!speedupPass) {
    reasons.push(
      `Speedup ${round(performance.speedupVsIndividual, 2)}x < ${PROMOTION_CRITERIA.minSpeedupVsIndividual}x`,
    );
  }
  if (!exceptionalBurstRecallPass) {
    reasons.push(
      `Exceptional burst recall ${(quality.exceptionalBurstRecall * 100).toFixed(1)}% < 98.0%`,
    );
  }
  if (!keeperRecallPass) {
    reasons.push(
      `Keeper recall delta ${(quality.keeperRecallDeltaVsIndividual * 100).toFixed(2)} pp < -1.00 pp`,
    );
  }
  if (!safetyAndOperatorPass) {
    reasons.push(
      `Safety/operator regressions: safety=${quality.safetyExclusionRegressions}, operator=${quality.operatorProtectionRegressions}`,
    );
  }
  if (!memoryPass) {
    reasons.push(
      `Peak memory ${round(performance.peakMemoryMb, 1)} MB > ${PROMOTION_CRITERIA.maxPeakMemoryMb} MB`,
    );
  }

  return {
    passed:
      speedupPass &&
      exceptionalBurstRecallPass &&
      keeperRecallPass &&
      safetyAndOperatorPass &&
      memoryPass,
    speedupPass,
    exceptionalBurstRecallPass,
    keeperRecallPass,
    safetyAndOperatorPass,
    memoryPass,
    reasons,
  };
}

/**
 * Computes the Quality-versus-Latency Pareto frontier across evaluated strategies.
 * A strategy is Pareto-optimal if no other strategy is strictly better on at least
 * one of (speedupVsIndividual, exceptionalBurstRecall, humanKeeperRecall) while
 * being at least as good on all three (and having zero safety/operator regressions).
 */
export function computeParetoFrontier(
  summaries: readonly StrategyEvaluationSummary[],
): string[] {
  const frontier: string[] = [];
  for (const cand of summaries) {
    if (
      cand.quality.safetyExclusionRegressions > 0 ||
      cand.quality.operatorProtectionRegressions > 0
    ) {
      continue;
    }
    let dominated = false;
    for (const other of summaries) {
      if (other.strategy.id === cand.strategy.id) continue;
      if (
        other.quality.safetyExclusionRegressions > 0 ||
        other.quality.operatorProtectionRegressions > 0
      ) {
        continue;
      }
      const geSpeed = other.performance.speedupVsIndividual >= cand.performance.speedupVsIndividual - 1e-6;
      const geExc = other.quality.exceptionalBurstRecall >= cand.quality.exceptionalBurstRecall - 1e-6;
      const geKeep = other.quality.humanKeeperRecall >= cand.quality.humanKeeperRecall - 1e-6;
      const strictlyBetter =
        other.performance.speedupVsIndividual > cand.performance.speedupVsIndividual + 1e-4 ||
        other.quality.exceptionalBurstRecall > cand.quality.exceptionalBurstRecall + 1e-4 ||
        other.quality.humanKeeperRecall > cand.quality.humanKeeperRecall + 1e-4;
      if (geSpeed && geExc && geKeep && strictlyBetter) {
        dominated = true;
        break;
      }
    }
    if (!dominated) {
      frontier.push(cand.strategy.id);
    }
  }
  return frontier;
}

export interface EvaluateStrategiesOptions {
  datasets: readonly GameEvaluationDataset[];
  /** Strategy results keyed by `strategyId` -> array aligned with `datasets`. */
  resultsByStrategyId: ReadonlyMap<string, readonly StrategyExecutionResult[]>;
  referenceStrategyId?: string;
  weights?: ScoringWeights;
  portfolioConfig?: PortfolioConfig;
  burstConfig?: BurstConfig;
  seed?: number;
}

/**
 * Evaluates all strategies against the `individual` reference over complete
 * held-out games, computing stratified metrics, paired game-level bootstrap
 * 95% CIs, Pareto frontier, failure analysis, and promotion recommendation.
 */
export function evaluateBurstInferenceStrategies(
  options: EvaluateStrategiesOptions,
): BurstInferenceEvaluationReport {
  const referenceId = options.referenceStrategyId ?? "individual";
  const refGameResults = options.resultsByStrategyId.get(referenceId);
  if (!refGameResults || refGameResults.length !== options.datasets.length) {
    throw new Error(`Reference strategy "${referenceId}" results missing or misaligned with datasets.`);
  }

  const weights = options.weights ?? DEFAULT_SCORING_WEIGHTS;
  const portfolioConfig = options.portfolioConfig ?? DEFAULT_PORTFOLIO_CONFIG;
  const burstConfig = options.burstConfig ?? {};
  const seed = options.seed ?? 42;

  const keeperEvidenceMode: KeeperEvidenceMode =
    options.datasets.find((d) => d.keeperEvidenceMode)?.keeperEvidenceMode ??
    (options.datasets.some((d) => d.keeperPhotoIds) ? "labeled_keepers" : "reference_proxy");

  let totalPhotos = 0;
  let totalBursts = 0;
  for (let g = 0; g < options.datasets.length; g += 1) {
    totalPhotos += options.datasets[g]!.photos.length;
    totalBursts += refGameResults[g]!.performance.burstCount;
  }

  const summaries: StrategyEvaluationSummary[] = [];

  for (const [strategyId, candGameResults] of options.resultsByStrategyId.entries()) {
    if (candGameResults.length !== options.datasets.length) {
      throw new Error(`Strategy "${strategyId}" game count mismatch.`);
    }

    const perGame: SingleGameEvalResult[] = [];
    for (let g = 0; g < options.datasets.length; g += 1) {
      perGame.push(
        evaluateSingleGame(
          {
            dataset: options.datasets[g]!,
            referenceResult: refGameResults[g]!,
            candidateResult: candGameResults[g]!,
          },
          { weights, portfolioConfig, burstConfig },
        ),
      );
    }

    // Aggregate quality across all games.
    let excTotal = 0;
    let excHit = 0;
    let keeperTotal = 0;
    let keeperHit = 0;
    let refKeeperHit = 0;
    let peakBursts = 0;
    let peakExact = 0;
    let peakWithin1 = 0;
    let peakErrSum = 0;
    let distTotal = 0;
    let distCovered = 0;
    let activeFrames = 0;
    let falseRoutine = 0;
    let portApproved = 0;
    let refPortApproved = 0;
    let portOverlap = 0;
    let safetyTotal = 0;
    let safetyReg = 0;
    let opTotal = 0;
    let opReg = 0;
    let offBalTotal = 0;
    let offBalDisagree = 0;
    const allRefScores: number[] = [];
    const allCandScores: number[] = [];
    const allFailures: RepresentativeFailure[] = [];

    const mergedStrata: SingleGameEvalResult["stratumBuckets"] = {
      burstLength: new Map(),
      framing: new Map(),
      playerCount: new Map(),
      shootingCadence: new Map(),
      actionCategory: new Map(),
      subjectSize: new Map(),
    };

    for (const gr of perGame) {
      excTotal += gr.exceptionalBurstCount;
      excHit += gr.exceptionalBurstsRecalled;
      keeperTotal += gr.keeperCount;
      keeperHit += gr.keepersRecalled;
      refKeeperHit += gr.refKeepersRecalled;
      peakBursts += gr.peakMomentBursts;
      peakExact += gr.peakMomentExact;
      peakWithin1 += gr.peakMomentWithin1;
      peakErrSum += gr.peakMomentFrameErrorSum;
      distTotal += gr.distinctMomentsTotal;
      distCovered += gr.distinctMomentsCovered;
      activeFrames += gr.activeReferenceFrames;
      falseRoutine += gr.falseRoutineFrames;
      portApproved += gr.portfolioApprovedCount;
      refPortApproved += gr.referencePortfolioApprovedCount;
      portOverlap += gr.portfolioOverlapCount;
      safetyTotal += gr.safetyExclusionCount;
      safetyReg += gr.safetyExclusionRegressions;
      opTotal += gr.operatorProtectedCount;
      opReg += gr.operatorProtectionRegressions;
      offBalTotal += gr.offBalanceReviewCount;
      offBalDisagree += gr.offBalanceDisagreements;
      for (const v of gr.refScores) allRefScores.push(v);
      for (const v of gr.candScores) allCandScores.push(v);
      for (const f of gr.failures) allFailures.push(f);

      for (const dim of Object.keys(mergedStrata) as Array<keyof typeof mergedStrata>) {
        for (const [k, b] of gr.stratumBuckets[dim].entries()) {
          let dst = mergedStrata[dim].get(k);
          if (!dst) {
            dst = createStratumAccumulator();
            mergedStrata[dim].set(k, dst);
          }
          dst.photoCount += b.photoCount;
          for (const bid of b.burstIds) dst.burstIds.add(`${gr.gameId}:${bid}`);
          dst.exceptionalTotal += b.exceptionalTotal;
          dst.exceptionalHit += b.exceptionalHit;
          dst.keeperTotal += b.keeperTotal;
          dst.keeperHit += b.keeperHit;
          dst.activeTotal += b.activeTotal;
          dst.falseRoutine += b.falseRoutine;
          dst.absErrSum += b.absErrSum;
          dst.absErrCount += b.absErrCount;
        }
      }
    }

    let absErrSum = 0;
    for (let i = 0; i < allRefScores.length; i += 1) {
      absErrSum += Math.abs(allRefScores[i]! - allCandScores[i]!);
    }

    const humanKeeperRecall = keeperTotal > 0 ? keeperHit / keeperTotal : 1;
    const refKeeperRecall = keeperTotal > 0 ? refKeeperHit / keeperTotal : 1;
    const quality: StrategyQualityMetrics = {
      exceptionalBurstCount: excTotal,
      exceptionalBurstRecall: round(excTotal > 0 ? excHit / excTotal : 1, 4),
      keeperCount: keeperTotal,
      keeperEvidenceMode,
      humanKeeperRecall: round(humanKeeperRecall, 4),
      keeperRecallDeltaVsIndividual: round(humanKeeperRecall - refKeeperRecall, 4),
      peakMomentBurstCount: peakBursts,
      peakMomentRecallExact: round(peakBursts > 0 ? peakExact / peakBursts : 1, 4),
      peakMomentRecallWithin1: round(peakBursts > 0 ? peakWithin1 / peakBursts : 1, 4),
      peakMomentMeanFrameError: round(peakBursts > 0 ? peakErrSum / peakBursts : 0, 3),
      distinctMomentCoverage: round(distTotal > 0 ? distCovered / distTotal : 1, 4),
      falseRoutineRate: round(activeFrames > 0 ? falseRoutine / activeFrames : 0, 4),
      portfolioApprovedCount: portApproved,
      referencePortfolioApprovedCount: refPortApproved,
      portfolioApprovedYield: round(refPortApproved > 0 ? portOverlap / refPortApproved : 1, 4),
      agreementPearsonR:
        pearsonCorrelation(allRefScores, allCandScores) !== null
          ? round(pearsonCorrelation(allRefScores, allCandScores)!, 4)
          : null,
      agreementSpearmanRho:
        spearmanCorrelation(allRefScores, allCandScores) !== null
          ? round(spearmanCorrelation(allRefScores, allCandScores)!, 4)
          : null,
      agreementMae: allRefScores.length > 0 ? round(absErrSum / allRefScores.length, 3) : null,
      agreementTopKOverlap: round(
        perGame.reduce((s, g) => s + g.topKOverlap, 0) / Math.max(1, perGame.length),
        4,
      ),
      safetyExclusionCount: safetyTotal,
      safetyExclusionRegressions: safetyReg,
      operatorProtectedCount: opTotal,
      operatorProtectionRegressions: opReg,
      offBalanceReviewCount: offBalTotal,
      offBalanceDisagreements: offBalDisagree,
    };

    // Aggregate performance across all games.
    let eligiblePhotos = 0;
    let modelExecs = 0;
    let gpuMs = 0;
    let mosaicDecodeMs = 0;
    let refTotalMs = 0;
    let peakMemBytes = 0;
    let fallbacks = 0;
    let refinedPhotos = 0;
    let mandatorySafetyRef = 0;

    for (let g = 0; g < candGameResults.length; g += 1) {
      const p = candGameResults[g]!.performance;
      const rp = refGameResults[g]!.performance;
      eligiblePhotos += p.eligiblePhotoCount;
      modelExecs += p.modelExecutions;
      gpuMs += p.gpuInferenceMs;
      mosaicDecodeMs += p.mosaicAndDecodeMs;
      refTotalMs += rp.gpuInferenceMs + rp.mosaicAndDecodeMs;
      peakMemBytes = Math.max(peakMemBytes, p.peakMemoryBytes);
      fallbacks += p.fallbackCount;
      refinedPhotos += p.refinedPhotoCount;
      mandatorySafetyRef += p.mandatorySafetyRefinements;
    }

    const totalProcessingMs = gpuMs + mosaicDecodeMs;
    const denomPhotos = Math.max(1, eligiblePhotos);
    const performance: StrategyLatencyMetrics = {
      eligiblePhotoCount: eligiblePhotos,
      modelExecutions: modelExecs,
      modelExecutionsPer1000Photos: round((modelExecs / denomPhotos) * 1000, 1),
      gpuInferenceMsPerPhoto: round(gpuMs / denomPhotos, 3),
      mosaicAndDecodeMsPerPhoto: round(mosaicDecodeMs / denomPhotos, 3),
      totalProcessingMsPerPhoto: round(totalProcessingMs / denomPhotos, 3),
      totalWallSecPer1000Photos: round(((totalProcessingMs / denomPhotos) * 1000) / 1000, 2),
      speedupVsIndividual: round(refTotalMs / Math.max(1e-3, totalProcessingMs), 3),
      peakMemoryMb: round(peakMemBytes / (1024 * 1024), 2),
      fallbackRate: round(fallbacks / Math.max(1, modelExecs), 4),
      refinedPhotoRate: round(refinedPhotos / denomPhotos, 4),
      mandatorySafetyRefinementRate: round(mandatorySafetyRef / denomPhotos, 4),
    };

    const pairedDeltaCi95 = {
      exceptionalBurstRecall: pairedBootstrapCi95(
        perGame
          .filter((g) => g.exceptionalBurstCount > 0)
          .map((g) => g.exceptionalBurstsRecalled / g.exceptionalBurstCount - 1),
        seed + 1,
      ),
      humanKeeperRecall: pairedBootstrapCi95(
        perGame
          .filter((g) => g.keeperCount > 0)
          .map((g) => (g.keepersRecalled - g.refKeepersRecalled) / g.keeperCount),
        seed + 2,
      ),
      portfolioApprovedYield: pairedBootstrapCi95(
        perGame
          .filter((g) => g.referencePortfolioApprovedCount > 0)
          .map((g) => g.portfolioOverlapCount / g.referencePortfolioApprovedCount - 1),
        seed + 3,
      ),
      falseRoutineRate: pairedBootstrapCi95(
        perGame
          .filter((g) => g.activeReferenceFrames > 0)
          .map((g) => g.falseRoutineFrames / g.activeReferenceFrames),
        seed + 4,
      ),
      speedupVsIndividual: pairedBootstrapCi95(
        perGame.map((g) => g.speedupVsIndividual),
        seed + 5,
      ),
    };

    const finalizeStrata = (
      map: Map<string, ReturnType<typeof createStratumAccumulator>>,
    ): StratumSummary[] =>
      [...map.entries()]
        .sort(([a], [b]) => a.localeCompare(b))
        .map(([stratum, b]) => ({
          stratum,
          photoCount: b.photoCount,
          burstCount: b.burstIds.size,
          exceptionalBurstRecall:
            b.exceptionalTotal > 0 ? round(b.exceptionalHit / b.exceptionalTotal, 4) : null,
          humanKeeperRecall:
            b.keeperTotal > 0 ? round(b.keeperHit / b.keeperTotal, 4) : null,
          falseRoutineRate:
            b.activeTotal > 0 ? round(b.falseRoutine / b.activeTotal, 4) : null,
          agreementMae: b.absErrCount > 0 ? round(b.absErrSum / b.absErrCount, 2) : null,
        }));

    // Keep top 12 representative failures sorted by severity.
    const severityOrder: Record<RepresentativeFailure["category"], number> = {
      safety_exclusion_regression: 0,
      missed_exceptional_burst: 1,
      false_routine_classification: 2,
      peak_moment_localization_miss: 3,
    };
    allFailures.sort((a, b) => {
      const sd = severityOrder[a.category] - severityOrder[b.category];
      if (sd !== 0) return sd;
      return b.referenceScore - a.referenceScore;
    });

    const promotion = evaluatePromotionGates(quality, performance);

    summaries.push({
      strategy: candGameResults[0]!.strategy,
      quality,
      performance,
      pairedDeltaCi95,
      strata: {
        burstLength: finalizeStrata(mergedStrata.burstLength),
        framing: finalizeStrata(mergedStrata.framing),
        playerCount: finalizeStrata(mergedStrata.playerCount),
        shootingCadence: finalizeStrata(mergedStrata.shootingCadence),
        actionCategory: finalizeStrata(mergedStrata.actionCategory),
        subjectSize: finalizeStrata(mergedStrata.subjectSize),
      },
      failures: allFailures.slice(0, 12),
      promotion,
      onParetoFrontier: false,
    });
  }

  const paretoIds = computeParetoFrontier(summaries);
  const paretoSet = new Set(paretoIds);
  for (const s of summaries) {
    s.onParetoFrontier = paretoSet.has(s.strategy.id);
  }

  // Recommendation logic:
  // - Identify best promotable strategy overall, best batched strategy, best mosaic strategy.
  // - Retain individual inference if no strategy passes promotion criteria OR if no mosaic
  //   strategy outperforms batched individual inference at comparable quality.
  const promotable = summaries
    .filter((s) => s.promotion.passed && s.strategy.id !== referenceId)
    .sort((a, b) => {
      if (b.quality.exceptionalBurstRecall !== a.quality.exceptionalBurstRecall) {
        return b.quality.exceptionalBurstRecall - a.quality.exceptionalBurstRecall;
      }
      return b.performance.speedupVsIndividual - a.performance.speedupVsIndividual;
    });

  const bestBatched =
    summaries
      .filter((s) => s.strategy.kind === "batched" && s.promotion.passed)
      .sort((a, b) => b.performance.speedupVsIndividual - a.performance.speedupVsIndividual)[0] ??
    null;

  const bestMosaic =
    summaries
      .filter(
        (s) =>
          (s.strategy.kind === "mosaic-2x2" ||
            s.strategy.kind === "mosaic-player-2x2" ||
            s.strategy.kind === "mosaic-player-3x3" ||
            s.strategy.kind === "mosaic-overlap" ||
            s.strategy.kind === "mosaic-adaptive") &&
          s.promotion.passed,
      )
      .sort((a, b) => b.performance.speedupVsIndividual - a.performance.speedupVsIndividual)[0] ??
    null;

  let recommendedId = referenceId;
  let retainIndividualInProduction = true;
  let rationale =
    "No candidate strategy met all promotion gates (>=2x speedup, >=98% exceptional burst recall, <=1 pp keeper recall degradation, zero safety/operator regressions, bounded memory). Retain individual inference.";

  if (bestBatched && bestMosaic) {
    const mosaicOutperformsBatched =
      bestMosaic.performance.speedupVsIndividual >
        bestBatched.performance.speedupVsIndividual * 1.15 &&
      bestMosaic.quality.exceptionalBurstRecall >=
        bestBatched.quality.exceptionalBurstRecall - 0.01 &&
      bestMosaic.quality.humanKeeperRecall >= bestBatched.quality.humanKeeperRecall - 0.01;

    if (mosaicOutperformsBatched) {
      recommendedId = bestMosaic.strategy.id;
      retainIndividualInProduction = false;
      rationale = `${bestMosaic.strategy.id} meets all promotion gates and outperforms ${bestBatched.strategy.id} (${bestMosaic.performance.speedupVsIndividual}x vs ${bestBatched.performance.speedupVsIndividual}x speedup) at comparable quality.`;
    } else {
      recommendedId = bestBatched.strategy.id;
      retainIndividualInProduction = false;
      rationale = `${bestBatched.strategy.id} meets all promotion gates (${bestBatched.performance.speedupVsIndividual}x speedup, ${(bestBatched.quality.exceptionalBurstRecall * 100).toFixed(1)}% exceptional burst recall) with full per-frame fidelity; no mosaic strategy outperforms batched individual inference at comparable quality.`;
    }
  } else if (bestBatched) {
    recommendedId = bestBatched.strategy.id;
    retainIndividualInProduction = false;
    rationale = `${bestBatched.strategy.id} meets all promotion gates (${bestBatched.performance.speedupVsIndividual}x speedup, 100% per-frame score fidelity) while no mosaic strategy passed all quality/safety gates.`;
  } else if (bestMosaic) {
    recommendedId = bestMosaic.strategy.id;
    retainIndividualInProduction = false;
    rationale = `${bestMosaic.strategy.id} meets all promotion gates (${bestMosaic.performance.speedupVsIndividual}x speedup, ${(bestMosaic.quality.exceptionalBurstRecall * 100).toFixed(1)}% exceptional burst recall, ${(bestMosaic.quality.humanKeeperRecall * 100).toFixed(1)}% keeper recall).`;
  } else if (promotable.length > 0) {
    recommendedId = promotable[0]!.strategy.id;
    retainIndividualInProduction = false;
    rationale = `${recommendedId} meets all promotion gates.`;
  }

  return {
    generatedAt: new Date().toISOString(),
    seed,
    gameCount: options.datasets.length,
    totalPhotos,
    totalBursts,
    keeperEvidenceMode,
    promotionCriteria: PROMOTION_CRITERIA,
    strategies: summaries,
    paretoFrontierStrategyIds: paretoIds,
    recommendation: {
      strategyId: recommendedId,
      retainIndividualInProduction,
      bestPromotableStrategyId: promotable[0]?.strategy.id ?? null,
      bestBatchedStrategyId: bestBatched?.strategy.id ?? null,
      bestMosaicStrategyId: bestMosaic?.strategy.id ?? null,
      rationale,
    },
  };
}

function fmtPct(v: number | null): string {
  return v === null || !Number.isFinite(v) ? "—" : `${(v * 100).toFixed(1)}%`;
}

function fmtNum(v: number | null, digits = 2): string {
  return v === null || !Number.isFinite(v) ? "—" : v.toFixed(digits);
}

/**
 * Renders a privacy-safe Markdown evaluation report containing comparison tables,
 * Pareto frontier, stratified breakdowns, paired bootstrap 95% CIs, failure
 * analysis, and promotion-criteria recommendation.
 */
export function formatBurstInferenceMarkdownReport(
  report: BurstInferenceEvaluationReport,
): string {
  const lines: string[] = [];
  lines.push("# SigLIP-2 Burst Inference Strategy Evaluation");
  lines.push("");
  lines.push(
    `- **Games evaluated:** ${report.gameCount} (${report.totalPhotos.toLocaleString()} photos across ${report.totalBursts.toLocaleString()} bursts)`,
  );
  lines.push(`- **Keeper evidence mode:** \`${report.keeperEvidenceMode}\``);
  lines.push(
    `- **Recommended strategy:** \`${report.recommendation.strategyId}\` (retain individual in production: ${report.recommendation.retainIndividualInProduction ? "yes" : "no"})`,
  );
  lines.push(`- **Rationale:** ${report.recommendation.rationale}`);
  lines.push("");

  lines.push("## Strategy Comparison");
  lines.push("");
  lines.push(
    "| Strategy | Speedup | Wall s/1k | GPU ms/img | Mosaic/Dec ms | Model Execs/1k | Exc. Burst Recall | Keeper Recall | Peak ±1 Recall | False Routine | Portfolio Yield | Safety Reg. | Peak MB | Pareto | Gates |",
  );
  lines.push("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|");
  for (const s of report.strategies) {
    const q = s.quality;
    const p = s.performance;
    lines.push(
      `| \`${s.strategy.id}\` | ${fmtNum(p.speedupVsIndividual, 2)}x | ${fmtNum(p.totalWallSecPer1000Photos, 1)} | ${fmtNum(p.gpuInferenceMsPerPhoto, 2)} | ${fmtNum(p.mosaicAndDecodeMsPerPhoto, 2)} | ${fmtNum(p.modelExecutionsPer1000Photos, 0)} | ${fmtPct(q.exceptionalBurstRecall)} | ${fmtPct(q.humanKeeperRecall)} | ${fmtPct(q.peakMomentRecallWithin1)} | ${fmtPct(q.falseRoutineRate)} | ${fmtPct(q.portfolioApprovedYield)} | ${q.safetyExclusionRegressions + q.operatorProtectionRegressions} | ${fmtNum(p.peakMemoryMb, 1)} | ${s.onParetoFrontier ? "yes" : "no"} | ${s.promotion.passed ? "PASS" : "FAIL"} |`,
    );
  }
  lines.push("");

  lines.push("## Quality-vs-Latency Pareto Frontier");
  lines.push("");
  if (report.paretoFrontierStrategyIds.length === 0) {
    lines.push("No non-dominated strategies without safety regressions.");
  } else {
    for (const id of report.paretoFrontierStrategyIds) {
      const s = report.strategies.find((x) => x.strategy.id === id)!;
      lines.push(
        `- \`${id}\`: **${fmtNum(s.performance.speedupVsIndividual, 2)}x** speedup (${fmtNum(s.performance.totalWallSecPer1000Photos, 1)} s/1k), exceptional burst recall **${fmtPct(s.quality.exceptionalBurstRecall)}**, keeper recall **${fmtPct(s.quality.humanKeeperRecall)}**, agreement r=${fmtNum(s.quality.agreementPearsonR, 3)}`,
      );
    }
  }
  lines.push("");

  lines.push("## Paired Game-Level 95% Confidence Intervals (Delta vs Individual)");
  lines.push("");
  lines.push("| Strategy | Exc. Burst Recall Δ | Keeper Recall Δ | Portfolio Yield Δ | Speedup (95% CI) |");
  lines.push("|---|---|---|---|---|");
  const fmtCi = (ci: ConfidenceInterval95 | null, pct: boolean) => {
    if (!ci) return "—";
    if (pct) {
      return `${(ci.mean * 100).toFixed(2)} pp [${(ci.lower * 100).toFixed(2)}, ${(ci.upper * 100).toFixed(2)}]`;
    }
    return `${ci.mean.toFixed(2)}x [${ci.lower.toFixed(2)}, ${ci.upper.toFixed(2)}]`;
  };
  for (const s of report.strategies) {
    lines.push(
      `| \`${s.strategy.id}\` | ${fmtCi(s.pairedDeltaCi95.exceptionalBurstRecall, true)} | ${fmtCi(s.pairedDeltaCi95.humanKeeperRecall, true)} | ${fmtCi(s.pairedDeltaCi95.portfolioApprovedYield, true)} | ${fmtCi(s.pairedDeltaCi95.speedupVsIndividual, false)} |`,
    );
  }
  lines.push("");

  // Representative failure analysis (top non-reference strategies with failures).
  lines.push("## Representative Failure Analysis");
  lines.push("");
  const withFailures = report.strategies.filter(
    (s) => s.strategy.id !== "individual" && s.failures.length > 0,
  );
  if (withFailures.length === 0) {
    lines.push("No representative failures recorded across candidate strategies.");
  } else {
    for (const s of withFailures.slice(0, 6)) {
      lines.push(`### \`${s.strategy.id}\` (${s.failures.length} sampled)`);
      lines.push("");
      lines.push("| Game | Burst | Failure Category | Burst Len | Framing | Action | Ref Score | Cand Score | Source | Trigger |");
      lines.push("|---|---|---|---:|---|---|---:|---:|---|---|");
      for (const f of s.failures.slice(0, 5)) {
        lines.push(
          `| \`${f.gameId}\` | \`${f.burstId}\` | \`${f.category}\` | ${f.burstLength} | \`${f.framing}\` | \`${f.actionCategory}\` | ${fmtNum(f.referenceScore, 1)} | ${fmtNum(f.candidateScore, 1)} | \`${f.source}\` | \`${f.dominantTrigger ?? "—"}\` |`,
        );
      }
      lines.push("");
    }
  }

  lines.push("## Promotion Criteria Check");
  lines.push("");
  lines.push(
    `Criteria: >=${report.promotionCriteria.minSpeedupVsIndividual}x speedup, >=${(report.promotionCriteria.minExceptionalBurstRecall * 100).toFixed(0)}% exceptional burst recall, <=${(report.promotionCriteria.maxKeeperRecallDegradation * 100).toFixed(0)} pp keeper recall degradation, 0 safety/operator regressions, <=${report.promotionCriteria.maxPeakMemoryMb} MB peak memory.`,
  );
  lines.push("");
  for (const s of report.strategies) {
    if (s.strategy.id === "individual") continue;
    const status = s.promotion.passed ? "PASS" : `FAIL (${s.promotion.reasons.join("; ")})`;
    lines.push(`- \`${s.strategy.id}\`: ${status}`);
  }
  lines.push("");

  return lines.join("\n");
}
