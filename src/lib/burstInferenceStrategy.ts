/**
 * Reusable SigLIP-2 burst inference strategy interface and adaptive refinement
 * engine for evaluating alternative Action processing policies.
 *
 * Key invariant: mosaic predictions are stored strictly as window-level
 * evidence (`WindowEvidence`) and are NEVER assigned directly as per-frame
 * SigLIP scores.
 */

import type {
  Layer3SemanticAnalysis,
  PhotoRecord,
} from "../types";
import type { SiglipZeroShotScores } from "./inferenceStack";
import { computePeakMomentScore } from "./portfolioRanker";
import { hasOperatorPin } from "./burstSelection";
import {
  OFF_BALANCE_HAZARD_INJURY,
  OFF_BALANCE_MAX_FOUL,
  OFF_BALANCE_MAX_INJURY,
  offBalanceCue,
} from "./offBalance";
import {
  composeMosaicRgb,
  computeBoxIoU,
  extractBoundedCropRgb,
  planBurstWindows,
  planSubjectNormalizedCrop,
  type BurstWindowPlan,
  type RgbImageBuffer,
} from "./burstMosaic";

export type BurstInferenceStrategyKind =
  | "individual"
  | "batched"
  | "player-crop"
  | "mosaic-2x2"
  | "mosaic-player-2x2"
  | "mosaic-player-3x3"
  | "mosaic-overlap"
  | "mosaic-adaptive";

export interface BurstInferenceStrategyConfig {
  /** Stable identifier for reports, e.g. "batched-4" or "mosaic-adaptive-20". */
  id: string;
  kind: BurstInferenceStrategyKind;
  /** Batch size for `batched` (2, 4, 8) or batched mosaic/refinement execution. */
  batchSize?: number;
  /** Individual refinement fraction for `mosaic-adaptive` (e.g. 0.1, 0.2, 0.3, 0.5). */
  refinementBudget?: number;
  /** Underlying mosaic grid for `mosaic-adaptive` (defaults to `mosaic-player-2x2`). */
  adaptiveBaseMosaic?: "mosaic-2x2" | "mosaic-player-2x2" | "mosaic-overlap";
  /** Whether `mosaic-overlap` uses subject-normalized crops (default: true). */
  overlapUseSubjectCrops?: boolean;
  /** Max mosaic canvas dimension in pixels (bounded <= 512). */
  canvasPx?: number;
}

export const ADAPTIVE_REFINEMENT_BUDGETS = [0.1, 0.2, 0.3, 0.5] as const;
export const BATCH_SIZES = [2, 4, 8] as const;

export const DEFAULT_EVALUATION_STRATEGIES: readonly BurstInferenceStrategyConfig[] = [
  { id: "individual", kind: "individual", batchSize: 1 },
  { id: "batched-2", kind: "batched", batchSize: 2 },
  { id: "batched-4", kind: "batched", batchSize: 4 },
  { id: "batched-8", kind: "batched", batchSize: 8 },
  { id: "player-crop", kind: "player-crop", batchSize: 1 },
  { id: "mosaic-2x2", kind: "mosaic-2x2", batchSize: 1 },
  { id: "mosaic-player-2x2", kind: "mosaic-player-2x2", batchSize: 1 },
  { id: "mosaic-player-3x3", kind: "mosaic-player-3x3", batchSize: 1 },
  { id: "mosaic-overlap", kind: "mosaic-overlap", batchSize: 1, overlapUseSubjectCrops: true },
  { id: "mosaic-adaptive-10", kind: "mosaic-adaptive", refinementBudget: 0.1, adaptiveBaseMosaic: "mosaic-player-2x2" },
  { id: "mosaic-adaptive-20", kind: "mosaic-adaptive", refinementBudget: 0.2, adaptiveBaseMosaic: "mosaic-player-2x2" },
  { id: "mosaic-adaptive-30", kind: "mosaic-adaptive", refinementBudget: 0.3, adaptiveBaseMosaic: "mosaic-player-2x2" },
  { id: "mosaic-adaptive-50", kind: "mosaic-adaptive", refinementBudget: 0.5, adaptiveBaseMosaic: "mosaic-player-2x2" },
];

export interface WindowEvidence {
  windowId: string;
  burstId: string;
  frameIds: string[];
  gridCols: number;
  gridRows: number;
  filledSlots: number;
  totalSlots: number;
  incompleteGrid: boolean;
  /** Window-level SigLIP-2 prediction (never copied directly onto individual frames). */
  scores: SiglipZeroShotScores;
  /** Derived window-level peak moment intensity (0..100). */
  peakMomentScore: number;
  /** Whether the window shows any injury/foul hazard signal. */
  hasSafetyHazard: boolean;
}

export interface AdaptiveRefinementTriggerScores {
  photoId: string;
  windowId: string;
  burstId: string;
  semanticActionIntensity: number;
  predictionUncertainty: number;
  poseMovementAndShooting: number;
  goalieCelebrationInteraction: number;
  subjectChanges: number;
  poseMosaicDisagreement: number;
  safetyOrOperatorProtected: boolean;
  /** Combined priority score (0..100) for ranking refinement candidates. */
  priorityScore: number;
  dominantTrigger:
    | "safety_or_operator"
    | "semantic_action"
    | "uncertainty"
    | "pose_movement"
    | "goalie_celebration_interaction"
    | "subject_change"
    | "pose_mosaic_disagreement";
}

export type FrameScoreSource =
  | "individual"
  | "batched"
  | "player_crop"
  | "window_only"
  | "adaptive_refined";

export interface FrameInferenceOutcome {
  photoId: string;
  burstId: string;
  source: FrameScoreSource;
  /** Present ONLY when this frame received individual/batched/crop/refined inference. */
  individualScores: SiglipZeroShotScores | null;
  /** Window-level evidence covering this frame (may be multiple for overlapping mosaics). */
  windowEvidenceIds: string[];
  /** Highest window-level peak moment score covering this frame (screening signal only). */
  windowPeakMomentHint: number | null;
  /** Whether any covering window flagged a safety hazard. */
  windowSafetyHazard: boolean;
  /** Adaptive refinement trigger breakdown when evaluated by `mosaic-adaptive`. */
  refinementTrigger?: AdaptiveRefinementTriggerScores;
}

export interface StrategyPerformanceMetrics {
  eligiblePhotoCount: number;
  burstCount: number;
  windowCount: number;
  incompleteGridCount: number;
  refinedPhotoCount: number;
  mandatorySafetyRefinements: number;
  modelExecutions: number;
  gpuInferenceMs: number;
  mosaicAndDecodeMs: number;
  totalWallMs: number;
  peakMemoryBytes: number;
  fallbackCount: number;
}

export interface StrategyExecutionResult {
  strategy: BurstInferenceStrategyConfig;
  outcomesByPhotoId: Map<string, FrameInferenceOutcome>;
  windowsById: Map<string, WindowEvidence>;
  performance: StrategyPerformanceMetrics;
}

export interface ActionInferenceBackendInput {
  key: string;
  photoIds: readonly string[];
  image?: RgbImageBuffer;
  kind: "full_frame" | "player_crop" | "mosaic";
}

export interface ActionInferenceBackendResult {
  scores: SiglipZeroShotScores;
  inferenceMs: number;
  fallback: boolean;
}

export interface ActionInferenceBatchBackendResult {
  scores: SiglipZeroShotScores[];
  inferenceMs: number;
  modelExecutions: number;
  fallbackCount: number;
}

/**
 * Injectable backend so the exact same strategy code runs on:
 * - real Chrome WebGPU (`runSiglipZeroShot` / `runSiglipZeroShotBatch`)
 * - Node ONNX Runtime (with disk caching in `scripts/eval-burst-inference.mjs`)
 * - deterministic synthetic fixtures (`tests/burstInferenceStrategy.test.ts`)
 */
export interface ActionInferenceBackend {
  /** Loads RGB pixels for a photo when crop/mosaic composition is needed. */
  loadRgb(photoId: string): Promise<{ image: RgbImageBuffer; decodeMs: number }>;
  /** Scores a single image (full frame, player crop, or composed mosaic). */
  scoreSingle(input: ActionInferenceBackendInput): Promise<ActionInferenceBackendResult>;
  /** Scores a batch of independent images in one GPU forward pass. */
  scoreBatch(inputs: readonly ActionInferenceBackendInput[]): Promise<ActionInferenceBatchBackendResult>;
}

function clamp100(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(100, value));
}

export function isWindowSafetyHazard(scores: SiglipZeroShotScores): boolean {
  const ob = scores.siglipMoments?.offBalance;
  if (!ob) return false;
  return ob.injury >= OFF_BALANCE_MAX_INJURY || ob.foul > OFF_BALANCE_MAX_FOUL;
}

export function computeWindowPeakMoment(scores: SiglipZeroShotScores): number {
  const momentPeak = scores.siglipMoments
    ? computePeakMomentScore(scores.siglipMoments)
    : 0;
  const groupPeak = scores.siglipGroup
    ? Math.max(
        scores.siglipGroup.celebrationGroupScore,
        scores.siglipGroup.duelGroupScore,
        scores.siglipGroup.connectionGroupScore * 0.85,
      )
    : 0;
  return clamp100(Math.max(scores.siglipActionScore, momentPeak, groupPeak));
}

function computeFramePoseCue(photo: PhotoRecord): number {
  const l2 = photo.layer2;
  if (!l2 || l2.fallbackReason || !l2.poseScores) return 0;
  const ps = l2.poseScores;
  return clamp100(
    Math.max(
      ps.shootingReach,
      ps.goalieSave,
      ps.celebration,
      ps.flying,
      ps.collision,
      ps.falling,
      l2.poseMovementScore * 0.9,
    ),
  );
}

/**
 * Evaluates all 6 adaptive refinement trigger families + safety/operator
 * protection for every frame in a screened mosaic window.
 */
export function scoreAdaptiveRefinementTriggers(
  burstFrames: readonly PhotoRecord[],
  windowPlan: BurstWindowPlan,
  windowEvidence: WindowEvidence,
): AdaptiveRefinementTriggerScores[] {
  const scores = windowEvidence.scores;
  const moments = scores.siglipMoments;
  const group = scores.siglipGroup;

  // 1. Semantic action intensity (0..100)
  const semanticActionIntensity = clamp100(
    Math.max(scores.siglipActionScore, windowEvidence.peakMomentScore),
  );

  // 2. Prediction uncertainty (0..100): highest near decision boundaries (~45-68)
  // or when action/portrait/moment axes are tightly clustered / ambiguous.
  const boundaryDistance = Math.min(
    Math.abs(semanticActionIntensity - 58),
    Math.abs(scores.siglipActionScore - 52),
  );
  const boundaryUncertainty = clamp100(100 - boundaryDistance * 3.2);
  const axisSpread = Math.abs(scores.siglipActionScore - scores.siglipPortraitScore);
  const axisAmbiguity = clamp100(80 - axisSpread * 2.0);
  const incompleteBoost = windowPlan.incompleteGrid ? 10 : 0;
  const predictionUncertainty = clamp100(
    0.65 * boundaryUncertainty + 0.35 * axisAmbiguity + incompleteBoost,
  );

  // 4. Goalie, celebration, and interaction evidence (window + frame)
  const windowSpecialCue = clamp100(
    Math.max(
      moments?.goalieSaveScore ?? 0,
      moments?.reactionScore ?? 0,
      moments?.netActionScore ?? 0,
      moments?.panoShotOnGoalScore ?? 0,
      group?.celebrationGroupScore ?? 0,
      group?.duelGroupScore ?? 0,
      group?.connectionGroupScore ?? 0,
    ),
  );

  const results: AdaptiveRefinementTriggerScores[] = [];

  for (let localIdx = 0; localIdx < windowPlan.burstFrameIndices.length; localIdx += 1) {
    const burstIdx = windowPlan.burstFrameIndices[localIdx]!;
    const photo = burstFrames[burstIdx]!;
    const prevPhoto = burstIdx > 0 ? burstFrames[burstIdx - 1] : undefined;

    // 3. Pose movement and shooting cues (frame-level + frame-to-frame delta)
    const poseCue = computeFramePoseCue(photo);
    const prevPoseCue = prevPhoto ? computeFramePoseCue(prevPhoto) : poseCue;
    const poseDelta = Math.abs(poseCue - prevPoseCue);
    const poseMovementAndShooting = clamp100(Math.max(poseCue, poseCue * 0.7 + poseDelta * 1.4));

    // Frame-level goalie / celebration / group / panoramic boost
    const l2 = photo.layer2;
    const frameGroupCue =
      l2?.groupInteraction &&
      l2.groupInteraction.subjects.length >= 2 &&
      l2.groupInteraction.primaryCategory !== "incidental_group"
        ? 72
        : 0;
    const framePanoCue =
      photo.panoramicAction && photo.panoramicAction.isCandidate && photo.panoramicAction.confidence >= 0.55
        ? 76
        : 0;
    const frameGoalieCelebCue = l2?.poseScores
      ? Math.max(l2.poseScores.goalieSave, l2.poseScores.celebration)
      : 0;
    const goalieCelebrationInteraction = clamp100(
      Math.max(windowSpecialCue, frameGroupCue, framePanoCue, frameGoalieCelebCue),
    );

    // 5. Subject changes (box shift, subject count change, framing shift)
    let subjectChanges = 0;
    if (prevPhoto) {
      const prevL2 = prevPhoto.layer2;
      const boxIoU = computeBoxIoU(prevL2?.primarySubjectBox, l2?.primarySubjectBox);
      const boxShiftScore =
        prevL2?.primarySubjectBox && l2?.primarySubjectBox
          ? clamp100((1 - boxIoU) * 100)
          : prevL2?.playerCount !== l2?.playerCount
            ? 80
            : 0;
      const countDelta = Math.abs((l2?.playerCount ?? 0) - (prevL2?.playerCount ?? 0));
      const framingChanged =
        prevL2?.framingType && l2?.framingType && prevL2.framingType !== l2.framingType ? 45 : 0;
      subjectChanges = clamp100(
        Math.max(boxShiftScore, countDelta >= 2 ? 85 : countDelta === 1 ? 50 : 0, framingChanged),
      );
    }

    // 6. Disagreement between pose and mosaic evidence
    const hasPose = Boolean(l2 && !l2.fallbackReason && l2.playerCount > 0 && l2.poseScores);
    const poseMosaicDisagreement = hasPose
      ? clamp100(Math.abs(poseCue - semanticActionIntensity) * 1.4)
      : 0;

    // 7. Safety & operator protections
    const hasOffBalancePoseCue = offBalanceCue(photo) !== null;
    const operatorProtected = hasOperatorPin(photo);
    const safetyOrOperatorProtected =
      hasOffBalancePoseCue || windowEvidence.hasSafetyHazard || operatorProtected;

    const weightedScore = clamp100(
      0.26 * semanticActionIntensity +
        0.18 * goalieCelebrationInteraction +
        0.18 * poseMovementAndShooting +
        0.15 * poseMosaicDisagreement +
        0.13 * predictionUncertainty +
        0.10 * subjectChanges,
    );

    // Also allow any single very strong cue to lift priority so rare moments aren't averaged out.
    const peakSingleCue = Math.max(
      semanticActionIntensity,
      goalieCelebrationInteraction,
      poseMovementAndShooting,
      poseMosaicDisagreement * 0.92,
      predictionUncertainty * 0.88,
      subjectChanges * 0.85,
    );

    const priorityScore = safetyOrOperatorProtected
      ? 100
      : clamp100(0.55 * weightedScore + 0.45 * peakSingleCue);

    let dominantTrigger: AdaptiveRefinementTriggerScores["dominantTrigger"];
    if (safetyOrOperatorProtected) {
      dominantTrigger = "safety_or_operator";
    } else {
      const pairs: Array<[AdaptiveRefinementTriggerScores["dominantTrigger"], number]> = [
        ["semantic_action", semanticActionIntensity],
        ["uncertainty", predictionUncertainty],
        ["pose_movement", poseMovementAndShooting],
        ["goalie_celebration_interaction", goalieCelebrationInteraction],
        ["subject_change", subjectChanges],
        ["pose_mosaic_disagreement", poseMosaicDisagreement],
      ];
      pairs.sort((a, b) => b[1] - a[1]);
      dominantTrigger = pairs[0]![0];
    }

    results.push({
      photoId: photo.id,
      windowId: windowPlan.windowId,
      burstId: windowPlan.burstId,
      semanticActionIntensity: Math.round(semanticActionIntensity * 10) / 10,
      predictionUncertainty: Math.round(predictionUncertainty * 10) / 10,
      poseMovementAndShooting: Math.round(poseMovementAndShooting * 10) / 10,
      goalieCelebrationInteraction: Math.round(goalieCelebrationInteraction * 10) / 10,
      subjectChanges: Math.round(subjectChanges * 10) / 10,
      poseMosaicDisagreement: Math.round(poseMosaicDisagreement * 10) / 10,
      safetyOrOperatorProtected,
      priorityScore: Math.round(priorityScore * 10) / 10,
      dominantTrigger,
    });
  }

  return results;
}

/**
 * Executes a single burst inference strategy deterministically over a set of
 * reconstructed chronological bursts.
 */
export async function executeBurstInferenceStrategy(
  bursts: readonly (readonly PhotoRecord[])[],
  strategy: BurstInferenceStrategyConfig,
  backend: ActionInferenceBackend,
): Promise<StrategyExecutionResult> {
  const wallStarted = performance.now();
  const outcomesByPhotoId = new Map<string, FrameInferenceOutcome>();
  const windowsById = new Map<string, WindowEvidence>();

  let eligiblePhotoCount = 0;
  let windowCount = 0;
  let incompleteGridCount = 0;
  let refinedPhotoCount = 0;
  let mandatorySafetyRefinements = 0;
  let modelExecutions = 0;
  let gpuInferenceMs = 0;
  let mosaicAndDecodeMs = 0;
  let peakMemoryBytes = 0;
  let fallbackCount = 0;

  const trackMemory = (bytes: number) => {
    if (bytes > peakMemoryBytes) peakMemoryBytes = bytes;
  };

  // Flatten eligible frames in deterministic burst order while preserving burst IDs.
  const normalizedBursts = bursts
    .filter((b) => b.length > 0)
    .map((group, idx) => ({
      burstId: group[0]!.burstId || `burst_${String(idx + 1).padStart(4, "0")}`,
      frames: group,
    }));

  for (const b of normalizedBursts) {
    eligiblePhotoCount += b.frames.length;
  }

  if (strategy.kind === "individual") {
    for (const burst of normalizedBursts) {
      for (const photo of burst.frames) {
        const res = await backend.scoreSingle({
          key: `individual:${photo.id}`,
          photoIds: [photo.id],
          kind: "full_frame",
        });
        modelExecutions += 1;
        gpuInferenceMs += res.inferenceMs;
        if (res.fallback) fallbackCount += 1;
        outcomesByPhotoId.set(photo.id, {
          photoId: photo.id,
          burstId: burst.burstId,
          source: "individual",
          individualScores: res.scores,
          windowEvidenceIds: [],
          windowPeakMomentHint: null,
          windowSafetyHazard: isWindowSafetyHazard(res.scores),
        });
      }
    }
  } else if (strategy.kind === "batched") {
    const batchSize = Math.max(1, Math.floor(strategy.batchSize ?? 4));
    const flat: Array<{ photo: PhotoRecord; burstId: string }> = [];
    for (const burst of normalizedBursts) {
      for (const photo of burst.frames) {
        flat.push({ photo, burstId: burst.burstId });
      }
    }
    for (let i = 0; i < flat.length; i += batchSize) {
      const slice = flat.slice(i, i + batchSize);
      const batchInputs: ActionInferenceBackendInput[] = slice.map((item) => ({
        key: `individual:${item.photo.id}`,
        photoIds: [item.photo.id],
        kind: "full_frame",
      }));
      // Estimate batch tensor memory (float32 3*256*256 per item = ~0.78 MB/item).
      trackMemory(slice.length * 3 * 256 * 256 * 4);
      const res = await backend.scoreBatch(batchInputs);
      modelExecutions += res.modelExecutions;
      gpuInferenceMs += res.inferenceMs;
      fallbackCount += res.fallbackCount;
      for (let j = 0; j < slice.length; j += 1) {
        const item = slice[j]!;
        const scores = res.scores[j]!;
        outcomesByPhotoId.set(item.photo.id, {
          photoId: item.photo.id,
          burstId: item.burstId,
          source: "batched",
          individualScores: scores,
          windowEvidenceIds: [],
          windowPeakMomentHint: null,
          windowSafetyHazard: isWindowSafetyHazard(scores),
        });
      }
    }
  } else if (strategy.kind === "player-crop") {
    for (const burst of normalizedBursts) {
      let prevCrop = null;
      for (const photo of burst.frames) {
        const planned = planSubjectNormalizedCrop(photo, prevCrop);
        prevCrop = planned;
        const loaded = await backend.loadRgb(photo.id);
        mosaicAndDecodeMs += loaded.decodeMs;
        const cropped = extractBoundedCropRgb(loaded.image, planned.box, strategy.canvasPx ?? 384);
        mosaicAndDecodeMs += cropped.compositionMs;
        trackMemory(loaded.image.data.byteLength + cropped.estimatedBytes);

        const res = await backend.scoreSingle({
          key: `player-crop:${photo.id}`,
          photoIds: [photo.id],
          image: cropped.image,
          kind: "player_crop",
        });
        modelExecutions += 1;
        gpuInferenceMs += res.inferenceMs;
        if (res.fallback) fallbackCount += 1;
        outcomesByPhotoId.set(photo.id, {
          photoId: photo.id,
          burstId: burst.burstId,
          source: "player_crop",
          individualScores: res.scores,
          windowEvidenceIds: [],
          windowPeakMomentHint: null,
          windowSafetyHazard: isWindowSafetyHazard(res.scores),
        });
      }
    }
  } else {
    // Mosaic-based strategies: mosaic-2x2, mosaic-player-2x2, mosaic-player-3x3,
    // mosaic-overlap, mosaic-adaptive.
    const baseKind =
      strategy.kind === "mosaic-adaptive"
        ? (strategy.adaptiveBaseMosaic ?? "mosaic-player-2x2")
        : strategy.kind;

    const gridCols = baseKind === "mosaic-player-3x3" ? 3 : 2;
    const gridRows = baseKind === "mosaic-player-3x3" ? 3 : 2;
    const stride = baseKind === "mosaic-overlap" ? 2 : gridCols * gridRows;
    const useSubjectCrops =
      baseKind === "mosaic-player-2x2" ||
      baseKind === "mosaic-player-3x3" ||
      (baseKind === "mosaic-overlap" && strategy.overlapUseSubjectCrops !== false);

    // Initialize frame outcomes as window-only before screening.
    for (const burst of normalizedBursts) {
      for (const photo of burst.frames) {
        outcomesByPhotoId.set(photo.id, {
          photoId: photo.id,
          burstId: burst.burstId,
          source: "window_only",
          individualScores: null,
          windowEvidenceIds: [],
          windowPeakMomentHint: null,
          windowSafetyHazard: false,
        });
      }
    }

    const triggerCandidates = new Map<string, AdaptiveRefinementTriggerScores>();

    for (const burst of normalizedBursts) {
      const plans = planBurstWindows(burst.frames, {
        burstId: burst.burstId,
        gridCols,
        gridRows,
        stride,
        useSubjectCrops,
      });

      // Bounded per-burst RGB cache for overlapping windows so frames aren't decoded twice.
      const burstRgbCache = new Map<string, RgbImageBuffer>();
      let burstRgbBytes = 0;

      for (const plan of plans) {
        windowCount += 1;
        if (plan.incompleteGrid) incompleteGridCount += 1;

        for (const frameId of plan.frameIds) {
          if (!burstRgbCache.has(frameId)) {
            const loaded = await backend.loadRgb(frameId);
            mosaicAndDecodeMs += loaded.decodeMs;
            burstRgbCache.set(frameId, loaded.image);
            burstRgbBytes += loaded.image.data.byteLength;
          }
        }

        const composed = composeMosaicRgb(plan, burstRgbCache, {
          canvasPx: strategy.canvasPx,
        });
        mosaicAndDecodeMs += composed.compositionMs;
        trackMemory(burstRgbBytes + composed.estimatedBytes);

        // Single-frame burst runs as a 1x1 window — if full-frame or crop, it's direct per-frame evidence.
        const inputKind = plan.isSingleFrameBurst
          ? useSubjectCrops
            ? "player_crop"
            : "full_frame"
          : "mosaic";

        const res = await backend.scoreSingle({
          key: `${baseKind}:${plan.windowId}:${plan.frameIds.join(",")}`,
          photoIds: plan.frameIds,
          image: composed.image,
          kind: inputKind,
        });
        modelExecutions += 1;
        gpuInferenceMs += res.inferenceMs;
        if (res.fallback) fallbackCount += 1;

        const peakMomentScore = computeWindowPeakMoment(res.scores);
        const hasSafetyHazard = isWindowSafetyHazard(res.scores);

        const evidence: WindowEvidence = {
          windowId: plan.windowId,
          burstId: plan.burstId,
          frameIds: [...plan.frameIds],
          gridCols: plan.gridCols,
          gridRows: plan.gridRows,
          filledSlots: plan.filledSlots,
          totalSlots: plan.totalSlots,
          incompleteGrid: plan.incompleteGrid,
          scores: res.scores,
          peakMomentScore,
          hasSafetyHazard,
        };
        windowsById.set(plan.windowId, evidence);

        for (const frameId of plan.frameIds) {
          const outcome = outcomesByPhotoId.get(frameId)!;
          outcome.windowEvidenceIds.push(plan.windowId);
          outcome.windowPeakMomentHint =
            outcome.windowPeakMomentHint === null
              ? peakMomentScore
              : Math.max(outcome.windowPeakMomentHint, peakMomentScore);
          outcome.windowSafetyHazard = outcome.windowSafetyHazard || hasSafetyHazard;

          // Single-frame bursts had no mosaic mixing, so the 1x1 score IS direct frame evidence.
          if (plan.isSingleFrameBurst) {
            outcome.source = useSubjectCrops ? "player_crop" : "individual";
            outcome.individualScores = res.scores;
          }
        }

        if (strategy.kind === "mosaic-adaptive" && !plan.isSingleFrameBurst) {
          const triggers = scoreAdaptiveRefinementTriggers(burst.frames, plan, evidence);
          for (const trig of triggers) {
            const existing = triggerCandidates.get(trig.photoId);
            if (!existing || trig.priorityScore > existing.priorityScore) {
              triggerCandidates.set(trig.photoId, trig);
            }
          }
        }
      }

      // Free per-burst RGB cache immediately to keep memory strictly bounded.
      burstRgbCache.clear();
    }

    // Selective individual refinement pass for `mosaic-adaptive`.
    if (strategy.kind === "mosaic-adaptive") {
      const budgetFraction = Math.max(0, Math.min(1, strategy.refinementBudget ?? 0.2));
      const budgetCount = Math.round(eligiblePhotoCount * budgetFraction);

      const candidates = [...triggerCandidates.values()].sort((a, b) => {
        if (a.safetyOrOperatorProtected !== b.safetyOrOperatorProtected) {
          return a.safetyOrOperatorProtected ? -1 : 1;
        }
        if (b.priorityScore !== a.priorityScore) {
          return b.priorityScore - a.priorityScore;
        }
        return a.photoId.localeCompare(b.photoId);
      });

      const selectedToRefine: AdaptiveRefinementTriggerScores[] = [];
      for (const candidate of candidates) {
        const outcome = outcomesByPhotoId.get(candidate.photoId)!;
        outcome.refinementTrigger = candidate;
        if (candidate.safetyOrOperatorProtected) {
          selectedToRefine.push(candidate);
          mandatorySafetyRefinements += 1;
        } else if (selectedToRefine.length < budgetCount) {
          selectedToRefine.push(candidate);
        }
      }

      const refineBatchSize = Math.max(1, Math.floor(strategy.batchSize ?? 1));
      for (let i = 0; i < selectedToRefine.length; i += refineBatchSize) {
        const slice = selectedToRefine.slice(i, i + refineBatchSize);
        if (refineBatchSize > 1 && slice.length > 1) {
          const res = await backend.scoreBatch(
            slice.map((c) => ({
              key: `individual:${c.photoId}`,
              photoIds: [c.photoId],
              kind: "full_frame" as const,
            })),
          );
          modelExecutions += res.modelExecutions;
          gpuInferenceMs += res.inferenceMs;
          fallbackCount += res.fallbackCount;
          for (let j = 0; j < slice.length; j += 1) {
            const c = slice[j]!;
            const outcome = outcomesByPhotoId.get(c.photoId)!;
            outcome.source = "adaptive_refined";
            outcome.individualScores = res.scores[j]!;
            refinedPhotoCount += 1;
          }
        } else {
          for (const c of slice) {
            const res = await backend.scoreSingle({
              key: `individual:${c.photoId}`,
              photoIds: [c.photoId],
              kind: "full_frame",
            });
            modelExecutions += 1;
            gpuInferenceMs += res.inferenceMs;
            if (res.fallback) fallbackCount += 1;
            const outcome = outcomesByPhotoId.get(c.photoId)!;
            outcome.source = "adaptive_refined";
            outcome.individualScores = res.scores;
            refinedPhotoCount += 1;
          }
        }
      }
    }
  }

  return {
    strategy,
    outcomesByPhotoId,
    windowsById,
    performance: {
      eligiblePhotoCount,
      burstCount: normalizedBursts.length,
      windowCount,
      incompleteGridCount,
      refinedPhotoCount,
      mandatorySafetyRefinements,
      modelExecutions,
      gpuInferenceMs,
      mosaicAndDecodeMs,
      totalWallMs: performance.now() - wallStarted,
      peakMemoryBytes,
      fallbackCount,
    },
  };
}

/**
 * Produces a cloned `PhotoRecord[]` reflecting a strategy's outcomes for
 * downstream `rankGamePhotos(...)` portfolio evaluation.
 *
 * Strictly enforces the invariant: `window_only` frames NEVER receive a global
 * mosaic score on `layer3.siglipActionScore`. If a covering window flagged a
 * safety hazard, `offBalance` hazard scores are retained solely as a conservative
 * review-withhold guard so safety exclusions never regress.
 */
export function applyStrategyOutcomesToPhotos(
  photos: readonly PhotoRecord[],
  result: StrategyExecutionResult,
): PhotoRecord[] {
  return photos.map((photo) => {
    const outcome = result.outcomesByPhotoId.get(photo.id);
    if (!outcome) return photo;

    const baseLayer3: Layer3SemanticAnalysis = photo.layer3 ?? {
      siglipActionScore: null,
      siglipPortraitScore: null,
      siglipFramingScore: null,
      siglipFallbackReason: null,
      vlmAnalyzed: false,
      detectedPlayers: [],
      actions: [],
      caption: "",
      vlmCoolnessScore: null,
      vlmFaceEyesVisible: null,
      needsJerseyReview: false,
      modelUsed: null,
    };

    if (outcome.individualScores) {
      const s = outcome.individualScores;
      return {
        ...photo,
        layer3: {
          ...baseLayer3,
          siglipActionScore: s.siglipActionScore,
          siglipPortraitScore: s.siglipPortraitScore,
          siglipFramingScore: s.siglipFramingScore,
          siglipMoments: s.siglipMoments,
          siglipGroup: s.siglipGroup,
          siglipPromptVersion: s.siglipPromptVersion,
          siglipFallbackReason: s.siglipFallbackReason,
        },
      };
    }

    // Window-only frame: NEVER assign global mosaic score to individual frame!
    // If a covering window detected a safety hazard, preserve conservative review withhold.
    const safetyGuardMoments = outcome.windowSafetyHazard
      ? {
          effortScore: 0,
          goalieSaveScore: 0,
          netActionScore: 0,
          reactionScore: 0,
          offBalance: {
            lossOfControl: 0,
            injury: OFF_BALANCE_HAZARD_INJURY,
            foul: OFF_BALANCE_MAX_FOUL + 1,
          },
        }
      : undefined;

    return {
      ...photo,
      layer3: {
        ...baseLayer3,
        siglipActionScore: null,
        siglipPortraitScore: null,
        siglipFramingScore: null,
        siglipMoments: safetyGuardMoments,
        siglipGroup: undefined,
        siglipFallbackReason: null,
      },
    };
  });
}
