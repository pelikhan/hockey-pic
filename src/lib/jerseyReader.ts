import { RawImage, type ImageToTextPipeline, type Tensor } from "@huggingface/transformers";

import type {
  BurstIdentityRead,
  JerseyReadTarget,
  JerseyReadTargetResult,
  JerseyScanRoiKind,
} from "../types";
import { planJerseyOcrRois, type JerseyOcrCropPlan } from "./jerseyOcr";
import { warpRectifiedCropRgba } from "./jerseyRoi";

const DIGIT_KINDS: ReadonlySet<JerseyScanRoiKind> = new Set(["back_number", "left_sleeve", "right_sleeve"]);
const MAX_NEW_TOKENS = 6;

export interface DecodedText {
  text: string;
  /** Minimum per-step probability of the greedy decode (0..1). */
  confidence: number;
}

export type CropDecoder = (image: RawImage) => Promise<DecodedText>;

/** Digit-bearing, pose-rectified crops for one detection, most reliable first. */
export function planTargetCrops(
  target: Pick<JerseyReadTarget, "box" | "keypoints" | "maxCrops">,
  width: number,
  height: number,
): JerseyOcrCropPlan[] {
  return planJerseyOcrRois(target.keypoints, target.box, null, width, height)
    .filter((plan) => DIGIT_KINDS.has(plan.kind))
    .slice(0, Math.max(0, target.maxCrops));
}

function rgbaToRgbImage(rgba: Uint8ClampedArray, width: number, height: number): RawImage {
  const rgb = new Uint8ClampedArray(width * height * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4, j += 3) {
    rgb[j] = rgba[i]!;
    rgb[j + 1] = rgba[i + 1]!;
    rgb[j + 2] = rgba[i + 2]!;
  }
  return new RawImage(rgb, width, height, 3);
}

/** Reads every planned crop of every target on one decoded frame. */
export async function readJerseyTargets(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  targets: readonly JerseyReadTarget[],
  decode: CropDecoder,
): Promise<JerseyReadTargetResult[]> {
  const results: JerseyReadTargetResult[] = [];
  for (const target of targets) {
    const reads: BurstIdentityRead[] = [];
    for (const plan of planTargetCrops(target, width, height)) {
      const crop = warpRectifiedCropRgba(rgba, width, height, plan.roi, plan.outWidth, plan.outHeight);
      const decoded = await decode(rgbaToRgbImage(crop, plan.outWidth, plan.outHeight));
      reads.push({
        cacheKey: target.cacheKey,
        kind: plan.kind,
        text: decoded.text.trim(),
        confidence: Math.max(0, Math.min(1, decoded.confidence)),
        roiConfidence: plan.roi.confidence,
      });
    }
    results.push({ observationKey: target.observationKey, reads });
  }
  return results;
}

/** Largest softmax probability of the first row of a `[batch, vocab]` logits tensor. */
export function maxSoftmaxProbability(logits: Pick<Tensor, "data" | "dims">): number {
  const vocab = logits.dims.at(-1) ?? 0;
  const data = logits.data as Float32Array;
  if (vocab <= 0) return 0;
  let max = -Infinity;
  for (let i = 0; i < vocab; i += 1) if (data[i]! > max) max = data[i]!;
  if (!Number.isFinite(max)) return 0;
  let sum = 0;
  for (let i = 0; i < vocab; i += 1) sum += Math.exp(data[i]! - max);
  return sum > 0 ? 1 / sum : 0;
}

/**
 * Greedy image-to-text decode that records the chosen token's probability at each
 * step. The lowest step probability is the read's confidence, so an uncertain digit
 * or an uncertain end of the number both lower it.
 */
export function createCropDecoder(recognizer: ImageToTextPipeline): CropDecoder {
  return async (image) => {
    const inputs = await recognizer.processor(image);
    const probabilities: number[] = [];
    const recorder = (_inputIds: bigint[][], logits: Tensor) => {
      probabilities.push(maxSoftmaxProbability(logits));
      return logits;
    };
    const generate = recognizer.model.generate as (options: Record<string, unknown>) => Promise<Tensor>;
    let ids: Tensor | undefined;
    try {
      ids = await generate.call(recognizer.model, {
        ...inputs,
        max_new_tokens: MAX_NEW_TOKENS,
        do_sample: false,
        num_beams: 1,
        logits_processor: [recorder],
      });
      const text = recognizer.tokenizer.batch_decode(ids, { skip_special_tokens: true })[0] ?? "";
      return { text, confidence: probabilities.length > 0 ? Math.min(...probabilities) : 0 };
    } finally {
      ids?.dispose?.();
      for (const value of Object.values(inputs as Record<string, { dispose?: () => void }>)) value?.dispose?.();
    }
  };
}
