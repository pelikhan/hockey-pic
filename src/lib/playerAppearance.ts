import type {
  BoundingBoxNormalized,
  HairColorCategory,
  HairLengthCategory,
  PlayerAppearanceFeatures,
  PlayerAppearanceMatchSummary,
  PlayerAppearancePrototype,
  StickColorCategory,
} from "../types";

/**
 * Verified Hugging Face ONNX / Transformers.js models for player appearance & Re-ID.
 * `siglip2` is already loaded by default in `DEFAULT_PIPELINE_CONFIG.siglipModelId`;
 * the remaining models are opt-in via `PipelineConfig` so default installs require
 * zero additional model downloads.
 */
export const RECOMMENDED_PLAYER_FEATURE_MODELS = {
  siglip2: "onnx-community/siglip2-base-patch16-256-ONNX",
  hairParsingFast: "Xenova/segformer_b0_clothes",
  hairParsingDetailed: "Xenova/segformer_b2_clothes",
  faceParsing: "jonathandinu/face-parsing",
  playerReid: "onnx-community/dinov3-vits16-pretrain-lvd1689m-ONNX",
  stickDetector: "onnx-community/grounding-dino-tiny-ONNX",
} as const;

export const SIGLIP_APPEARANCE_LABELS = {
  // Hair length under a hockey helmet
  hairLong1:
    "ice hockey player with long hair, a ponytail, or a braid hanging out below the back of the hockey helmet",
  hairLong2:
    "hockey player with long flowing hair visible past the helmet collar and shoulders",
  hairShort:
    "ice hockey player with short cropped hair trimmed close above the collar under a helmet",
  hairHidden:
    "ice hockey player with no hair visible outside the hockey helmet",

  // Hair color
  hairBlonde:
    "ice hockey player with blonde, light golden, or dirty blonde hair visible under the helmet",
  hairBrown:
    "ice hockey player with medium brown or brunette hair visible under the helmet",
  hairBlack:
    "ice hockey player with jet black or very dark hair visible under the helmet",
  hairRed:
    "ice hockey player with red, auburn, or ginger hair visible under the helmet",

  // Hockey stick shaft / blade color
  stickBlack:
    "ice hockey player holding a black carbon-fiber hockey stick",
  stickWhite:
    "ice hockey player holding a white hockey stick with a bright white shaft",
  stickYellow:
    "ice hockey player holding a bright yellow or neon yellow-green hockey stick",
  stickOrange:
    "ice hockey player holding a bright orange hockey stick",
  stickGreen:
    "ice hockey player holding a green hockey stick",
  stickBlue:
    "ice hockey player holding a blue hockey stick",
  stickRed:
    "ice hockey player holding a red hockey stick",
  stickSilver:
    "ice hockey player holding a silver, chrome, or metallic grey hockey stick",
} as const;

export const ALL_SIGLIP_APPEARANCE_LABELS: readonly string[] = Object.values(
  SIGLIP_APPEARANCE_LABELS,
);

const COMPACT_EMBEDDING_DIM = 64;
const MIN_SIGLIP_VOTE_CONFIDENCE = 0.52;
const VETO_HAIR_LENGTH_CONFIDENCE = 0.72;
const VETO_HAIR_COLOR_CONFIDENCE = 0.75;

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function round4(value: number): number {
  return Math.round(value * 10000) / 10000;
}

/**
 * Deterministic L2-normalized signed random projection (Rademacher matrix) so
 * 384-d DINOv3 or 768-d SigLIP player-crop embeddings stay compact in IndexedDB
 * while preserving cosine similarity ordering across frames.
 */
export function compactVisualEmbedding(
  embedding: ArrayLike<number> | null | undefined,
  targetDim: number = COMPACT_EMBEDDING_DIM,
): number[] | null {
  if (!embedding || embedding.length === 0) {
    return null;
  }
  const srcLen = embedding.length;
  const outDim = Math.max(8, Math.min(targetDim, srcLen));

  if (srcLen <= outDim) {
    let normSq = 0;
    const copy = new Array<number>(srcLen);
    for (let i = 0; i < srcLen; i += 1) {
      const v = embedding[i] ?? 0;
      if (!Number.isFinite(v)) return null;
      copy[i] = v;
      normSq += v * v;
    }
    const norm = Math.sqrt(normSq);
    if (!(norm > 1e-8)) return null;
    return copy.map((v) => round4(v / norm));
  }

  const projected = new Float64Array(outDim);
  for (let i = 0; i < srcLen; i += 1) {
    const v = embedding[i] ?? 0;
    if (!Number.isFinite(v)) return null;
    if (v === 0) continue;
    // Fast deterministic hash mixing (splitmix32-style) per (row, col)
    let state = (Math.imul(i + 1, 0x9e3779b1) ^ Math.imul(srcLen, 0x85ebca77)) >>> 0;
    for (let j = 0; j < outDim; j += 1) {
      state = (state + 0x9e3779b9) >>> 0;
      let z = state;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b) >>> 0;
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35) >>> 0;
      const sign = ((z ^ (z >>> 16)) & 1) === 0 ? 1 : -1;
      projected[j] += sign * v;
    }
  }

  let normSq = 0;
  for (let j = 0; j < outDim; j += 1) {
    normSq += projected[j]! * projected[j]!;
  }
  const norm = Math.sqrt(normSq);
  if (!(norm > 1e-8)) return null;

  const result = new Array<number>(outDim);
  for (let j = 0; j < outDim; j += 1) {
    result[j] = round4(projected[j]! / norm);
  }
  return result;
}

export function cosineSimilarity(
  a: readonly number[] | null | undefined,
  b: readonly number[] | null | undefined,
): number | null {
  if (!a || !b || a.length === 0 || a.length !== b.length) {
    return null;
  }
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i += 1) {
    const x = a[i]!;
    const y = b[i]!;
    dot += x * y;
    normA += x * x;
    normB += y * y;
  }
  const denom = Math.sqrt(normA * normB);
  if (!(denom > 1e-8)) return null;
  return clamp(dot / denom, -1, 1);
}

function selectCategoricalWinner<T extends string>(
  scores: ReadonlyArray<readonly [T, number]>,
  minTopScore: number,
  minRelativeMargin: number,
): { value: T | "unknown"; confidence: number } {
  if (scores.length === 0) {
    return { value: "unknown", confidence: 0 };
  }
  const sorted = [...scores].sort((a, b) => b[1] - a[1]);
  const [bestLabel, bestScore] = sorted[0]!;
  const secondScore = sorted[1]?.[1] ?? 0;

  if (!Number.isFinite(bestScore) || bestScore < minTopScore) {
    return { value: "unknown", confidence: 0 };
  }

  const denom = Math.max(1e-6, bestScore + secondScore);
  const relativeShare = bestScore / denom;
  const relativeMargin = (bestScore - secondScore) / denom;
  if (relativeMargin < minRelativeMargin) {
    return { value: "unknown", confidence: 0 };
  }

  const strength = clamp(Math.sqrt(bestScore), 0, 1);
  const confidence = round3(clamp(0.42 + relativeShare * 0.36 + strength * 0.22, 0, 0.96));
  return { value: bestLabel, confidence };
}

/**
 * Converts SigLIP 2 zero-shot probabilities on a primary-player crop into
 * structured hair length, hair color, and stick color attributes.
 * Ambiguous frames abstain to `"unknown"` rather than polluting prototypes.
 */
export function scorePlayerAppearanceFromSiglip(
  scoreByLabel: ReadonlyMap<string, number>,
  visualEmbedding?: ArrayLike<number> | null,
  source: string = "siglip2",
): PlayerAppearanceFeatures {
  const get = (label: string) => clamp(scoreByLabel.get(label) ?? 0, 0, 1);

  const hairLengthResult = selectCategoricalWinner<Exclude<HairLengthCategory, "unknown">>(
    [
      ["long", Math.max(get(SIGLIP_APPEARANCE_LABELS.hairLong1), get(SIGLIP_APPEARANCE_LABELS.hairLong2))],
      ["short", get(SIGLIP_APPEARANCE_LABELS.hairShort)],
      ["hidden", get(SIGLIP_APPEARANCE_LABELS.hairHidden)],
    ],
    0.04,
    0.1,
  );

  let hairColorResult = selectCategoricalWinner<Exclude<HairColorCategory, "unknown">>(
    [
      ["blonde", get(SIGLIP_APPEARANCE_LABELS.hairBlonde)],
      ["brown", get(SIGLIP_APPEARANCE_LABELS.hairBrown)],
      ["black", get(SIGLIP_APPEARANCE_LABELS.hairBlack)],
      ["red", get(SIGLIP_APPEARANCE_LABELS.hairRed)],
    ],
    0.04,
    0.08,
  );

  // When hair is confidently hidden under the helmet, abstain on hair color.
  if (hairLengthResult.value === "hidden" && hairLengthResult.confidence >= 0.72) {
    hairColorResult = { value: "unknown", confidence: 0 };
  }

  const stickColorResult = selectCategoricalWinner<Exclude<StickColorCategory, "unknown">>(
    [
      ["black", get(SIGLIP_APPEARANCE_LABELS.stickBlack)],
      ["white", get(SIGLIP_APPEARANCE_LABELS.stickWhite)],
      ["yellow", get(SIGLIP_APPEARANCE_LABELS.stickYellow)],
      ["orange", get(SIGLIP_APPEARANCE_LABELS.stickOrange)],
      ["green", get(SIGLIP_APPEARANCE_LABELS.stickGreen)],
      ["blue", get(SIGLIP_APPEARANCE_LABELS.stickBlue)],
      ["red", get(SIGLIP_APPEARANCE_LABELS.stickRed)],
      ["silver", get(SIGLIP_APPEARANCE_LABELS.stickSilver)],
    ],
    0.04,
    0.08,
  );

  const compact = compactVisualEmbedding(visualEmbedding);

  return {
    hairLength: hairLengthResult.value,
    hairLengthConfidence: hairLengthResult.confidence,
    hairColor: hairColorResult.value,
    hairColorConfidence: hairColorResult.confidence,
    stickColor: stickColorResult.value,
    stickColorConfidence: stickColorResult.confidence,
    ...(compact ? { visualEmbedding: compact } : {}),
    source,
  };
}

function rgbToHsv(r: number, g: number, b: number): { h: number; s: number; v: number } {
  const rn = r / 255;
  const gn = g / 255;
  const bn = b / 255;
  const max = Math.max(rn, gn, bn);
  const min = Math.min(rn, gn, bn);
  const d = max - min;
  let h = 0;
  if (d > 1e-6) {
    if (max === rn) {
      h = ((gn - bn) / d) % 6;
    } else if (max === gn) {
      h = (bn - rn) / d + 2;
    } else {
      h = (rn - gn) / d + 4;
    }
    h *= 60;
    if (h < 0) h += 360;
  }
  const s = max > 1e-6 ? d / max : 0;
  return { h, s, v: max };
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  values.sort((a, b) => a - b);
  const mid = values.length >> 1;
  return values.length % 2 === 1
    ? values[mid]!
    : (values[mid - 1]! + values[mid]!) * 0.5;
}

/**
 * Extracts hair length and hair color from a SegFormer (`Xenova/segformer_b0_clothes`
 * or `jonathandinu/face-parsing`) hair segmentation mask over a player/head crop.
 */
export function extractHairAttributesFromMask(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  hairMask: Uint8Array | Uint8ClampedArray | Float32Array,
  headBox: BoundingBoxNormalized,
  shoulderYNorm?: number | null,
): Pick<
  PlayerAppearanceFeatures,
  "hairLength" | "hairLengthConfidence" | "hairColor" | "hairColorConfidence"
> {
  if (width <= 0 || height <= 0 || hairMask.length < width * height) {
    return {
      hairLength: "unknown",
      hairLengthConfidence: 0,
      hairColor: "unknown",
      hairColorConfidence: 0,
    };
  }

  const headTop = Math.max(0, Math.floor(headBox.y1 * height));
  const headBottom = Math.min(height - 1, Math.ceil(headBox.y2 * height));
  const headHeight = Math.max(4, headBottom - headTop);
  const shoulderPx =
    typeof shoulderYNorm === "number" && Number.isFinite(shoulderYNorm)
      ? shoulderYNorm * height
      : headBottom + headHeight * 0.25;

  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];
  let hairPixels = 0;
  let belowShoulderPixels = 0;
  let minY = height;
  let maxY = 0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const idx = y * width + x;
      const maskVal = hairMask[idx] ?? 0;
      if (maskVal < 0.5) continue;
      hairPixels += 1;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;
      if (y >= shoulderPx) belowShoulderPixels += 1;

      const p = idx * 4;
      const r = rgba[p] ?? 0;
      const g = rgba[p + 1] ?? 0;
      const b = rgba[p + 2] ?? 0;
      // Ignore blown-out rink highlights
      if (r > 246 && g > 246 && b > 246) continue;
      rs.push(r);
      gs.push(g);
      bs.push(b);
    }
  }

  const headArea = Math.max(16, (headBox.x2 - headBox.x1) * width * headHeight);
  const coverage = hairPixels / headArea;

  if (hairPixels < 12 || coverage < 0.03) {
    return {
      hairLength: "hidden",
      hairLengthConfidence: round3(clamp(0.76 - coverage * 4, 0.58, 0.82)),
      hairColor: "unknown",
      hairColorConfidence: 0,
    };
  }

  const spanRatio = (maxY - minY + 1) / headHeight;
  const belowShoulderRatio = belowShoulderPixels / hairPixels;
  let hairLength: HairLengthCategory;
  let hairLengthConfidence: number;

  if (spanRatio >= 1.15 || belowShoulderRatio >= 0.22 || (maxY - headBottom) >= headHeight * 0.35) {
    hairLength = "long";
    hairLengthConfidence = round3(clamp(0.68 + Math.min(0.24, belowShoulderRatio * 0.6 + (spanRatio - 1) * 0.15), 0.65, 0.94));
  } else {
    hairLength = "short";
    hairLengthConfidence = round3(clamp(0.62 + Math.min(0.22, (1.1 - spanRatio) * 0.25), 0.58, 0.86));
  }

  if (rs.length < 8) {
    return {
      hairLength,
      hairLengthConfidence,
      hairColor: "unknown",
      hairColorConfidence: 0,
    };
  }

  const medR = medianOf(rs);
  const medG = medianOf(gs);
  const medB = medianOf(bs);
  const { h, s, v } = rgbToHsv(medR, medG, medB);

  let hairColor: HairColorCategory = "unknown";
  let hairColorConfidence = 0;

  if (v < 0.22 || (v < 0.28 && s < 0.22)) {
    hairColor = "black";
    hairColorConfidence = round3(clamp(0.72 + (0.28 - v) * 0.7, 0.66, 0.9));
  } else if (h >= 0 && h <= 24 && s >= 0.35 && v >= 0.26 && medR > medG * 1.25) {
    hairColor = "red";
    hairColorConfidence = round3(clamp(0.68 + s * 0.25, 0.66, 0.9));
  } else if (h >= 34 && h <= 65 && v >= 0.52 && s >= 0.18) {
    hairColor = "blonde";
    hairColorConfidence = round3(clamp(0.7 + (v - 0.5) * 0.45, 0.68, 0.92));
  } else if (v >= 0.22 && v <= 0.62 && ((h >= 12 && h <= 45) || s <= 0.45)) {
    hairColor = "brown";
    hairColorConfidence = round3(clamp(0.66 + (0.45 - Math.abs(v - 0.38)) * 0.3, 0.62, 0.86));
  }

  return {
    hairLength,
    hairLengthConfidence,
    hairColor,
    hairColorConfidence,
  };
}

/**
 * Classifies dominant hockey stick color inside a detected stick bounding box
 * (from Florence-2 `<OPEN_VOCABULARY_DETECTION>` or Grounding DINO), suppressing
 * bright ice-white glare pixels unless the shaft itself is white/silver.
 */
export function classifyStickColorFromPixels(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  stickBox: BoundingBoxNormalized,
): { stickColor: StickColorCategory; stickColorConfidence: number } {
  if (width <= 0 || height <= 0) {
    return { stickColor: "unknown", stickColorConfidence: 0 };
  }
  const x1 = Math.max(0, Math.floor(stickBox.x1 * width));
  const y1 = Math.max(0, Math.floor(stickBox.y1 * height));
  const x2 = Math.min(width - 1, Math.ceil(stickBox.x2 * width));
  const y2 = Math.min(height - 1, Math.ceil(stickBox.y2 * height));
  if (x2 <= x1 || y2 <= y1) {
    return { stickColor: "unknown", stickColorConfidence: 0 };
  }

  const votes: Record<Exclude<StickColorCategory, "unknown">, number> = {
    black: 0,
    white: 0,
    yellow: 0,
    orange: 0,
    green: 0,
    blue: 0,
    red: 0,
    silver: 0,
  };

  let totalNonIce = 0;
  let whiteCount = 0;
  let totalSampled = 0;

  for (let y = y1; y <= y2; y += 1) {
    for (let x = x1; x <= x2; x += 1) {
      totalSampled += 1;
      const p = (y * width + x) * 4;
      const r = rgba[p] ?? 0;
      const g = rgba[p + 1] ?? 0;
      const b = rgba[p + 2] ?? 0;
      const { h, s, v } = rgbToHsv(r, g, b);

      // Ice/boards background is very bright and desaturated
      if (v > 0.86 && s < 0.12) {
        whiteCount += 1;
        continue;
      }

      totalNonIce += 1;
      if (v < 0.24) {
        votes.black += 1;
      } else if (s < 0.16 && v >= 0.45 && v <= 0.86) {
        votes.silver += 1;
      } else if (s >= 0.28) {
        if (h < 15 || h >= 342) votes.red += 1;
        else if (h < 42) votes.orange += 1;
        else if (h < 76) votes.yellow += 1;
        else if (h < 165) votes.green += 1;
        else if (h < 255) votes.blue += 1;
      }
    }
  }

  if (totalSampled < 16) {
    return { stickColor: "unknown", stickColorConfidence: 0 };
  }

  if (totalNonIce < 10) {
    const whiteRatio = whiteCount / totalSampled;
    if (whiteRatio >= 0.7) {
      return { stickColor: "white", stickColorConfidence: 0.62 };
    }
    return { stickColor: "unknown", stickColorConfidence: 0 };
  }

  const entries = Object.entries(votes) as Array<[Exclude<StickColorCategory, "unknown">, number]>;
  entries.sort((a, b) => b[1] - a[1]);
  const [bestColor, bestVotes] = entries[0]!;
  const secondVotes = entries[1]?.[1] ?? 0;
  const share = bestVotes / totalNonIce;

  if (bestVotes < 8 || share < 0.34 || bestVotes < secondVotes * 1.35) {
    return { stickColor: "unknown", stickColorConfidence: 0 };
  }

  return {
    stickColor: bestColor,
    stickColorConfidence: round3(clamp(0.55 + share * 0.35, 0.55, 0.9)),
  };
}

/**
 * Merges two appearance feature observations (for example, SegFormer hair parsing
 * combined with SigLIP 2 stick color and DINOv3 visual Re-ID embedding).
 */
export function mergePlayerAppearanceFeatures(
  primary: PlayerAppearanceFeatures | null | undefined,
  secondary: PlayerAppearanceFeatures | null | undefined,
): PlayerAppearanceFeatures | null {
  if (!primary && !secondary) return null;
  if (!primary) return secondary ?? null;
  if (!secondary) return primary;

  const pickHairLength =
    primary.hairLength !== "unknown" &&
    (secondary.hairLength === "unknown" || primary.hairLengthConfidence >= secondary.hairLengthConfidence);
  const pickHairColor =
    primary.hairColor !== "unknown" &&
    (secondary.hairColor === "unknown" || primary.hairColorConfidence >= secondary.hairColorConfidence);
  const pickStickColor =
    primary.stickColor !== "unknown" &&
    (secondary.stickColor === "unknown" || primary.stickColorConfidence >= secondary.stickColorConfidence);

  const sources = [primary.source, secondary.source].filter(Boolean);
  const uniqueSources = [...new Set(sources)].join("+");

  return {
    hairLength: pickHairLength ? primary.hairLength : secondary.hairLength,
    hairLengthConfidence: pickHairLength
      ? primary.hairLengthConfidence
      : secondary.hairLengthConfidence,
    hairColor: pickHairColor ? primary.hairColor : secondary.hairColor,
    hairColorConfidence: pickHairColor
      ? primary.hairColorConfidence
      : secondary.hairColorConfidence,
    stickColor: pickStickColor ? primary.stickColor : secondary.stickColor,
    stickColorConfidence: pickStickColor
      ? primary.stickColorConfidence
      : secondary.stickColorConfidence,
    visualEmbedding: secondary.visualEmbedding ?? primary.visualEmbedding ?? null,
    ...(uniqueSources ? { source: uniqueSources } : {}),
  };
}

function aggregateCategoricalVotes<T extends string>(
  samples: ReadonlyArray<{ value: T | "unknown"; confidence: number }>,
  minVotes: number = 2,
): {
  value: T | "unknown";
  confidence: number;
  votes: Partial<Record<T, number>>;
} {
  const counts = new Map<T, number>();
  let totalWeighted = 0;
  let validCount = 0;

  for (const s of samples) {
    if (s.value === "unknown" || s.confidence < MIN_SIGLIP_VOTE_CONFIDENCE) {
      continue;
    }
    validCount += 1;
    const weight = clamp(s.confidence, 0.5, 1);
    totalWeighted += weight;
    counts.set(s.value, (counts.get(s.value) ?? 0) + 1);
  }

  const votesObj: Partial<Record<T, number>> = {};
  for (const [k, v] of counts.entries()) {
    votesObj[k] = v;
  }

  if (validCount < minVotes || counts.size === 0 || totalWeighted <= 0) {
    return { value: "unknown", confidence: 0, votes: votesObj };
  }

  const sorted = [...counts.entries()].sort((a, b) => b[1] - a[1]);
  const [winner, winCount] = sorted[0]!;
  const ratio = winCount / validCount;
  const posterior = (winCount + 1) / (validCount + 2);

  if ((validCount >= 3 && ratio >= 0.6) || (validCount === 2 && winCount === 2)) {
    return {
      value: winner,
      confidence: round3(posterior),
      votes: votesObj,
    };
  }

  return { value: "unknown", confidence: 0, votes: votesObj };
}

/**
 * Learns a per-player appearance prototype (hair length, hair color, stick color,
 * and L2-normalized visual Re-ID centroid) from confirmed frames in a game.
 */
export function learnPlayerAppearancePrototype(
  samples: readonly PlayerAppearanceFeatures[],
): PlayerAppearancePrototype | undefined {
  if (samples.length === 0) {
    return undefined;
  }

  const hairLengthAgg = aggregateCategoricalVotes<Exclude<HairLengthCategory, "unknown">>(
    samples.map((s) => ({ value: s.hairLength, confidence: s.hairLengthConfidence })),
  );
  const hairColorAgg = aggregateCategoricalVotes<Exclude<HairColorCategory, "unknown">>(
    samples.map((s) => ({ value: s.hairColor, confidence: s.hairColorConfidence })),
  );
  const stickColorAgg = aggregateCategoricalVotes<Exclude<StickColorCategory, "unknown">>(
    samples.map((s) => ({ value: s.stickColor, confidence: s.stickColorConfidence })),
  );

  // Average L2-normalized embeddings of matching dimensionality
  const embeddings = samples
    .map((s) => s.visualEmbedding)
    .filter((e): e is number[] => Array.isArray(e) && e.length > 0);
  let visualEmbedding: number[] | null = null;
  let embeddingSampleCount = 0;

  if (embeddings.length >= 2) {
    const dim = embeddings[0]!.length;
    const compatible = embeddings.filter((e) => e.length === dim);
    if (compatible.length >= 2) {
      const sum = new Float64Array(dim);
      for (const emb of compatible) {
        for (let i = 0; i < dim; i += 1) {
          sum[i] += emb[i]!;
        }
      }
      let normSq = 0;
      for (let i = 0; i < dim; i += 1) {
        normSq += sum[i]! * sum[i]!;
      }
      const norm = Math.sqrt(normSq);
      if (norm > 1e-8) {
        visualEmbedding = Array.from(sum, (v) => round4(v / norm));
        embeddingSampleCount = compatible.length;
      }
    }
  }

  const hasAnySignal =
    hairLengthAgg.value !== "unknown" ||
    hairColorAgg.value !== "unknown" ||
    stickColorAgg.value !== "unknown" ||
    visualEmbedding !== null;

  if (!hasAnySignal) {
    return undefined;
  }

  return {
    hairLength: hairLengthAgg.value,
    hairLengthConfidence: hairLengthAgg.confidence,
    hairLengthVotes: hairLengthAgg.votes,
    hairColor: hairColorAgg.value,
    hairColorConfidence: hairColorAgg.confidence,
    hairColorVotes: hairColorAgg.votes,
    stickColor: stickColorAgg.value,
    stickColorConfidence: stickColorAgg.confidence,
    stickColorVotes: stickColorAgg.votes,
    visualEmbedding,
    embeddingSampleCount,
  };
}

function isSoftHairColorPair(a: HairColorCategory, b: HairColorCategory): boolean {
  return (a === "brown" && b === "black") || (a === "black" && b === "brown");
}

function isSoftStickColorPair(a: StickColorCategory, b: StickColorCategory): boolean {
  return (
    (a === "black" && b === "silver") ||
    (a === "silver" && b === "black") ||
    (a === "yellow" && b === "orange") ||
    (a === "orange" && b === "yellow")
  );
}

/**
 * Computes the additive distance adjustment (negative = agreement, positive = contradiction)
 * between a query photo's appearance features and a player's learned game prototype.
 */
export function evaluatePlayerAppearanceMatch(
  query: PlayerAppearanceFeatures | null | undefined,
  prototype: PlayerAppearancePrototype | null | undefined,
): { distanceDelta: number; matchSummary: PlayerAppearanceMatchSummary } {
  const emptySummary: PlayerAppearanceMatchSummary = {
    hairLengthMatch: null,
    hairColorMatch: null,
    stickColorMatch: null,
    embeddingSimilarity: null,
  };

  if (!query || !prototype) {
    return { distanceDelta: 0, matchSummary: emptySummary };
  }

  let delta = 0;
  let hairLengthMatch: boolean | null = null;
  let hairColorMatch: boolean | null = null;
  let stickColorMatch: boolean | null = null;

  if (
    query.hairLength !== "unknown" &&
    prototype.hairLength !== "unknown" &&
    query.hairLengthConfidence >= MIN_SIGLIP_VOTE_CONFIDENCE
  ) {
    const weight = clamp(query.hairLengthConfidence * prototype.hairLengthConfidence, 0.35, 1);
    if (query.hairLength === prototype.hairLength) {
      hairLengthMatch = true;
      delta -= 0.22 * weight;
    } else {
      hairLengthMatch = false;
      const isStrongFlip =
        query.hairLength === "long" || prototype.hairLength === "long";
      delta += (isStrongFlip ? 0.85 : 0.3) * weight;
    }
  }

  if (
    query.hairColor !== "unknown" &&
    prototype.hairColor !== "unknown" &&
    query.hairColorConfidence >= MIN_SIGLIP_VOTE_CONFIDENCE
  ) {
    const weight = clamp(query.hairColorConfidence * prototype.hairColorConfidence, 0.35, 1);
    if (query.hairColor === prototype.hairColor) {
      hairColorMatch = true;
      delta -= 0.18 * weight;
    } else {
      hairColorMatch = false;
      const penalty = isSoftHairColorPair(query.hairColor, prototype.hairColor)
        ? 0.25
        : 0.65;
      delta += penalty * weight;
    }
  }

  if (
    query.stickColor !== "unknown" &&
    prototype.stickColor !== "unknown" &&
    query.stickColorConfidence >= MIN_SIGLIP_VOTE_CONFIDENCE
  ) {
    const weight = clamp(query.stickColorConfidence * prototype.stickColorConfidence, 0.35, 1);
    if (query.stickColor === prototype.stickColor) {
      stickColorMatch = true;
      delta -= 0.16 * weight;
    } else {
      stickColorMatch = false;
      const penalty = isSoftStickColorPair(query.stickColor, prototype.stickColor)
        ? 0.18
        : 0.42;
      delta += penalty * weight;
    }
  }

  const embeddingSimilarity = cosineSimilarity(
    query.visualEmbedding,
    prototype.visualEmbedding,
  );
  if (embeddingSimilarity !== null) {
    if (embeddingSimilarity >= 0.78) {
      delta -= clamp((embeddingSimilarity - 0.78) * 1.6, 0, 0.35);
    } else if (embeddingSimilarity <= 0.45) {
      delta += clamp((0.45 - embeddingSimilarity) * 1.5, 0, 0.55);
    }
  }

  return {
    distanceDelta: round3(delta),
    matchSummary: {
      hairLengthMatch,
      hairColorMatch,
      stickColorMatch,
      embeddingSimilarity:
        embeddingSimilarity !== null ? round3(embeddingSimilarity) : null,
    },
  };
}

/**
 * Zero-false-positive cross-frame consistency guard for burst / temporal propagation:
 * returns false when two frames have high-confidence contradicting hair length
 * (long vs short/hidden) or clearly distinct hair color (e.g. blonde vs black).
 */
export function appearanceConsistencyCompatible(
  anchor: PlayerAppearanceFeatures | null | undefined,
  candidate: PlayerAppearanceFeatures | null | undefined,
): boolean {
  if (!anchor || !candidate) {
    return true;
  }

  if (
    anchor.hairLength !== "unknown" &&
    candidate.hairLength !== "unknown" &&
    anchor.hairLength !== candidate.hairLength &&
    anchor.hairLengthConfidence >= VETO_HAIR_LENGTH_CONFIDENCE &&
    candidate.hairLengthConfidence >= VETO_HAIR_LENGTH_CONFIDENCE &&
    (anchor.hairLength === "long" || candidate.hairLength === "long")
  ) {
    return false;
  }

  if (
    anchor.hairColor !== "unknown" &&
    candidate.hairColor !== "unknown" &&
    anchor.hairColor !== candidate.hairColor &&
    !isSoftHairColorPair(anchor.hairColor, candidate.hairColor) &&
    anchor.hairColorConfidence >= VETO_HAIR_COLOR_CONFIDENCE &&
    candidate.hairColorConfidence >= VETO_HAIR_COLOR_CONFIDENCE
  ) {
    return false;
  }

  return true;
}
