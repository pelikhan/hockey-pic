import type {
  BoundingBoxNormalized,
  DetectedJerseyPlayer,
  JerseyColor,
  Keypoint2D,
  PartialIdentityObservation,
  PhotoRecord,
  RosterPlayer,
} from "../types";
import {
  isConfirmedMatch,
  normalizeJerseyNumber,
  normalizeNameplateString,
  resolveRosterNameplate,
  teamsFuzzyMatch,
} from "./roster";
import { poseConsistencyCompatible } from "./poseIdentity";
import { resolveCaptureTime } from "./captureTime";

// ---------------------------------------------------------------------------
// Utility math & roster role helpers
// ---------------------------------------------------------------------------

function logSumExp(a: number, b: number): number {
  if (!Number.isFinite(a)) return b;
  if (!Number.isFinite(b)) return a;
  const max = a > b ? a : b;
  return max + Math.log(Math.exp(a - max) + Math.exp(b - max));
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export function isRosterGoalie(player: Pick<RosterPlayer, "position">): boolean {
  const pos = (player.position ?? "").trim().toUpperCase();
  return pos === "G" || pos === "GK" || pos.startsWith("GOAL");
}

export function isRosterDefense(player: Pick<RosterPlayer, "position">): boolean {
  const pos = (player.position ?? "").trim().toUpperCase();
  return pos === "D" || pos === "LD" || pos === "RD" || pos.startsWith("DEF");
}

export function isRosterForward(player: Pick<RosterPlayer, "position">): boolean {
  const pos = (player.position ?? "").trim().toUpperCase();
  return (
    pos === "F" ||
    pos === "C" ||
    pos === "LW" ||
    pos === "RW" ||
    pos === "W" ||
    pos.startsWith("FORW")
  );
}

// ---------------------------------------------------------------------------
// 1. Partial Jersey Digit Pattern Parsing & Roster Scoring
// ---------------------------------------------------------------------------

export type SinglePartialDigitPattern =
  | { kind: "exact"; number: string }
  | { kind: "alternatives"; numbers: string[] }
  | { kind: "prefix"; digit: string; requireTwoDigits: boolean }
  | { kind: "suffix"; digit: string; requireTwoDigits: boolean }
  | { kind: "contains"; digit: string; requireTwoDigits: boolean };

export type ParsedPartialDigitPattern =
  | SinglePartialDigitPattern
  | { kind: "combo"; patterns: SinglePartialDigitPattern[] }
  | { kind: "none" };

function parseSinglePartialDigitPattern(
  cleaned: string,
  occludedSide?: PartialIdentityObservation["occludedSide"],
  digitCountHint?: 1 | 2 | null,
): SinglePartialDigitPattern | { kind: "none" } {
  if (!cleaned) return { kind: "none" };

  // Explicit alternatives: "14 or 19", "14/19", "14, 19"
  if (/(?:\bor\b|\/|,)/i.test(cleaned)) {
    const tokens = cleaned
      .split(/(?:\bor\b|\/|,)+/i)
      .map((part) => part.trim().replace(/^#+/, "").trim())
      .filter((part) => /^\d{1,2}$/.test(part))
      .map((part) => normalizeJerseyNumber(part));
    const unique = [...new Set(tokens)];
    if (unique.length >= 2) {
      return { kind: "alternatives", numbers: unique };
    }
    if (unique.length === 1) {
      return { kind: "exact", number: unique[0]! };
    }
  }

  // Exact complete 1-2 digit number with no wildcards and no occlusion
  if (/^\d{1,2}$/.test(cleaned)) {
    const norm = normalizeJerseyNumber(cleaned);
    if (norm.length === 1) {
      if (occludedSide === "right") {
        return { kind: "prefix", digit: norm, requireTwoDigits: digitCountHint === 2 };
      }
      if (occludedSide === "left") {
        return { kind: "suffix", digit: norm, requireTwoDigits: digitCountHint === 2 };
      }
      if (occludedSide === "both" || digitCountHint === 2) {
        return { kind: "contains", digit: norm, requireTwoDigits: digitCountHint === 2 };
      }
    }
    return { kind: "exact", number: norm };
  }

  // Wildcard patterns: "8_", "8?", "?7", "_6", "?8?"
  const compact = cleaned.replace(/\s+/g, "").replace(/[?*xX.]/g, "_").replace(/_+/g, "_");
  const prefixMatch = compact.match(/^(\d)_$/);
  if (prefixMatch) {
    return {
      kind: "prefix",
      digit: prefixMatch[1]!,
      requireTwoDigits: digitCountHint === 2,
    };
  }
  const suffixMatch = compact.match(/^_(\d)$/);
  if (suffixMatch) {
    return {
      kind: "suffix",
      digit: suffixMatch[1]!,
      requireTwoDigits: digitCountHint === 2,
    };
  }
  const containsMatch = compact.match(/^_(\d)_$/);
  if (containsMatch) {
    return {
      kind: "contains",
      digit: containsMatch[1]!,
      requireTwoDigits: digitCountHint === 2,
    };
  }

  // Fallback: extract single visible digit if accompanied by occlusion markers
  const digitsOnly = cleaned.replace(/\D+/g, "");
  if (digitsOnly.length === 1 && /[?_*xX]/.test(cleaned)) {
    if (occludedSide === "right") {
      return { kind: "prefix", digit: digitsOnly, requireTwoDigits: digitCountHint === 2 };
    }
    if (occludedSide === "left") {
      return { kind: "suffix", digit: digitsOnly, requireTwoDigits: digitCountHint === 2 };
    }
    return { kind: "contains", digit: digitsOnly, requireTwoDigits: digitCountHint === 2 };
  }

  return { kind: "none" };
}

/**
 * Parses a raw partial jersey pattern string (e.g. "8_", "_6", "1?", "14 or 19", "14/19",
 * or combined partial views from the same player like "1_ + _6", "1 and 6", "1_, _6")
 * combined with optional occlusion-side and digit-count metadata.
 */
export function parsePartialDigitPattern(
  raw: string | null | undefined,
  occludedSide?: PartialIdentityObservation["occludedSide"],
  digitCountHint?: 1 | 2 | null,
): ParsedPartialDigitPattern {
  if (!raw) return { kind: "none" };
  const cleaned = raw.trim().replace(/^#+/, "").trim();
  if (!cleaned) return { kind: "none" };

  // Combined partial digits from two locations on the same player:
  // - explicit conjunctions: "1_ + _6", "1 and 6", "1_ & _6", "_6; 1_"
  // - comma-separated partial wildcard patterns: "1_, _6", "_6, 1_"
  const hasExplicitConjunction = /\s*(?:\band\b|\+|&|;)\s*/i.test(cleaned);
  const hasWildcardCommaCombo = cleaned.includes(",") && /[_?*xX]/.test(cleaned);
  if (hasExplicitConjunction || hasWildcardCommaCombo) {
    const splitter = hasExplicitConjunction
      ? /\s*(?:\band\b|\+|&|;|,)\s*/i
      : /\s*,\s*/;
    const rawParts = cleaned
      .split(splitter)
      .map((part) => part.trim().replace(/^#+/, "").trim())
      .filter((part) => part.length > 0);
    if (rawParts.length >= 2) {
      const subPatterns: SinglePartialDigitPattern[] = [];
      for (const part of rawParts) {
        const sub = parseSinglePartialDigitPattern(part, undefined, 2);
        if (sub.kind !== "none") {
          subPatterns.push(sub);
        }
      }
      if (subPatterns.length >= 2) {
        return { kind: "combo", patterns: subPatterns };
      }
    }
  }

  return parseSinglePartialDigitPattern(cleaned, occludedSide, digitCountHint);
}

const DIGIT_CONFUSIONS: Record<string, readonly string[]> = {
  "0": ["8", "6", "9"],
  "1": ["7", "4"],
  "2": ["7", "3"],
  "3": ["8", "2", "5"],
  "4": ["9", "1"],
  "5": ["6", "3", "8"],
  "6": ["8", "0", "5"],
  "7": ["1", "2"],
  "8": ["0", "3", "6", "9"],
  "9": ["4", "8", "0"],
};

function isDigitConfusable(a: string, b: string): boolean {
  return Boolean(DIGIT_CONFUSIONS[a]?.includes(b));
}

export interface PartialDigitScoreResult {
  /** Roster jersey number -> log-likelihood contribution (higher is better). */
  logScores: Map<string, number>;
  /** Roster jersey numbers that strictly match the partial pattern & role. */
  hardMatches: Set<string>;
  pattern: ParsedPartialDigitPattern;
}

function scoreSinglePartialDigitPattern(
  pattern: SinglePartialDigitPattern,
  obs: Pick<
    PartialIdentityObservation,
    "occludedSide" | "isGoalie" | "confidence"
  >,
  roster: readonly RosterPlayer[],
): { logScores: Map<string, number>; hardMatches: Set<string> } {
  const logScores = new Map<string, number>();
  const hardMatches = new Set<string>();
  const conf = clamp01(obs.confidence || 0.7);
  const strongMatch = 1.6 + 2.4 * conf; // ~3.3..4.0
  const softSecondaryMatch = 1.0 + 1.4 * conf; // e.g. 1-digit match when side is occluded
  const confusionMatch = -0.6; // soft fallback for OCR confusion
  const mismatchPenalty = -4.2 - 1.5 * conf;

  for (const player of roster) {
    const num = normalizeJerseyNumber(player.jerseyNumber);
    if (!num) continue;

    if (obs.isGoalie === true && !isRosterGoalie(player)) {
      logScores.set(num, -7.5);
      continue;
    }
    if (obs.isGoalie === false && isRosterGoalie(player)) {
      logScores.set(num, -7.5);
      continue;
    }

    if (pattern.kind === "exact") {
      if (num === pattern.number) {
        hardMatches.add(num);
        logScores.set(num, strongMatch + 0.8);
      } else if (
        num.length === pattern.number.length &&
        num.length === 2 &&
        ((num[0] === pattern.number[0] && isDigitConfusable(num[1]!, pattern.number[1]!)) ||
          (num[1] === pattern.number[1] && isDigitConfusable(num[0]!, pattern.number[0]!)))
      ) {
        logScores.set(num, confusionMatch);
      } else {
        logScores.set(num, mismatchPenalty);
      }
      continue;
    }

    if (pattern.kind === "alternatives") {
      if (pattern.numbers.includes(num)) {
        hardMatches.add(num);
        logScores.set(num, strongMatch);
      } else {
        logScores.set(num, mismatchPenalty);
      }
      continue;
    }

    if (pattern.kind === "prefix") {
      const d = pattern.digit;
      if (num.length === 2 && num[0] === d) {
        hardMatches.add(num);
        logScores.set(num, strongMatch);
      } else if (num.length === 1 && num === d && !pattern.requireTwoDigits) {
        hardMatches.add(num);
        // Slightly lower than 2-digit when an explicit right-side occluder was reported
        logScores.set(num, obs.occludedSide === "right" ? softSecondaryMatch : strongMatch);
      } else if (num.length === 2 && isDigitConfusable(num[0]!, d)) {
        logScores.set(num, confusionMatch);
      } else {
        logScores.set(num, mismatchPenalty);
      }
      continue;
    }

    if (pattern.kind === "suffix") {
      const d = pattern.digit;
      if (num.length === 2 && num[1] === d) {
        hardMatches.add(num);
        logScores.set(num, strongMatch);
      } else if (num.length === 1 && num === d && !pattern.requireTwoDigits) {
        hardMatches.add(num);
        logScores.set(num, obs.occludedSide === "left" ? softSecondaryMatch : strongMatch);
      } else if (num.length === 2 && isDigitConfusable(num[1]!, d)) {
        logScores.set(num, confusionMatch);
      } else {
        logScores.set(num, mismatchPenalty);
      }
      continue;
    }

    // "contains"
    const d = pattern.digit;
    if (num.includes(d) && (!pattern.requireTwoDigits || num.length === 2)) {
      hardMatches.add(num);
      logScores.set(num, strongMatch);
    } else if (
      [...num].some((ch) => isDigitConfusable(ch, d)) &&
      (!pattern.requireTwoDigits || num.length === 2)
    ) {
      logScores.set(num, confusionMatch);
    } else {
      logScores.set(num, mismatchPenalty);
    }
  }

  return { logScores, hardMatches };
}

/**
 * Scores every player on the target roster against a partial jersey-digit observation,
 * taking into account occluded side, digit-count hints, combined partial digits, and skater/goalie role.
 */
export function scorePartialDigitCandidates(
  obs: Pick<
    PartialIdentityObservation,
    "partialDigits" | "occludedSide" | "digitCountHint" | "isGoalie" | "confidence"
  >,
  roster: readonly RosterPlayer[],
): PartialDigitScoreResult {
  const pattern = parsePartialDigitPattern(
    obs.partialDigits,
    obs.occludedSide,
    obs.digitCountHint,
  );
  if (pattern.kind === "none" || roster.length === 0) {
    return { logScores: new Map<string, number>(), hardMatches: new Set<string>(), pattern };
  }

  if (pattern.kind !== "combo") {
    const res = scoreSinglePartialDigitPattern(pattern, obs, roster);
    return { ...res, pattern };
  }

  // Combined partial digits from two locations on the same player (e.g. "1_ + _6" or "1 and 6"):
  // intersect hardMatches and sum log-likelihoods across sub-patterns.
  const combineSubPatterns = (subs: readonly SinglePartialDigitPattern[]) => {
    const logScores = new Map<string, number>();
    let intersectedHard: Set<string> | null = null;
    for (const sub of subs) {
      const subRes = scoreSinglePartialDigitPattern(sub, obs, roster);
      for (const [num, score] of subRes.logScores.entries()) {
        logScores.set(num, (logScores.get(num) ?? 0) + score);
      }
      if (intersectedHard === null) {
        intersectedHard = new Set(subRes.hardMatches);
      } else {
        const next = new Set<string>();
        for (const num of intersectedHard) {
          if (subRes.hardMatches.has(num)) next.add(num);
        }
        intersectedHard = next;
      }
    }
    return { logScores, hardMatches: intersectedHard ?? new Set<string>() };
  };

  const strict = combineSubPatterns(pattern.patterns);
  if (strict.hardMatches.size > 0) {
    return { ...strict, pattern };
  }

  // Fallback when wildcard side was flipped on one of the partial views (e.g. "6_, 1_" for #16):
  // re-score each single-digit sub-pattern as unordered "contains" within a 2-digit roster number.
  const containsFallback: SinglePartialDigitPattern[] = [];
  for (const sub of pattern.patterns) {
    if (sub.kind === "prefix" || sub.kind === "suffix" || sub.kind === "contains") {
      containsFallback.push({ kind: "contains", digit: sub.digit, requireTwoDigits: true });
    } else {
      return { ...strict, pattern };
    }
  }
  const relaxed = combineSubPatterns(containsFallback);
  return { ...(relaxed.hardMatches.size > 0 ? relaxed : strict), pattern };
}

// ---------------------------------------------------------------------------
// 2. Back Nameplate Gapped & Soft-Confusion Matcher (Ponytail-Tolerant)
// ---------------------------------------------------------------------------

const LETTER_CONFUSION_PAIRS: readonly (readonly [string, string])[] = [
  ["O", "D"],
  ["O", "Q"],
  ["D", "Q"],
  ["I", "L"],
  ["I", "T"],
  ["L", "T"],
  ["E", "F"],
  ["C", "G"],
  ["B", "R"],
  ["B", "P"],
  ["P", "R"],
  ["M", "N"],
  ["M", "W"],
  ["U", "V"],
  ["V", "Y"],
  ["K", "X"],
  ["S", "Z"],
  ["H", "N"],
];

const LETTER_CONFUSION_MAP = new Map<string, Set<string>>();
for (const [a, b] of LETTER_CONFUSION_PAIRS) {
  if (!LETTER_CONFUSION_MAP.has(a)) LETTER_CONFUSION_MAP.set(a, new Set());
  if (!LETTER_CONFUSION_MAP.has(b)) LETTER_CONFUSION_MAP.set(b, new Set());
  LETTER_CONFUSION_MAP.get(a)!.add(b);
  LETTER_CONFUSION_MAP.get(b)!.add(a);
}

const DIGIT_TO_LETTER_HOMOGLYPH: Record<string, string> = {
  "0": "O",
  "1": "I",
  "3": "E",
  "4": "A",
  "5": "S",
  "6": "G",
  "7": "T",
  "8": "B",
};

function charMatchScore(obsChar: string, targetChar: string): number {
  if (obsChar === targetChar) return 1.0;
  if (LETTER_CONFUSION_MAP.get(obsChar)?.has(targetChar)) return 0.72;
  return 0.0;
}

interface ParsedNameplateQuery {
  segments: string[];
  leadingGap: boolean;
  trailingGap: boolean;
  totalLetters: number;
}

function parseNameplateQuery(raw: string | null | undefined): ParsedNameplateQuery | null {
  if (!raw) return null;
  const normalized = raw
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toUpperCase()
    .trim();
  if (!normalized) return null;

  // Map digit homoglyphs (e.g. R055I -> ROSSI), treat wildcard/punctuation/spaces as gaps
  let tokenized = "";
  for (let i = 0; i < normalized.length; i += 1) {
    const ch = normalized[i]!;
    if (ch >= "A" && ch <= "Z") {
      tokenized += ch;
    } else if (DIGIT_TO_LETTER_HOMOGLYPH[ch]) {
      tokenized += DIGIT_TO_LETTER_HOMOGLYPH[ch]!;
    } else if (/[?_.*\-/\s]/.test(ch)) {
      tokenized += "_";
    }
  }
  const collapsed = tokenized.replace(/_+/g, "_");
  const leadingGap = collapsed.startsWith("_");
  const trailingGap = collapsed.endsWith("_");
  const segments = collapsed.split("_").filter((seg) => seg.length > 0);
  const totalLetters = segments.reduce((acc, seg) => acc + seg.length, 0);
  if (totalLetters === 0) return null;

  return { segments, leadingGap, trailingGap, totalLetters };
}

/**
 * Computes best fuzzy alignment similarity (0..1) of ordered visible nameplate segments
 * against a target uppercase surname, handling:
 * - exact / blurred full reads (R055I -> ROSSI)
 * - left or right clipped fragments (DESJ_, _ARDINS)
 * - interior ponytail occlusion gaps (CA___HAN -> CALLAHAN, DES...INS -> DESJARDINS)
 */
export function scoreNameplatePatternMatch(
  rawQuery: string,
  targetSurname: string,
  isInitialOnly = false,
): number {
  const query = parseNameplateQuery(rawQuery);
  const target = normalizeNameplateString(targetSurname);
  if (!query || !target) return 0;

  if (isInitialOnly) {
    // Roster only knows 1-letter initial (e.g. "Marin W"): match only against leading letter
    if (query.leadingGap) return 0;
    const firstChar = query.segments[0]?.[0];
    if (!firstChar) return 0;
    return charMatchScore(firstChar, target[0]!);
  }

  // Case 1: Single contiguous segment (no interior gap)
  if (query.segments.length === 1) {
    const seg = query.segments[0]!;
    // Allow 1-character insertion/deletion tolerance via Levenshtein-like alignment when full word
    if (!query.leadingGap && !query.trailingGap) {
      // Could still be a partial visible read if VLM omitted trailing/leading '_' -> evaluate both full & best substring
      const fullSim = computeSoftLevenshteinSimilarity(seg, target);
      const subSim = seg.length >= 3 && seg.length < target.length
        ? bestSubstringScore(seg, target, "any") * 0.92
        : 0;
      return Math.max(fullSim, subSim);
    }
    if (!query.leadingGap && query.trailingGap) {
      return bestSubstringScore(seg, target, "prefix");
    }
    if (query.leadingGap && !query.trailingGap) {
      return bestSubstringScore(seg, target, "suffix");
    }
    return bestSubstringScore(seg, target, "any");
  }

  // Case 2: Multiple segments separated by occluded gaps (e.g. ponytail center gap CA___HAN)
  // Find optimal ordered non-overlapping placement of all segments inside `target`.
  const segs = query.segments;
  const totalLen = query.totalLetters;
  if (totalLen > target.length + 1) return 0;

  // Recursive memoized DP over segment index `k` and target start cursor `pos`
  const memo = new Map<string, number>();
  const solve = (k: number, pos: number): number => {
    if (k === segs.length) return 0;
    const key = `${k}:${pos}`;
    const cached = memo.get(key);
    if (cached !== undefined) return cached;

    const seg = segs[k]!;
    let best = -1;
    const isFirst = k === 0;
    const isLast = k === segs.length - 1;

    const minStart = isFirst && !query.leadingGap ? 0 : pos;
    const maxStart = target.length - seg.length;
    const endStart = isFirst && !query.leadingGap ? Math.min(1, maxStart) : maxStart;

    for (let start = minStart; start <= endStart; start += 1) {
      if (isLast && !query.trailingGap && start + seg.length < target.length - 1) {
        continue;
      }
      let segScore = 0;
      for (let j = 0; j < seg.length; j += 1) {
        segScore += charMatchScore(seg[j]!, target[start + j]!);
      }
      // Require minimum per-segment fidelity so garbage fragments don't match by coincidence
      if (segScore < seg.length * 0.5) continue;
      // If there's another segment after this gap, require at least 1 gap character between them
      const nextMinPos = start + seg.length + (k < segs.length - 1 ? 1 : 0);
      if (k < segs.length - 1 && nextMinPos >= target.length) continue;
      const tail = solve(k + 1, nextMinPos);
      if (tail >= 0) {
        const candidate = segScore + tail;
        if (candidate > best) best = candidate;
      }
    }
    memo.set(key, best);
    return best;
  };

  const bestCharSum = solve(0, 0);
  if (bestCharSum <= 0) return 0;
  return clamp01(bestCharSum / totalLen);
}

function bestSubstringScore(
  seg: string,
  target: string,
  mode: "prefix" | "suffix" | "any",
): number {
  if (seg.length > target.length) {
    // Allow minor extra-character OCR hallucination via full soft edit similarity
    return computeSoftLevenshteinSimilarity(seg, target) * 0.85;
  }
  const startMin =
    mode === "prefix" ? 0 : mode === "suffix" ? Math.max(0, target.length - seg.length - 1) : 0;
  const startMax =
    mode === "prefix" ? Math.min(1, target.length - seg.length) : target.length - seg.length;

  let best = 0;
  for (let start = startMin; start <= startMax; start += 1) {
    let score = 0;
    for (let j = 0; j < seg.length; j += 1) {
      score += charMatchScore(seg[j]!, target[start + j]!);
    }
    // Slight bonus for exact anchor alignment at 0 (prefix) or target.length - seg.length (suffix)
    const exactAnchor =
      (mode === "prefix" && start === 0) ||
      (mode === "suffix" && start === target.length - seg.length);
    const normalized = (score / seg.length) * (exactAnchor || mode === "any" ? 1 : 0.94);
    if (normalized > best) best = normalized;
  }
  return clamp01(best);
}

function computeSoftLevenshteinSimilarity(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0 || n === 0) return 0;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(n + 1).fill(0));
  for (let i = 0; i <= m; i += 1) dp[i]![0] = i;
  for (let j = 0; j <= n; j += 1) dp[0]![j] = j;

  for (let i = 1; i <= m; i += 1) {
    for (let j = 1; j <= n; j += 1) {
      const match = charMatchScore(a[i - 1]!, b[j - 1]!);
      const subCost = 1 - match;
      dp[i]![j] = Math.min(
        dp[i - 1]![j]! + 1,
        dp[i]![j - 1]! + 1,
        dp[i - 1]![j - 1]! + subCost,
      );
    }
  }
  const dist = dp[m]![n]!;
  return clamp01(1 - dist / Math.max(m, n));
}

export interface NameplateScoreResult {
  logScores: Map<string, number>;
  hardMatches: Set<string>;
}

/**
 * Scores every player on the target roster against a back-nameplate observation
 * (supporting full text, prefix/suffix, ponytail center gaps, OCR confusion,
 * privacy-shortened initials, and coarse ink-width length hints).
 */
export function scoreNameplateCandidates(
  obs: Pick<
    PartialIdentityObservation,
    "nameplateText" | "nameplateEstimatedLength" | "isGoalie" | "confidence"
  >,
  roster: readonly RosterPlayer[],
): NameplateScoreResult {
  const logScores = new Map<string, number>();
  const hardMatches = new Set<string>();
  const query = parseNameplateQuery(obs.nameplateText);
  const estLen =
    typeof obs.nameplateEstimatedLength === "number" &&
    Number.isFinite(obs.nameplateEstimatedLength) &&
    obs.nameplateEstimatedLength >= 2
      ? obs.nameplateEstimatedLength
      : null;

  if (!query && estLen === null) {
    return { logScores, hardMatches };
  }

  const conf = clamp01(obs.confidence || 0.7);
  // More visible letters -> stronger evidence weight
  const letterStrength = query ? Math.min(1, 0.35 + query.totalLetters * 0.14) : 0;

  for (const player of roster) {
    const num = normalizeJerseyNumber(player.jerseyNumber);
    if (!num) continue;

    if (obs.isGoalie === true && !isRosterGoalie(player)) {
      logScores.set(num, -7.5);
      continue;
    }
    if (obs.isGoalie === false && isRosterGoalie(player)) {
      logScores.set(num, -7.5);
      continue;
    }

    const resolved = resolveRosterNameplate(player);
    if (!resolved) {
      logScores.set(num, 0);
      continue;
    }

    let score = 0;
    if (query) {
      const sim = scoreNameplatePatternMatch(
        obs.nameplateText!,
        resolved.text,
        resolved.isInitialOnly,
      );
      if (resolved.isInitialOnly) {
        // Privacy initial narrows softly as a tie-breaker without ever hard-locking from 1 letter alone
        if (sim >= 0.7) {
          score += 0.55 * sim * conf;
        } else {
          score -= 0.85 * conf;
        }
      } else {
        if (sim >= 0.78) {
          hardMatches.add(num);
          score += (2.2 + 3.0 * sim) * letterStrength * conf;
        } else if (sim >= 0.58) {
          score += 0.6 * sim * letterStrength * conf;
        } else {
          score -= (2.8 + 2.2 * letterStrength) * conf;
        }
      }
    }

    // Optional coarse nameplate width / letter-count Gaussian prior
    if (estLen !== null && !resolved.isInitialOnly) {
      const diff = Math.abs(resolved.text.length - estLen);
      score += Math.max(-1.8, 0.65 - (diff * diff) / 6.0);
    }

    logScores.set(num, score);
  }

  return { logScores, hardMatches };
}

// ---------------------------------------------------------------------------
// 3. Game-Level Shift Co-Occurrence Learner
// ---------------------------------------------------------------------------

export interface ShiftCooccurrenceModel {
  /** Symmetric pair key `${minNum}::${maxNum}` -> bounded log-affinity boost. */
  pairAffinities: Map<string, number>;
  confirmedPhotoCount: number;
}

function pairKey(a: string, b: string): string {
  return a < b ? `${a}::${b}` : `${b}::${a}`;
}

function photoTimestampMs(photo: PhotoRecord): number | null {
  return resolveCaptureTime(photo).timestampMs;
}

/**
 * Learns soft on-ice line / D-pairing co-occurrence affinities from confirmed
 * target-team frames in the same game (same-frame = 1.0, within ±15s shift = 0.45).
 */
export function learnShiftCooccurrence(
  photos: readonly PhotoRecord[],
  targetTeamName: string,
  shiftWindowMs = 15_000,
): ShiftCooccurrenceModel {
  const confirmedByPhoto: Array<{ ts: number | null; numbers: string[] }> = [];

  for (const photo of photos) {
    if (photo.operatorDecision === "reject") continue;
    const nums = new Set<string>();
    for (const mp of photo.matchedPlayers ?? []) {
      if (!mp.isTargetTeam || !teamsFuzzyMatch(mp.team, targetTeamName)) continue;
      if (!isConfirmedMatch(photo, mp)) continue;
      const n = normalizeJerseyNumber(mp.jerseyNumber);
      if (n) nums.add(n);
    }
    if (nums.size > 0) {
      confirmedByPhoto.push({ ts: photoTimestampMs(photo), numbers: [...nums] });
    }
  }

  const playerCounts = new Map<string, number>();
  const pairCounts = new Map<string, number>();
  let totalPairWeight = 0;

  for (const item of confirmedByPhoto) {
    for (const n of item.numbers) {
      playerCounts.set(n, (playerCounts.get(n) ?? 0) + 1);
    }
    for (let i = 0; i < item.numbers.length; i += 1) {
      for (let j = i + 1; j < item.numbers.length; j += 1) {
        const key = pairKey(item.numbers[i]!, item.numbers[j]!);
        pairCounts.set(key, (pairCounts.get(key) ?? 0) + 1.0);
        totalPairWeight += 1.0;
      }
    }
  }

  // Adjacent-shift temporal co-occurrence within ±shiftWindowMs
  const timed = confirmedByPhoto
    .filter((item): item is { ts: number; numbers: string[] } => item.ts !== null)
    .sort((a, b) => a.ts - b.ts);

  for (let i = 0; i < timed.length; i += 1) {
    const a = timed[i]!;
    for (let j = i + 1; j < timed.length; j += 1) {
      const b = timed[j]!;
      const dt = b.ts - a.ts;
      if (dt > shiftWindowMs) break;
      const decay = 0.45 * (1 - dt / (shiftWindowMs * 1.15));
      for (const na of a.numbers) {
        for (const nb of b.numbers) {
          if (na === nb) continue;
          const key = pairKey(na, nb);
          pairCounts.set(key, (pairCounts.get(key) ?? 0) + decay);
          totalPairWeight += decay;
        }
      }
    }
  }

  const pairAffinities = new Map<string, number>();
  if (totalPairWeight < 2) {
    return { pairAffinities, confirmedPhotoCount: confirmedByPhoto.length };
  }

  const totalPlayerObs = Math.max(
    1,
    [...playerCounts.values()].reduce((acc, v) => acc + v, 0),
  );

  for (const [key, count] of pairCounts.entries()) {
    const [na, nb] = key.split("::");
    const ca = playerCounts.get(na!) ?? 1;
    const cb = playerCounts.get(nb!) ?? 1;
    // Laplace-smoothed PMI bounded gently to [-0.25, +0.55] so shift priors only break ties
    const pPair = (count + 0.5) / (totalPairWeight + 4.0);
    const pIndep = ((ca + 0.5) / (totalPlayerObs + 2.0)) * ((cb + 0.5) / (totalPlayerObs + 2.0));
    const pmi = Math.log(pPair / Math.max(1e-6, pIndep));
    const bounded = Math.max(-0.25, Math.min(0.55, pmi * 0.22));
    if (Math.abs(bounded) > 0.02) {
      pairAffinities.set(key, bounded);
    }
  }

  return { pairAffinities, confirmedPhotoCount: confirmedByPhoto.length };
}

// ---------------------------------------------------------------------------
// 4. Combinatorial Multi-Player Solver (AC-3 / Hall Pruning + Exact Marginals)
// ---------------------------------------------------------------------------

export interface PlayerAssignmentSlot {
  slotId: string;
  /** When non-null, this player is already confirmed (locks slot & excludes number from all teammates). */
  confirmedJerseyNumber?: string | null;
  /** Optional explicit hard candidate domain restriction (e.g. from exact partial cues). */
  hardDomain?: ReadonlySet<string> | null;
  /** Unary log-likelihoods per roster jersey number. */
  unaryLogScores: ReadonlyMap<string, number>;
  /** True when the slot carries at least one direct visual cue (digit, nameplate, captaincy, tracklet). */
  hasDirectVisualCue: boolean;
  /** Optional role constraint if observed on this slot. */
  isGoalie?: boolean;
}

export interface SlotCandidateMarginal {
  jerseyNumber: string;
  playerName: string | null;
  marginalProb: number;
  unaryLogScore: number;
}

export interface SolvedSlotAssignment {
  slotId: string;
  bestJerseyNumber: string | null;
  bestPlayerName: string | null;
  bestMarginalProb: number;
  runnerUpGap: number;
  resolved: boolean;
  excludedNumbers: string[];
  rankedCandidates: SlotCandidateMarginal[];
}

export interface AllDifferentSolveOptions {
  minPosterior?: number; // Default 0.86
  minRunnerUpGap?: number; // Default 0.25
  shiftCooccurrence?: ShiftCooccurrenceModel | null;
  usePositionPriors?: boolean; // Default true (penalize >1 goalie or >2 defensemen)
  maxCandidatesPerSlot?: number; // Default 8
}

/**
 * Runs AC-3 + Hall naked-pair/triple domain propagation on finite domains.
 * Returns pruned domains, or falls back to unpruned domains if constraints are over-constrained/noisy.
 */
function propagateAllDifferentDomains(
  initialDomains: ReadonlyArray<Set<string>>,
): Set<string>[] {
  const domains = initialDomains.map((d) => new Set(d));
  const n = domains.length;
  let changed = true;
  let guard = 0;

  while (changed && guard < 16) {
    changed = false;
    guard += 1;

    // 1. Singleton elimination (confirmed or narrowed to 1 player -> remove from all others)
    for (let i = 0; i < n; i += 1) {
      if (domains[i]!.size !== 1) continue;
      const [only] = domains[i]!;
      for (let j = 0; j < n; j += 1) {
        if (i === j || domains[j]!.size <= 1) continue;
        if (domains[j]!.delete(only!)) {
          changed = true;
        }
      }
    }

    // 2. Hall's Marriage naked pairs: two slots sharing exact same 2-element domain {a, b}
    for (let i = 0; i < n; i += 1) {
      if (domains[i]!.size !== 2) continue;
      const vals = [...domains[i]!];
      for (let j = i + 1; j < n; j += 1) {
        if (domains[j]!.size !== 2) continue;
        if (domains[j]!.has(vals[0]!) && domains[j]!.has(vals[1]!)) {
          for (let k = 0; k < n; k += 1) {
            if (k === i || k === j || domains[k]!.size <= 1) continue;
            const d1 = domains[k]!.delete(vals[0]!);
            const d2 = domains[k]!.delete(vals[1]!);
            if (d1 || d2) changed = true;
          }
        }
      }
    }

    // 3. Hall's Marriage naked triples: three slots whose union has size 3
    if (n >= 4) {
      for (let i = 0; i < n; i += 1) {
        if (domains[i]!.size < 2 || domains[i]!.size > 3) continue;
        for (let j = i + 1; j < n; j += 1) {
          if (domains[j]!.size < 2 || domains[j]!.size > 3) continue;
          for (let k = j + 1; k < n; k += 1) {
            if (domains[k]!.size < 2 || domains[k]!.size > 3) continue;
            const union = new Set<string>([...domains[i]!, ...domains[j]!, ...domains[k]!]);
            if (union.size !== 3) continue;
            for (let m = 0; m < n; m += 1) {
              if (m === i || m === j || m === k || domains[m]!.size <= 1) continue;
              for (const val of union) {
                if (domains[m]!.delete(val)) changed = true;
              }
            }
          }
        }
      }
    }
  }

  // Guard against empty domain from contradictory noisy observations
  if (domains.some((d) => d.size === 0)) {
    return initialDomains.map((d) => new Set(d));
  }
  return domains;
}

/**
 * Exact combinatorial multi-player AllDifferent solver.
 * Computes exact marginal posteriors over all valid injective assignments of target-team
 * roster players to `slots`, incorporating:
 * - Hard AC-3 & Hall naked-pair/triple exclusion,
 * - Exact injective (`AllDifferent`) joint marginalization,
 * - Hockey lineup priors (>1 goalie or >2 defensemen simultaneously on ice), and
 * - Optional game-learned shift co-occurrence affinities.
 */
export function solveAllDifferentAssignment(
  slots: readonly PlayerAssignmentSlot[],
  roster: readonly RosterPlayer[],
  options: AllDifferentSolveOptions = {},
): SolvedSlotAssignment[] {
  if (slots.length === 0 || roster.length === 0) {
    return [];
  }

  const minPosterior = options.minPosterior ?? 0.86;
  const minRunnerUpGap = options.minRunnerUpGap ?? 0.25;
  const usePositionPriors = options.usePositionPriors ?? true;
  const shiftAffinities = options.shiftCooccurrence?.pairAffinities ?? null;
  const maxCandidatesPerSlot =
    options.maxCandidatesPerSlot ?? (slots.length <= 4 ? 10 : slots.length <= 6 ? 7 : 5);

  const rosterByNum = new Map<string, RosterPlayer>();
  for (const player of roster) {
    const num = normalizeJerseyNumber(player.jerseyNumber);
    if (num) rosterByNum.set(num, player);
  }
  const allRosterNums = [...rosterByNum.keys()];

  // Build initial domains per slot
  const initialDomains: Set<string>[] = slots.map((slot) => {
    const confirmed = slot.confirmedJerseyNumber
      ? normalizeJerseyNumber(slot.confirmedJerseyNumber)
      : "";
    if (confirmed && rosterByNum.has(confirmed)) {
      return new Set([confirmed]);
    }
    if (slot.hardDomain && slot.hardDomain.size > 0) {
      const valid = new Set<string>();
      for (const n of slot.hardDomain) {
        if (rosterByNum.has(n)) valid.add(n);
      }
      if (valid.size > 0) return valid;
    }
    const roleFiltered = allRosterNums.filter((n) => {
      const p = rosterByNum.get(n)!;
      if (slot.isGoalie === true) return isRosterGoalie(p);
      if (slot.isGoalie === false) return !isRosterGoalie(p);
      return true;
    });
    return new Set(roleFiltered.length > 0 ? roleFiltered : allRosterNums);
  });

  const prunedDomains = propagateAllDifferentDomains(initialDomains);

  // Track which candidates were eliminated from each slot by AllDifferent propagation
  const excludedPerSlot: string[][] = slots.map((_, i) => {
    const before = initialDomains[i]!;
    const after = prunedDomains[i]!;
    const removed: string[] = [];
    for (const num of before) {
      if (!after.has(num)) removed.push(num);
    }
    return removed.sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  });

  // Partition slots: only confirmed slots and slots with direct visual cues participate in
  // combinatorial AllDifferent enumeration. Uninformative slots (no confirmed jersey and no
  // partial visual cue) have uniform scores, cannot constrain others, and can never resolve
  // unless deterministic pruning already narrowed them to a singleton — excluding them prevents
  // exponential dead-end blowup on crowded 10+ player hockey scrums or bench shots.
  const activeIndices: number[] = [];
  for (let i = 0; i < slots.length; i += 1) {
    const slot = slots[i]!;
    if (
      slot.confirmedJerseyNumber ||
      slot.hasDirectVisualCue ||
      prunedDomains[i]!.size === 1
    ) {
      activeIndices.push(i);
    }
  }

  // Order candidate lists per slot by unary score and cap for fast exact enumeration.
  // Ensure the per-slot cap is at least activeIndices.length when possible so injective
  // assignments exist instead of hitting pigeonhole dead ends.
  const effectiveCap = Math.min(
    allRosterNums.length,
    Math.max(maxCandidatesPerSlot, activeIndices.length),
  );
  const slotCandidateLists: Array<Array<{ num: string; unary: number }>> = slots.map((slot, i) => {
    const domain = prunedDomains[i]!;
    const scored = [...domain].map((num) => ({
      num,
      unary: slot.unaryLogScores.get(num) ?? 0,
    }));
    scored.sort((a, b) => b.unary - a.unary);
    if (scored.length <= effectiveCap) return scored;
    const best = scored[0]!.unary;
    const narrowed = scored.filter((item, idx) => idx < effectiveCap && best - item.unary <= 8.5);
    return narrowed.length >= Math.min(activeIndices.length, scored.length)
      ? narrowed.slice(0, effectiveCap)
      : scored.slice(0, effectiveCap);
  });

  // Sort active traversal order: smallest domains first (MRV heuristic) for rapid backtracking
  const order = [...activeIndices].sort(
    (a, b) => slotCandidateLists[a]!.length - slotCandidateLists[b]!.length,
  );

  // Exact injective enumeration accumulating marginal log-sums per (slot, num)
  const marginalLogAcc: Array<Map<string, number>> = slots.map(() => new Map());
  let totalLogZ = -Infinity;
  const chosen = new Array<string>(slots.length).fill("");
  const used = new Set<string>();
  let visitedAssignments = 0;
  let visitedNodes = 0;
  const MAX_ASSIGNMENTS = 80_000;
  const MAX_NODES = 200_000;

  const enumerate = (
    depth: number,
    runningLogScore: number,
    goalieCount: number,
    defenseCount: number,
  ) => {
    visitedNodes += 1;
    if (visitedAssignments >= MAX_ASSIGNMENTS || visitedNodes >= MAX_NODES) return;
    if (depth === order.length) {
      visitedAssignments += 1;
      let totalScore = runningLogScore;

      // Soft hockey lineup priors (only meaningful when multiple players are on ice)
      if (usePositionPriors && order.length >= 2) {
        if (goalieCount > 1) totalScore -= 4.0 * (goalieCount - 1);
        if (defenseCount > 2) totalScore -= 0.9 * (defenseCount - 2);
      }

      totalLogZ = logSumExp(totalLogZ, totalScore);
      for (let k = 0; k < order.length; k += 1) {
        const i = order[k]!;
        const num = chosen[i]!;
        const acc = marginalLogAcc[i]!;
        acc.set(num, logSumExp(acc.get(num) ?? -Infinity, totalScore));
      }
      return;
    }

    const slotIdx = order[depth]!;
    const candidates = slotCandidateLists[slotIdx]!;

    for (let c = 0; c < candidates.length; c += 1) {
      if (visitedAssignments >= MAX_ASSIGNMENTS || visitedNodes >= MAX_NODES) break;
      const { num, unary } = candidates[c]!;
      if (used.has(num)) continue;

      let pairBoost = 0;
      if (shiftAffinities && depth > 0) {
        for (let prev = 0; prev < depth; prev += 1) {
          const prevNum = chosen[order[prev]!]!;
          const aff = shiftAffinities.get(pairKey(num, prevNum));
          if (aff) pairBoost += aff;
        }
      }

      const player = rosterByNum.get(num);
      const nextGoalies = goalieCount + (player && isRosterGoalie(player) ? 1 : 0);
      const nextDef = defenseCount + (player && isRosterDefense(player) ? 1 : 0);

      used.add(num);
      chosen[slotIdx] = num;
      enumerate(depth + 1, runningLogScore + unary + pairBoost, nextGoalies, nextDef);
      used.delete(num);
    }
  };

  if (order.length > 0) {
    enumerate(0, 0, 0, 0);
  }

  // Build calibrated marginal outputs per slot
  return slots.map((slot, i) => {
    const acc = marginalLogAcc[i]!;
    const ranked: SlotCandidateMarginal[] = [];

    if (Number.isFinite(totalLogZ) && acc.size > 0) {
      for (const [num, logMass] of acc.entries()) {
        const player = rosterByNum.get(num);
        ranked.push({
          jerseyNumber: num,
          playerName: player?.playerName ?? null,
          marginalProb: Math.exp(logMass - totalLogZ),
          unaryLogScore: slot.unaryLogScores.get(num) ?? 0,
        });
      }
    } else {
      // Fallback: normalize unary scores directly if no injective assignment existed
      const cands = slotCandidateLists[i]!;
      let maxU = -Infinity;
      for (const c of cands) if (c.unary > maxU) maxU = c.unary;
      let sumE = 0;
      for (const c of cands) sumE += Math.exp(c.unary - maxU);
      const denom = Math.max(1e-12, sumE);
      for (const c of cands) {
        const player = rosterByNum.get(c.num);
        ranked.push({
          jerseyNumber: c.num,
          playerName: player?.playerName ?? null,
          marginalProb: Math.exp(c.unary - maxU) / denom,
          unaryLogScore: c.unary,
        });
      }
    }

    ranked.sort((a, b) => b.marginalProb - a.marginalProb);
    const top1 = ranked[0] ?? null;
    const top2 = ranked[1] ?? null;
    const bestProb = top1?.marginalProb ?? 0;
    const gap = top1 ? bestProb - (top2?.marginalProb ?? 0) : 0;
    const isDeterministicSingleton = prunedDomains[i]!.size === 1;
    const resolved = Boolean(
      top1 &&
        (slot.confirmedJerseyNumber ||
          ((slot.hasDirectVisualCue || isDeterministicSingleton) &&
            bestProb >= minPosterior &&
            gap >= minRunnerUpGap)),
    );

    return {
      slotId: slot.slotId,
      bestJerseyNumber: top1?.jerseyNumber ?? null,
      bestPlayerName: top1?.playerName ?? null,
      bestMarginalProb: bestProb,
      runnerUpGap: gap,
      resolved,
      excludedNumbers: excludedPerSlot[i]!,
      rankedCandidates: ranked,
    };
  });
}

// ---------------------------------------------------------------------------
// 5. Building Unary Scores from Structured Partial Observations
// ---------------------------------------------------------------------------

/**
 * Combines partial jersey digits, back nameplate text/width, captaincy letter,
 * and goalie/skater role into a single `PlayerAssignmentSlot` for the AllDifferent solver.
 */
export function buildSlotFromObservations(
  slotId: string,
  observations: readonly PartialIdentityObservation[],
  roster: readonly RosterPlayer[],
  confirmedJerseyNumber?: string | null,
): PlayerAssignmentSlot {
  const combinedLogScores = new Map<string, number>();
  let intersectedHard: Set<string> | null = null;
  let hasVisualCue = Boolean(confirmedJerseyNumber);
  let inferredGoalie: boolean | undefined;

  for (const player of roster) {
    const num = normalizeJerseyNumber(player.jerseyNumber);
    if (num) combinedLogScores.set(num, 0);
  }

  const intersectHard = (matches: Set<string>) => {
    if (matches.size === 0) return;
    if (intersectedHard === null) {
      intersectedHard = new Set(matches);
    } else {
      const next = new Set<string>();
      for (const n of intersectedHard) {
        if (matches.has(n)) next.add(n);
      }
      // Only tighten hard domain when intersection stays non-empty (protect against noisy single frames)
      if (next.size > 0) intersectedHard = next;
    }
  };

  for (const obs of observations) {
    if (obs.isGoalie !== undefined && inferredGoalie === undefined) {
      inferredGoalie = obs.isGoalie;
    }

    // 1. Partial jersey digits
    if (obs.partialDigits) {
      const digitRes = scorePartialDigitCandidates(obs, roster);
      if (digitRes.pattern.kind !== "none") {
        hasVisualCue = true;
        for (const [num, score] of digitRes.logScores.entries()) {
          combinedLogScores.set(num, (combinedLogScores.get(num) ?? 0) + score);
        }
        intersectHard(digitRes.hardMatches);
      }
    }

    // 2. Back nameplate letters & width
    if (obs.nameplateText || obs.nameplateEstimatedLength) {
      const nameRes = scoreNameplateCandidates(obs, roster);
      if (nameRes.logScores.size > 0) {
        // Only full-surname nameplate matches count as a standalone direct visual cue;
        // 1-letter privacy initials and width-only hints remain soft corroborating priors.
        if (nameRes.hardMatches.size > 0) {
          hasVisualCue = true;
        }
        for (const [num, score] of nameRes.logScores.entries()) {
          combinedLogScores.set(num, (combinedLogScores.get(num) ?? 0) + score);
        }
        intersectHard(nameRes.hardMatches);
      }
    }

    // 3. Captain / Alternate chest letter
    if (obs.captainLetter === "C" || obs.captainLetter === "A") {
      const captainRosterMatches = new Set<string>();
      for (const player of roster) {
        if (player.captaincy === obs.captainLetter) {
          captainRosterMatches.add(normalizeJerseyNumber(player.jerseyNumber));
        }
      }
      if (captainRosterMatches.size > 0) {
        hasVisualCue = true;
        for (const player of roster) {
          const num = normalizeJerseyNumber(player.jerseyNumber);
          if (!num) continue;
          const delta = captainRosterMatches.has(num) ? 2.8 : -4.5;
          combinedLogScores.set(num, (combinedLogScores.get(num) ?? 0) + delta);
        }
        intersectHard(captainRosterMatches);
      }
    }
  }

  return {
    slotId,
    confirmedJerseyNumber: confirmedJerseyNumber ?? null,
    hardDomain: intersectedHard,
    unaryLogScores: combinedLogScores,
    hasDirectVisualCue: hasVisualCue,
    isGoalie: inferredGoalie,
  };
}

// ---------------------------------------------------------------------------
// 6. Multi-Player Pan-Compensated Burst Tracklets
// ---------------------------------------------------------------------------

const TRACKLET_ASSOCIATION_AMBIGUITY_MARGIN = 0.15;

export interface TrackletFrameDetection {
  photoId: string;
  frameIndex: number;
  box: BoundingBoxNormalized;
  isPrimary: boolean;
  /** 0-based index into Layer2PoseAnalysis.otherPlayerBoxes when non-primary (undefined if primary or candidate-only). */
  otherBoxIndex?: number;
  jerseyColor: JerseyColor | null;
  keypoints: Keypoint2D[] | null;
}

export interface BurstTracklet {
  trackletId: string;
  detections: TrackletFrameDetection[];
  /** Photo IDs where this tracklet is the primary subject. */
  primaryPhotoIds: Set<string>;
}

export function boxIoU(a: BoundingBoxNormalized, b: BoundingBoxNormalized): number {
  const ix1 = Math.max(a.x1, b.x1);
  const iy1 = Math.max(a.y1, b.y1);
  const ix2 = Math.min(a.x2, b.x2);
  const iy2 = Math.min(a.y2, b.y2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  if (inter <= 0) return 0;
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);
  const union = areaA + areaB - inter;
  return union > 0 ? inter / union : 0;
}

function shiftBox(box: BoundingBoxNormalized, dx: number, dy: number): BoundingBoxNormalized {
  return {
    x1: box.x1 + dx,
    y1: box.y1 + dy,
    x2: box.x2 + dx,
    y2: box.y2 + dy,
  };
}

function boxCenter(box: BoundingBoxNormalized): { cx: number; cy: number; h: number } {
  return {
    cx: (box.x1 + box.x2) * 0.5,
    cy: (box.y1 + box.y2) * 0.5,
    h: Math.max(0.01, box.y2 - box.y1),
  };
}

function median(values: readonly number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) * 0.5;
}

function extractFramePlayerBoxes(
  photo: PhotoRecord,
  frameIndex: number,
  teamJersey?: JerseyColor | null,
): TrackletFrameDetection[] {
  const l2 = photo.layer2;
  if (!l2) return [];
  const results: TrackletFrameDetection[] = [];

  const isDuplicateBox = (box: BoundingBoxNormalized) =>
    results.some((existing) => boxIoU(existing.box, box) >= 0.72);

  if (l2.primarySubjectBox) {
    results.push({
      photoId: photo.id,
      frameIndex,
      box: l2.primarySubjectBox,
      isPrimary: true,
      jerseyColor: l2.jerseyColor ?? null,
      keypoints: l2.primaryKeypoints ?? null,
    });
  }

  // Pull non-referee multi-player candidate poses (excluding confirmed wrong-jersey opponents when teamJersey is set)
  if (l2.candidatePoses) {
    for (const cand of l2.candidatePoses) {
      if (cand.isReferee) continue;
      if (teamJersey && cand.jerseyColor && cand.jerseyColor !== teamJersey) continue;
      if (isDuplicateBox(cand.box)) continue;
      results.push({
        photoId: photo.id,
        frameIndex,
        box: cand.box,
        isPrimary: false,
        jerseyColor: cand.jerseyColor ?? null,
        keypoints: cand.keypoints ?? null,
      });
    }
  }

  // Fallback to non-referee secondary boxes when candidatePoses isn't populated
  if (l2.otherPlayerBoxes) {
    for (let idx = 0; idx < l2.otherPlayerBoxes.length; idx += 1) {
      const other = l2.otherPlayerBoxes[idx]!;
      if (other.isReferee) continue;
      if (isDuplicateBox(other.box)) continue;
      results.push({
        photoId: photo.id,
        frameIndex,
        box: other.box,
        isPrimary: false,
        otherBoxIndex: idx,
        jerseyColor: null,
        keypoints: null,
      });
    }
  }

  return results.slice(0, 8);
}

/**
 * Estimates global camera pan (dx, dy) between consecutive burst frames
 * using the median displacement of mutually closest similar-scale boxes.
 */
function estimateCameraPan(
  prevDets: readonly TrackletFrameDetection[],
  nextDets: readonly TrackletFrameDetection[],
): { dx: number; dy: number } {
  if (prevDets.length === 0 || nextDets.length === 0) return { dx: 0, dy: 0 };
  const dxs: number[] = [];
  const dys: number[] = [];

  for (const a of prevDets) {
    const ca = boxCenter(a.box);
    let bestB: TrackletFrameDetection | null = null;
    let bestDist = Infinity;
    for (const b of nextDets) {
      const cb = boxCenter(b.box);
      const scaleRatio = Math.max(ca.h, cb.h) / Math.min(ca.h, cb.h);
      if (scaleRatio > 1.55) continue;
      const d = Math.hypot(cb.cx - ca.cx, cb.cy - ca.cy);
      if (d < bestDist) {
        bestDist = d;
        bestB = b;
      }
    }
    if (bestB && bestDist < 0.28) {
      const cb = boxCenter(bestB.box);
      dxs.push(cb.cx - ca.cx);
      dys.push(cb.cy - ca.cy);
    }
  }

  if (dxs.length === 0) return { dx: 0, dy: 0 };
  return { dx: median(dxs), dy: median(dys) };
}

/**
 * Computes association cost between two player detections across consecutive burst frames
 * after subtracting estimated camera pan. Returns `Infinity` when incompatible.
 */
function detectionPairCost(
  prev: TrackletFrameDetection,
  next: TrackletFrameDetection,
  pan: { dx: number; dy: number },
  prevPhoto: PhotoRecord,
  nextPhoto: PhotoRecord,
): number {
  if (prev.jerseyColor && next.jerseyColor && prev.jerseyColor !== next.jerseyColor) {
    return Infinity;
  }

  const shiftedPrev = shiftBox(prev.box, pan.dx, pan.dy);
  const cPrev = boxCenter(shiftedPrev);
  const cNext = boxCenter(next.box);

  const scaleRatio = Math.max(cPrev.h, cNext.h) / Math.min(cPrev.h, cNext.h);
  if (scaleRatio > 1.75) return Infinity;

  const dist = Math.hypot(cNext.cx - cPrev.cx, cNext.cy - cPrev.cy);
  const normDist = dist / Math.max(0.14, (cPrev.h + cNext.h) * 0.5);
  const iou = boxIoU(shiftedPrev, next.box);

  // Reject impossible jumps unless IoU is strong
  if (iou < 0.08 && normDist > 1.05) return Infinity;

  // Non-face handedness veto when both frames have primary keypoints
  if (prev.isPrimary && next.isPrimary) {
    if (!poseConsistencyCompatible(prevPhoto, nextPhoto)) {
      return Infinity;
    }
  }

  return (1 - iou) * 0.55 + Math.min(1.5, normDist) * 0.35 + (scaleRatio - 1) * 0.2;
}

/**
 * Exact minimum-cost bipartite matching for small frame detection sets (k <= 8).
 */
function matchFrameDetections(
  prevCount: number,
  nextCount: number,
  costFn: (i: number, j: number) => number,
  maxAllowedCost = 1.05,
  ambiguityMargin = TRACKLET_ASSOCIATION_AMBIGUITY_MARGIN,
): Array<[number, number]> {
  const costs = Array.from({ length: prevCount }, (_, i) =>
    Array.from({ length: nextCount }, (_, j) => costFn(i, j)),
  );
  let bestPairs: Array<[number, number]> = [];
  let bestScore = -Infinity;
  const usedNext = new Set<number>();
  const current: Array<[number, number]> = [];

  const search = (i: number, score: number) => {
    if (i === prevCount) {
      if (score > bestScore) {
        bestScore = score;
        bestPairs = [...current];
      }
      return;
    }
    // Option A: leave prev[i] unmatched
    search(i + 1, score);
    // Option B: match prev[i] -> next[j]
    for (let j = 0; j < nextCount; j += 1) {
      if (usedNext.has(j)) continue;
      const cost = costs[i]![j]!;
      if (cost > maxAllowedCost) continue;
      usedNext.add(j);
      current.push([i, j]);
      // Reward each valid match by (maxAllowedCost + 0.2 - cost) so we maximize matched pairs first
      search(i + 1, score + (maxAllowedCost + 0.2 - cost));
      current.pop();
      usedNext.delete(j);
    }
  };

  search(0, 0);
  // Geometry-only ties are unsafe for identity propagation; leave those detections unmatched.
  return bestPairs.filter(([i, j]) => {
    const cost = costs[i]![j]!;
    const alternativeForPrevious = Math.min(
      ...costs[i]!.filter(
        (candidateCost, candidate) => candidate !== j && candidateCost <= maxAllowedCost,
      ),
    );
    const alternativeForNext = Math.min(
      ...costs
        .filter((_, candidate) => candidate !== i)
        .map((row) => row[j]!)
        .filter((candidateCost) => candidateCost <= maxAllowedCost),
    );
    return (
      alternativeForPrevious > cost + ambiguityMargin &&
      alternativeForNext > cost + ambiguityMargin
    );
  });
}

/**
 * Builds pan-compensated multi-player tracklets across ordered frames of a burst.
 * Handles up to 8 concurrent non-referee players per frame and tolerates 1-frame gaps.
 */
export function buildBurstTracklets(
  burstPhotos: readonly PhotoRecord[],
  teamJersey?: JerseyColor | null,
): BurstTracklet[] {
  if (burstPhotos.length === 0) return [];

  const ordered = [...burstPhotos].sort((a, b) => {
    const ta = photoTimestampMs(a) ?? a.burstIndex;
    const tb = photoTimestampMs(b) ?? b.burstIndex;
    return ta !== tb ? ta - tb : a.burstIndex - b.burstIndex;
  });

  const activeTracklets: BurstTracklet[] = [];
  const allTracklets: BurstTracklet[] = [];
  let nextTrackId = 1;

  for (let frameIdx = 0; frameIdx < ordered.length; frameIdx += 1) {
    const photo = ordered[frameIdx]!;
    const frameDets = extractFramePlayerBoxes(photo, frameIdx, teamJersey);
    if (frameDets.length === 0) continue;

    // Candidate active tracklets seen within the last 2 frames
    const candidates = activeTracklets.filter((tr) => {
      const last = tr.detections[tr.detections.length - 1]!;
      return frameIdx - last.frameIndex <= 2;
    });

    if (candidates.length === 0) {
      for (const det of frameDets) {
        const tr: BurstTracklet = {
          trackletId: `T${nextTrackId++}`,
          detections: [det],
          primaryPhotoIds: det.isPrimary ? new Set([photo.id]) : new Set(),
        };
        activeTracklets.push(tr);
        allTracklets.push(tr);
      }
      continue;
    }

    const lastDets = candidates.map((tr) => tr.detections[tr.detections.length - 1]!);
    const pan = estimateCameraPan(lastDets, frameDets);
    const matched = matchFrameDetections(
      candidates.length,
      frameDets.length,
      (i, j) => {
        const prevDet = lastDets[i]!;
        const prevPhoto = ordered[prevDet.frameIndex]!;
        const gapPenalty = (frameIdx - prevDet.frameIndex - 1) * 0.14;
        return detectionPairCost(prevDet, frameDets[j]!, pan, prevPhoto, photo) + gapPenalty;
      },
    );

    const matchedNextIndices = new Set<number>();
    for (const [candIdx, nextIdx] of matched) {
      const tr = candidates[candIdx]!;
      const det = frameDets[nextIdx]!;
      tr.detections.push(det);
      if (det.isPrimary) tr.primaryPhotoIds.add(photo.id);
      matchedNextIndices.add(nextIdx);
    }

    for (let j = 0; j < frameDets.length; j += 1) {
      if (matchedNextIndices.has(j)) continue;
      const det = frameDets[j]!;
      const tr: BurstTracklet = {
        trackletId: `T${nextTrackId++}`,
        detections: [det],
        primaryPhotoIds: det.isPrimary ? new Set([photo.id]) : new Set(),
      };
      activeTracklets.push(tr);
      allTracklets.push(tr);
    }
  }

  return allTracklets;
}

/**
 * Computes maximum overlap IoU of the primary subject box against any other player box in the frame.
 * Used by burst anchor selection to favor unoccluded sibling frames.
 */
export function computePrimaryBoxOcclusion(photo: PhotoRecord): number {
  const l2 = photo.layer2;
  if (!l2?.primarySubjectBox) return 0;
  let maxOverlap = 0;
  const others = l2.otherPlayerBoxes ?? [];
  for (const other of others) {
    const iou = boxIoU(l2.primarySubjectBox, other.box);
    if (iou > maxOverlap) maxOverlap = iou;
  }
  return maxOverlap;
}

/**
 * Helper to check whether a photo's VLM detectedPlayers already has a confirmed target-team number
 * for the primary player.
 */
export function hasConfirmedPrimaryTargetNumber(
  detected: readonly DetectedJerseyPlayer[],
  targetTeamName: string,
): boolean {
  return detected.some(
    (p) =>
      p.isPrimary &&
      !p.source &&
      Boolean(p.jerseyNumber && normalizeJerseyNumber(p.jerseyNumber)) &&
      teamsFuzzyMatch(p.team, targetTeamName),
  );
}
