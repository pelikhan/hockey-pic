import type {
  BoundingBoxNormalized,
  DetectedJerseyPlayer,
  GameJersey,
  JerseyOcrInferenceResult,
  JerseyScanRoi,
  JerseyScanRoiKind,
  Keypoint2D,
  Layer3SemanticAnalysis,
  PartialIdentityObservation,
  RosterPlayer,
} from "../types";
import { extractJerseyScanRois } from "./jerseyRoi";
import {
  getTargetTeamRoster,
  normalizeJerseyNumber,
  normalizeNameplateString,
  resolveRosterNameplate,
} from "./roster";

export const DEFAULT_JERSEY_OCR_MODEL_ID = "onnx-community/Florence-2-base-ft";

const IGNORED_HOCKEY_OCR_WORDS = new Set([
  "CCM",
  "BAUER",
  "WARRIOR",
  "TRUE",
  "SHERWOOD",
  "EASTON",
  "REEBOK",
  "VAUGHN",
  "BRIANS",
  "THUNDERBIRD",
  "THUNDERBIRDS",
  "SNOKING",
  "KING",
  "JR",
  "SEATTLE",
  "LOGIX",
  "HOCKEY",
]);

/**
 * Computes a lightly padded normalized crop box around the primary player for
 * single-pass scene OCR (`Florence-2` `<OCR_WITH_REGION>`), preserving context
 * around back, sleeves, and helmet while excluding most background dasher boards.
 */
export function computePrimaryPlayerOcrCropBox(
  primarySubjectBox: BoundingBoxNormalized | null | undefined,
  jerseyCropBox?: BoundingBoxNormalized | null,
): BoundingBoxNormalized | null {
  const base = primarySubjectBox ?? jerseyCropBox;
  if (!base) return null;
  const bw = base.x2 - base.x1;
  const bh = base.y2 - base.y1;
  if (bw <= 0.02 || bh <= 0.02) return null;
  const padX = bw * 0.08;
  const padY = bh * 0.08;
  return {
    x1: clamp01(base.x1 - padX),
    y1: clamp01(base.y1 - padY),
    x2: clamp01(base.x2 + padX),
    y2: clamp01(base.y2 + padY),
  };
}

/**
 * Maps Florence-2 `<OCR_WITH_REGION>` `(labels, quad_boxes)` detections from a
 * primary-player crop into `JerseyOcrRawRead[]`, filtering out rink dasher-board
 * ads near crop borders and hockey equipment/crest brand words.
 */
export function mapFlorenceOcrRegionsToReads(
  labels: readonly string[],
  quadBoxes: readonly (readonly number[])[],
  cropWidth: number,
  cropHeight: number,
): JerseyOcrRawRead[] {
  if (cropWidth <= 0 || cropHeight <= 0 || labels.length === 0) return [];
  const reads: JerseyOcrRawRead[] = [];

  for (let i = 0; i < labels.length; i += 1) {
    const rawLabel = String(labels[i] ?? "")
      .replace(/^<\/?s>/g, "")
      .trim();
    if (!rawLabel) continue;

    const quad = quadBoxes[i];
    let cx = 0.5;
    let cy = 0.45;
    let regionBox: BoundingBoxNormalized | null = null;
    if (Array.isArray(quad) && quad.length >= 8) {
      const xs = [quad[0]!, quad[2]!, quad[4]!, quad[6]!];
      const ys = [quad[1]!, quad[3]!, quad[5]!, quad[7]!];
      const minX = Math.min(...xs) / cropWidth;
      const maxX = Math.max(...xs) / cropWidth;
      const minY = Math.min(...ys) / cropHeight;
      const maxY = Math.max(...ys) / cropHeight;
      cx = (minX + maxX) * 0.5;
      cy = (minY + maxY) * 0.5;
      regionBox = {
        x1: clamp01(minX),
        y1: clamp01(minY),
        x2: clamp01(maxX),
        y2: clamp01(maxY),
      };
    }

    // Reject rink dasher-board ads and frame-border artifacts outside the player body.
    if (cx < 0.08 || cx > 0.92 || cy < 0.06 || cy > 0.92) {
      continue;
    }

    const upperAlpha = rawLabel.toUpperCase().replace(/[^A-Z]/g, "");
    const hasDigit = /\d/.test(rawLabel);
    if (!hasDigit && IGNORED_HOCKEY_OCR_WORDS.has(upperAlpha)) {
      continue;
    }

    let kind: JerseyScanRoiKind;
    let roiConfidence: number;
    if (cy < 0.25) {
      kind = hasDigit ? "helmet" : "nameplate";
      roiConfidence = hasDigit ? 0.78 : 0.76;
    } else if (!hasDigit && cy <= 0.38 && upperAlpha.length >= 3) {
      kind = "nameplate";
      roiConfidence = 0.8;
    } else if (cx < 0.28) {
      kind = "left_sleeve";
      roiConfidence = 0.8;
    } else if (cx > 0.72) {
      kind = "right_sleeve";
      roiConfidence = 0.8;
    } else {
      kind = "back_number";
      roiConfidence = 0.88;
    }

    reads.push({
      kind,
      text: rawLabel,
      roiConfidence,
      box: regionBox,
    });
  }

  return reads;
}

export interface JerseyOcrCropPlan {
  kind: JerseyScanRoiKind;
  roi: JerseyScanRoi;
  outWidth: number;
  outHeight: number;
}

export interface JerseyOcrRawRead {
  kind: JerseyScanRoiKind;
  text: string;
  roiConfidence: number;
  box?: BoundingBoxNormalized | null;
}

export interface InterpretJerseyOcrInput {
  reads: readonly JerseyOcrRawRead[];
  roster: readonly RosterPlayer[];
  targetTeamName: string;
  gameJersey: GameJersey | null;
  isOpponentTorso?: boolean;
  modelId: string;
  primarySubjectBox?: BoundingBoxNormalized | null;
}

const ROI_DIMENSIONS: Record<JerseyScanRoiKind, { width: number; height: number }> = {
  back_number: { width: 192, height: 128 },
  left_sleeve: { width: 128, height: 128 },
  right_sleeve: { width: 128, height: 128 },
  nameplate: { width: 256, height: 64 },
  helmet: { width: 128, height: 96 },
};

const ROI_PRIORITY: readonly JerseyScanRoiKind[] = [
  "back_number",
  "left_sleeve",
  "right_sleeve",
  "nameplate",
];

const MIN_SOURCE_ROI_PX = 16;

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

function emptyUnresolvedSemantic(
  partialObservations: PartialIdentityObservation[] = [],
): Omit<
  Layer3SemanticAnalysis,
  "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
> {
  return {
    vlmAnalyzed: false,
    detectedPlayers: [],
    ...(partialObservations.length > 0 ? { partialObservations } : {}),
    actions: [],
    caption: "",
    vlmCoolnessScore: null,
    vlmFaceEyesVisible: null,
    needsJerseyReview: false,
    modelUsed: null,
  };
}

/**
 * Plans prioritized upright-rectified crops for lightweight jersey OCR.
 * Uses COCO-17 keypoint-guided ROIs when available, falling back to the center-torso
 * sub-region of `jerseyCropBox` when keypoints are missing.
 */
export function planJerseyOcrRois(
  primaryKeypoints: Keypoint2D[] | null | undefined,
  primarySubjectBox: BoundingBoxNormalized | null | undefined,
  jerseyCropBox: BoundingBoxNormalized | null | undefined,
  imageWidth: number,
  imageHeight: number,
): JerseyOcrCropPlan[] {
  if (imageWidth <= 0 || imageHeight <= 0) return [];
  const aspectRatio = imageWidth / imageHeight;

  let rois: JerseyScanRoi[] = [];
  if (primaryKeypoints && primaryKeypoints.length > 0) {
    rois = extractJerseyScanRois(
      primaryKeypoints,
      primarySubjectBox ?? jerseyCropBox ?? null,
      aspectRatio,
    );
  }

  // Fallback to a tight center-torso crop when pose keypoints are unavailable.
  if (rois.length === 0 && jerseyCropBox) {
    const bw = Math.max(0, jerseyCropBox.x2 - jerseyCropBox.x1);
    const bh = Math.max(0, jerseyCropBox.y2 - jerseyCropBox.y1);
    if (bw > 0.02 && bh > 0.02) {
      rois = [
        {
          kind: "back_number",
          box: {
            x1: clamp01(jerseyCropBox.x1 + bw * 0.12),
            y1: clamp01(jerseyCropBox.y1 + bh * 0.18),
            x2: clamp01(jerseyCropBox.x2 - bw * 0.12),
            y2: clamp01(jerseyCropBox.y2 - bh * 0.12),
          },
          angleRad: 0,
          confidence: 0.72,
        },
      ];
    }
  }

  const byKind = new Map<JerseyScanRoiKind, JerseyScanRoi>();
  for (const roi of rois) {
    const pxW = (roi.box.x2 - roi.box.x1) * imageWidth;
    const pxH = (roi.box.y2 - roi.box.y1) * imageHeight;
    if (pxW < MIN_SOURCE_ROI_PX || pxH < MIN_SOURCE_ROI_PX) continue;
    const existing = byKind.get(roi.kind);
    if (!existing || roi.confidence > existing.confidence) {
      byKind.set(roi.kind, roi);
    }
  }

  const plans: JerseyOcrCropPlan[] = [];
  for (const kind of ROI_PRIORITY) {
    const roi = byKind.get(kind);
    if (!roi) continue;
    const dims = ROI_DIMENSIONS[kind];
    plans.push({
      kind,
      roi,
      outWidth: dims.width,
      outHeight: dims.height,
    });
  }
  return plans;
}

/**
 * Conservatively extracts a 1- or 2-digit hockey jersey number from a raw OCR string.
 * Returns null for multi-word noise, 3+ digit strings (years/scores), or mixed letters.
 */
export function parseOcrJerseyDigits(rawText: string): {
  jerseyNumber: string;
  cleanStandalone: boolean;
} | null {
  const trimmed = rawText.trim();
  if (!trimmed) return null;

  // Reject any text with alphabetic characters (e.g. "CCM 14", "BAUER", "SEATTLE")
  if (/[a-zA-Z]/.test(trimmed)) return null;

  // Strip common outer punctuation/whitespace around a pure jersey number
  const stripped = trimmed
    .replace(/^[#.\-–—:;,|'"`(\s]+/, "")
    .replace(/[#.\-–—:;,|'"`)\s]+$/, "")
    .replace(/\s+/g, "");

  if (!/^\d{1,2}$/.test(stripped)) return null;

  const normalized = normalizeJerseyNumber(stripped);
  if (!normalized) return null;

  const cleanStandalone = /^#?\s*\d{1,2}\s*$/.test(trimmed);
  return { jerseyNumber: normalized, cleanStandalone };
}

/**
 * Extracts an uppercase ASCII nameplate token from a nameplate ROI OCR string.
 */
export function parseOcrNameplate(rawText: string): string | null {
  const normalized = normalizeNameplateString(rawText);
  if (normalized.length < 4) return null;
  return normalized;
}

function levenshteinDistance(a: string, b: string): number {
  if (a === b) return 0;
  if (a.length === 0) return b.length;
  if (b.length === 0) return a.length;

  const prev = new Int32Array(b.length + 1);
  const curr = new Int32Array(b.length + 1);
  for (let j = 0; j <= b.length; j += 1) prev[j] = j;

  for (let i = 1; i <= a.length; i += 1) {
    curr[0] = i;
    for (let j = 1; j <= b.length; j += 1) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      curr[j] = Math.min(
        prev[j]! + 1,
        curr[j - 1]! + 1,
        prev[j - 1]! + cost,
      );
    }
    prev.set(curr);
  }
  return prev[b.length]!;
}

function matchUniqueRosterNameplate(
  observed: string,
  targetRoster: readonly RosterPlayer[],
): { player: RosterPlayer; exact: boolean } | null {
  const exactMatches: RosterPlayer[] = [];
  const nearMatches: Array<{ player: RosterPlayer; dist: number }> = [];

  for (const player of targetRoster) {
    const resolved = resolveRosterNameplate(player);
    if (!resolved || resolved.isInitialOnly || resolved.text.length < 4) continue;
    if (resolved.text === observed) {
      exactMatches.push(player);
      continue;
    }
    const dist = levenshteinDistance(observed, resolved.text);
    if (dist <= 2) {
      nearMatches.push({ player, dist });
    }
  }

  if (exactMatches.length === 1) {
    return { player: exactMatches[0]!, exact: true };
  }
  if (exactMatches.length > 1) return null;

  // Allow 1-character OCR typo only for longer surnames (>= 6 chars) with no runner-up within dist 2
  if (observed.length >= 6) {
    const dist1 = nearMatches.filter((m) => m.dist === 1);
    const dist2 = nearMatches.filter((m) => m.dist === 2);
    if (dist1.length === 1 && dist2.length === 0) {
      return { player: dist1[0]!.player, exact: false };
    }
  }

  return null;
}

function hasConflictingGameJersey(gameJersey: GameJersey | null): boolean {
  if (!gameJersey?.mainPlayer) return false;
  return gameJersey.mainPlayer !== gameJersey.team;
}

function buildResolvedResult(
  player: RosterPlayer,
  confidence: number,
  gameJersey: GameJersey | null,
  modelId: string,
): JerseyOcrInferenceResult {
  const detected: DetectedJerseyPlayer = {
    team: player.team,
    jerseyNumber: player.jerseyNumber,
    confidence: Math.round(clamp01(confidence) * 100) / 100,
    isPrimary: true,
    jerseyColor: gameJersey?.mainPlayer ?? null,
    source: "jersey_ocr",
  };
  return {
    resolved: true,
    semantic: {
      vlmAnalyzed: true,
      detectedPlayers: [detected],
      actions: [],
      caption: "",
      vlmCoolnessScore: null,
      vlmFaceEyesVisible: null,
      needsJerseyReview: false,
      modelUsed: modelId,
    },
  };
}

/**
 * Interprets lightweight OCR reads against the target-team roster with strict
 * ambiguity gating. Returns `resolved: true` only for clean, unambiguous target-team
 * roster matches; returns `resolved: false` to escalate ambiguous frames to Qwen3-VL-2B.
 */
export function interpretJerseyOcrReads(
  input: InterpretJerseyOcrInput,
): JerseyOcrInferenceResult {
  const {
    reads,
    roster,
    targetTeamName,
    gameJersey,
    isOpponentTorso = false,
    modelId,
    primarySubjectBox = null,
  } = input;

  if (isOpponentTorso || hasConflictingGameJersey(gameJersey)) {
    return {
      resolved: false,
      semantic: emptyUnresolvedSemantic(),
      escalationReason: "opponent_jersey",
    };
  }

  const targetRoster = getTargetTeamRoster(roster as RosterPlayer[], targetTeamName);
  if (targetRoster.length === 0) {
    return {
      resolved: false,
      semantic: emptyUnresolvedSemantic(),
      escalationReason: "empty_target_roster",
    };
  }

  const rosterByNumber = new Map<string, RosterPlayer>();
  for (const player of targetRoster) {
    const num = normalizeJerseyNumber(player.jerseyNumber);
    if (num && !rosterByNumber.has(num)) {
      rosterByNumber.set(num, player);
    }
  }

  interface CandidateHit {
    player: RosterPlayer;
    kind: JerseyScanRoiKind;
    roiConfidence: number;
    cleanStandalone: boolean;
  }

  const digitHits: CandidateHit[] = [];
  const nameplateHits: Array<{ player: RosterPlayer; exact: boolean; roiConfidence: number }> = [];
  const partialObservations: PartialIdentityObservation[] = [];

  for (const read of reads) {
    if (read.kind === "nameplate") {
      const text = parseOcrNameplate(read.text);
      if (!text) continue;
      const matched = matchUniqueRosterNameplate(text, targetRoster);
      if (matched) {
        nameplateHits.push({
          player: matched.player,
          exact: matched.exact,
          roiConfidence: read.roiConfidence,
        });
      } else if (text.length >= 4) {
        partialObservations.push({
          playerIndex: -1,
          team: targetTeamName,
          isPrimary: true,
          location: "back",
          nameplateText: text,
          nameplateEstimatedLength: text.length,
          box: read.box ?? primarySubjectBox,
          confidence: clamp01(read.roiConfidence * 0.7),
        });
      }
      continue;
    }

    const parsed = parseOcrJerseyDigits(read.text);
    if (!parsed) continue;
    const matchedPlayer = rosterByNumber.get(parsed.jerseyNumber);
    if (matchedPlayer) {
      digitHits.push({
        player: matchedPlayer,
        kind: read.kind,
        roiConfidence: read.roiConfidence,
        cleanStandalone: parsed.cleanStandalone,
      });
    } else if (parsed.jerseyNumber.length === 1) {
      // Single digit not itself on roster, but may be a partial read of a 2-digit roster number
      const matchingTwoDigit = [...rosterByNumber.keys()].some(
        (num) => num.length === 2 && num.includes(parsed.jerseyNumber),
      );
      if (matchingTwoDigit) {
        const obsLocation =
          read.kind === "back_number"
            ? "back"
            : read.kind === "left_sleeve" || read.kind === "right_sleeve"
              ? read.kind
              : "unknown";
        partialObservations.push({
          playerIndex: -1,
          team: targetTeamName,
          isPrimary: true,
          partialDigits: `${parsed.jerseyNumber}_`,
          digitCountHint: 2,
          location: obsLocation,
          box: read.box ?? primarySubjectBox,
          confidence: clamp01(read.roiConfidence * 0.65),
        });
      }
    }
  }

  // Detect conflicting roster numbers across ROIs -> escalate to VLM
  const distinctNumbers = new Set<string>([
    ...digitHits.map((h) => h.player.jerseyNumber),
    ...nameplateHits.map((h) => h.player.jerseyNumber),
  ]);
  if (distinctNumbers.size > 1) {
    return {
      resolved: false,
      semantic: emptyUnresolvedSemantic(partialObservations),
      escalationReason: "ambiguous_conflict",
    };
  }

  const backHit = digitHits.find((h) => h.kind === "back_number");
  const sleeveHits = digitHits.filter(
    (h) => h.kind === "left_sleeve" || h.kind === "right_sleeve",
  );
  const helmetHits = digitHits.filter((h) => h.kind === "helmet");
  const nameplateHit = nameplateHits[0];

  // Case 1: Back number matched target roster
  if (backHit) {
    const num = backHit.player.jerseyNumber;
    const corroborated =
      sleeveHits.length > 0 || helmetHits.length > 0 || Boolean(nameplateHit);
    const hasTwoDigitSuperstring =
      num.length === 1 &&
      [...rosterByNumber.keys()].some((cand) => cand.length === 2 && cand.includes(num));

    if (hasTwoDigitSuperstring && !corroborated) {
      // Guard against partially occluded 2-digit jerseys reading as a 1-digit roster number
      if (!backHit.cleanStandalone || backHit.roiConfidence < 0.78) {
        partialObservations.push({
          playerIndex: -1,
          team: targetTeamName,
          isPrimary: true,
          partialDigits: `${num}_`,
          digitCountHint: null,
          location: "back",
          box: primarySubjectBox,
          confidence: clamp01(backHit.roiConfidence * 0.7),
        });
        return {
          resolved: false,
          semantic: emptyUnresolvedSemantic(partialObservations),
          escalationReason: "ambiguous_single_digit",
        };
      }
    }

    const confidence = corroborated ? 0.92 : 0.86;
    return buildResolvedResult(backHit.player, confidence, gameJersey, modelId);
  }

  // Case 2: Sleeve consensus or high-confidence 2-digit sleeve hit (or sleeve + nameplate)
  if (sleeveHits.length > 0) {
    const first = sleeveHits[0]!;
    const num = first.player.jerseyNumber;
    const multiCorroborated = sleeveHits.length >= 2 || Boolean(nameplateHit);
    const strongTwoDigitSleeve =
      num.length === 2 && first.cleanStandalone && first.roiConfidence >= 0.72;

    if (multiCorroborated || strongTwoDigitSleeve) {
      const confidence = multiCorroborated ? 0.86 : 0.8;
      return buildResolvedResult(first.player, confidence, gameJersey, modelId);
    }
  }

  // Case 3: Unique nameplate match
  if (nameplateHit) {
    const confidence = nameplateHit.exact ? 0.84 : 0.78;
    return buildResolvedResult(nameplateHit.player, confidence, gameJersey, modelId);
  }

  return {
    resolved: false,
    semantic: emptyUnresolvedSemantic(partialObservations),
    escalationReason: reads.length === 0 ? "no_roi" : "no_roster_match",
  };
}
