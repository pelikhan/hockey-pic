import {
  ALLOWED_HOCKEY_ACTIONS,
  type DetectedJerseyPlayer,
  type HockeyAction,
  type JerseyColor,
  type Layer3SemanticAnalysis,
  type PipelineConfig,
  type RosterPlayer,
} from "../types";
import { parseJerseyColor } from "./teamJersey";

export type VlmSemanticPayload = Omit<
  Layer3SemanticAnalysis,
  "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
>;

const ALLOWED_ACTION_SET = new Set<string>(ALLOWED_HOCKEY_ACTIONS);

const OPPONENT_ONLY_COLOR_REGEX =
  /\b(?:red|crimson|scarlet|maroon|burgundy|orange|yellow|gold|amber|purple|violet|pink|magenta|teal|turquoise|cyan|aqua|ice[\s-]?blue|light[\s-]?blue|sky[\s-]?blue|baby[\s-]?blue)\b/i;

const SNOKING_GREEN_CUE_REGEX = /\b(?:kelly|green|thunderbird|snoking|sno[\s-]?king)\b/i;

const GOALIE_CAPTION_REGEX =
  /\b(?:goalie|goaltender|netminder|goal\s+crease|butterfly\s+save|pad\s+save|leg\s+pads?|blocker|trapper|catcher\s+glove|catching\s+glove|goalie\s+mask|goalie\s+stick)\b/i;

const OPPONENT_CAPTION_REGEX =
  /\b(?:opponent|opposing\s+goalie|other\s+team(?:'s)?\s+goalie)\b/i;

export interface BurstSiblingJerseyRead {
  jerseyNumber: string;
  team?: string | null;
  confidence: number;
  isGoalie?: boolean;
}

export interface HockeyIdentityHeuristicContext {
  /** Explicit goalie signal from VLM metadata or upstream pose/equipment detection */
  primaryIsGoalie?: boolean;
  /** Active target-team goalie jersey number already confirmed in this game/period */
  knownActiveGoalieNumber?: string | null;
  /** High-confidence jersey number reads from sibling frames in the same burst (for forward-facing skaters) */
  burstSiblingNumbers?: BurstSiblingJerseyRead[];
}

export interface ParsedVlmResponseWithMeta {
  payload: VlmSemanticPayload;
  primaryIsGoalie: boolean;
}

/**
 * Returns true when a roster position string represents a hockey goaltender.
 */
export function isGoaliePosition(position: string | null | undefined): boolean {
  if (!position) {
    return false;
  }
  const normalized = position.trim().toLowerCase();
  return (
    normalized === "g" ||
    normalized === "gk" ||
    normalized === "goalie" ||
    normalized === "goaltender" ||
    normalized === "netminder"
  );
}

function normalizeTeamKey(name: string): string {
  return name
    .toLowerCase()
    .split(":")[0]
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
}

function teamsLikelyMatch(
  candidate: string | null | undefined,
  reference: string | null | undefined,
): boolean {
  if (!candidate || !reference) {
    return false;
  }
  const a = normalizeTeamKey(candidate);
  const b = normalizeTeamKey(reference);
  if (!a || !b) {
    return false;
  }
  if (a === b || a.includes(b) || b.includes(a)) {
    return true;
  }
  const tokensA = new Set(a.split(" ").filter((t) => t.length >= 3));
  const tokensB = new Set(b.split(" ").filter((t) => t.length >= 3));
  if (tokensA.size === 0 || tokensB.size === 0) {
    return false;
  }
  let shared = 0;
  for (const tok of tokensA) {
    if (tokensB.has(tok)) {
      shared++;
    }
  }
  return shared >= Math.min(2, Math.min(tokensA.size, tokensB.size));
}

/**
 * Returns true if the VLM semantic output indicates the primary subject is a hockey goalie.
 */
export function isGoalieVisualCue(
  payload: VlmSemanticPayload,
  explicitPrimaryIsGoalie = false,
): boolean {
  if (explicitPrimaryIsGoalie) {
    return true;
  }
  if (payload.actions.includes("goalie_save")) {
    return true;
  }
  return GOALIE_CAPTION_REGEX.test(payload.caption);
}

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

export function isSnoKingTargetTeam(targetTeamName?: string | null): boolean {
  if (!targetTeamName) return false;
  return /\b(?:sno[\s-]?king|thunderbirds?|14u\s*aa\s+girls|18u?\s*c\s+szabo)\b/i.test(
    targetTeamName,
  );
}

function extractFirstJsonObject(rawText: string): Record<string, unknown> {
  const trimmed = rawText.trim();
  if (!trimmed) {
    throw new Error("VLM returned an empty response.");
  }

  const tryParseObject = (candidate: string): Record<string, unknown> | null => {
    const attempts = [
      candidate,
      candidate.replace(/,\s*([}\]])/g, "$1"),
    ];
    for (const attempt of attempts) {
      try {
        const parsed: unknown = JSON.parse(attempt);
        if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
          return parsed as Record<string, unknown>;
        }
      } catch {
        // Continue trying balanced extraction
      }
    }
    return null;
  };

  // 1. Check markdown code fences first
  const fenceRegex = /```(?:json)?\s*([\s\S]*?)```/gi;
  let fenceMatch: RegExpExecArray | null;
  while ((fenceMatch = fenceRegex.exec(trimmed)) !== null) {
    const inner = fenceMatch[1].trim();
    const parsedFence = tryParseObject(inner);
    if (parsedFence) {
      return parsedFence;
    }
  }

  // 2. Direct full-string parse
  const direct = tryParseObject(trimmed);
  if (direct) {
    return direct;
  }

  // 3. Balanced brace scan respecting JSON strings and escapes
  for (let start = 0; start < trimmed.length; start++) {
    if (trimmed[start] !== "{") {
      continue;
    }
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = start; i < trimmed.length; i++) {
      const ch = trimmed[i];
      if (inString) {
        if (escaped) {
          escaped = false;
        } else if (ch === "\\") {
          escaped = true;
        } else if (ch === '"') {
          inString = false;
        }
        continue;
      }
      if (ch === '"') {
        inString = true;
      } else if (ch === "{") {
        depth++;
      } else if (ch === "}") {
        depth--;
        if (depth === 0) {
          const slice = trimmed.slice(start, i + 1);
          const parsedSlice = tryParseObject(slice);
          if (parsedSlice) {
            return parsedSlice;
          }
          break;
        }
      }
    }
  }

  throw new Error("VLM response did not contain a valid JSON object.");
}

function cleanTeamName(raw: unknown, targetTeamName?: string): string | null {
  if (raw === null || raw === undefined) {
    return null;
  }
  const str = String(raw).trim();
  if (!str) {
    return null;
  }
  const lower = str.toLowerCase();
  if (
    lower === "null" ||
    lower === "none" ||
    lower === "unknown" ||
    lower === "n/a" ||
    lower === "?" ||
    lower === "unclear"
  ) {
    return null;
  }
  if (lower === "target" || lower === "target_team") {
    return targetTeamName?.trim() || "Target Team";
  }
  if (lower === "opponent" || lower === "opponents" || lower === "visitor" || lower === "visitors") {
    return lower === "visitors" ? "Visitors" : "Opponent";
  }
  return str.slice(0, 120);
}

/**
 * Cleans a VLM jersey number without ever guessing partially obscured digits.
 * Accepts 1-2 unambiguous digits (with optional leading `#` or `No.`).
 * Any wildcard (`?`, `*`, `x`), range, alternative (`14 or 19`), or partial string
 * resolves to `{ value: null, uncertain: true }`.
 */
function cleanJerseyNumber(raw: unknown): {
  value: string | null;
  uncertain: boolean;
} {
  if (raw === null || raw === undefined) {
    return { value: null, uncertain: false };
  }
  if (typeof raw === "number") {
    if (Number.isInteger(raw) && raw >= 0 && raw <= 99) {
      return { value: String(raw), uncertain: false };
    }
    return { value: null, uncertain: true };
  }
  if (typeof raw !== "string") {
    return { value: null, uncertain: true };
  }

  const trimmed = raw.trim();
  if (!trimmed) {
    return { value: null, uncertain: false };
  }

  const lower = trimmed.toLowerCase();
  if (
    lower === "null" ||
    lower === "none" ||
    lower === "n/a" ||
    lower === "na" ||
    lower === "unknown" ||
    lower === "unreadable" ||
    lower === "obscured"
  ) {
    return { value: null, uncertain: true };
  }

  const stripped = trimmed.replace(/^(?:jersey\s*#?\s*|no\.?\s*|#\s*)/i, "").trim();
  if (/^\d{1,2}$/.test(stripped)) {
    return { value: stripped, uncertain: false };
  }

  return { value: null, uncertain: true };
}

function parseOptionalBoolean(raw: unknown): boolean | null {
  if (typeof raw === "boolean") {
    return raw;
  }
  if (typeof raw === "string") {
    const lower = raw.trim().toLowerCase();
    if (lower === "true" || lower === "yes") {
      return true;
    }
    if (lower === "false" || lower === "no") {
      return false;
    }
  }
  return null;
}

function parseDetectedPlayers(
  data: Record<string, unknown>,
  targetTeamName?: string,
): {
  players: DetectedJerseyPlayer[];
  uncertain: boolean;
  primaryIsGoalie: boolean;
} {
  const rawList = Array.isArray(data.detectedPlayers)
    ? data.detectedPlayers
    : Array.isArray(data.players)
      ? data.players
      : [];

  let uncertain = false;
  const players: DetectedJerseyPlayer[] = [];
  const playerIsGoalieFlags: boolean[] = [];
  const checkSnoKingColors = isSnoKingTargetTeam(targetTeamName);

  for (const entry of rawList) {
    if (!entry || typeof entry !== "object") {
      continue;
    }
    const rec = entry as Record<string, unknown>;
    let team = cleanTeamName(rec.team, targetTeamName);
    const rawJersey = rec.jerseyNumber ?? rec.jersey_number ?? rec.number;
    const jersey = cleanJerseyNumber(rawJersey);
    if (jersey.uncertain) {
      uncertain = true;
    }

    const rawConf = Number(rec.confidence);
    let confidence = Number.isFinite(rawConf)
      ? Math.round(clamp(rawConf, 0, 1) * 1000) / 1000
      : jersey.value
        ? 0.5
        : 0;

    const numberComplete = parseOptionalBoolean(
      rec.numberComplete ?? rec.number_complete,
    );
    let finalJersey = jersey.value;

    // Discard explicitly incomplete/cut-off digits
    if (numberComplete === false && finalJersey !== null) {
      finalJersey = null;
      confidence = 0;
      uncertain = true;
    }

    // Small 2B VLMs often hallucinate cut-off vertical strokes (e.g. half of 47/14/21)
    // as single-digit "1" around 0.75 confidence. Require high confidence for bare "1".
    if (
      finalJersey === "1" &&
      (confidence < 0.85 || (numberComplete !== true && confidence < 0.88))
    ) {
      finalJersey = null;
      confidence = 0;
      uncertain = true;
    }

    // Guard against the VLM echoing Sno-King when its own observed jersey colors contradict it
    const jerseyColors =
      typeof rec.jerseyColors === "string"
        ? rec.jerseyColors
        : typeof rec.jersey_colors === "string"
          ? rec.jersey_colors
          : "";
    if (
      checkSnoKingColors &&
      team &&
      isSnoKingTargetTeam(team) &&
      jerseyColors &&
      OPPONENT_ONLY_COLOR_REGEX.test(jerseyColors) &&
      !SNOKING_GREEN_CUE_REGEX.test(jerseyColors)
    ) {
      team = "Opponent";
      uncertain = true;
    }

    const isPrimary = Boolean(rec.isPrimary ?? rec.primary ?? false);
    const entryGoalie =
      parseOptionalBoolean(rec.isGoalie ?? rec.is_goalie) === true ||
      (typeof rec.role === "string" && isGoaliePosition(rec.role)) ||
      (typeof rec.position === "string" && isGoaliePosition(rec.position));

    if (!team && !finalJersey && !isPrimary && !entryGoalie && confidence === 0) {
      continue;
    }

    players.push({
      team,
      jerseyNumber: finalJersey,
      confidence,
      isPrimary,
      jerseyColor: parseJerseyColor(jerseyColors),
    });
    playerIsGoalieFlags.push(entryGoalie);
  }

  // Enforce at most one primary player (keep highest confidence if multiple marked)
  const primaryIndices = players
    .map((p, idx) => (p.isPrimary ? idx : -1))
    .filter((idx) => idx >= 0);

  let primaryIdx = primaryIndices.length > 0 ? primaryIndices[0] : -1;
  if (primaryIndices.length > 1) {
    uncertain = true;
    let bestIdx = primaryIndices[0];
    for (const idx of primaryIndices) {
      if (players[idx].confidence > players[bestIdx].confidence) {
        bestIdx = idx;
      }
    }
    primaryIdx = bestIdx;
    for (const idx of primaryIndices) {
      players[idx] = { ...players[idx], isPrimary: idx === bestIdx };
    }
  } else if (primaryIndices.length === 0 && players.length === 1) {
    players[0] = { ...players[0], isPrimary: true };
    primaryIdx = 0;
  }

  const topLevelGoalie =
    parseOptionalBoolean(
      data.primaryIsGoalie ?? data.primary_is_goalie ?? data.isGoalie ?? data.is_goalie,
    ) === true;

  const primaryIsGoalie =
    topLevelGoalie ||
    (primaryIdx >= 0 && Boolean(playerIsGoalieFlags[primaryIdx]));

  return { players, uncertain, primaryIsGoalie };
}

function parseHockeyActions(rawActions: unknown): HockeyAction[] {
  if (!Array.isArray(rawActions)) {
    return ["unknown"];
  }

  const seen = new Set<HockeyAction>();
  const filtered: HockeyAction[] = [];

  for (const item of rawActions) {
    if (typeof item !== "string") {
      continue;
    }
    const normalized = item
      .trim()
      .toLowerCase()
      .replace(/[\s-]+/g, "_");

    if (ALLOWED_ACTION_SET.has(normalized)) {
      const action = normalized as HockeyAction;
      if (!seen.has(action)) {
        seen.add(action);
        filtered.push(action);
      }
    }
  }

  return filtered.length > 0 ? filtered : ["unknown"];
}

function parseOptionalScore100(raw: unknown): number | null {
  if (raw === null || raw === undefined || raw === "") {
    return null;
  }
  const num = Number(raw);
  if (!Number.isFinite(num)) {
    return null;
  }
  return Math.round(clamp(num, 0, 100) * 10) / 10;
}

/**
 * Deterministic RGB/HSV torso-crop check for Sno-King Jr. Thunderbirds (navy, kelly green,
 * white, silver/grey). Detects unmistakable opponent-only jersey hues (red/crimson/maroon,
 * orange, yellow/gold, purple, or cyan/ice-blue teal) when kelly green is absent so a small
 * 2B VLM cannot mislabel brightly colored opponent jerseys as Sno-King.
 */
export function detectOpponentTorsoFromRgb(
  rgbData: Uint8ClampedArray,
  width: number,
  height: number,
): boolean {
  if (width < 12 || height < 12 || rgbData.length < width * height * 3) {
    return false;
  }

  const x0 = Math.floor(width * 0.2);
  const x1 = Math.ceil(width * 0.8);
  const y0 = Math.floor(height * 0.28);
  const y1 = Math.ceil(height * 0.82);
  const stepX = Math.max(1, Math.floor((x1 - x0) / 48));
  const stepY = Math.max(1, Math.floor((y1 - y0) / 48));

  let totalSamples = 0;
  let saturatedSamples = 0;
  let opponentHueSamples = 0;
  let kellyGreenSamples = 0;

  for (let y = y0; y < y1; y += stepY) {
    for (let x = x0; x < x1; x += stepX) {
      const idx = (y * width + x) * 3;
      const r = rgbData[idx] / 255;
      const g = rgbData[idx + 1] / 255;
      const b = rgbData[idx + 2] / 255;
      totalSamples++;

      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const delta = maxC - minC;
      if (maxC < 0.16 || delta < 0.08) continue;

      const sat = delta / maxC;
      if (sat < 0.36) continue;
      saturatedSamples++;

      let hue: number;
      if (maxC === r) {
        hue = 60 * (((g - b) / delta) % 6);
      } else if (maxC === g) {
        hue = 60 * ((b - r) / delta + 2);
      } else {
        hue = 60 * ((r - g) / delta + 4);
      }
      if (hue < 0) hue += 360;

      // Kelly green (Sno-King signature trim: ~100..162 deg)
      if (hue >= 100 && hue <= 162 && sat >= 0.36) {
        kellyGreenSamples++;
        continue;
      }

      // Unmistakable non-Sno-King jersey hues (avoiding warm pale skin tones by requiring high saturation):
      // - Vivid red / crimson / maroon (hue <= 14 or >= 338, sat >= 0.50)
      // - Vivid orange / gold / yellow (hue 20..65, sat >= 0.58)
      // - Bright cyan / ice-blue / Kraken teal (hue 176..204, sat >= 0.44, maxC >= 0.35)
      // - Vivid purple / magenta (hue 272..337, sat >= 0.44)
      const isVividRed = (hue <= 14 || hue >= 338) && sat >= 0.5;
      const isVividGoldOrange = hue >= 20 && hue <= 65 && sat >= 0.58;
      const isIceTeal = hue >= 176 && hue <= 204 && sat >= 0.44 && maxC >= 0.35;
      const isVividPurple = hue >= 272 && hue <= 337 && sat >= 0.44;

      if (isVividRed || isVividGoldOrange || isIceTeal || isVividPurple) {
        opponentHueSamples++;
      }
    }
  }

  if (totalSamples === 0 || saturatedSamples < 12) {
    return false;
  }

  const oppShareOfTorso = opponentHueSamples / totalSamples;
  const oppShareOfSat = opponentHueSamples / saturatedSamples;
  const greenShareOfSat = kellyGreenSamples / saturatedSamples;

  return oppShareOfTorso >= 0.06 && oppShareOfSat >= 0.28 && greenShareOfSat < 0.08;
}

/**
 * Parses a raw text or markdown-fenced JSON response from the in-browser WebGPU
 * Qwen3-VL model into a sanitized Layer 3 semantic payload plus parsed goalie metadata.
 */
export function parseVlmJsonWithMeta(
  rawText: string,
  modelUsed: string | null = null,
  targetTeamName?: string,
): ParsedVlmResponseWithMeta {
  const data = extractFirstJsonObject(rawText);
  const {
    players: detectedPlayers,
    uncertain,
    primaryIsGoalie,
  } = parseDetectedPlayers(data, targetTeamName);
  const actions = parseHockeyActions(data.actions);

  const rawCaption = data.caption ?? data.description ?? "";
  const caption =
    typeof rawCaption === "string" ? rawCaption.trim().slice(0, 1000) : "";

  const vlmCoolnessScore = parseOptionalScore100(
    data.vlmCoolnessScore ?? data.coolness_score ?? data.coolnessScore,
  );

  const vlmFaceEyesVisible = parseOptionalBoolean(
    data.vlmFaceEyesVisible ??
      data.face_eyes_visible ??
      data.faceEyesVisible ??
      data.eyesVisible,
  );

  const explicitNeedsReview = parseOptionalBoolean(
    data.needsJerseyReview ?? data.needs_review,
  );

  const hasIncompletePlayer =
    detectedPlayers.length === 0 ||
    detectedPlayers.some(
      (p) => !p.jerseyNumber || !p.team || p.confidence < 0.65,
    );

  const needsJerseyReview =
    Boolean(explicitNeedsReview) || uncertain || hasIncompletePlayer;

  const resolvedModel =
    typeof data.modelUsed === "string" && data.modelUsed.trim()
      ? data.modelUsed.trim()
      : modelUsed;

  return {
    payload: {
      vlmAnalyzed: true,
      detectedPlayers,
      actions,
      caption,
      vlmCoolnessScore,
      vlmFaceEyesVisible,
      needsJerseyReview,
      modelUsed: resolvedModel ?? null,
    },
    primaryIsGoalie,
  };
}

/**
 * Parses a raw text or markdown-fenced JSON response from the in-browser WebGPU
 * Qwen3-VL model into a sanitized Layer 3 semantic payload.
 */
export function parseVlmJsonResponse(
  rawText: string,
  modelUsed: string | null = null,
  targetTeamName?: string,
): VlmSemanticPayload {
  return parseVlmJsonWithMeta(rawText, modelUsed, targetTeamName).payload;
}

/**
 * Applies ice-hockey domain heuristics for two structural realities:
 * 1. Goalies face the camera and almost never show their back number — resolve target-team
 *    goalies via sole-goalie roster deduction or a previously confirmed active game goalie.
 * 2. Forward-facing skaters do not have chest numbers — propagate unanimous high-confidence
 *    jersey reads from adjacent frames in the same Canon burst or tight temporal window.
 */
export function applyHockeyIdentityHeuristics(
  payload: VlmSemanticPayload,
  config: PipelineConfig,
  rosterHint: RosterPlayer[],
  context?: HockeyIdentityHeuristicContext,
): VlmSemanticPayload {
  const targetTeam = config.targetTeamName.trim();
  const targetRoster = targetTeam
    ? rosterHint.filter((r) => teamsLikelyMatch(r.team, targetTeam))
    : rosterHint;
  const targetGoalies = targetRoster.filter((r) => isGoaliePosition(r.position));
  const targetGoalieNumbers = new Set(
    targetGoalies.map((g) => g.jerseyNumber.trim()),
  );

  const players = payload.detectedPlayers.map((p) => ({ ...p }));
  let primaryIdx = players.findIndex((p) => p.isPrimary);
  if (primaryIdx === -1 && players.length > 0) {
    primaryIdx = 0;
  }
  const primary = primaryIdx >= 0 ? players[primaryIdx] : null;
  const primaryIsGoalie = isGoalieVisualCue(
    payload,
    Boolean(context?.primaryIsGoalie),
  );

  const primaryMatchesOpponent = Boolean(
    primary?.team &&
      targetTeam &&
      !teamsLikelyMatch(primary.team, targetTeam),
  );

  const opponentTeamNames = config.teamDescriptions
    .map((desc) => desc.split(":")[0]?.trim() ?? "")
    .filter((name) => name && targetTeam && !teamsLikelyMatch(name, targetTeam));

  const captionMentionsOpponent =
    OPPONENT_CAPTION_REGEX.test(payload.caption) ||
    opponentTeamNames.some(
      (opp) =>
        normalizeTeamKey(opp).length >= 3 &&
        normalizeTeamKey(payload.caption).includes(normalizeTeamKey(opp)),
    );

  const primaryCanBeTargetTeam =
    !primaryMatchesOpponent &&
    (Boolean(primary?.team && teamsLikelyMatch(primary.team, targetTeam)) ||
      (!primary?.team && !captionMentionsOpponent));

  let actions = [...payload.actions];
  let resolvedByHeuristic = false;

  // 1. Goalie attribution heuristic (goalies are almost never photographed from the back)
  if (
    primaryIsGoalie &&
    primaryCanBeTargetTeam &&
    (!primary || primary.jerseyNumber === null)
  ) {
    if (actions.length === 1 && actions[0] === "unknown") {
      actions = ["goalie_save"];
    }

    let resolvedGoalie: RosterPlayer | null = null;
    let heuristicConfidence = 0.78;

    if (targetGoalies.length === 1) {
      resolvedGoalie = targetGoalies[0];
      heuristicConfidence = 0.78;
    } else if (
      targetGoalies.length >= 2 &&
      context?.knownActiveGoalieNumber?.trim()
    ) {
      const activeNum = cleanJerseyNumber(context.knownActiveGoalieNumber).value;
      if (activeNum) {
        resolvedGoalie =
          targetGoalies.find((g) => g.jerseyNumber.trim() === activeNum) ?? null;
        heuristicConfidence = 0.74;
      }
    }

    if (resolvedGoalie) {
      const resolvedEntry: DetectedJerseyPlayer = {
        team: resolvedGoalie.team,
        source: "goalie_backfill",
        jerseyNumber: resolvedGoalie.jerseyNumber.trim(),
        confidence:
          Math.round(
            Math.max(primary?.confidence ?? 0, heuristicConfidence) * 1000,
          ) / 1000,
        isPrimary: true,
      };
      if (primaryIdx >= 0) {
        players[primaryIdx] = resolvedEntry;
      } else {
        players.unshift(resolvedEntry);
        primaryIdx = 0;
      }
      resolvedByHeuristic = true;
    } else if (primaryIdx === -1 && targetTeam) {
      // Preserve target-team goalie placeholder so downstream multi-goalie propagation sees it
      players.unshift({
        team: targetTeam,
        jerseyNumber: null,
        confidence: 0.5,
        isPrimary: true,
      });
      primaryIdx = 0;
    }
  }

  // 2. Burst-sibling identity propagation for forward-facing skaters with no front chest number
  const currentPrimary = primaryIdx >= 0 ? players[primaryIdx] : null;
  if (
    !resolvedByHeuristic &&
    primaryCanBeTargetTeam &&
    (!currentPrimary || currentPrimary.jerseyNumber === null) &&
    Array.isArray(context?.burstSiblingNumbers) &&
    context.burstSiblingNumbers.length > 0
  ) {
    const qualifying = context.burstSiblingNumbers
      .map((item) => {
        const cleaned = cleanJerseyNumber(item.jerseyNumber);
        return {
          jerseyNumber: cleaned.value,
          team: item.team ?? null,
          confidence: Number.isFinite(item.confidence)
            ? clamp(item.confidence, 0, 1)
            : 0,
          isGoalie: item.isGoalie,
        };
      })
      .filter(
        (
          item,
        ): item is {
          jerseyNumber: string;
          team: string | null;
          confidence: number;
          isGoalie: boolean | undefined;
        } => {
          if (!item.jerseyNumber || item.confidence < 0.65) {
            return false;
          }
          if (
            item.team &&
            targetTeam &&
            !teamsLikelyMatch(item.team, targetTeam)
          ) {
            return false;
          }
          // Prevent propagating a goalie number onto a non-goalie skater or vice versa
          const siblingIsGoalie =
            item.isGoalie ?? targetGoalieNumbers.has(item.jerseyNumber);
          if (primaryIsGoalie && targetGoalieNumbers.size > 0 && !siblingIsGoalie) {
            return false;
          }
          if (!primaryIsGoalie && siblingIsGoalie) {
            return false;
          }
          return true;
        },
      );

    const uniqueNumbers = Array.from(
      new Set(qualifying.map((q) => q.jerseyNumber)),
    );

    if (uniqueNumbers.length === 1) {
      const agreedNumber = uniqueNumbers[0];
      const maxConf = Math.max(...qualifying.map((q) => q.confidence));
      const rosterHit = targetRoster.find(
        (r) => r.jerseyNumber.trim() === agreedNumber,
      );
      const propagatedConf =
        Math.round(Math.min(0.82, maxConf * 0.9) * 1000) / 1000;
      const resolvedEntry: DetectedJerseyPlayer = {
        team: rosterHit?.team ?? currentPrimary?.team ?? (targetTeam || null),
        jerseyNumber: agreedNumber,
        source: "burst_propagation",
        confidence: Math.max(currentPrimary?.confidence ?? 0, propagatedConf),
        isPrimary: true,
      };
      if (primaryIdx >= 0) {
        players[primaryIdx] = resolvedEntry;
      } else {
        players.unshift(resolvedEntry);
        primaryIdx = 0;
      }
      resolvedByHeuristic = true;
    }
  }

  // Recompute needsJerseyReview cleanly based on the updated primary/detected players
  const hasIncompletePrimary =
    primaryIdx < 0 ||
    !players[primaryIdx]?.jerseyNumber ||
    !players[primaryIdx]?.team ||
    players[primaryIdx].confidence < 0.65;

  const needsJerseyReview = resolvedByHeuristic
    ? hasIncompletePrimary
    : payload.needsJerseyReview;

  return {
    ...payload,
    detectedPlayers: players,
    actions,
    needsJerseyReview,
  };
}

/**
 * Builds the structured hockey VLM prompt for in-browser WebGPU Qwen3-VL.
 */
export function buildHockeyVlmPrompt(
  config: PipelineConfig,
  rosterHint: RosterPlayer[],
  hasJerseyCrop: boolean,
  /** True when the crop sits below the frame in one image instead of being a second image. */
  cropIsStacked = false,
  /** What the target team wears in this game, when the operator has set it. */
  teamJersey?: JerseyColor | null,
): string {
  const otherUniform = teamJersey === "white" ? /\bdark\b/i : /\bwhite\b/i;
  const descriptions = config.teamDescriptions.filter(
    (text) => !teamJersey || !otherUniform.test(text.split(":")[0]),
  );
  const teamLines = [
    ...(descriptions.length > 0 ? descriptions : [config.targetTeamName]),
    ...(teamJersey === "white"
      ? ["In this game the target team wears WHITE jerseys. Players in dark or colored jerseys are opponents."]
      : teamJersey === "color"
        ? ["In this game the target team wears DARK or COLORED jerseys. Players in white jerseys are opponents."]
        : []),
  ]
    .map((line) => `- ${line}`)
    .join("\n");
  const targetUniform =
    teamJersey === "white" ? "white" : teamJersey === "color" ? "navy" : "navy/white";

  const targetTeam = config.targetTeamName.trim();
  const goalieRoster = rosterHint.filter(
    (r) =>
      isGoaliePosition(r.position) &&
      (!targetTeam || teamsLikelyMatch(r.team, targetTeam)),
  );
  const skaterRoster = rosterHint.filter((r) => !goalieRoster.includes(r));

  const goalieNumbersLine =
    goalieRoster.length > 0
      ? `Target team roster goalies (face play, rarely show back numbers): ${goalieRoster
          .map((r) => `#${r.jerseyNumber} (${r.team}, G)`)
          .join(", ")}`
      : "";

  const rosterNumbers = skaterRoster
    .slice(0, 40)
    .map(
      (r) => `#${r.jerseyNumber} (${r.team}${r.position ? `, ${r.position}` : ""})`,
    )
    .join(", ");

  const [frameName, cropName] = cropIsStacked
    ? ["The upper picture", "the lower picture"]
    : ["Image 1", "Image 2"];
  const cropNote = hasJerseyCrop
    ? `${frameName} shows the full hockey frame; ${cropName} shows a high-resolution crop of the primary player's helmet, upper sleeves/shoulders, and torso to read sleeve numbers, front/side helmet number decals, or back numbers.`
    : "Analyze the full hockey frame, checking upper sleeve/shoulder numbers, front/side helmet number decals, pant leg numbers, and back numbers when turned.";

  return `Analyze this youth ice hockey photograph (Sno-King 14UAA Girls / 18C Szabo). Return ONLY a single valid JSON object with no markdown commentary.
${cropNote}

Target team ("target"): ${config.targetTeamName}
Team uniform descriptions:
${teamLines}
${goalieNumbersLine ? `${goalieNumbersLine}\n` : ""}${rosterNumbers ? `Valid target-team skater roster numbers for reference ONLY (DO NOT guess if obscured): ${rosterNumbers}` : ""}

Allowed actions: ${ALLOWED_HOCKEY_ACTIONS.join(", ")}

Required JSON schema:
{
  "detectedPlayers": [
    {
      "jerseyColors": "actual observed jersey primary and stripe colors, e.g. 'navy and kelly green', 'white and red', 'black and orange'",
      "team": "target | opponent | null",
      "jerseyNumber": "exact 1-2 digit string ONLY if clearly readable on upper sleeves, front helmet decal, pant leg, or back, otherwise null",
      "numberComplete": true,
      "confidence": 0.0,
      "isPrimary": true,
      "isGoalie": false
    }
  ],
  "actions": ["skating"],
  "caption": "One concise factual sentence describing the hockey action, framing, and for goalies any distinctive pad/mask colors without guessing player names.",
  "vlmCoolnessScore": 0,
  "vlmFaceEyesVisible": true,
  "needsJerseyReview": false
}

Rules:
1. First observe jerseyColors honestly. Set "team" to "target" ONLY if the player clearly wears the target team uniform (${targetUniform} with kelly green stripes or Thunderbirds crest). Set "team" to "opponent" for any contrasting jersey colors (red, orange, yellow/gold, purple, maroon, ice-blue/teal, etc.) or different crest. Set "team" to null if unclear. NEVER label opponents as "target".
2. HOCKEY JERSEYS DO NOT HAVE FRONT CHEST NUMBERS — the front chest only displays the team logo/crest. NEVER invent digits from a front jersey logo. For forward-facing skaters, check BOTH upper sleeves/shoulders, the front helmet forehead number decal, and hockey pant leg numbers (plus back numbers when turned sideways or away).
3. If the primary skater faces forward with no visible sleeve/helmet/back number, still return their matched "team" (by jersey colors/crest), "jerseyNumber": null, "isPrimary": true, and "needsJerseyReview": true — do NOT penalize vlmCoolnessScore for a missing front number.
4. GOALIES ARE ALMOST NEVER SEEN FROM THE BACK: detect goalies visually by thick leg pads, blocker, catching glove (trapper), wide goalie stick, goalie mask, or painted blue crease/net. Set "isGoalie": true, include "goalie_save" in actions when defending or saving in the crease, and read any visible sleeve/mask/cuff number (or set "jerseyNumber": null and describe pad/mask colors in caption if unreadable).
5. Set numberComplete to true ONLY when clear fabric margin is visible on BOTH sides of the full number. NEVER guess partially obscured, folded, or cut-off digits — especially do NOT turn a partial digit, stick, or stripe into "1". Set jerseyNumber to null and needsJerseyReview to true whenever uncertain.
6. Ignore referees and linespeople in vertical black-and-white stripes, even if centered. Mark at most one skater or goalie with isPrimary: true (${hasJerseyCrop ? "the player featured in the crop" : "the main focal subject"}). Judge eye visibility for that player only. If only officials are visible, return an empty detectedPlayers list and vlmFaceEyesVisible: false.
7. Youth players wear mandatory black wire helmet cages (or goalie mask cages): treat eyes/face visible through the wire cage bars as POSITIVE visible eyes (vlmFaceEyesVisible: true), while pure back-of-helmet / back-of-jersey shots facing away have vlmFaceEyesVisible: false and lower coolness.
8. vlmCoolnessScore (0-100) is strictly a photographic quality and impact score (peak hockey intensity, skating drive, goalie saves, puck interaction, visible eyes through the helmet cage, and framing). Jersey number visibility is ONLY for roster coverage and must NEVER raise or lower vlmCoolnessScore — a sharp, exciting unnumbered front-facing shot deserves 85-100, while static back-of-jersey shots score lower even when the back number is large and legible.`;
}
