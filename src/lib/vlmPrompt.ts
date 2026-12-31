import {
  ALLOWED_HOCKEY_ACTIONS,
  type DetectedJerseyPlayer,
  type HockeyAction,
  type Layer3SemanticAnalysis,
  type PipelineConfig,
  type RosterPlayer,
} from "../types";

export type VlmSemanticPayload = Omit<
  Layer3SemanticAnalysis,
  "siglipActionScore" | "siglipPortraitScore" | "siglipFramingScore"
>;

const ALLOWED_ACTION_SET = new Set<string>(ALLOWED_HOCKEY_ACTIONS);

const OPPONENT_ONLY_COLOR_REGEX =
  /\b(?:red|crimson|scarlet|maroon|burgundy|orange|yellow|gold|amber|purple|violet|pink|magenta|teal|turquoise|cyan|aqua|ice[\s-]?blue|light[\s-]?blue|sky[\s-]?blue|baby[\s-]?blue)\b/i;

const SNOKING_GREEN_CUE_REGEX = /\b(?:kelly|green|thunderbird|snoking|sno[\s-]?king)\b/i;

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

export function isSnoKingTargetTeam(targetTeamName?: string | null): boolean {
  if (!targetTeamName) return false;
  return /\b(?:sno[\s-]?king|thunderbirds?)\b/i.test(targetTeamName);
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
} {
  const rawList = Array.isArray(data.detectedPlayers)
    ? data.detectedPlayers
    : Array.isArray(data.players)
      ? data.players
      : [];

  let uncertain = false;
  const players: DetectedJerseyPlayer[] = [];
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

    if (!team && !finalJersey && !isPrimary && confidence === 0) {
      continue;
    }

    players.push({
      team,
      jerseyNumber: finalJersey,
      confidence,
      isPrimary,
    });
  }

  // Enforce at most one primary player (keep highest confidence if multiple marked)
  const primaryIndices = players
    .map((p, idx) => (p.isPrimary ? idx : -1))
    .filter((idx) => idx >= 0);

  if (primaryIndices.length > 1) {
    uncertain = true;
    let bestIdx = primaryIndices[0];
    for (const idx of primaryIndices) {
      if (players[idx].confidence > players[bestIdx].confidence) {
        bestIdx = idx;
      }
    }
    for (const idx of primaryIndices) {
      players[idx] = { ...players[idx], isPrimary: idx === bestIdx };
    }
  } else if (primaryIndices.length === 0 && players.length === 1) {
    players[0] = { ...players[0], isPrimary: true };
  }

  return { players, uncertain };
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
 * Qwen3-VL model into a sanitized Layer 3 semantic payload.
 */
export function parseVlmJsonResponse(
  rawText: string,
  modelUsed: string | null = null,
  targetTeamName?: string,
): VlmSemanticPayload {
  const data = extractFirstJsonObject(rawText);
  const { players: detectedPlayers, uncertain } = parseDetectedPlayers(
    data,
    targetTeamName,
  );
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
    vlmAnalyzed: true,
    detectedPlayers,
    actions,
    caption,
    vlmCoolnessScore,
    vlmFaceEyesVisible,
    needsJerseyReview,
    modelUsed: resolvedModel ?? null,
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
): string {
  const teamLines =
    config.teamDescriptions.length > 0
      ? config.teamDescriptions.map((t) => `- ${t}`).join("\n")
      : `- ${config.targetTeamName}`;

  const rosterNumbers = rosterHint
    .slice(0, 40)
    .map((r) => `#${r.jerseyNumber} (${r.team}${r.position ? `, ${r.position}` : ""})`)
    .join(", ");

  const [frameName, cropName] = cropIsStacked
    ? ["The upper picture", "the lower picture"]
    : ["Image 1", "Image 2"];
  const cropNote = hasJerseyCrop
    ? `${frameName} shows the full hockey frame; ${cropName} shows a high-resolution crop of the primary player's helmet, sleeves, and torso to read front/side/back helmet number decals, sleeve numbers, or chest/back numbers.`
    : "Analyze the full hockey frame, checking chest, back, sleeve numbers, and front/side/back helmet number decals.";

  return `Analyze this youth ice hockey photograph (Sno-King 14UAA girls / 18UC boys). Return ONLY a single valid JSON object with no markdown commentary.
${cropNote}

Target team ("target"): ${config.targetTeamName}
Team uniform descriptions:
${teamLines}
${rosterNumbers ? `Valid target-team roster numbers for reference ONLY (DO NOT guess if obscured): ${rosterNumbers}` : ""}

Allowed actions: ${ALLOWED_HOCKEY_ACTIONS.join(", ")}

Required JSON schema:
{
  "detectedPlayers": [
    {
      "jerseyColors": "actual observed jersey primary and stripe colors, e.g. 'navy and kelly green', 'white and red', 'black and orange'",
      "team": "target | opponent | null",
      "jerseyNumber": "exact 1-2 digit string ONLY if the full number is clearly readable on chest, back, sleeves, or helmet decal, otherwise null",
      "numberComplete": true,
      "confidence": 0.0,
      "isPrimary": true
    }
  ],
  "actions": ["skating"],
  "caption": "One concise factual sentence describing the hockey action and framing without guessing player names.",
  "vlmCoolnessScore": 0,
  "vlmFaceEyesVisible": true,
  "needsJerseyReview": false
}

Rules:
1. First observe jerseyColors honestly. Set "team" to "target" ONLY if the player clearly wears the target team uniform (navy/white with kelly green stripes or Thunderbirds crest). Set "team" to "opponent" for any contrasting jersey colors (red, orange, yellow/gold, purple, maroon, ice-blue/teal, etc.) or different crest. Set "team" to null if unclear. NEVER label opponents as "target".
2. Check chest numbers, back numbers, sleeve numbers, AND front/side/back helmet number decals. Set numberComplete to true ONLY when clear fabric margin is visible on BOTH sides of the full number. NEVER guess partially obscured, folded, or cut-off digits — especially do NOT turn a partial digit, stick, or stripe into "1". Set jerseyNumber to null and needsJerseyReview to true whenever uncertain.
3. Mark at most one player with isPrimary: true (the main focal subject).
4. Youth players wear mandatory black wire helmet cages (facemasks): treat eyes/face visible through the black wire cage bars as POSITIVE visible eyes (vlmFaceEyesVisible: true), while pure back-of-helmet / back-of-jersey shots facing away have vlmFaceEyesVisible: false and lower coolness.
5. vlmCoolnessScore (0-100) rates peak hockey intensity, skating drive, puck interaction, visible eyes through the helmet cage, and visual impact (penalize static back-of-jersey shots or empty dasher-board/ice shots).`;
}
