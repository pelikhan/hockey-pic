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

const LOOPBACK_IPV4_REGEX =
  /^127(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}$/;

const LOOPBACK_IPV6_SET = new Set<string>([
  "[::1]",
  "::1",
  "[0:0:0:0:0:0:0:1]",
  "0:0:0:0:0:0:0:1",
]);

function clamp(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) {
    return min;
  }
  return Math.max(min, Math.min(max, value));
}

/**
 * Validates that a base URL targets a strict local loopback interface
 * (`127.0.0.1` / `127.0.0.0/8`, `localhost`, or `[::1]`) over HTTP(S).
 * Throws an Error for any remote, LAN, wildcard, or malformed host so minor
 * player photographs never leave the local machine.
 */
export function validateLoopbackUrl(url: string): string {
  const trimmed = url.trim();
  if (!trimmed) {
    throw new Error("Loopback VLM URL must not be empty.");
  }

  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error(`Invalid loopback VLM URL: "${url}".`);
  }

  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error(
      `Unsupported protocol "${parsed.protocol}" in loopback URL. Only http: and https: are allowed.`,
    );
  }

  if (parsed.username || parsed.password) {
    throw new Error(
      "Loopback VLM URL must not contain embedded userinfo credentials.",
    );
  }

  const host = parsed.hostname.toLowerCase();
  const isLoopback =
    host === "localhost" ||
    LOOPBACK_IPV4_REGEX.test(host) ||
    LOOPBACK_IPV6_SET.has(host);

  if (!isLoopback) {
    throw new Error(
      `Privacy guard blocked non-loopback VLM host "${parsed.hostname}". Photos of youth players may only be sent to localhost, 127.0.0.1, or [::1].`,
    );
  }

  return parsed.toString().replace(/\/+$/, "");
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

function cleanTeamName(raw: unknown): string | null {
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

  // Strip benign `#` or `jersey #` prefix only; never strip `?` or letters attached to digits
  const stripped = trimmed.replace(/^(?:jersey\s*#?\s*|no\.?\s*|#\s*)/i, "").trim();
  if (/^\d{1,2}$/.test(stripped)) {
    // Normalize single-zero-prefixed single digits like "07" -> "7" ONLY if desired?
    // Keep exact 1-2 digit string so both "00" and "7" / "14" match roster strings accurately.
    return { value: stripped, uncertain: false };
  }

  return { value: null, uncertain: true };
}

function parseDetectedPlayers(data: Record<string, unknown>): {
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

  for (const entry of rawList) {
    if (!entry || typeof entry !== "object") {
      continue;
    }
    const rec = entry as Record<string, unknown>;
    const team = cleanTeamName(rec.team);
    const rawJersey = rec.jerseyNumber ?? rec.jersey_number ?? rec.number;
    const jersey = cleanJerseyNumber(rawJersey);
    if (jersey.uncertain) {
      uncertain = true;
    }

    const rawConf = Number(rec.confidence);
    const confidence = Number.isFinite(rawConf)
      ? Math.round(clamp(rawConf, 0, 1) * 1000) / 1000
      : jersey.value
        ? 0.5
        : 0;

    const isPrimary = Boolean(rec.isPrimary ?? rec.primary ?? false);

    // Drop completely empty hallucinated placeholder objects
    if (!team && !jersey.value && !isPrimary && confidence === 0) {
      continue;
    }

    players.push({
      team,
      jerseyNumber: jersey.value,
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

/**
 * Parses a raw text or markdown-fenced JSON response from Qwen3-VL or a local
 * loopback VLM into a sanitized Layer 3 semantic payload.
 */
export function parseVlmJsonResponse(
  rawText: string,
  modelUsed: string | null = null,
): VlmSemanticPayload {
  const data = extractFirstJsonObject(rawText);
  const { players: detectedPlayers, uncertain } = parseDetectedPlayers(data);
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
 * Builds the structured hockey VLM prompt shared by local loopback VLM and WebGPU Qwen3-VL.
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

Target team: ${config.targetTeamName}
Team uniform descriptions:
${teamLines}
${rosterNumbers ? `Valid roster jersey numbers for reference (DO NOT guess if obscured): ${rosterNumbers}` : ""}

Allowed actions: ${ALLOWED_HOCKEY_ACTIONS.join(", ")}

Required JSON schema:
{
  "detectedPlayers": [
    {
      "team": "exact team name or null",
      "jerseyNumber": "exact 1-2 digit string if clearly readable on chest, back, sleeves, or front/side/back helmet decal, otherwise null",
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
1. Check chest numbers, back numbers, sleeve numbers, AND front/side/back helmet number decals. NEVER guess or infer partially obscured, blurred, or cut-off digits — set jerseyNumber to null and needsJerseyReview to true if uncertain.
2. Mark at most one player with isPrimary: true (the main focal subject).
3. Youth players wear mandatory black wire helmet cages (facemasks): treat eyes/face visible through the black wire cage bars as POSITIVE visible eyes (vlmFaceEyesVisible: true), while pure back-of-helmet / back-of-jersey shots facing away have vlmFaceEyesVisible: false and lower coolness.
4. vlmCoolnessScore (0-100) rates peak hockey intensity, skating drive, puck interaction, visible eyes through the helmet cage, and visual impact (penalize static back-of-jersey shots or empty dasher-board/ice shots).`;
}

function uint8ToBase64(bytes: Uint8Array): string {
  if (typeof Buffer !== "undefined") {
    return Buffer.from(bytes).toString("base64");
  }
  const chunkSize = 0x8000;
  let binary = "";
  for (let i = 0; i < bytes.length; i += chunkSize) {
    const slice = bytes.subarray(i, i + chunkSize);
    binary += String.fromCharCode(...slice);
  }
  return btoa(binary);
}

async function blobToDataUrl(blob: Blob): Promise<string> {
  const mime = blob.type && blob.type.startsWith("image/") ? blob.type : "image/jpeg";
  const buffer = await blob.arrayBuffer();
  const b64 = uint8ToBase64(new Uint8Array(buffer));
  return `data:${mime};base64,${b64}`;
}

interface OpenAiChatResponse {
  choices?: Array<{
    message?: {
      content?: string | Array<{ type?: string; text?: string }>;
    };
  }>;
}

function extractOpenAiMessageText(payload: OpenAiChatResponse): string {
  const content = payload.choices?.[0]?.message?.content;
  if (typeof content === "string") {
    return content;
  }
  if (Array.isArray(content)) {
    return content
      .filter((part) => part && part.type === "text" && typeof part.text === "string")
      .map((part) => part.text)
      .join("");
  }
  throw new Error("Loopback VLM returned an unexpected OpenAI chat payload.");
}

async function postLoopbackChatCompletion(
  baseUrl: string,
  apiKey: string,
  body: Record<string, unknown>,
  timeoutMs = 45_000,
): Promise<string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
  };
  if (apiKey.trim()) {
    headers.Authorization = `Bearer ${apiKey.trim()}`;
  }

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });

    if (!res.ok) {
      const detail = await res.text().catch(() => "");
      throw new Error(
        `Loopback VLM HTTP ${res.status}: ${detail.slice(0, 300) || res.statusText}`,
      );
    }

    const json = (await res.json()) as OpenAiChatResponse;
    return extractOpenAiMessageText(json);
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Analyzes an image (plus optional high-resolution jersey crop) via a privacy-guarded
 * local loopback OpenAI-compatible VLM (`oMLX` or `Ollama`), with optional OCR fallback
 * when jersey numbers remain unresolved.
 */
export async function analyzeWithLoopbackVlm(
  imageBlob: Blob,
  cropBlob: Blob | null,
  config: PipelineConfig,
  rosterHint: RosterPlayer[],
): Promise<VlmSemanticPayload> {
  const baseUrl = validateLoopbackUrl(config.loopbackBaseUrl);
  const modelName = config.loopbackModel.trim() || "hockey-vlm";

  const fullDataUrl = await blobToDataUrl(imageBlob);
  const cropDataUrl = cropBlob ? await blobToDataUrl(cropBlob) : null;

  const prompt = buildHockeyVlmPrompt(config, rosterHint, cropDataUrl !== null);
  const userContent: Array<Record<string, unknown>> = [
    { type: "text", text: prompt },
    { type: "image_url", image_url: { url: fullDataUrl } },
  ];
  if (cropDataUrl) {
    userContent.push({ type: "image_url", image_url: { url: cropDataUrl } });
  }

  const rawPrimary = await postLoopbackChatCompletion(
    baseUrl,
    config.loopbackApiKey,
    {
      model: modelName,
      temperature: 0.1,
      max_tokens: 500,
      messages: [{ role: "user", content: userContent }],
    },
  );

  const primaryResult = parseVlmJsonResponse(rawPrimary, modelName);

  const hasResolvedJersey = primaryResult.detectedPlayers.some(
    (p) => p.jerseyNumber !== null && p.confidence >= 0.6,
  );
  const ocrModel = config.loopbackOcrModel.trim();

  if (!hasResolvedJersey && ocrModel) {
    try {
      const teamContext =
        config.teamDescriptions.length > 0
          ? config.teamDescriptions.map((t) => `- ${t}`).join("\n")
          : `- ${config.targetTeamName}`;

      const ocrPrompt = `Read ONLY clearly visible 1-2 digit hockey player numbers on sleeve numbers, front helmet number decals, chest, or back.
Known teams:
${teamContext}

Return JSON only:
{"detectedPlayers":[{"team":"exact team or null","jerseyNumber":"1-2 digit string or null","confidence":0.0,"isPrimary":true}]}
Never guess obscured digits; return an empty detectedPlayers array if unreadable.`;

      const ocrImageUrl = cropDataUrl ?? fullDataUrl;
      const rawOcr = await postLoopbackChatCompletion(
        baseUrl,
        config.loopbackApiKey,
        {
          model: ocrModel,
          temperature: 0,
          max_tokens: 250,
          messages: [
            {
              role: "user",
              content: [
                { type: "text", text: ocrPrompt },
                { type: "image_url", image_url: { url: ocrImageUrl } },
              ],
            },
          ],
        },
        30_000,
      );

      const ocrParsed = parseVlmJsonResponse(rawOcr, ocrModel);
      const readableOcrPlayers = ocrParsed.detectedPlayers.filter(
        (p) => p.jerseyNumber !== null,
      );

      if (readableOcrPlayers.length > 0) {
        const mergedPlayers = readableOcrPlayers.map((p, idx) => ({
          ...p,
          team:
            p.team ??
            primaryResult.detectedPlayers.find((orig) => orig.isPrimary)?.team ??
            null,
          isPrimary: idx === 0,
        }));
        const stillNeedsReview = mergedPlayers.some(
          (p) => !p.jerseyNumber || !p.team || p.confidence < 0.65,
        );

        return {
          ...primaryResult,
          detectedPlayers: mergedPlayers,
          needsJerseyReview: stillNeedsReview,
          modelUsed: `${modelName}+${ocrModel}`,
        };
      }
    } catch {
      // Preserve primary VLM output if optional secondary OCR model is unavailable
    }
  }

  return primaryResult;
}
