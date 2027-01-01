import {
  SNOKING_14UAA_TEAM_INFO,
  type DetectedJerseyPlayer,
  type MatchedPlayer,
  type PhotoRecord,
  type RosterCoverageSummary,
  type RosterPlayer,
} from "../types";

export const DEFAULT_14UAA_ROSTER_CSV = `team,jersey_number,player_name,position
Sno-King Jr. Thunderbirds 14UAA,1,Chloe Lindqvist,G
Sno-King Jr. Thunderbirds 14UAA,4,Maya Chen,D
Sno-King Jr. Thunderbirds 14UAA,7,Ava Kowalski,F
Sno-King Jr. Thunderbirds 14UAA,9,Sofia Ramirez,F
Sno-King Jr. Thunderbirds 14UAA,11,Harper Sullivan,D
Sno-King Jr. Thunderbirds 14UAA,14,Claire Tremblay,F
Sno-King Jr. Thunderbirds 14UAA,16,Zoe Nakamura,F
Sno-King Jr. Thunderbirds 14UAA,18,Nora Bergstrom,D
Sno-King Jr. Thunderbirds 14UAA,19,Elena Rossi,F
Sno-King Jr. Thunderbirds 14UAA,21,Tessa MacLeod,D
Sno-King Jr. Thunderbirds 14UAA,23,Ruby Okafor,F
Sno-King Jr. Thunderbirds 14UAA,27,Sadie Pelletier,F
Sno-King Jr. Thunderbirds 14UAA,31,Brooke Halvorsen,G
Sno-King Jr. Thunderbirds 14UAA,44,Paige Callahan,D
Sno-King Jr. Thunderbirds 14UAA,77,Quinn Johansson,F
Sno-King Jr. Thunderbirds 14UAA,88,Keira Desjardins,F
`;

const DIVISION_ONLY_TOKENS = new Set([
  "10u",
  "12u",
  "14u",
  "16u",
  "18u",
  "19u",
  "14uaa",
  "14ua",
  "14uc",
  "14uaaa",
  "12uaa",
  "16uaa",
  "16uc",
  "18ua",
  "18uaa",
  "18uc",
  "19uaa",
  "aa",
  "aaa",
  "tier",
  "i",
  "ii",
  "jr",
  "junior",
  "seattle",
  "girls",
  "boys",
  "hockey",
  "hc",
  "club",
  "team",
]);

/**
 * Normalizes a team name for case-insensitive, whitespace-collapsed comparison.
 */
export function normalizeTeamName(team: string): string {
  return team
    .replace(/^\uFEFF/, "")
    .trim()
    .replace(/\s+/g, " ")
    .toLowerCase();
}

/**
 * Normalizes a jersey number string or number:
 * - Trims whitespace and strips leading '#'
 * - Preserves "0" and "00" as distinct jersey numbers
 * - Strips leading zeros from positive numbers (e.g. "07" -> "7", "#04" -> "4")
 */
export function normalizeJerseyNumber(num: string | number): string {
  const raw = String(num)
    .trim()
    .replace(/^#+\s*/, "")
    .trim();
  if (!raw) {
    return "";
  }
  if (raw === "00") {
    return "00";
  }
  if (/^0+$/.test(raw)) {
    return "0";
  }
  return raw.replace(/^0+(?=[1-9a-zA-Z])/, "").toUpperCase();
}

function stripTeamDescription(rawTeam: string): string {
  const withoutColonDesc = rawTeam.split(":")[0] ?? rawTeam;
  const withoutParens = withoutColonDesc.replace(/\([^)]*\)/g, " ");
  return normalizeTeamName(withoutParens)
    .replace(/\bsno[\s-]+king\b/g, "snoking")
    .replace(/\bjr\.\b/g, "jr")
    .replace(/\s+/g, " ")
    .trim();
}

function extractDistinctiveTeamTokens(normalizedTeam: string): string[] {
  return normalizedTeam
    .replace(/[^a-z0-9\s]+/g, " ")
    .split(/\s+/)
    .filter((tok) => tok.length >= 2 && !DIVISION_ONLY_TOKENS.has(tok));
}

function classifySnoKingClubTeam(
  stripped: string,
): { division: "14uaa" | "18c" | null } | null {
  const hasSnoKingBrand = /\b(?:snoking|thunderbirds?)\b/i.test(stripped);
  const is14uaaPreset = /^14u\s*aa\s+girls$/i.test(stripped);
  const is18cSzaboPreset = /\bszabo\b/i.test(stripped);
  if (!hasSnoKingBrand && !is14uaaPreset && !is18cSzaboPreset) {
    return null;
  }
  if (is14uaaPreset || /\b14u\s*aa\b/i.test(stripped)) {
    return { division: "14uaa" };
  }
  if (is18cSzaboPreset || /\b18u?\s*c\b/i.test(stripped)) {
    return { division: "18c" };
  }
  // Mentioned another explicit age division -> keep separate from 14UAA / 18C
  if (/\b(?:10u|12u|14u|16u|18u|19u)\b/i.test(stripped)) {
    return null;
  }
  return { division: null };
}

/**
 * Fuzzy team matcher handling VLM team descriptions (e.g. "Sno-King Jr. Thunderbirds 14UAA: navy...")
 * and shortened club/mascot aliases (e.g. "Sno-King", "SnoKing", "Jr. Thunderbirds", "14UAA Girls", "18C Szabo").
 */
export function teamsFuzzyMatch(
  detectedTeam: string | null | undefined,
  candidateTeam: string | null | undefined,
): boolean {
  if (!detectedTeam || !candidateTeam) {
    return false;
  }
  const fullA = normalizeTeamName(detectedTeam);
  const fullB = normalizeTeamName(candidateTeam);
  if (!fullA || !fullB) {
    return false;
  }
  if (fullA === fullB) {
    return true;
  }

  const a = stripTeamDescription(detectedTeam);
  const b = stripTeamDescription(candidateTeam);
  if (!a || !b) {
    return false;
  }
  if (a === b) {
    return true;
  }

  const skA = classifySnoKingClubTeam(a);
  const skB = classifySnoKingClubTeam(b);
  if (skA && skB) {
    return skA.division === null || skB.division === null || skA.division === skB.division;
  }

  if (a.length >= 3 && b.length >= 3) {
    const shorter = a.length <= b.length ? a : b;
    const longer = a.length <= b.length ? b : a;
    if (DIVISION_ONLY_TOKENS.has(shorter)) {
      return false;
    }
    if (longer.startsWith(`${shorter} `) || longer.endsWith(` ${shorter}`)) {
      const shorterTokens = shorter.split(" ").filter(Boolean);
      const hasDistinctiveToken = shorterTokens.some(
        (tok) => !DIVISION_ONLY_TOKENS.has(tok),
      );
      if (hasDistinctiveToken) {
        return true;
      }
    }

    // Also match when every distinctive club/mascot token of the shorter alias
    // appears inside the longer canonical team name (e.g. "Sno-King 14U AA Girls"
    // or "Jr. Thunderbirds" matching "Sno-King Jr. Thunderbirds 14UAA").
    const tokensA = extractDistinctiveTeamTokens(a);
    const tokensB = extractDistinctiveTeamTokens(b);
    if (tokensA.length > 0 && tokensB.length > 0) {
      const smaller = tokensA.length <= tokensB.length ? tokensA : tokensB;
      const largerSet = new Set(
        tokensA.length <= tokensB.length ? tokensB : tokensA,
      );
      if (smaller.every((tok) => largerSet.has(tok))) {
        return true;
      }
    }
  }

  return false;
}

function parseDelimitedRecords(csvText: string): string[][] {
  const cleanText = csvText.replace(/^\uFEFF/, "");
  const firstNonEmptyLine =
    cleanText
      .split(/\r?\n/)
      .map((l) => l.trim())
      .find(Boolean) ?? "";
  const delimiter =
    firstNonEmptyLine.includes("\t") && !firstNonEmptyLine.includes(",")
      ? "\t"
      : ",";

  const rows: string[][] = [];
  let currentRow: string[] = [];
  let currentCell = "";
  let inQuotes = false;

  for (let i = 0; i < cleanText.length; i += 1) {
    const ch = cleanText[i];
    if (inQuotes) {
      if (ch === '"') {
        if (cleanText[i + 1] === '"') {
          currentCell += '"';
          i += 1;
        } else {
          inQuotes = false;
        }
      } else {
        currentCell += ch;
      }
      continue;
    }

    if (ch === '"') {
      inQuotes = true;
    } else if (ch === delimiter) {
      currentRow.push(currentCell);
      currentCell = "";
    } else if (ch === "\r" || ch === "\n") {
      if (ch === "\r" && cleanText[i + 1] === "\n") {
        i += 1;
      }
      currentRow.push(currentCell);
      currentCell = "";
      if (currentRow.some((cell) => cell.trim() !== "")) {
        rows.push(currentRow);
      }
      currentRow = [];
    } else {
      currentCell += ch;
    }
  }

  if (inQuotes) {
    throw new Error("Invalid roster CSV: unterminated quoted field");
  }

  if (currentCell !== "" || currentRow.length > 0) {
    currentRow.push(currentCell);
    if (currentRow.some((cell) => cell.trim() !== "")) {
      rows.push(currentRow);
    }
  }

  return rows;
}

function escapeCsvCell(value: string): string {
  if (/[",\r\n]/.test(value)) {
    return `"${value.replace(/"/g, '""')}"`;
  }
  return value;
}

/**
 * Parses a roster CSV or tab-separated Sprocket Sports roster paste
 * (team, jersey_number, player_name, optional position).
 * When a Sprocket Sports paste omits the `team` column (e.g. `#\tName\tPosition`),
 * fills `defaultTeamName` (defaulting to Sno-King Jr. Thunderbirds 14UAA).
 */
export function parseRosterCsv(
  csvText: string,
  defaultTeamName: string = SNOKING_14UAA_TEAM_INFO.teamName,
): RosterPlayer[] {
  const rows = parseDelimitedRecords(csvText);
  if (rows.length === 0) {
    return [];
  }

  const headerRow = rows[0].map((col) =>
    col.trim().toLowerCase().replace(/[\s-]+/g, "_"),
  );
  const teamIdx = headerRow.findIndex((h) => h === "team" || h === "team_name");
  const numberIdx = headerRow.findIndex(
    (h) =>
      h === "jersey_number" ||
      h === "jersey" ||
      h === "number" ||
      h === "jersey_#" ||
      h === "#" ||
      h === "no" ||
      h === "no.",
  );
  const nameIdx = headerRow.findIndex(
    (h) =>
      h === "player_name" ||
      h === "name" ||
      h === "player" ||
      h === "full_name",
  );
  const positionIdx = headerRow.findIndex(
    (h) => h === "position" || h === "pos",
  );
  const nameplateIdx = headerRow.findIndex(
    (h) =>
      h === "nameplate" ||
      h === "name_bar" ||
      h === "namebar" ||
      h === "back_name" ||
      h === "surname" ||
      h === "last_name",
  );
  const captaincyIdx = headerRow.findIndex(
    (h) =>
      h === "captaincy" ||
      h === "captain" ||
      h === "letter" ||
      h === "role_letter",
  );

  // Allow Sprocket Sports table pastes with (#, Name, Position) and no team column
  // when numberIdx & nameIdx are present AND either tab-delimited or explicit default team.
  const isTeamlessSprocketHeader =
    teamIdx === -1 && numberIdx !== -1 && nameIdx !== -1;

  if (
    (teamIdx === -1 && !isTeamlessSprocketHeader) ||
    numberIdx === -1 ||
    nameIdx === -1
  ) {
    throw new Error(
      "Roster CSV header must include team, jersey_number, and player_name columns",
    );
  }

  const players: RosterPlayer[] = [];
  const seenKeys = new Set<string>();

  for (let i = 1; i < rows.length; i += 1) {
    const row = rows[i];
    const rowNumber = i + 1;
    const rawTeam =
      teamIdx >= 0
        ? (row[teamIdx] ?? "").trim().replace(/\s+/g, " ")
        : defaultTeamName.trim();
    const rawNumber = (row[numberIdx] ?? "").trim();
    const rawName = (row[nameIdx] ?? "").trim().replace(/\s+/g, " ");
    const rawPosition =
      positionIdx >= 0 ? (row[positionIdx] ?? "").trim() : "";
    const rawNameplate =
      nameplateIdx >= 0 ? (row[nameplateIdx] ?? "").trim() : "";
    const rawCaptaincy =
      captaincyIdx >= 0 ? (row[captaincyIdx] ?? "").trim().toUpperCase() : "";

    const jerseyNumber = normalizeJerseyNumber(rawNumber);
    if (!rawTeam || !jerseyNumber || !rawName) {
      throw new Error(`Roster row ${rowNumber} has an empty required field`);
    }

    const dedupeKey = `${normalizeTeamName(rawTeam)}::${jerseyNumber}`;
    if (seenKeys.has(dedupeKey)) {
      throw new Error(
        `Duplicate roster entry for ${rawTeam} #${jerseyNumber} at row ${rowNumber}`,
      );
    }
    seenKeys.add(dedupeKey);

    const player: RosterPlayer = {
      team: rawTeam,
      jerseyNumber,
      playerName: rawName,
    };
    if (rawPosition) {
      player.position = rawPosition;
    }
    const cleanNameplate = normalizeNameplateString(rawNameplate);
    if (cleanNameplate) {
      player.nameplate = cleanNameplate;
    }
    if (rawCaptaincy === "C" || rawCaptaincy === "A") {
      player.captaincy = rawCaptaincy;
    }
    players.push(player);
  }

  return players;
}

/**
 * Normalizes a nameplate string to uppercase ASCII letters (stripping spaces/punctuation/diacritics).
 */
export function normalizeNameplateString(raw: string | null | undefined): string {
  if (!raw) return "";
  return raw
    .normalize("NFKD")
    .replace(/[\u0300-\u036f]/g, "")
    .toUpperCase()
    .replace(/[^A-Z]/g, "");
}

/**
 * Resolves the expected jersey back nameplate text for a roster player.
 * Uses explicit `player.nameplate` when provided; otherwise extracts the surname
 * from `player.playerName` (handling privacy-shortened 1-letter initials like "Marin W").
 */
export function resolveRosterNameplate(
  player: Pick<RosterPlayer, "playerName" | "nameplate">,
): { text: string; isInitialOnly: boolean } | null {
  const explicit = normalizeNameplateString(player.nameplate);
  if (explicit) {
    return { text: explicit, isInitialOnly: explicit.length === 1 };
  }
  const tokens = player.playerName
    .trim()
    .replace(/\.+$/g, "")
    .split(/\s+/)
    .filter(Boolean);
  if (tokens.length < 2) {
    return null;
  }
  // Drop common suffixes like Jr., III
  let lastIdx = tokens.length - 1;
  while (
    lastIdx >= 1 &&
    /^(?:jr|sr|ii|iii|iv)\.?$/i.test(tokens[lastIdx]!)
  ) {
    lastIdx -= 1;
  }
  // Combine common multi-part surname particles (e.g. "Van Der Berg", "De La Cruz", "St. Louis")
  const particles = new Set([
    "de",
    "del",
    "della",
    "der",
    "den",
    "des",
    "di",
    "du",
    "la",
    "le",
    "st",
    "st.",
    "san",
    "van",
    "von",
    "mac",
    "mc",
    "da",
  ]);
  let startIdx = lastIdx;
  while (startIdx > 1 && particles.has(tokens[startIdx - 1]!.toLowerCase())) {
    startIdx -= 1;
  }
  const surname = normalizeNameplateString(tokens.slice(startIdx, lastIdx + 1).join(""));
  if (!surname) {
    return null;
  }
  return { text: surname, isInitialOnly: surname.length === 1 };
}

/**
 * Serializes a RosterPlayer array back to canonical RFC-4180 CSV format.
 */
export function serializeRosterCsv(players: RosterPlayer[]): string {
  const includePosition = players.some(
    (p) => typeof p.position === "string" && p.position.trim() !== "",
  );
  const includeNameplate = players.some(
    (p) => typeof p.nameplate === "string" && p.nameplate.trim() !== "",
  );
  const includeCaptaincy = players.some(
    (p) => p.captaincy === "C" || p.captaincy === "A",
  );
  const columns = ["team", "jersey_number", "player_name"];
  if (includePosition) columns.push("position");
  if (includeNameplate) columns.push("nameplate");
  if (includeCaptaincy) columns.push("captaincy");

  const lines = [columns.join(",")];
  for (const player of players) {
    const cells = [
      escapeCsvCell(player.team.trim()),
      escapeCsvCell(normalizeJerseyNumber(player.jerseyNumber)),
      escapeCsvCell(player.playerName.trim()),
    ];
    if (includePosition) cells.push(escapeCsvCell((player.position ?? "").trim()));
    if (includeNameplate) cells.push(escapeCsvCell((player.nameplate ?? "").trim()));
    if (includeCaptaincy) cells.push(escapeCsvCell(player.captaincy ?? ""));
    lines.push(cells.join(","));
  }
  return `${lines.join("\n")}\n`;
}

/**
 * Finds a matching RosterPlayer by (fuzzy) team name and jersey number.
 */
export function findRosterPlayer(
  roster: RosterPlayer[],
  team: string | null | undefined,
  jerseyNumber: string | number | null | undefined,
): RosterPlayer | null {
  if (!team || jerseyNumber === null || jerseyNumber === undefined) {
    return null;
  }
  const normNumber = normalizeJerseyNumber(jerseyNumber);
  if (!normNumber) {
    return null;
  }

  const normTeam = normalizeTeamName(team);
  const exact = roster.find(
    (p) =>
      normalizeTeamName(p.team) === normTeam && p.jerseyNumber === normNumber,
  );
  if (exact) {
    return exact;
  }

  return (
    roster.find(
      (p) => p.jerseyNumber === normNumber && teamsFuzzyMatch(team, p.team),
    ) ?? null
  );
}

/**
 * Filters a roster down to players belonging to the target team.
 */
export function getTargetTeamRoster(
  roster: RosterPlayer[],
  targetTeamName: string,
): RosterPlayer[] {
  if (!targetTeamName.trim()) {
    return [...roster];
  }
  return roster.filter((p) => teamsFuzzyMatch(p.team, targetTeamName));
}

/**
 * Resolves VLM-detected jersey numbers and teams against the configured roster,
 * handling fuzzy team prefix/description strings and operator manual overrides.
 */
export function resolvePhotoPlayers(
  detected: DetectedJerseyPlayer[],
  roster: RosterPlayer[],
  targetTeamName: string,
  manualJerseyNumber?: string | null,
  manualPlayerName?: string | null,
): MatchedPlayer[] {
  const results: MatchedPlayer[] = [];
  const seenKeys = new Set<string>();
  const canonicalTargetTeam = targetTeamName.trim() || "Target Team";
  const targetRoster = getTargetTeamRoster(roster, canonicalTargetTeam);

  const manualNum = manualJerseyNumber
    ? normalizeJerseyNumber(manualJerseyNumber)
    : "";
  const manualName = manualPlayerName?.trim() || null;
  const hasManualOverride = Boolean(manualNum || manualName);

  if (hasManualOverride) {
    let rosterHit: RosterPlayer | undefined;
    if (manualNum) {
      rosterHit =
        targetRoster.find((p) => p.jerseyNumber === manualNum) ??
        roster.find(
          (p) =>
            p.jerseyNumber === manualNum &&
            teamsFuzzyMatch(p.team, canonicalTargetTeam),
        );
    } else if (manualName) {
      const lowerManual = manualName.toLowerCase();
      rosterHit = targetRoster.find(
        (p) => p.playerName.toLowerCase() === lowerManual,
      );
    }

    const resolvedTeam = rosterHit?.team ?? canonicalTargetTeam;
    const resolvedJersey = manualNum || rosterHit?.jerseyNumber || "";
    const resolvedName = manualName ?? rosterHit?.playerName ?? null;
    const manualEntry: MatchedPlayer = {
      team: resolvedTeam,
      jerseyNumber: resolvedJersey,
      playerName: resolvedName,
      confidence: 1,
      isTargetTeam: true,
      isPrimary: true,
    };
    if (rosterHit?.position) {
      manualEntry.position = rosterHit.position;
    }

    const key = `${normalizeTeamName(resolvedTeam)}::${resolvedJersey || (resolvedName ?? "").toLowerCase()}`;
    seenKeys.add(key);
    results.push(manualEntry);
  }

  for (const item of detected) {
    const normNum = item.jerseyNumber
      ? normalizeJerseyNumber(item.jerseyNumber)
      : "";
    const rawTeam = item.team?.trim() || "";
    if (!normNum && !rawTeam) {
      continue;
    }

    const rosterMatch = rawTeam
      ? findRosterPlayer(roster, rawTeam, normNum)
      : null;

    const isTarget = rosterMatch
      ? teamsFuzzyMatch(rosterMatch.team, canonicalTargetTeam)
      : teamsFuzzyMatch(rawTeam, canonicalTargetTeam);

    const displayTeam =
      rosterMatch?.team ??
      (isTarget
        ? canonicalTargetTeam
        : rawTeam.split(":")[0]?.trim() || "Unknown");

    const key = `${normalizeTeamName(displayTeam)}::${normNum}`;
    if (seenKeys.has(key)) {
      const existing = results.find(
        (r) =>
          `${normalizeTeamName(r.team)}::${r.jerseyNumber}` === key,
      );
      if (existing) {
        existing.confidence = Math.max(
          existing.confidence,
          clamp01(item.confidence),
        );
        if (!hasManualOverride && item.isPrimary) {
          existing.isPrimary = true;
        }
      }
      continue;
    }

    seenKeys.add(key);
    const matched: MatchedPlayer = {
      team: displayTeam,
      ...(item.source && { source: item.source }),
      jerseyNumber: normNum,
      playerName: rosterMatch?.playerName ?? null,
      confidence: clamp01(item.confidence),
      isTargetTeam: isTarget,
      isPrimary: hasManualOverride ? false : Boolean(item.isPrimary),
    };
    if (rosterMatch?.position) {
      matched.position = rosterMatch.position;
    }
    results.push(matched);
  }

  // Ensure exactly one primary player when players exist
  if (results.length > 0) {
    const primaryIdx = results.findIndex((r) => r.isPrimary);
    if (primaryIdx === -1) {
      const bestTargetIdx = results.findIndex((r) => r.isTargetTeam);
      results[bestTargetIdx >= 0 ? bestTargetIdx : 0].isPrimary = true;
    } else {
      for (let i = 0; i < results.length; i += 1) {
        results[i].isPrimary = i === primaryIdx;
      }
    }
  }

  return results;
}

/** Only direct, reliable reads and explicit assignments count toward roster coverage. */
export function isConfirmedMatch(photo: PhotoRecord, player: MatchedPlayer): boolean {
  if (!player.isTargetTeam || !normalizeJerseyNumber(player.jerseyNumber)) return false;
  if (photo.manualJerseyNumber?.trim() || photo.manualPlayerName?.trim()) {
    return player.isPrimary;
  }

  return (
    (!player.source || player.source === "vlm" || player.source === "jersey_ocr") &&
    !photo.layer3?.needsJerseyReview &&
    player.confidence >= 0.65
  );
}

export function coverageNotice(coverage: readonly RosterCoverageSummary[]): string {
  if (!coverage.length) return "";
  const missing = coverage.filter((entry) => entry.selectedCount === 0);
  if (!missing.length) return "All roster players have a confirmed selected photo.";
  const names = missing.map(({ player }) => `#${player.jerseyNumber} ${player.playerName}`);
  return `No confirmed selected photo for ${names.join(", ")}.`;
}

function clamp01(val: number): number {
  if (!Number.isFinite(val)) {
    return 0;
  }
  return Math.max(0, Math.min(1, val));
}
