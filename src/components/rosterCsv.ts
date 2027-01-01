import type { RosterPlayer } from "../types";
import { normalizeNameplateString } from "../lib/roster";

/** Removes `#` and leading zeros, but keeps "00", which is distinct from "0". */
export function normalizeJerseyNumber(value: string): string {
  const digits = value.trim().replace(/^#\s*/, "");
  if (/^0+$/.test(digits)) return digits;
  return digits.replace(/^0+(?=\d)/, "");
}

function parseCaptaincyCell(raw: string | undefined): RosterPlayer["captaincy"] {
  if (!raw) return undefined;
  const cleaned = raw.trim().toUpperCase().replace(/[^A-Z]/g, "");
  if (cleaned === "C" || cleaned === "CAPTAIN") return "C";
  if (cleaned === "A" || cleaned === "ALTERNATE" || cleaned === "ALT") return "A";
  return undefined;
}

function parseCsvRows(text: string): Array<{ line: number; cells: string[] }> {
  const rows: Array<{ line: number; cells: string[] }> = [];
  let cells: string[] = [];
  let cell = "";
  let quoted = false;
  let line = 1;
  let rowLine = 1;

  const endRow = () => {
    cells.push(cell.trim());
    if (cells.some(Boolean)) rows.push({ line: rowLine, cells });
    cells = [];
    cell = "";
  };

  for (let i = 0; i < text.length; i += 1) {
    const char = text[i]!;
    if (char === "\n") line += 1;
    if (quoted) {
      if (char === '"' && text[i + 1] === '"') {
        cell += '"';
        i += 1;
      } else if (char === '"') quoted = false;
      else cell += char;
    } else if (char === '"' && cell.trim() === "") {
      cell = "";
      quoted = true;
    } else if (char === ",") {
      cells.push(cell.trim());
      cell = "";
    } else if (char === "\n") {
      endRow();
      rowLine = line;
    } else cell += char;
  }
  endRow();
  return rows;
}

export interface RosterCsvResult {
  players: RosterPlayer[];
  errors: string[];
}

/**
 * Parses `team,jersey_number,player_name[,position]`. `team` may be omitted when
 * `defaultTeam` is given. Invalid rows are reported and skipped.
 */
export function parseRosterCsv(text: string, defaultTeam = ""): RosterCsvResult {
  const [header, ...rows] = parseCsvRows(text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n"));
  if (!header) return { players: [], errors: ["The CSV is empty."] };

  const names = header.cells.map((c) => c.toLowerCase().replace(/\s+/g, "_"));
  const findCol = (aliases: readonly string[]) =>
    names.findIndex((name) => aliases.includes(name));
  const column = {
    team: names.indexOf("team"),
    number: names.indexOf("jersey_number"),
    name: names.indexOf("player_name"),
    position: names.indexOf("position"),
    nameplate: findCol(["nameplate", "name_bar", "namebar", "back_name", "surname", "last_name"]),
    captaincy: findCol(["captaincy", "captain", "letter", "role_letter"]),
  };
  if (column.number < 0 || column.name < 0) {
    return {
      players: [],
      errors: ["The first line must name the columns jersey_number and player_name."],
    };
  }

  const players: RosterPlayer[] = [];
  const errors: string[] = [];
  const seen = new Set<string>();
  for (const { line, cells } of rows) {
    const team = cells[column.team] || defaultTeam;
    const jerseyNumber = normalizeJerseyNumber(cells[column.number] ?? "");
    const playerName = cells[column.name] ?? "";
    const position = column.position >= 0 ? cells[column.position] : undefined;
    const rawNameplate = column.nameplate >= 0 ? cells[column.nameplate] : undefined;
    const nameplate = rawNameplate ? normalizeNameplateString(rawNameplate) : "";
    const captaincy = column.captaincy >= 0 ? parseCaptaincyCell(cells[column.captaincy]) : undefined;
    const problem = validatePlayer({ team, jerseyNumber, playerName });
    const key = `${team.toLowerCase()}::${jerseyNumber}`;
    if (problem) {
      errors.push(`Line ${line}: ${problem}`);
    } else if (seen.has(key)) {
      errors.push(`Line ${line}: #${jerseyNumber} is already on ${team}.`);
    } else {
      seen.add(key);
      players.push({
        team,
        jerseyNumber,
        playerName,
        ...(position ? { position } : {}),
        ...(nameplate ? { nameplate } : {}),
        ...(captaincy ? { captaincy } : {}),
      });
    }
  }
  if (rows.length === 0) errors.push("The CSV has no players.");
  return { players, errors };
}

export function validatePlayer(player: RosterPlayer): string | null {
  if (!/^\d{1,2}$/.test(player.jerseyNumber)) return "Enter a jersey number from 0 to 99.";
  if (!player.playerName.trim()) return "Enter a player name.";
  if (!player.team.trim()) return "Enter a team name.";
  return null;
}
