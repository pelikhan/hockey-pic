import { DEFAULT_PIPELINE_CONFIG, type RosterPlayer } from "../types";
import {
  DEFAULT_14UAA_ROSTER_CSV,
  normalizeTeamName,
  parseRosterCsv,
  serializeRosterCsv,
} from "./roster";

export interface TeamRoster {
  /** The file name without its extension, for example "14UAA". Also the label in the app. */
  id: string;
  teamName: string;
  players: RosterPlayer[];
}

/** Changed rosters as CSV, by team id. Teams without an entry use the file in `rosters/`. */
export type RosterEdits = Record<string, string>;

const files = import.meta.glob<string>("../../rosters/*.csv", {
  query: "?raw",
  import: "default",
  eager: true,
});

export const TEAM_ROSTERS: readonly TeamRoster[] = Object.entries(files).flatMap(
  ([path, csv]) => {
    const players = parseRosterCsv(csv);
    const teamName = players[0]?.team;
    if (!teamName) return [];
    return [{ id: path.split("/").pop()!.replace(/\.csv$/, ""), teamName, players }];
  },
);

function teamNamed(teamName: string): TeamRoster | undefined {
  const name = normalizeTeamName(teamName);
  return TEAM_ROSTERS.find((team) => normalizeTeamName(team.teamName) === name);
}

/** The team with this name, or the default team when no file has it. */
export function findTeamRoster(teamName: string): TeamRoster {
  return (
    teamNamed(teamName) ??
    teamNamed(DEFAULT_PIPELINE_CONFIG.targetTeamName) ??
    TEAM_ROSTERS[0]!
  );
}

export function playersForTeam(team: TeamRoster, edits: RosterEdits): RosterPlayer[] {
  const csv = edits[team.id];
  if (csv === undefined) return team.players;
  try {
    return parseRosterCsv(csv);
  } catch {
    return team.players;
  }
}

/** Keeps no copy of an unchanged roster, so later updates to its file still arrive. */
export function withRosterEdit(
  edits: RosterEdits,
  team: TeamRoster,
  players: RosterPlayer[],
): RosterEdits {
  const next = { ...edits };
  const csv = serializeRosterCsv(players);
  if (csv === serializeRosterCsv(team.players)) delete next[team.id];
  else next[team.id] = csv;
  return next;
}

/** Older versions saved one roster for all teams. */
export function migrateSingleRoster(csv: string | undefined): RosterEdits {
  // They also saved the invented example roster as the default.
  if (!csv || csv === DEFAULT_14UAA_ROSTER_CSV) return {};
  const byTeam = new Map<TeamRoster, RosterPlayer[]>();
  try {
    for (const player of parseRosterCsv(csv)) {
      const team = findTeamRoster(player.team);
      byTeam.set(team, [...(byTeam.get(team) ?? []), player]);
    }
  } catch {
    return {};
  }
  let edits: RosterEdits = {};
  for (const [team, players] of byTeam) edits = withRosterEdit(edits, team, players);
  return edits;
}
