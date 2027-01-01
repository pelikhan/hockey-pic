import { SNOKING_TEAM_PRESETS } from "../types";
import { normalizeTeamName, teamsFuzzyMatch } from "./roster";

export function teamPresetById(id: string | null) {
  const canonical = id === "14UAA" ? "snoking-14uaa-girls" : id === "18UC" ? "snoking-18uc-boys" : id;
  return SNOKING_TEAM_PRESETS.find((team) => team.id === canonical);
}

export function findTeamPreset(teamName: string) {
  const name = normalizeTeamName(teamName);
  return teamPresetById(teamName) ??
    SNOKING_TEAM_PRESETS.find((team) =>
      normalizeTeamName(team.teamName) === name || normalizeTeamName(team.label) === name,
    ) ??
    SNOKING_TEAM_PRESETS.find((team) => teamsFuzzyMatch(teamName, team.teamName)) ??
    SNOKING_TEAM_PRESETS[0];
}
