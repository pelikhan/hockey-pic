import { describe, expect, it } from "vitest";
import { DEFAULT_14UAA_ROSTER_CSV, serializeRosterCsv } from "../src/lib/roster";
import {
  findTeamRoster,
  migrateSingleRoster,
  playersForTeam,
  TEAM_ROSTERS,
  withRosterEdit,
} from "../src/lib/teamRosters";
import { SNOKING_18UC_TEAM_INFO, SNOKING_TEAM_PRESETS } from "../src/types";

const u14 = TEAM_ROSTERS.find((t) => t.id === "14UAA")!;
const u18 = TEAM_ROSTERS.find((t) => t.id === "18UC")!;

describe("team rosters", () => {
  it("loads the files in rosters/ under the team names the app uses", () => {
    expect([u14.teamName, u18.teamName]).toEqual(SNOKING_TEAM_PRESETS.map((p) => p.teamName));
    for (const team of TEAM_ROSTERS) {
      expect(new Set(team.players.map((p) => p.team))).toEqual(new Set([team.teamName]));
    }
  });

  it("finds a team by name and falls back to 14UAA", () => {
    expect(findTeamRoster(SNOKING_18UC_TEAM_INFO.teamName)).toBe(u18);
    expect(findTeamRoster("Some other team")).toBe(u14);
  });

  it("keeps edits per team and drops them when the original is restored", () => {
    const edits = withRosterEdit({}, u14, u14.players.slice(1));
    expect(playersForTeam(u14, edits)).toEqual(u14.players.slice(1));
    expect(playersForTeam(u18, edits)).toBe(u18.players);
    expect(playersForTeam(u14, withRosterEdit(edits, u14, []))).toEqual([]);
    expect(withRosterEdit(edits, u14, u14.players)).toEqual({});
  });

  it("moves the single roster of older versions to its teams, without the invented one", () => {
    const old = serializeRosterCsv([
      { team: "My Team", jerseyNumber: "3", playerName: "A" },
      { team: u18.teamName, jerseyNumber: "3", playerName: "B" },
    ]);
    const edits = migrateSingleRoster(old);
    expect(playersForTeam(u14, edits).map((p) => p.playerName)).toEqual(["A"]);
    expect(playersForTeam(u18, edits).map((p) => p.playerName)).toEqual(["B"]);
    expect(migrateSingleRoster(DEFAULT_14UAA_ROSTER_CSV)).toEqual({});
    expect(migrateSingleRoster("")).toEqual({});
  });
});
