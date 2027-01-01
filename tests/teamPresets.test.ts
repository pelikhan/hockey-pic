import { describe, expect, it } from "vitest";
import { findTeamPreset } from "../src/lib/teamPresets";
import { SNOKING_TEAM_PRESETS } from "../src/types";

describe("team presets", () => {
  it("restores saved team names and former roster IDs without roster files", () => {
    const [u14, u18] = SNOKING_TEAM_PRESETS;
    expect(findTeamPreset("Sno-King Jr. Thunderbirds 14UAA")).toBe(u14);
    expect(findTeamPreset("Sno-King 18C Szabo")).toBe(u18);
    expect(findTeamPreset("18UC")).toBe(u18);
    expect(findTeamPreset("")).toBe(u14);
  });
});
