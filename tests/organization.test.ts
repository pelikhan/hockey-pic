import { describe, expect, it } from "vitest";
import { teamsFuzzyMatch } from "../src/lib/roster";
import { loadUserSettings, saveUserSettings } from "../src/lib/storage";
import { DEFAULT_PIPELINE_CONFIG } from "../src/types";

describe("built-in organization", () => {
  it("takes branding from the built-in organization, not stored preferences", async () => {
    await saveUserSettings({
      pipelineConfig: {
        ...DEFAULT_PIPELINE_CONFIG,
        targetTeamName: "Sample team",
        teamDescriptions: ["Sample team: orange jerseys"],
        burstGapMs: 900,
      },
    });
    const { pipelineConfig } = await loadUserSettings();
    expect(pipelineConfig.targetTeamName).toBe("SnoKing Jr Thunderbirds");
    expect(pipelineConfig.teamDescriptions).toEqual(expect.arrayContaining([
      expect.stringMatching(/Home\/Dark:.*dark navy blue.*Thunderbird shoulder patch/),
      expect.stringMatching(/Away\/White:.*white jerseys.*JR THUNDERBIRDS.*chest crest/),
    ]));
    expect(pipelineConfig.teamDescriptions.join(" ")).not.toMatch(/Sample team|14UAA|18C/);
    expect(pipelineConfig.burstGapMs).toBe(900);
  });

  it("matches the organization to other divisions without matching unrelated clubs", () => {
    const target = DEFAULT_PIPELINE_CONFIG.targetTeamName;
    expect(teamsFuzzyMatch(target, "Sno-King 12U A")).toBe(true);
    expect(teamsFuzzyMatch("Sno-King Jr. Thunderbirds 16U B", target)).toBe(true);
    expect(teamsFuzzyMatch(target, "Seattle Jr. Kraken 12U A")).toBe(false);
    expect(teamsFuzzyMatch(target, "18C Szabo")).toBe(false);
  });
});
