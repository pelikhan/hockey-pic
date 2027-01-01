import { describe, expect, it } from "vitest";
import {
  measureJerseyColor,
  parseJerseyColor,
  playersByJersey,
  sharedTeamJersey,
  summarizeGameJerseys,
} from "../src/lib/teamJersey";
import { buildHockeyVlmPrompt } from "../src/lib/vlmPrompt";
import { selectLayer3VlmCandidates } from "../src/pipeline/recoveryPlanner";
import {
  DEFAULT_PIPELINE_CONFIG,
  type DetectedJerseyPlayer,
  type JerseyColor,
  type Keypoint2D,
  type PhotoRecord,
} from "../src/types";

const TEAM = DEFAULT_PIPELINE_CONFIG.targetTeamName;

/** A player in a 200x200 frame on bright, blue-tinted ice. */
function rinkFrame(jersey: [number, number, number]) {
  const size = 200;
  const rgba = new Uint8ClampedArray(size * size * 4);
  for (let y = 0; y < size; y += 1) {
    for (let x = 0; x < size; x += 1) {
      const onPlayer = x >= 70 && x < 130 && y >= 50 && y < 150;
      rgba.set([...(onPlayer ? jersey : [150, 160, 230]), 255], (y * size + x) * 4);
    }
  }
  const keypoints: Keypoint2D[] = Array.from({ length: 17 }, () => ({ x: 0, y: 0, score: 0 }));
  keypoints[5] = { x: 0.4, y: 0.3, score: 0.9 };
  keypoints[6] = { x: 0.6, y: 0.3, score: 0.9 };
  keypoints[11] = { x: 0.42, y: 0.65, score: 0.9 };
  keypoints[12] = { x: 0.58, y: 0.65, score: 0.9 };
  return { rgba, size, keypoints };
}

function photo(
  teamJersey: JerseyColor | undefined,
  measured: JerseyColor | null,
  detectedPlayers: DetectedJerseyPlayer[] = [],
) {
  return {
    teamJersey,
    layer2: { jerseyColor: measured },
    layer3: { detectedPlayers },
  } as unknown as PhotoRecord;
}

const player = (over: Partial<DetectedJerseyPlayer>): DetectedJerseyPlayer => ({
  team: TEAM,
  jerseyNumber: "14",
  confidence: 0.9,
  isPrimary: true,
  ...over,
});

describe("Our jerseys setting", () => {
  it("measures the jersey against the ice, also with a blue color cast", () => {
    const measure = (jersey: [number, number, number]) => {
      const { rgba, size, keypoints } = rinkFrame(jersey);
      return measureJerseyColor(rgba, size, size, keypoints);
    };
    expect(measure([140, 145, 220])).toBe("white");
    expect(measure([25, 30, 80])).toBe("color");
    expect(measure([170, 30, 40])).toBe("color");
  });

  it("ignores opposite-color shoulder yokes and hem stripes when measuring the torso", () => {
    const patternedFrame = (
      yoke: [number, number, number],
      body: [number, number, number],
      hem: [number, number, number],
    ) => {
      const { rgba, size, keypoints } = rinkFrame(body);
      // Shoulders at y=60, hips at y=130 (span=70px): top 30% yoke (y=60..81), hem at y=114..130
      for (let y = 50; y < 150; y += 1) {
        const pixel = y < 82 ? yoke : y >= 114 ? hem : body;
        for (let x = 70; x < 130; x += 1) {
          rgba.set([...pixel, 255], (y * size + x) * 4);
        }
      }
      return measureJerseyColor(rgba, size, size, keypoints);
    };
    // Dark navy opponent jersey with broad white shoulder yoke and white hem stripe
    expect(patternedFrame([230, 232, 238], [22, 30, 62], [230, 232, 238])).toBe("color");
    // White target jersey with dark shoulder yoke and dark hockey pants below
    expect(patternedFrame([20, 50, 40], [220, 224, 230], [20, 24, 30])).toBe("white");
  });

  it("does not guess when the shoulders or hips are not found", () => {
    const { rgba, size, keypoints } = rinkFrame([25, 30, 80]);
    keypoints[11].score = 0.1;
    keypoints[12].score = 0.1;
    expect(measureJerseyColor(rgba, size, size, keypoints)).toBeNull();
    expect(measureJerseyColor(rgba, size, size, null)).toBeNull();
  });

  it("reads the main color from the model's description", () => {
    expect(parseJerseyColor("white with navy numbers")).toBe("white");
    expect(parseJerseyColor("Navy and white")).toBe("color");
    expect(parseJerseyColor("unknown")).toBeNull();
  });

  it("changes nothing until the operator sets it", () => {
    const players = [player({ team: "Opponent" })];
    expect(playersByJersey(photo(undefined, "white", players), TEAM)).toEqual(players);
    expect(playersByJersey(photo(undefined, "color"), TEAM)).toEqual([]);
  });

  it("lets the measured jersey decide the team of the main player in both directions", () => {
    const teamOf = (setting: JerseyColor, measured: JerseyColor | null, team: string) =>
      playersByJersey(photo(setting, measured, [player({ team })]), TEAM)[0].team;
    expect(teamOf("white", "color", TEAM)).toBe("Opponent");
    expect(teamOf("white", "white", "Opponent")).toBe(TEAM);
    expect(teamOf("color", "white", TEAM)).toBe("Opponent");
    expect(teamOf("white", null, TEAM)).toBe(TEAM);
  });

  it("rules out other players by their description, but never adds them to the team", () => {
    const others = [
      player({ isPrimary: false, jerseyColor: "color" }),
      player({ isPrimary: false, jerseyColor: "white", team: "Opponent" }),
    ];
    const result = playersByJersey(photo("white", "white", others), TEAM);
    expect(result.map((p) => p.team)).toEqual(["Opponent", "Opponent"]);
  });

  it("marks an opponent before the slow model has seen the photo", () => {
    expect(playersByJersey(photo("white", "color"), TEAM)).toMatchObject([
      { team: "Opponent", jerseyNumber: null },
    ]);
    expect(playersByJersey(photo("white", "white"), TEAM)).toEqual([]);
  });

  it("sends our own team to the slow model first", () => {
    const candidate = (id: string, measured: JerseyColor, faceEyeScore: number) =>
      ({
        id,
        burstId: id,
        teamJersey: "white",
        operatorDecision: "unreviewed",
        layer1: { technicalQuality: 70, exposureScore: 70, opticalMotionScore: 50 },
        layer2: {
          jerseyColor: measured,
          playerCount: 1,
          faceEyeScore,
          poseMovementScore: 50,
          framingScore: 50,
          eyesVisible: true,
          framingType: "whole_body",
        },
        layer3: null,
      }) as unknown as PhotoRecord;
    const picked = selectLayer3VlmCandidates(
      [candidate("opponent", "color", 100), candidate("ours", "white", 10)],
      1,
    );
    expect(picked.map((p) => p.id)).toEqual(["ours"]);
  });

  it("tells the model only about the uniform worn in this game", () => {
    const prompt = (jersey: JerseyColor | null) =>
      buildHockeyVlmPrompt(DEFAULT_PIPELINE_CONFIG, [], true, true, jersey);
    const dark = DEFAULT_PIPELINE_CONFIG.teamDescriptions.find((t) => /dark/i.test(t.split(":")[0]))!;
    const white = DEFAULT_PIPELINE_CONFIG.teamDescriptions.find((t) => /white/i.test(t.split(":")[0]))!;
    expect(prompt(null)).toContain(dark);
    expect(prompt(null)).toContain(white);
    expect(prompt("white")).toContain(white);
    expect(prompt("white")).not.toContain(dark);
    expect(prompt("color")).toContain(dark);
    expect(prompt("color")).not.toContain(white);
  });

  it("reports games with different settings as mixed", () => {
    expect(sharedTeamJersey([photo("white", null), photo("white", null)])).toBe("white");
    expect(sharedTeamJersey([photo("white", null), photo("color", null)])).toBe("mixed");
    expect(sharedTeamJersey([photo(undefined, null)])).toBeNull();
  });

  it("summarizes per-game jersey settings for the multi-game header", () => {
    expect(summarizeGameJerseys([])).toBe("Not set");
    expect(summarizeGameJerseys([null, null])).toBe("Not set");
    expect(summarizeGameJerseys(["white", "white"])).toBe("All white");
    expect(summarizeGameJerseys(["color", "color"])).toBe("All color");
    expect(summarizeGameJerseys(["white", "color"])).toBe("1 white, 1 color");
    expect(summarizeGameJerseys(["white", "color", "color"])).toBe("1 white, 2 color");
    expect(summarizeGameJerseys(["white", null])).toBe("1 of 2 set");
    expect(summarizeGameJerseys(["white", "color", null])).toBe("2 of 3 set");
    expect(summarizeGameJerseys(["mixed", "white"])).toBe("Varies");
  });
});
