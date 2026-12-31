import { describe, expect, it } from "vitest";
import { formatForecast, forecastRun, parseStageSpeeds, SpeedMeter } from "../src/lib/timeForecast";
import { createInitialProgress } from "../src/pipeline/pipelineController";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  type PhotoRecord,
  type PipelineProgress,
} from "../src/types";

const speeds = { sharpness: 10, pose: 10, playerSharp: 25, action: 5, jersey: 0.25 };
const unprocessed = Array.from({ length: 14112 }, () => ({}) as PhotoRecord);

function forecast(
  progress: Partial<PipelineProgress>,
  options: Partial<Parameters<typeof forecastRun>[0]> = {},
) {
  const full = { ...createInitialProgress(14112), ...progress };
  return forecastRun({
    progress: full,
    activePhase: full.phase,
    photos: unprocessed,
    rosterSize: 0,
    config: DEFAULT_PIPELINE_CONFIG,
    portfolio: DEFAULT_PORTFOLIO_CONFIG,
    speeds,
    ...options,
  });
}

describe("time forecast", () => {
  it("covers every remaining stage, not only the current one", () => {
    const result = forecast({ phase: "layer1_metrics", layer1Completed: 4112, layer1Survivors: 4000 })!;
    expect(result.seconds).toEqual({
      sharpness: 1000,
      pose: 135,
      playerSharp: 54,
      action: 90,
      jersey: 1800,
    });
    expect(result.totalSeconds).toBe(3025);
    expect(result.isRough).toBe(false);
  });

  it("counts only the longer remaining pose or focus workload while both are running", () => {
    const result = forecast({
      phase: "layer2_pose",
      layer2Total: 100,
      layer2Completed: 95,
      playerSharpTotal: 80,
      playerSharpCompleted: 55,
    })!;
    expect(result.seconds.pose).toBe(0.5);
    expect(result.seconds.playerSharp).toBe(1);
    expect(result.totalSeconds).toBe(1 + 80 / speeds.action + 80 / speeds.jersey);
  });

  it("uses exact counts once a stage starts and drops finished stages", () => {
    const vlm = { phase: "layer3_vlm", layer2Total: 1350, playerSharpTotal: 1000, layer3Total: 300, layer3Completed: 200 } as const;
    expect(forecast(vlm)!.seconds).toEqual({ sharpness: 0, pose: 0, playerSharp: 0, action: 0, jersey: 400 });
    expect(forecast({ ...vlm, phase: "paused" }, { activePhase: "layer3_vlm" })!.totalSeconds).toBe(400);
  });

  it("includes roster recovery", () => {
    const base = { phase: "layer3_vlm", layer3Total: 100, layer3Completed: 100, layer1Completed: 10, layer1Survivors: 10 } as const;
    expect(forecast(base, { rosterSize: 16 })!.totalSeconds).toBe(60 / 5 + 60 / 0.25);
    expect(
      forecast({ ...base, phase: "roster_recovery", recoveryActionLeft: 0, recoveryJerseyLeft: 10 }, { rosterSize: 16 })!.totalSeconds,
    ).toBe(40);
  });

  it("does not count saved work again before a resumed run", () => {
    const done = { layer1: { isBlurry: false } } as PhotoRecord;
    const photos = [...Array.from({ length: 100 }, () => done), ...unprocessed.slice(0, 50)];
    expect(forecast({}, { photos })!.seconds.sharpness).toBe(5);
  });

  it("is rough until each remaining stage was timed, and absent after the run", () => {
    expect(forecast({ phase: "layer1_metrics" }, { speeds: { sharpness: 10 } })!.isRough).toBe(true);
    expect(forecast({ phase: "complete" })).toBeNull();
    expect(parseStageSpeeds('{"pose":0,"jersey":0.2,"x":1}')).toEqual({ jersey: 0.2 });
    expect(parseStageSpeeds("not json")).toEqual({});
  });

  it("measures recent speed without model loading or pauses", () => {
    const meter = new SpeedMeter(60_000);
    expect(meter.add(1, 30_000)).toBeUndefined();
    expect(meter.add(2, 34_000)).toBe(0.25);
    meter.reset();
    expect(meter.add(3, 900_000)).toBeUndefined();
    expect(meter.add(5, 901_000)).toBe(2);
    expect(meter.add(6, 1_100_000)).toBeGreaterThan(0);
  });

  it("formats times without false precision", () => {
    expect([20, 600, 3700, 5520].map(formatForecast)).toEqual(["under 1 min", "10 min", "1 h", "1 h 30 min"]);
  });
});
