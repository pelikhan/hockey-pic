import { describe, expect, it } from "vitest";
import { formatForecast, forecastRun, forecastSave, parseStageSpeeds, SpeedMeter } from "../src/lib/timeForecast";
import { createInitialProgress } from "../src/pipeline/pipelineController";
import {
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  type PhotoRecord,
  type PipelineProgress,
} from "../src/types";

const speeds = { previews: 10, pose: 10, playerSharp: 25, jerseyOcr: 5, action: 5, jersey: 0.25 };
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
    rosterSize: 16,
    config: DEFAULT_PIPELINE_CONFIG,
    portfolio: DEFAULT_PORTFOLIO_CONFIG,
    speeds,
    ...options,
  });
}

describe("time forecast", () => {
  it("predicts the finish from remaining photos and updates when export speed changes", () => {
    const meter = new SpeedMeter();
    const progress = { total: 10, completed: 0 };
    expect(forecastSave(progress, meter.add(0, 0), 0)).toBeUndefined();
    expect(forecastSave({ ...progress, completed: 1 }, meter.add(1, 2000), 2000))
      .toEqual({ secondsLeft: 18, finishAtMs: 20000 });
    expect(forecastSave({ ...progress, completed: 4 }, meter.add(4, 4000), 4000))
      .toEqual({ secondsLeft: 6, finishAtMs: 10000 });
    expect(forecastSave({ ...progress, completed: 10 }, 1, 10000)).toBeUndefined();
  });

  it("covers every remaining stage, not only the current one", () => {
    const result = forecast({ phase: "scanning", layer1Completed: 4112 })!;
    expect(result.seconds).toEqual({
      previews: 1000,
      pose: 1411.2,
      playerSharp: 564.48,
      jerseyOcr: 90,
      action: 90,
      jersey: 1040,
    });
    expect(result.totalSeconds).toBe(2631.2);
    expect(result.isRough).toBe(false);
  });

  it("counts only the longer remaining pre-Distinct stage while Capture, Pose, and Focus run in parallel", () => {
    const parallelScan = forecast({
      phase: "scanning",
      layer1Completed: 13_612, // 500 previews left -> 50s
      layer2Total: 1350,
      layer2Completed: 350, // 1000 poses left -> 100s (bottleneck!)
      playerSharpTotal: 1350,
      playerSharpCompleted: 350, // 1000 focus left -> 40s
    })!;
    expect(parallelScan.seconds.previews).toBe(50);
    expect(parallelScan.seconds.pose).toBe(100);
    expect(parallelScan.seconds.playerSharp).toBe(40);
    expect(parallelScan.stageLeftSeconds.previews).toBe(50);
    expect(parallelScan.stageLeftSeconds.pose).toBe(100);
    expect(parallelScan.stageLeftSeconds.playerSharp).toBe(100);
    expect(parallelScan.totalSeconds).toBe(
      100 + parallelScan.seconds.jerseyOcr + parallelScan.seconds.action + parallelScan.seconds.jersey,
    );

    // When Capture is the bottleneck and downstream stages have almost caught up,
    // each active downstream stage's time left still includes the upstream Capture queue.
    const captureBottleneck = forecast({
      phase: "scanning",
      layer1Completed: 9_192, // 4,920 previews left -> 492s
      layer2Total: 1241,
      layer2PlannedTotal: 1350,
      layer2Completed: 1241, // 109 poses left -> 10.9s
      playerSharpTotal: 1241,
      playerSharpPlannedTotal: 1350,
      playerSharpCompleted: 1240, // 110 focus left -> 4.4s
    })!;
    expect(captureBottleneck.seconds.pose).toBeCloseTo(10.9, 5);
    expect(captureBottleneck.seconds.playerSharp).toBeCloseTo(4.4, 5);
    expect(captureBottleneck.stageLeftSeconds.pose).toBe(492);
    expect(captureBottleneck.stageLeftSeconds.playerSharp).toBe(492);
    expect(captureBottleneck.stageLeftSeconds.action).toBe(492 + captureBottleneck.seconds.action);
    expect(captureBottleneck.stageLeftSeconds.jerseyOcr).toBe(
      492 + captureBottleneck.seconds.jerseyOcr + captureBottleneck.seconds.action,
    );
    expect(captureBottleneck.stageLeftSeconds.jersey).toBe(
      492 +
        captureBottleneck.seconds.jerseyOcr +
        captureBottleneck.seconds.action +
        captureBottleneck.seconds.jersey,
    );

    const result = forecast({
      phase: "layer2_pose",
      layer2Total: 100,
      layer2Completed: 95,
      playerSharpTotal: 80,
      playerSharpCompleted: 55,
    })!;
    expect(result.seconds.pose).toBe(0.5);
    expect(result.seconds.playerSharp).toBe(1);
    expect(result.stageLeftSeconds.pose).toBe(0.5);
    expect(result.stageLeftSeconds.playerSharp).toBe(1);
    expect(result.totalSeconds).toBe(
      1 + 80 / speeds.jerseyOcr + 80 / speeds.action + 80 / speeds.jersey,
    );
  });

  it("deducts streamed Action progress while earlier stages are still running", () => {
    const before = forecast({
      phase: "scanning",
      layer1Completed: 200,
      layer2Total: 400,
      layer2Completed: 120,
      playerSharpTotal: 400,
      playerSharpCompleted: 100,
      distinctCompleted: 90,
      layer3Total: 0,
      layer3Completed: 0,
    })!;
    const streaming = forecast({
      phase: "scanning",
      layer1Completed: 200,
      layer2Total: 400,
      layer2Completed: 120,
      playerSharpTotal: 400,
      playerSharpCompleted: 100,
      distinctCompleted: 90,
      layer3Total: 300,
      layer3Completed: 75,
    })!;
    expect(streaming.seconds.action).toBeLessThan(before.seconds.action);
  });

  it("uses exact counts once a stage starts and drops finished stages", () => {
    const ocr = {
      phase: "layer3_jersey_ocr",
      layer2Total: 1350,
      playerSharpTotal: 1000,
      jerseyOcrTotal: 200,
      jerseyOcrCompleted: 100,
    } as const;
    expect(forecast(ocr)!.seconds.jerseyOcr).toBe(20);
    expect(forecast(ocr)!.seconds.action).toBe(0);
    expect(forecast(ocr)!.seconds.previews).toBe(0);
    expect(forecast(ocr)!.seconds.pose).toBe(0);
    expect(forecast(ocr)!.seconds.playerSharp).toBe(0);
    expect(forecast(ocr)!.stageLeftSeconds.jerseyOcr).toBe(20);
    expect(forecast({}, { rosterSize: 0 })!.seconds.jerseyOcr).toBe(0);
    expect(
      forecast({}, { config: { ...DEFAULT_PIPELINE_CONFIG, jerseyOcrModelId: "" } })!.seconds.jerseyOcr,
    ).toBe(0);

    const vlm = { phase: "layer3_vlm", layer2Total: 1350, playerSharpTotal: 1000, layer3Total: 300, layer3Completed: 200 } as const;
    expect(forecast(vlm)!.seconds).toEqual({
      previews: 0,
      pose: 0,
      playerSharp: 0,
      jerseyOcr: 0,
      action: 0,
      jersey: 400,
    });
    expect(forecast({ ...vlm, phase: "paused" }, { activePhase: "layer3_vlm" })!.totalSeconds).toBe(400);
  });

  it("bounds jersey work by the roster, the read budget, and the actual recovery queue", () => {
    expect(forecast({}, { rosterSize: 0 })!.seconds.jersey).toBe(0);
    const config = { ...DEFAULT_PIPELINE_CONFIG, maxVlmCandidates: 10 };
    expect(forecast({}, { config })!.seconds.jersey).toBe(40);
    const progress = { phase: "roster_recovery", layer3Total: 12, layer3Completed: 2 } as const;
    expect(forecast(progress)!.totalSeconds).toBe(40);
    expect(forecast({ ...progress, phase: "paused" }, { activePhase: "roster_recovery" })!.totalSeconds).toBe(40);
    expect(forecast({ phase: "layer3_siglip", layer3Total: 0 })!.seconds.action).toBe(0);
  });

  it("does not count saved work again before a resumed run", () => {
    const done = { layer1: { exposureScore: 80 } } as PhotoRecord;
    const photos = [...Array.from({ length: 100 }, () => done), ...unprocessed.slice(0, 50)];
    expect(forecast({}, { photos })!.seconds.previews).toBe(5);
  });

  it("is rough until each remaining stage was timed, and absent after the run", () => {
    expect(forecast({ phase: "scanning" }, { speeds: { previews: 10 } })!.isRough).toBe(true);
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
