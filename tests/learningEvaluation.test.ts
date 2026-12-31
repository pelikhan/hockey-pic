import { describe, expect, it } from "vitest";
import type { TrainingSample } from "../src/learning/contracts";
import { evaluate } from "../src/learning/evaluate";

// Artificial two-dimensional signals only. Every game has six independent
// two-frame plays, alternating captures from two teams and three rinks.
function benchmark(count: number): TrainingSample[] {
  return Array.from({ length: count * 12 }, (_, i) => {
    const game = Math.floor(i / 12);
    const photoId = `photo-${i}`;
    const keep = i % 2;
    return {
      gameId: `game-${game}`, photoId, burstId: `play-${Math.floor(i % 12 / 2)}`,
      rink: `rink-${game % 3}`, team: `team-${game % 2}`, capturedAt: i,
      stage: i % 4 < 2 ? "pose" : "semantic",
      features: {
        photoId, featureVersion: "synthetic", encoderId: "fixture", preprocessingVersion: "1",
        numericalFeatures: Float32Array.of(keep, 1 - keep), missingFeatures: Uint8Array.of(0, 0),
        fullFrameEmbedding: Float32Array.of(1 - keep, keep),
        provenance: {
          poseAvailable: true, semanticModelAvailable: true, playerCropAvailable: false,
          editedDerivative: i % 4 < 2,
        },
      },
      historical: game === 0 && !!keep,
      weight: 1, editorial: keep, technical: keep, exceptional: keep,
      baseline: keep ? 40 : 60, frozenScore: keep ? 60 : 40,
      pairs: keep ? [{ alternativePhotoId: `photo-${i - 1}`, tie: false, weight: 1 }] : [],
    };
  });
}

describe("whole-game learning benchmark", () => {
  it("learns a latent timing preference despite a biased keeper album and changing rink brightness", () => {
    const games: TrainingSample[] = [];
    for (let game = 0; game < 12; game++) {
      const light = [0.1, 0.8, 0.5, 0.95][game % 4];
      for (let burst = 0; burst < 30; burst++) {
        for (let frame = 0; frame < 3; frame++) {
          const timing = ((burst + game + frame) % 3) / 2;
          const focus = 0.5 + 0.35 * Math.sin(burst + game);
          const editorial = Number(timing + 0.3 * focus > 0.95);
          const historical = game < 2;
          if (historical && (!editorial || focus < 0.5)) continue;
          const photoId = `${game}:${burst}:${frame}`;
          games.push({
            photoId, gameId: `game-${game}`, burstId: `play-${burst}`, rink: `rink-${game % 4}`,
            capturedAt: game * 1000 + burst * 3 + frame, baseline: 50 * (light + focus),
            historical, weight: historical ? 0.25 : 1, editorial,
            features: {
              photoId, featureVersion: "benchmark", encoderId: "fixture", preprocessingVersion: "1",
              numericalFeatures: Float32Array.of(focus, light), missingFeatures: new Uint8Array(2),
              fullFrameEmbedding: Float32Array.of(timing, 1 - timing, focus, light),
              provenance: { editedDerivative: historical, poseAvailable: false,
                playerCropAvailable: false, semanticModelAvailable: true },
            },
          });
        }
      }
    }
    const { comparisons, evaluationGames } = evaluate(games, "chronological", 91);
    expect(evaluationGames).toEqual(["game-9", "game-10", "game-11"]);
    expect(comparisons.combined.averagePrecision).toBeGreaterThan(0.95);
    expect(comparisons.combined.averagePrecision).toBeGreaterThan(comparisons.deterministic.averagePrecision + 0.4);
  });

  it("compares frozen, historical and learned ranks against a reversed baseline on future games", () => {
    const rows = benchmark(15);
    const report = evaluate(rows, "chronological", 13);
    expect(report.evaluationGames).toEqual(["game-12", "game-13", "game-14"]);
    expect(report.comparisons.deterministic).toMatchObject({
      positives: 18, judgedBursts: 18, burstWinnerAgreement: 0, pairwiseAccuracy: 0,
    });
    expect(report.comparisons.deterministic.precisionAt10).toBeCloseTo(0.4);
    for (const method of ["frozen", "historical", "numerical", "visual", "combined"] as const) {
      expect(report.comparisons[method]).toMatchObject({ averagePrecision: 1, burstWinnerAgreement: 1 });
    }
    expect(report.metrics.editorialBrier).toBeLessThan(0.25);
    expect(report.byStage.pose.combined.photos).toBe(18);
    expect(report.bySource.edited.combined.photos).toBe(18);
    expect(report.bySource.original.combined.photos).toBe(18);
    expect(report.uncertainty.burstWinnerAgreement).toEqual({ games: 3, delta: 1, lower: 1, upper: 1 });
    expect(report.examples.length).toBeGreaterThan(0);
    expect(JSON.parse(JSON.stringify(report))).toEqual(evaluate(rows, "chronological", 13));
  });

  it.each(["game", "team", "rink"] as const)("leaves out each %s once and fits only on other groups", split => {
    const rows = benchmark(6);
    const key = (row: TrainingSample) => split === "game" ? row.gameId : row[split];
    // Only game 0 has editorial labels or historical neighbors. Its own
    // predictions must lack those signals even though the other folds use them.
    for (const row of rows) {
      if (row.gameId !== "game-0") row.editorial = undefined;
    }
    const report = evaluate(rows, split, 23);
    expect(report.folds).toHaveLength(new Set(rows.map(key)).size);
    expect(report.evaluationGames.sort()).toEqual([...new Set(rows.map(row => row.gameId))].sort());
    for (const fold of report.folds) {
      const train = rows.filter(row => fold.trainingGames.includes(row.gameId));
      const test = rows.filter(row => fold.evaluationGames.includes(row.gameId));
      expect(train.length + test.length).toBe(rows.length);
      expect(new Set(test.map(key)).size).toBe(1);
      const trainedGroups = new Set(train.map(key));
      expect(test.some(row => trainedGroups.has(key(row)))).toBe(false);
    }
    expect(report.byGame["game-0"].historical.scored).toBe(0);
    expect(report.byGame["game-0"].combined.scored).toBe(0);
    expect(report.byGame["game-1"].historical.scored).toBe(12);
    expect(report.byGame["game-1"].combined.scored).toBe(12);
    expect(report.metrics.averagePrecision).toBeUndefined();
  });

  it("keeps unjudged frames in the ranking but out of precision, excludes ties and missing frozen scores", () => {
    const rows = benchmark(2);
    const test = rows.slice(12);
    test[0].editorial = undefined;
    test[1].pairs![0].tie = true;
    test[2].frozenScore = undefined;
    const report = evaluate(rows, "chronological", 0);
    expect(report.comparisons.deterministic).toMatchObject({
      unknown: 1, judgedBursts: 5, precisionAt10: 4 / 9, recallAt10: 4 / 6,
    });
    expect(report.comparisons.frozen.coverage).toBeCloseTo(11 / 12);
    expect(report.comparisons.frozen.judgedBursts).toBe(4);
    expect(report.uncertainty).toEqual({});
    expect(report.warnings.length).toBeGreaterThan(0);
  });

  it("reports pre-feedback frozen scores without fitting or claiming a holdout on one game", () => {
    const report = evaluate(benchmark(1), "game", 1);
    expect(report.folds).toEqual([]);
    expect(report.comparisons.combined).toEqual({});
    expect(report.comparisons.frozen).toMatchObject({ averagePrecision: 1, burstWinnerAgreement: 1 });
    expect(report.warnings.join(" ")).toMatch(/observed decisions/);
  });

  it("excludes duplicate content from the training gallery and does not invent historical negatives", () => {
    const rows = benchmark(2);
    const duplicate = rows[13];
    const retained = { ...duplicate, gameId: "earlier-import", historical: true, capturedAt: 1 };
    const future = rows.slice(12).map(row => ({
      ...row, editorial: row === duplicate ? 1 : undefined, pairs: [],
    }));
    const report = evaluate([retained, ...future], "chronological", 1);
    expect(report.comparisons.historical.scored).toBe(0);
    expect(report.comparisons.deterministic).toMatchObject({ positives: 1, unknown: 11, recallAt200: 1 });
    expect(report.comparisons.deterministic.precisionAt200).toBeUndefined();
    expect(report.comparisons.deterministic.averagePrecision).toBeUndefined();
  });

  it("never falls back to frame splitting when groups are missing, ambiguous or concurrent", () => {
    const rows = benchmark(2);
    rows[0].rink = "other";
    for (const row of rows) row.capturedAt = 99;
    for (const report of [
      evaluate([], "game", 1), evaluate(rows.slice(0, 12), "game", 1),
      evaluate(rows, "chronological", 1), evaluate(rows, "rink", 1),
    ]) {
      expect(report.evaluationGames).toEqual([]);
      expect(report.metrics).toEqual({});
      expect(report.warnings.join(" ")).toMatch(/insufficient/i);
    }
  });
});
