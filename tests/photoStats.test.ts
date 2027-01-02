import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { PhotoRecord } from "../src/types";
import { StatsDialog } from "../src/components/StatsDialog";
import { evaluateRanking, rankBands, rankCorrelation, scoreHistogram, summarizePhotos, type CategoryStats } from "../src/components/photoStats";

const pose = (overrides: object = {}) => ({
  playerCount: 1, framingType: "whole_body", faceOrientation: "frontal", eyesVisible: true,
  playerSharpnessScore: 80, playerFocusQuality: "sharp", ...overrides,
}) as PhotoRecord["layer2"];
const photo = (overrides: Partial<PhotoRecord> = {}) => ({
  id: "a", stageStatus: "layer3_scored", layer1: { exposureScore: 70 }, layer2: pose(), layer3: null,
  exif: { iso: 1600, exposureTimeSec: 1 / 1000, focalLengthMm: null },
  matchedPlayers: [], manualJerseyNumber: null, manualPlayerName: null, operatorDecision: "auto", starRating: 0,
  burstSize: 1, finalScore: 50, globalRank: 1, selectedForGame: false, selectionReason: "not_selected",
  faceEyeSubScore: 0, movementSubScore: 0, framingSubScore: 0, editorialSubScore: 0,
  ...overrides,
}) as PhotoRecord;
const unprocessed = photo({ stageStatus: "discovered", layer1: null, layer2: null, finalScore: 0, globalRank: 0 });
const counts = (data: CategoryStats) => data.rows.map((row) => row.count);
const group = (category: string, subjects = 2) => pose({
  playerCount: 4,
  groupInteraction: {
    primaryCategory: category,
    subjects: Array.from({ length: subjects }, (_, i) => ({ subjectId: `s${i}` })),
  },
});

describe("photo statistics", () => {
  it("bins scores at both ends and leaves out missing values", () => {
    const scores = [0, 4.99, 5, 100, null, NaN];
    const data = scoreHistogram(
      scores.map((_, i) => photo({ starRating: i as PhotoRecord["starRating"], selectedForGame: i === 3 })),
      (p) => scores[p.starRating],
    );
    expect(data.bins.map((bin) => bin.count)).toEqual([2, 1, ...Array<number>(16).fill(0), 0, 1]);
    expect(data.bins.at(-1)!.best).toBe(1);
    expect(data).toMatchObject({ measured: 4, missing: 2 });
    expect(data.median).toBeCloseTo(4.995);
  });

  it("does not count unprocessed photos as zero scores", () => {
    const stats = summarizePhotos([photo(), unprocessed], 44);
    expect(stats.finalScore).toMatchObject({ measured: 1, missing: 1, mean: 50 });
    expect(stats.scores.every(({ data }) => data.measured <= 1)).toBe(true);
    expect(stats.sharpness).toMatchObject({ measured: 1, missing: 1 });
  });

  it("counts blurry photos with the current sharpness minimum and the operator's flags", () => {
    const photos = [
      photo(),
      photo({ layer2: pose({ playerSharpnessScore: 50 }) }),
      photo({ operatorDecision: "reject", operatorBlurry: true }),
    ];
    expect(counts(summarizePhotos(photos, 44).sharpness)).toEqual([2, 1]);
    expect(counts(summarizePhotos(photos, 60).sharpness)).toEqual([1, 2]);
  });

  it("separates one main player from players who interact", () => {
    const stats = summarizePhotos([
      photo(),
      photo({ layer2: group("incidental_group") }),
      photo({ layer2: group("duel") }),
      photo({ layer2: group("duel"), manualExcludedSubjectIds: ["s1"] }),
      photo({ layer2: group("group_celebration", 3) }),
      photo({ layer2: pose({ playerCount: 0 }) }),
      photo({ layer2: pose({ playerCount: 2, fallbackReason: "no model" }) }),
    ], 44);
    expect(counts(stats.subjects)).toEqual([3, 1, 1]);
    expect(counts(stats.playerCount)).toEqual([1, 1, 0, 4]);
    expect(stats.playerCount.missing).toBe(1);
  });

  it("groups ranks into bands, including ranks shared by several games", () => {
    const ranked = Array.from({ length: 41 }, (_, i) => photo({ globalRank: i + 1, finalScore: 100 - i }));
    const bands = rankBands([...ranked, photo({ globalRank: 1, finalScore: 40, selectedForGame: true }), unprocessed]);
    expect(bands).toHaveLength(14);
    expect(bands[0]).toMatchObject({ from: 1, to: 3, count: 4, best: 1, meanScore: (100 + 99 + 98 + 40) / 4 });
    expect(bands.at(-1)).toMatchObject({ from: 40, to: 41, count: 2 });
    expect(rankBands([unprocessed])).toEqual([]);
  });

  it("measures how often favorites outscore excluded photos", () => {
    const pick = (finalScore: number, rest = {}) => photo({ operatorDecision: "pick", selectedForGame: true, finalScore, ...rest });
    const reject = (finalScore: number, rest = {}) => photo({ operatorDecision: "reject", finalScore, ...rest });
    const data = evaluateRanking([
      pick(80), pick(40), reject(40), reject(60),
      // Both decisions change the score, so they must not count as agreement.
      pick(90, { layer2: pose({ playerCount: 0 }) }), reject(30, { operatorWrongTeam: true }),
      unprocessed,
    ], 44);
    expect(data.agreement).toBe(2.5 / 4);
    expect(evaluateRanking([pick(80)], 44).agreement).toBeNull();
  });

  it("compares Best with the rest using only sharp, undecided photos", () => {
    const { effects, compared } = evaluateRanking([
      photo({ finalScore: 90, framingSubScore: 80, movementSubScore: 10, selectedForGame: true }),
      photo({ finalScore: 70, framingSubScore: 60, movementSubScore: 20 }),
      photo({ finalScore: 50, framingSubScore: 40, movementSubScore: 30 }),
      photo({ finalScore: 20, framingSubScore: 99, layer2: pose({ playerSharpnessScore: 10 }) }),
      photo({ finalScore: 20, framingSubScore: 99, layer2: pose({ playerCount: 0 }) }),
      photo({ finalScore: 10, framingSubScore: 99, operatorDecision: "pick", selectedForGame: true }),
    ], 44);
    expect(compared).toBe(3);
    expect(effects.find((row) => row.label === "Framing")).toMatchObject({ bestMean: 80, otherMean: 50, correlation: 1 });
    expect(effects.find((row) => row.label === "Movement")!.correlation).toBe(-1);
    expect(effects.find((row) => row.label === "Action model")).toMatchObject({ bestMean: null, correlation: null });
  });

  it("shows which filter would have dropped a favorite", () => {
    const pick = (rest = {}) => photo({ operatorDecision: "pick", selectedForGame: true, ...rest });
    const scored = { layer3: { siglipActionScore: 60, actions: [] } };
    const data = evaluateRanking([
      pick(scored), pick({ ...scored, layer2: pose({ playerSharpnessScore: 10 }) }),
      pick({ ...scored, stageStatus: "burst_duplicate" }), pick(), pick({ layer2: null }),
    ], 44);
    expect(counts(data.favoriteResults)).toEqual([1, 1, 1, 1, 1]);
  });

  it("gives tied values the same rank", () => {
    expect(rankCorrelation([1, 1, 2], [5, 5, 9])).toBeCloseTo(1);
    expect(rankCorrelation([1, 1, 1], [1, 2, 3])).toBeNull();
  });

  it("gives every histogram bar a text value", () => {
    const html = renderToStaticMarkup(createElement(StatsDialog, {
      photos: [photo({ finalScore: 100, selectedForGame: true })], minSharpnessGate: 44, onClose: () => {},
    }));
    expect(html).toContain("95–100: 1 photo, 1 in Best");
    expect(html).toContain("Rank 1: average score 100.0");
  });
});
