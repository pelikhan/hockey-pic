import assert from "node:assert/strict";
import test from "node:test";
import { compareHockeyVisionRankings } from "./hockey-vision-eval.mjs";

const photo = (id, finalScore, globalRank, selectedForGame) => ({ id, finalScore, globalRank, selectedForGame });

test("paired comparison counts score, rank and selection changes, including official-only removals", () => {
  const control = [photo("a", 80, 1, true), photo("b", 70, 2, true), photo("c", 60, 3, false)];
  const treatment = [photo("c", 65, 1, true), photo("a", 63, 2, true), photo("b", 20, 3, false)];
  const evidence = new Map([
    ["a", { puckBonus: 0, goalieBonus: 0, officialOnly: false }],
    ["b", { puckBonus: 0, goalieBonus: 0, officialOnly: true }],
    ["c", { puckBonus: 3, goalieBonus: 2, officialOnly: false }],
  ]);
  assert.deepEqual(compareHockeyVisionRankings(control, treatment, evidence), {
    photos: 3,
    puckBonusPhotos: 1,
    goalieBonusPhotos: 1,
    officialOnlyPhotos: 1,
    scoreChanged: 3,
    medianScoreDelta: -17,
    minScoreDelta: -50,
    maxScoreDelta: 5,
    medianAbsRankShift: 1,
    maxAbsRankShift: 2,
    selectedControl: 2,
    selectedTreatment: 2,
    selectedOverlap: 1,
    selectedAdded: 1,
    selectedRemoved: 1,
    selectedRemovedOfficialOnly: 1,
  });
  assert.throws(() => compareHockeyVisionRankings([], treatment, evidence), /missing from the control/);
});
