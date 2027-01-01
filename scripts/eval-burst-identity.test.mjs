import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { evaluateBurstIdentity } from "./eval-burst-identity.mjs";

const player = (playerId, x, evidence = {}) => ({
  playerId, box: { x1: x, y1: 0.2, x2: x + 0.18, y2: 0.73 }, ...evidence,
});
const frame = (timeMs, orientation, ...players) => ({ timeMs, orientation, players });

test("CLI scores correct and wrong away assignments without exposing replay labels", () => {
  const anchored = frame(0, "profile", player("private-player", 0.3, { read: "14" }));
  const bursts = [
    [anchored, frame(100, "away", player("private-player", 0.31, { jersey: "14" }))],
    [anchored, frame(100, "away", player("another-player", 0.31, { jersey: "28" }))],
    [frame(0, "away", player("private-player", 0.3, { jersey: "14", read: "14" })),
      frame(100, "away", player(null, 0.31))],
  ];
  const dir = mkdtempSync(join(tmpdir(), "rinkrank-burst-replay-"));
  try {
    const input = join(dir, "private-labels.json");
    writeFileSync(input, JSON.stringify(bursts));
    const raw = execFileSync(process.execPath, ["scripts/eval-burst-identity.mjs", "--input", input], { encoding: "utf8" });
    assert.doesNotMatch(raw, /private-player|private-labels/);
    const { association, awayPrimary } = JSON.parse(raw);
    assert.deepEqual(association, { correct: 1, predicted: 2, possible: 1, unscored: 1, precision: 0.5, recall: 1 });
    assert.deepEqual(awayPrimary, {
      labeled: 3, unlabeled: 1, correct: 1, wrong: 1, abstained: 1, unscoredAssignments: 0,
      precision: 0.5, recall: 1 / 3, coverage: 2 / 3,
    });
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test("an ambiguous crossing loses association recall but does not transfer a jersey", () => {
  const { association, awayPrimary } = evaluateBurstIdentity([[
    frame(0, "profile", player("a", 0.31, { read: "14" }), player("b", 0.51)),
    frame(100, "away", player("b", 0.39, { jersey: "28" }), player("a", 0.43)),
  ]]);
  assert.equal(association.possible, 2);
  assert.equal(association.predicted, 0);
  assert.equal(association.recall, 0);
  assert.equal(awayPrimary.abstained, 1);
  assert.equal(awayPrimary.wrong, 0);
});

test("invalid or unordered replay records cannot be mistaken for results", () => {
  assert.throws(() => evaluateBurstIdentity([[frame(100, "away"), frame(0, "away")]]), /ordered/);
  assert.throws(() => evaluateBurstIdentity([[frame(0, "away", player("a", 0.9)), frame(100, "away")]]), /normalized box/);
});
