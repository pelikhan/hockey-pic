import { test } from "node:test";
import assert from "node:assert/strict";
import { buildBoundaries } from "./burst-labels.mjs";

const pairs = [
  { previous: "a.jpg", current: "b.jpg", gapMs: 100 },
  { previous: "b.jpg", current: "c.jpg", gapMs: 400 },
  { previous: "c.jpg", current: "d.jpg", gapMs: 9000 },
  { previous: "d.jpg", current: "e.jpg", gapMs: 1500 },
];

test("merges visual labels with timing-only labels", () => {
  const boundaries = buildBoundaries(pairs, "# sheet 0\n1 S\n3 d\n", 120, 3000);
  assert.deepEqual(boundaries.map((b) => [b.sameBurst, b.source]), [
    [true, "physical"], [true, "visual"], [false, "physical"], [false, "visual"],
  ]);
});

test("requires every ambiguous pair unless partial", () => {
  assert.throws(() => buildBoundaries(pairs, "1 S\n", 120, 3000), /Pair 3/);
  assert.deepEqual(buildBoundaries(pairs, "1 S\n", 120, 3000, true).map((b) => b.current), ["b.jpg", "c.jpg", "d.jpg"]);
  assert.throws(() => buildBoundaries(pairs, "1 S\n1 D\n", 120, 3000), /Duplicate/);
  assert.throws(() => buildBoundaries(pairs, "9 S\n", 120, 3000), /outside/);
});
