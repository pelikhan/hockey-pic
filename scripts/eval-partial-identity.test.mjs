import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";

test("eval-partial-identity --synthetic runs cleanly and writes privacy-safe JSON", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "hockey-partial-eval-"));
  const outJson = path.join(tmp, "report.json");
  try {
    const stdout = execFileSync(
      process.execPath,
      [
        path.resolve("scripts/eval-partial-identity.mjs"),
        "--synthetic",
        "--json",
        outJson,
      ],
      { encoding: "utf8", timeout: 60_000 },
    );

    assert.match(stdout, /# Partial-Identity Synthetic Benchmark/);
    assert.match(stdout, /100\.0%/);

    const raw = readFileSync(outJson, "utf8");
    const report = JSON.parse(raw);
    assert.equal(report.synthetic.suite1PartialDigits.candidateRecall, 1);
    assert.equal(report.synthetic.suite1PartialDigits.uniquePrecision, 1);
    assert.equal(report.synthetic.suite2Nameplate.top1Accuracy, 1);
    assert.equal(report.synthetic.suite2Nameplate.privacyGuardedRate, 1);
    assert.equal(report.synthetic.suite3StrDecoders.ctcCleanAccuracy, 1);
    assert.equal(report.synthetic.suite3StrDecoders.slotCleanAccuracy, 1);
    assert.equal(report.synthetic.suite3StrDecoders.slotPartialPatternAccuracy, 1);
    assert.equal(report.synthetic.suite3StrDecoders.outOfRosterRejectRate, 1);
    assert.equal(report.synthetic.suite4AllDifferent.deducibleAccuracy, 1);
    assert.equal(report.synthetic.suite4AllDifferent.falsePositives, 0);
    assert.equal(report.synthetic.suite6PromptParser.passed, true);

    // Every synthetic occlusion tier must have zero false positives and non-negative recall lift.
    for (const row of report.synthetic.suite5BurstCurve) {
      assert.equal(row.newFalsePositives, 0);
      assert.ok(row.recallLiftPp >= 0);
    }

    // No local filesystem paths leaked into serialized report.
    assert.ok(!raw.includes("/Users/"));
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
