import { mkdtempSync, mkdirSync, readFileSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { test } from "node:test";
import assert from "node:assert/strict";

test("reports descriptive results without labels and metrics only for annotated boundaries", () => {
  const tmp = mkdtempSync(path.join(tmpdir(), "hockey-burst-test-"));
  try {
    const game = path.join(tmp, "game"), output = path.join(tmp, "results");
    mkdirSync(game);
    const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 0xaa, 0xff, 0xd9]);
    for (let i = 1; i <= 3; i++) {
      const file = path.join(game, `IMG_000${i}.JPG`);
      writeFileSync(file, jpeg);
      utimesSync(file, 1700000000 + (i - 1) * 2, 1700000000 + (i - 1) * 2);
    }
    const script = fileURLToPath(new URL("./eval-burst-timestamps.mjs", import.meta.url));
    const run = (...args) => spawnSync(process.execPath, [script, "--dir", game, ...args], { encoding: "utf8" });
    const descriptive = run();
    assert.equal(descriptive.status, 0, descriptive.stderr);
    const result = JSON.parse(descriptive.stdout);
    assert.equal(result.photoCount, 3);
    assert.equal(result.policies.timestamp.boundaryMetrics, null);
    assert.equal(descriptive.stdout.includes(game), false);

    const labels = path.join(tmp, "labels.json");
    writeFileSync(labels, JSON.stringify([
      { previous: "IMG_0001.JPG", current: "IMG_0002.JPG", sameBurst: false },
      { previous: "IMG_0002.JPG", current: "IMG_0003.JPG", sameBurst: false },
    ]));
    const annotated = run("--labels", labels, "--out", output);
    assert.equal(annotated.status, 0, annotated.stderr);
    const evaluated = JSON.parse(readFileSync(path.join(output, "burst-timestamps.json"), "utf8"));
    assert.equal(evaluated.policies.timestamp.boundaryMetrics.recall, 1);
    assert.equal(evaluated.policies.timestamp.pairMetrics.exactBurstReconstructionRate, 1);
    assert.equal(run("--out", output).status, 1);

    writeFileSync(labels, JSON.stringify([
      { previous: "IMG_0001.JPG", current: "IMG_0002.JPG", sameBurst: true, source: "visual" },
      { previous: "IMG_0002.JPG", current: "IMG_0003.JPG", sameBurst: true, source: "visual" },
    ]));
    const swept = run("--compare", "timestamp", "--gaps", "2500", "--labels", labels);
    assert.equal(swept.status, 0, swept.stderr);
    const sweep = JSON.parse(swept.stdout);
    assert.equal(sweep.policies.timestamp.pairMetrics.framePairRecall, 0);
    assert.equal(sweep.policies["timestamp@2500"].pairMetrics.exactBurstReconstructionRate, 1);
    assert.equal(sweep.policies["timestamp@2500"].strata["labelSource:visual"].count, 2);
    assert.equal(sweep.policies["timestamp@2500"].strata["interval:1001-2000"].falseSplitRate, 0);
    assert.equal(run("--gaps", "0").status, 1);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});
