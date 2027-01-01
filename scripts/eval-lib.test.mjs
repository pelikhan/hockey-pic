import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import {
  collectImageFiles,
  formatMarkdownTable,
  loadEvalLabelsFromDir,
  mean,
  median,
  parseCliArgs,
  pearsonCorrelation,
  quantile,
  readExifEvalLabel,
  registerSrcTsHooks,
  stratifiedSample,
} from "./eval-lib.mjs";

test("collectImageFiles skips hidden and AppleDouble files and sorts deterministically", () => {
  const tmp = mkdtempSync(path.join(os.tmpdir(), "hockey-eval-test-"));
  try {
    mkdirSync(path.join(tmp, "gameA"));
    mkdirSync(path.join(tmp, "gameB"));
    mkdirSync(path.join(tmp, ".hidden"));
    writeFileSync(path.join(tmp, "gameB", "b1.JPG"), "x");
    writeFileSync(path.join(tmp, "gameA", "a2.jpeg"), "x");
    writeFileSync(path.join(tmp, "gameA", "a1.jpg"), "x");
    writeFileSync(path.join(tmp, "gameA", "._a1.jpg"), "x");
    writeFileSync(path.join(tmp, "gameA", "notes.txt"), "x");
    writeFileSync(path.join(tmp, ".hidden", "secret.jpg"), "x");

    const files = collectImageFiles(tmp).map((f) => path.relative(tmp, f));
    assert.deepEqual(files, [
      path.join("gameA", "a1.jpg"),
      path.join("gameA", "a2.jpeg"),
      path.join("gameB", "b1.JPG"),
    ]);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

test("stratifiedSample balances across subdirectories deterministically", () => {
  const root = "/virtual/photos";
  const files = [
    ...Array.from({ length: 10 }, (_, i) => path.join(root, "game1", `img_${i}.jpg`)),
    ...Array.from({ length: 10 }, (_, i) => path.join(root, "game2", `img_${i}.jpg`)),
    ...Array.from({ length: 2 }, (_, i) => path.join(root, "game3", `img_${i}.jpg`)),
  ];
  const sample = stratifiedSample(files, 8, root);
  assert.equal(sample.length, 8);
  const counts = { game1: 0, game2: 0, game3: 0 };
  for (const f of sample) {
    const group = path.relative(root, f).split(path.sep)[0];
    counts[group]++;
  }
  assert.deepEqual(counts, { game1: 3, game2: 3, game3: 2 });
  assert.deepEqual(sample, stratifiedSample(files, 8, root));
});

test("statistics and table helpers compute expected values", () => {
  assert.equal(median([10, 2, 8, 4]), 6);
  assert.equal(quantile([0, 10, 20, 30, 40], 0.25), 10);
  assert.equal(mean([2, 4, 6, Number.NaN]), 4);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3, 4], [2, 4, 6, 8]) - 1) < 1e-12);
  assert.ok(Math.abs(pearsonCorrelation([1, 2, 3, 4], [8, 6, 4, 2]) + 1) < 1e-12);
  assert.equal(pearsonCorrelation([1, 1, 1], [1, 2, 3]), null);

  const table = formatMarkdownTable(["Model", "Score"], [["RTMO-l", "62.9"]]);
  assert.equal(
    table,
    "| Model | Score |\n| --- | --- |\n| RTMO-l | 62.9 |",
  );
});

test("parseCliArgs parses value flags, equals flags, and boolean flags", () => {
  const args = parseCliArgs(
    ["--dir", "/tmp/x", "--limit=50", "--siglip", "--models", "a,b"],
    { limit: "120", siglip: false },
  );
  assert.equal(args.dir, "/tmp/x");
  assert.equal(args.limit, "50");
  assert.equal(args.siglip, true);
  assert.equal(args.models, "a,b");
});

test("registerSrcTsHooks loads live TypeScript modules from src/lib", async () => {
  registerSrcTsHooks();
  const vitpose = await import("../src/lib/vitposeRefinement.ts");
  const pose = await import("../src/lib/poseScoring.ts");
  const ranker = await import("../src/lib/portfolioRanker.ts");
  assert.equal(typeof vitpose.mergeRefinedKeypoints, "function");
  assert.equal(typeof pose.postProcessRtmoPoseOutput, "function");
  assert.equal(typeof pose.postProcessYolo26End2EndPoseOutput, "function");
  assert.equal(typeof ranker.computePeakMomentScore, "function");
});

test("off-balance evaluation separates raw pose recall from safety-screened matches", async () => {
  const { summarize } = await import("./eval-off-balance.mjs");
  const sample = (label, foul, lossOfControl = 85) => ({
    label,
    photo: {
      layer2: {
        playerCount: 1, playerSharpnessScore: 85,
        candidatePoses: [{
          box: { x1: 0.1, y1: 0.2, x2: 0.8, y2: 0.6 }, score: 0.9,
          offBalance: { kind: "fall", score: 85, possibleContact: false },
        }],
      },
      layer3: { actions: [], siglipMoments: { offBalance: { lossOfControl, injury: 3, foul } } },
    },
  });
  const rows = [sample("off_balance", 5), sample("unsafe", 85), sample("controlled", 5, 12), sample(undefined, 80)];
  const raw = summarize(rows, true);
  assert.equal(raw.matches, null);
  assert.equal(raw.gates, null);
  assert.equal(raw.siglipStats, null);
  assert.equal(raw.labeled.unsafeMatches, 1);
  assert.equal(raw.labeled.precision, 1 / 3);
  const screened = summarize(rows, false);
  assert.equal(screened.matches.fall, 2);
  assert.equal(screened.withheld, 1);
  assert.equal(screened.gates.candidateFoulReview, 1);
  assert.equal(screened.gates.candidateLowLossOfControl, 1);
  assert.equal(screened.gates.matched, 2);
  assert.equal(screened.siglipStats.all.foulPass, 3);
  assert.equal(screened.labeled.unsafeMatches, 0);
  assert.equal(screened.labeled.precision, 1);
  assert.equal(screened.labeled.recall, 1);
});

test("off-balance labeled metrics break down misses and unsafe matches by framing and pose", async () => {
  const { summarize } = await import("./eval-off-balance.mjs");
  const sample = (label, framingType, foul, hasCue = true, lossOfControl = 85) => ({
    label,
    photo: {
      layer2: {
        playerCount: 1, playerSharpnessScore: 85, framingType,
        candidatePoses: hasCue ? [{
          box: { x1: 0.1, y1: 0.2, x2: 0.8, y2: 0.6 }, score: 0.9,
          offBalance: { kind: "fall", score: 85, possibleContact: false },
        }] : [],
      },
      layer3: { actions: [], siglipMoments: { offBalance: { lossOfControl, injury: 3, foul } } },
    },
  });
  const report = summarize([
    sample("off_balance", "whole_body", 5),
    sample("unsafe", "whole_body", 5),
    sample("controlled", "awkward_crop", 5),
    sample("off_balance", "awkward_crop", 5, false),
  ], false).labeled;

  assert.equal(report.byFraming.whole_body.unsafeMatches, 1);
  assert.equal(report.byFraming.whole_body.precision, 0.5);
  assert.equal(report.byFraming.awkward_crop.recall, 0);
  assert.equal(report.byPose.fall.falsePositives, 2);
  assert.equal(report.byPose.fall.unsafeMatches, 1);
  assert.equal(report.byPose.no_candidate.positives, 1);
  assert.equal(report.byPose.no_candidate.falsePositives, 0);
  assert.equal(report.byPose.no_candidate.recall, 0);
});

test("readExifEvalLabel and loadEvalLabelsFromDir extract EXIF labels from JPEGs", async () => {
  registerSrcTsHooks();
  const { createEvalLabel, writeEvalLabelToJpegBytes } = await import("../src/lib/evalLabels.ts");

  const minimalJpeg = new Uint8Array([
    0xff, 0xd8,
    0xff, 0xe0, 0x00, 0x10,
    0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00,
    0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3f, 0x00, 0xaa, 0xbb, 0xff, 0xd9,
  ]);

  const goodLabel = createEvalLabel("good", {
    rating: 5,
    tags: ["sharp_face", "peak_action"],
    jersey: "19",
    notes: "Clean action shot",
    updatedAt: "2026-04-02T10:00:00.000Z",
  });
  const badLabel = createEvalLabel("bad", {
    rating: 1,
    tags: ["blurry"],
    updatedAt: "2026-04-02T10:01:00.000Z",
  });

  const tmp = mkdtempSync(path.join(os.tmpdir(), "hockey-exif-labels-"));
  try {
    mkdirSync(path.join(tmp, "game1"));
    const goodPath = path.join(tmp, "game1", "IMG_0001.JPG");
    const badPath = path.join(tmp, "game1", "IMG_0002.JPG");
    const unlabeledPath = path.join(tmp, "game1", "IMG_0003.JPG");

    writeFileSync(goodPath, writeEvalLabelToJpegBytes(minimalJpeg, goodLabel).bytes);
    writeFileSync(badPath, writeEvalLabelToJpegBytes(minimalJpeg, badLabel).bytes);
    writeFileSync(unlabeledPath, minimalJpeg);

    // JPEG with >131 KB of APP2 segments containing decoy 0xFF 0xDA bytes before SOS
    const decoyChunk = new Uint8Array(65_000);
    decoyChunk[0] = 0xff;
    decoyChunk[1] = 0xe2;
    decoyChunk[2] = ((65_000 - 2) >> 8) & 0xff;
    decoyChunk[3] = (65_000 - 2) & 0xff;
    decoyChunk[100] = 0xff;
    decoyChunk[101] = 0xda;
    const largeHeaderJpeg = Buffer.concat([
      Buffer.from([0xff, 0xd8]),
      Buffer.from(decoyChunk),
      Buffer.from(decoyChunk),
      Buffer.from(decoyChunk),
      Buffer.from(minimalJpeg.subarray(2)),
    ]);
    const largeHeaderPath = path.join(tmp, "game1", "IMG_LARGE_HDR.JPG");
    writeFileSync(largeHeaderPath, writeEvalLabelToJpegBytes(new Uint8Array(largeHeaderJpeg), goodLabel).bytes);

    assert.deepEqual(await readExifEvalLabel(goodPath), goodLabel);
    assert.deepEqual(await readExifEvalLabel(badPath), badLabel);
    assert.equal(await readExifEvalLabel(unlabeledPath), null);
    assert.deepEqual(await readExifEvalLabel(largeHeaderPath), goodLabel);
    rmSync(largeHeaderPath);

    const loaded = await loadEvalLabelsFromDir(tmp);
    assert.equal(loaded.entries.length, 3);
    assert.equal(loaded.summary.total, 3);
    assert.equal(loaded.summary.labeled, 2);
    assert.equal(loaded.summary.unlabeled, 1);
    assert.deepEqual(loaded.summary.verdicts, { good: 1, bad: 1, maybe: 0 });
    assert.deepEqual(
      loaded.entries.map((r) => [r.relativePath, r.label?.verdict ?? null]),
      [
        ["game1/IMG_0001.JPG", "good"],
        ["game1/IMG_0002.JPG", "bad"],
        ["game1/IMG_0003.JPG", null],
      ],
    );
    assert.equal(loaded.labelsByRelPath.get("game1/IMG_0001.JPG")?.jersey, "19");

    // Verify CLI script end-to-end (privacy-safe Markdown + --json)
    const mdOut = execFileSync(process.execPath, ["scripts/read-eval-labels.mjs", "--dir", tmp], {
      encoding: "utf8",
    });
    assert.match(mdOut, /Total images\s*\|\s*3/);
    assert.match(mdOut, /Labeled \(EXIF\)\s*\|\s*2/);
    assert.ok(!mdOut.includes("IMG_0001.JPG"));

    const jsonOut = JSON.parse(
      execFileSync(process.execPath, ["scripts/read-eval-labels.mjs", "--dir", tmp, "--json"], {
        encoding: "utf8",
      }),
    );
    assert.equal(jsonOut.summary.labeled, 2);
    assert.equal(jsonOut.labels["game1/IMG_0001.JPG"].verdict, "good");
    assert.equal(jsonOut.labels["game1/IMG_0002.JPG"].tags[0], "blurry");
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
});

