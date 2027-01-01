import { describe, expect, it } from "vitest";
import { Corpus, extractionQueue, frameEntries, pendingKey } from "../src/learning/corpus";
import { captureDecisions } from "../src/learning/decisions";
import { train } from "../src/learning/engine";
import { numericalFeatures } from "../src/learning/features";
import { BLEND_VERSION, combinePrediction, DEFAULT_BUDGET, reviewQueue } from "../src/learning/ranking";
import { changeStatus, compatible, fingerprint, type PersonalModel } from "../src/learning/registry";
import { decisionEdit, EMPTY_OPERATOR_HISTORY, recordEdits, undoEdits } from "../src/lib/operatorEdits";
import { clearAnalysis } from "../src/lib/photoAnalysis";
import { buildInitialPhotoRecord } from "../src/pipeline/pipelineController";
import type { PhotoRecord } from "../src/types";

function frame(i: number): PhotoRecord {
  const id = `local-${i}`;
  return {
    ...buildInitialPhotoRecord({
      id, stemKey: id, fileName: `${id}.jpg`, relativePath: id, fileSize: 100_000, lastModified: i,
    }, "game"),
    learningKey: `temporary-${i}`, learningId: `image-${i}`, stageStatus: "burst_duplicate",
    burstId: `burst-${i >> 1}`, burstSize: 2, isBurstLeader: i % 2 === 0,
    layer1: { width: 640, height: 480,
      opticalMotionScore: 20, exposureScore: 60, technicalQuality: i,
      dHashHex: "", dominantSwatchHex: "" },
  };
}

describe("cross-session learning", () => {
  it("reconciles recorded decisions when capture burst membership changes", () => {
    const photo = frame(5);
    const original = new Corpus(frameEntries(photo, "team", new Corpus()));
    const step = recordEdits(EMPTY_OPERATOR_HISTORY, () => photo, "Pick", [decisionEdit(photo, "pick")])!;
    const [event] = captureDecisions(step, "apply", () => ({
      photoId: photo.learningId!, gameId: "game", burstId: `game:${photo.burstId}`,
      context: { pipelineVersion: "test", surface: "gallery", automaticallySelected: false },
    }));
    original.events.push(event);
    const regrouped = { ...photo, burstId: "burst-new", burstSize: 2 };
    const entries = frameEntries(regrouped, "team", original);
    const updated = new Corpus(entries);
    updated.events.push(event);
    expect(updated.decisions()[0]).toMatchObject({ photoId: photo.learningId, burstId: "game:burst-new" });
    const singleton = new Corpus(frameEntries({ ...photo, burstSize: 1 }, "team", updated));
    singleton.events.push(event);
    expect(singleton.decisions()[0]!.burstId).toBeUndefined();
  });

  it("resolves pre-analysis decisions, keeps observations across reset, and replays reversal after indexing", () => {
    const photo = frame(5);
    const before = { ...clearAnalysis(photo), learningId: undefined };
    const step = recordEdits(EMPTY_OPERATOR_HISTORY, () => before, "Pick", [decisionEdit(before, "pick")])!;
    const [pick] = captureDecisions(step, "apply", () => ({
      photoId: pendingKey(before), gameId: "game",
      context: { pipelineVersion: "test", surface: "gallery", automaticallySelected: false },
    }));
    const entries = frameEntries(photo, "team", new Corpus());
    entries.push({ kind: "decisions", id: pick.id, gameId: pick.gameId, data: pick });
    expect(new Corpus(entries).samples()[0].editorial).toBe(1);
    expect(new Corpus(entries).trainingSet()).toEqual([]);
    entries.push({ kind: "snapshots", id: "completed:game", gameId: "game", data: pick.timestamp });
    expect(new Corpus(entries).trainingSet()[0].editorial).toBe(1);
    expect(frameEntries(clearAnalysis(photo), "team", new Corpus(entries))).toEqual([]);
    const [undo] = captureDecisions(undoEdits(step.history)!, "undo", () => undefined);
    entries.push({ kind: "decisions", id: undo.id, gameId: undo.gameId, data: undo });
    const relocated = { ...photo, sessionId: "other", id: "renamed", learningKey: "new" };
    const reimported = new Corpus([...entries, ...frameEntries(relocated, "team", new Corpus(entries))]);
    expect(reimported.events).toHaveLength(2);
    expect(reimported.samples()).toHaveLength(1);
    expect(reimported.samples()[0].editorial).toBeUndefined();
  });

  it("excludes incompatible cached vectors and resolves exports to one keeper without technical supervision", () => {
    const photo = frame(2);
    const entries = frameEntries(photo, "team", new Corpus());
    const data = numericalFeatures(frame(6));
    data.photoId = "export";
    entries.push(
      { kind: "features", id: "export", data },
      { kind: "historical", id: "export", data: {
        originalPhotoId: photo.learningId, photoId: "export", gameId: "album", source: "edited_export",
      } },
    );
    const corpus = new Corpus(entries);
    expect(corpus.samples()).toHaveLength(1);
    expect(corpus.samples()[0]).toMatchObject({ photoId: "image-2", historical: true, editorial: 1, gameId: "game" });
    expect(corpus.samples()[0].technical).toBeUndefined();
    corpus.features.get("image-2")!.encoderId = "obsolete";
    expect(corpus.samples()).toEqual([]);
    expect(extractionQueue([photo], corpus, 44)).toEqual([photo]);
  });

  it("reverses promotion only with compatible weights; fingerprints include features and labels", async () => {
    const corpus = new Corpus([frame(0), frame(1)].flatMap((p) => frameEntries(p, "team", new Corpus())));
    const rows = corpus.samples().map((row, editorial) => ({ ...row, editorial }));
    const signal = new AbortController().signal;
    const hash = await fingerprint(rows, signal);
    expect(await fingerprint(structuredClone(rows), signal)).toBe(hash);
    const first: PersonalModel = {
      id: "a", createdAt: new Date(0).toISOString(), status: "active", model: train(rows, "numerical", 5),
      featureVersion: rows[0].features.featureVersion, encoderId: rows[0].features.encoderId,
      datasetFingerprint: hash, algorithm: "numerical", algorithmVersion: `linear-v1/${BLEND_VERSION}`,
      split: "game", trainingGames: ["game"], evaluationGames: [], metrics: {}, parameters: { seed: 5 },
      positiveCount: 1, negativeCount: 1, pairwiseCount: 0,
    };
    const second = { ...first, id: "b", status: "candidate" as const };
    const promoted = changeStatus([first, second], "b", "active");
    expect(promoted.map((m) => m.status)).toEqual(["retired", "active"]);
    expect(changeStatus(promoted, "a", "active").map((m) => m.status)).toEqual(["active", "retired"]);
    expect(compatible({ ...first, encoderId: "wrong" })).toBe(false);
    rows[0].editorial = 1;
    expect(await fingerprint(rows, signal)).not.toBe(hash);
    rows[0].editorial = 0;
    rows[0].features.numericalFeatures[0] += 1;
    expect(await fingerprint(rows, signal)).not.toBe(hash);
  });

  it("samples an independent rejected audit first and never penalizes low historical similarity", () => {
    const photos = Array.from({ length: 80 }, (_, i) => frame(i));
    const items = reviewQueue(photos, DEFAULT_BUDGET, () => 0.2);
    expect(items.filter((i) => i.strategy === "audit")).toHaveLength(10);
    expect(items[0].probability).toBe(10 / 80);
    expect(new Set(items.map((item) => item.photoId)).size).toBe(items.length);
    expect(items.map((i) => i.order)).toEqual(items.map((_, i) => i + 1));
    expect(combinePrediction("history", undefined, {
      fullFrameSimilarity: -0.1, nearestExamples: [], novelty: 1, confidence: 1, support: 1,
    }, false).contribution).toBe(0);
  });
});
