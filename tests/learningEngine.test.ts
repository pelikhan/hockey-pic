import { afterEach, describe, expect, it, vi } from "vitest";
import type { PhotoFeatures, TrainingSample } from "../src/learning/contracts";
import { affinity, buildIndex, isLinearModel, predict, train, trainAsync } from "../src/learning/engine";

function features(photoId: string, quality: number, action: number): PhotoFeatures {
  return {
    photoId, featureVersion: "fixture", preprocessingVersion: "v1", encoderId: "demo",
    numericalFeatures: Float32Array.of(quality),
    missingFeatures: Uint8Array.of(0),
    fullFrameEmbedding: Float32Array.of(action, 1 - action),
    provenance: {
      poseAvailable: false, semanticModelAvailable: true, playerCropAvailable: false, editedDerivative: false,
    },
  };
}

function examples(): TrainingSample[] {
  return Array.from({ length: 64 }, (_, i) => {
    const photoId = `p${i}`, technical = i % 2, editorial = i % 4 < 2 ? 1 : 0;
    return {
      photoId, gameId: `g${Math.floor(i / 8)}`, technical, editorial, exceptional: 1 - editorial,
      features: features(photoId, technical, editorial), weight: 1,
    };
  });
}

describe("historical visual index", () => {
  it("uses compatible positives only, caps correlated support and clusters reproducibly", () => {
    const rows = examples().slice(0, 16);
    for (const row of rows) {
      row.historical = row.photoId !== "p0";
      row.editorial = row.photoId === "p8" ? 0 : 1;
      row.burstId = "one";
      row.features.fullFrameEmbedding = row.features.fullFrameEmbedding!.map(n => n * 10);
      row.features.playerEmbedding = Float32Array.of(0, 4);
    }
    const query = features("p1", 0, 1);
    query.playerEmbedding = Float32Array.of(0, 1);
    const index = buildIndex(rows);
    const match = affinity(index, query)!;
    expect(match).toMatchObject({ fullFrameSimilarity: 1, playerSimilarity: 1, support: 2, novelty: 0 });
    expect(match.nearestExamples).not.toContain("p0");
    expect(match.nearestExamples).not.toContain("p1");
    expect(match.nearestExamples).not.toContain("p8");
    expect(match).toEqual(affinity(buildIndex(rows.reverse()), query));
    const other = affinity(index, features("new", 1, 0))!;
    expect(other.playerSimilarity).toBeUndefined();
    expect(other.nearestCluster).not.toBe(match.nearestCluster);
    expect(affinity(index, { ...query, encoderId: "unrelated" })).toBeUndefined();
    expect(affinity(index, { ...query, fullFrameEmbedding: Float32Array.of(NaN, 0) })).toBeUndefined();
    expect(affinity(buildIndex(examples()), query)).toBeUndefined();
  });
});

describe("local regularized models", () => {
  it("learns independent signals and generalizes to unseen frames after a JSON round trip", () => {
    const progress: number[] = [];
    const rows = examples();
    const model = train(rows, "combined", 42, p => progress.push(p));
    const imported: unknown = JSON.parse(JSON.stringify(model));
    expect(isLinearModel(imported)).toBe(true);
    if (!isLinearModel(imported)) throw new Error("Invalid fixture model");
    expect(imported).toEqual(train(rows, "combined", 42));
    expect(progress[0]).toBe(0);
    expect(progress.at(-1)).toBe(1);
    expect(progress).toEqual([...progress].sort((a, b) => a - b));
    const good = predict(imported, features("unseen", 0.8, 0.2));
    const action = predict(imported, features("other", 0.2, 0.8));
    expect(good.technicalQuality).toBeGreaterThan(action.technicalQuality!);
    expect(good.editorialPreference).toBeLessThan(action.editorialPreference!);
    expect(good.exceptionalProbability).toBeGreaterThan(action.exceptionalProbability!);
    expect(good.burstPreference).toBeUndefined();
  });

  it("keeps ablations independent, ignores invalid channels and abstains without evidence", () => {
    const rows = examples();
    const query = features("new", 0.95, 0.05);
    const numerical = train(rows, "numerical", 1);
    const visual = train(rows, "visual", 1);
    const combined = train(rows, "combined", 1);
    expect(predict(numerical, query)).toEqual(predict(numerical, features("other", 0.95, 1)));
    expect(predict(visual, query)).toEqual(predict(visual, features("other", 0, 0.05)));
    const masked = { ...query, missingFeatures: Uint8Array.of(1) };
    expect(predict(numerical, masked)).toEqual({ confidence: 0 });
    expect(predict(combined, masked).confidence).toBeLessThan(predict(combined, query).confidence);
    expect(predict(combined, masked)).toEqual(predict(combined, { ...query, numericalFeatures: Float32Array.of(NaN) }));
    expect(predict(combined, { ...query, featureVersion: "obsolete" })).toEqual({ confidence: 0 });
    for (const vector of [[1], [0, 0], [Infinity, 1]]) {
      expect(predict(visual, { ...query, fullFrameEmbedding: Float32Array.from(vector) })).toEqual({ confidence: 0 });
    }
    const positives = rows.map(row => ({ ...row, historical: true, editorial: 1, technical: undefined, exceptional: undefined }));
    expect(predict(train(positives, "combined", 1), query)).toEqual({ confidence: 0 });
  });

  it("gives each burst equal total weight and treats ties and out-of-game comparisons separately", () => {
    function burst(gameId: string, preferred: number, length: number, tie = false): TrainingSample[] {
      const alternatives = Array.from({ length }, (_, i) => `other-${i}`);
      return ["winner", ...alternatives].map((photoId, i) => ({
        gameId, burstId: "same-local-id", photoId, weight: 1,
        features: features(photoId, 0, i ? 1 - preferred : preferred),
        pairs: i ? [] : alternatives.map(alternativePhotoId => ({ alternativePhotoId, tie, weight: 1 })),
      }));
    }
    const score = (rows: TrainingSample[]) => predict(train(rows, "visual", 5), features("query", 0, 1));
    const long = burst("a", 1, 80);
    expect(score(long).burstPreference).toBeGreaterThan(0.5);
    expect(score([...long, ...burst("b", 0, 1)]).burstPreference).toBeCloseTo(0.5);
    expect(score(burst("a", 1, 1, true)).burstPreference).toBeCloseTo(0.5);
    expect(score([long[0], burst("b", 0, 1)[1]]).burstPreference).toBeUndefined();
    expect(score(long).editorialPreference).toBeUndefined();
  });

  it("rejects malformed model imports before inference", () => {
    const model = train(examples(), "combined", 7);
    const head = model.heads.technicalQuality!;
    for (const invalid of [
      null, {}, { ...model, variant: "visual" }, { ...model, seed: Infinity },
      { ...model, layout: { ...model.layout, scale: [0] } },
      { ...model, layout: { ...model.layout, player: -1 } },
      { ...model, heads: { unknown: head } },
      { ...model, heads: { technicalQuality: { ...head, bias: NaN } } },
      { ...model, heads: { technicalQuality: { ...head, weights: [1] } } },
      { ...model, heads: { technicalQuality: { ...head, weights: head.weights.map(() => Infinity) } } },
    ]) expect(isLinearModel(invalid)).toBe(false);
  });
});

describe("training worker", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("does not start or bind a worker when importing the engine", async () => {
    const start = vi.fn();
    const scope = { onmessage: null };
    vi.stubGlobal("Worker", class { constructor() { start(); } });
    vi.stubGlobal("self", scope);
    vi.resetModules();
    await import("../src/learning/engine");
    expect(start).not.toHaveBeenCalled();
    expect(scope.onmessage).toBeNull();
  });

  it("cancels before dispatch or terminates an in-flight worker on abort", async () => {
    const terminate = vi.fn();
    const postMessage = vi.fn();
    vi.stubGlobal("Worker", class { terminate = terminate; postMessage = postMessage; });
    const controller = new AbortController();
    const pending = trainAsync([], "combined", 1, "game", controller.signal, vi.fn());
    controller.abort();
    await expect(pending).rejects.toMatchObject({ name: "AbortError" });
    await expect(trainAsync([], "combined", 1, "game", controller.signal, vi.fn()))
      .rejects.toMatchObject({ name: "AbortError" });
    expect(terminate).toHaveBeenCalledOnce();
    expect(postMessage).toHaveBeenCalledOnce();
  });

  it("evaluates held-out games but refits the final model on all labels", async () => {
    const postMessage = vi.fn();
    const scope = { postMessage, onmessage: vi.fn() };
    vi.stubGlobal("self", scope);
    await import("../src/workers/trainingWorker");
    const samples = examples();
    scope.onmessage({ data: { samples, variant: "combined", seed: 12, split: "game" } });
    const messages = postMessage.mock.calls.map(([data]) => data);
    expect(messages.at(-2)).toEqual({ progress: 1 });
    expect(messages.at(-1).evaluation.evaluationGames.length).toBeGreaterThan(0);
    expect(messages.at(-1).model).toEqual(train(samples, "combined", 12));
  });
});
