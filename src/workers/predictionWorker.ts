import { affinity, buildIndex, predict } from "../learning/engine";
import { combinePrediction } from "../learning/ranking";
import type { PredictionRequest, Results } from "../learning/predictions";

self.onmessage = ({ data }: MessageEvent<PredictionRequest>) => {
  try {
    const { model, history, samples, burst } = data;
    const index = buildIndex(history);
    const results: Results = new Map();
    for (const sample of samples) {
      const similar = affinity(index, sample.features);
      const learned = model && predict(model.model, sample.features);
      if (!learned && !similar) continue;
      results.set(sample.photoId, {
        prediction: combinePrediction(model?.id ?? "historical-v1", learned, similar,
          burst && !!sample.burstId),
        history: similar,
      });
    }
    self.postMessage(results);
  } catch (error) {
    self.postMessage({ error: String(error) });
  }
};
