import { train, type TrainingRequest } from "../learning/engine";
import { evaluate } from "../learning/evaluate";

self.onmessage = ({ data }: MessageEvent<TrainingRequest>) => {
  try {
    const { samples, variant, seed, split } = data;
    self.postMessage({ progress: 0 });
    const evaluation = evaluate(samples, split, seed);
    const model = train(samples, variant, seed, (fraction) => {
      self.postMessage({ progress: 0.75 + fraction * 0.25 });
    });
    self.postMessage({ model, evaluation });
  } catch (error) {
    self.postMessage({ error: error instanceof Error ? error.message : String(error) });
  }
};
