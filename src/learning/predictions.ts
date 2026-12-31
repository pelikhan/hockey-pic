import type { HistoricalAffinity, PersonalizedPrediction, TrainingSample } from "./contracts";
import type { PersonalModel } from "./registry";

export interface PredictionRequest {
  samples: TrainingSample[];
  history: TrainingSample[];
  model?: PersonalModel;
  burst: boolean;
}

export interface Result {
  prediction: PersonalizedPrediction;
  history?: HistoricalAffinity;
}

export type Results = Map<string, Result>;

export async function predictGame(request: PredictionRequest, signal: AbortSignal) {
  signal.throwIfAborted();
  const worker = new Worker(new URL("../workers/predictionWorker.ts", import.meta.url), { type: "module" });
  let cancel: () => void;
  try {
    return await new Promise<Results>((resolve, reject) => {
      cancel = () => reject(signal.reason);
      signal.addEventListener("abort", cancel, { once: true });
      worker.onerror = (event) => reject(new Error(event.message));
      worker.onmessage = ({ data }: MessageEvent<Results | { error: string }>) => {
        if ("error" in data) reject(new Error(data.error));
        else resolve(data);
      };
      worker.postMessage(request);
    });
  } finally {
    signal.removeEventListener("abort", cancel!);
    worker.terminate();
  }
}
