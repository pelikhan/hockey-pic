import type { HistoricalAffinity, PhotoFeatures, TrainingSample } from "./contracts";
import { dot, featureSpace, unit } from "./learningVectors";

interface Example {
  photoId: string;
  gameId: string;
  burstId?: string;
  frame: Float32Array;
  player?: Float32Array;
}

interface Gallery {
  examples: Example[];
  centers: Float32Array[];
}

function closest(centers: Float32Array[], frame: Float32Array) {
  let index = 0;
  let score = -Infinity;
  for (let i = 0; i < centers.length; i++) {
    const similarity = dot(centers[i], frame);
    if (similarity > score) {
      score = similarity;
      index = i;
    }
  }
  return { index, score };
}

// Bounded spherical k-means with deterministic farthest-point initialization.
// Fit prototypes on a systematic sample; nearest-example search stays exact.
function cluster(examples: Example[]) {
  const count = Math.min(512, examples.length);
  const frames = Array.from({ length: count }, (_, i) =>
    examples[Math.floor(i * examples.length / count)].frame);
  const centers = [frames[0]];
  const k = Math.min(8, Math.ceil(Math.sqrt(count)));
  while (centers.length < k) {
    let farthest: Float32Array | undefined;
    let lowest = 1 - 1e-6;
    for (const frame of frames) {
      const { score } = closest(centers, frame);
      if (score < lowest) {
        lowest = score;
        farthest = frame;
      }
    }
    if (!farthest) break;
    centers.push(farthest);
  }
  for (let pass = 0; pass < 8; pass++) {
    const sums = centers.map((center) => new Float32Array(center.length));
    for (const frame of frames) {
      const sum = sums[closest(centers, frame).index];
      for (let j = 0; j < frame.length; j++) sum[j] += frame[j];
    }
    sums.forEach((sum, i) => { centers[i] = unit(sum) ?? centers[i]; });
  }
  return centers;
}

export function buildIndex(samples: TrainingSample[]) {
  const index = new Map<string, Gallery>();
  const seen = new Set<string>();
  for (const { historical, features, photoId, gameId, burstId, editorial } of samples) {
    if (!historical || editorial === 0 || seen.has(photoId)) continue;
    const frame = unit(features.fullFrameEmbedding);
    if (!frame) continue;
    const key = `${featureSpace(features)}:${frame.length}`;
    const gallery = index.get(key) ?? { examples: [], centers: [] };
    gallery.examples.push({ photoId, gameId, burstId, frame, player: unit(features.playerEmbedding) });
    seen.add(photoId);
    index.set(key, gallery);
  }
  for (const gallery of index.values()) {
    gallery.examples.sort((a, b) => a.photoId < b.photoId ? -1 : a.photoId > b.photoId ? 1 : 0);
    gallery.centers = cluster(gallery.examples);
  }
  return index;
}

export function affinity(index: ReturnType<typeof buildIndex>, features: PhotoFeatures): HistoricalAffinity | undefined {
  const frame = unit(features.fullFrameEmbedding);
  if (!frame) return;
  const gallery = index.get(`${featureSpace(features)}:${frame.length}`);
  if (!gallery) return;
  const player = unit(features.playerEmbedding);
  const matches = [];
  for (const example of gallery.examples) {
    if (example.photoId === features.photoId) continue;
    const full = Math.max(0, Math.min(1, dot(example.frame, frame)));
    const crop = player && example.player?.length === player.length
      ? Math.max(0, Math.min(1, dot(example.player, player))) : undefined;
    matches.push({ example, full, crop, score: (full + (crop ?? full)) / 2 });
  }
  if (!matches.length) return;
  matches.sort((a, b) => b.score - a.score);

  const games = new Map<string, number>();
  const bursts = new Set<string>();
  const neighbors = [];
  for (const match of matches) {
    const { gameId, burstId, photoId } = match.example;
    const burst = JSON.stringify([gameId, burstId ?? photoId]);
    const count = games.get(gameId) ?? 0;
    if (bursts.has(burst) || count >= 2) continue;
    if (match.score < matches[0].score - 0.15) break;
    games.set(gameId, count + 1);
    bursts.add(burst);
    neighbors.push(match);
    if (neighbors.length === 5) break;
  }
  const crops = neighbors.flatMap(({ crop }) => crop ?? []);
  return {
    fullFrameSimilarity: neighbors.reduce((sum, match) => sum + match.full, 0) / neighbors.length,
    playerSimilarity: crops.length ? crops.reduce((a, b) => a + b, 0) / crops.length : undefined,
    nearestExamples: neighbors.map(({ example }) => example.photoId),
    nearestCluster: `cluster-${closest(gallery.centers, frame).index + 1}`,
    novelty: 1 - matches[0].score,
    support: neighbors.length,
    confidence: matches[0].score * Math.sqrt((games.size * neighbors.length) / 25),
  };
}
