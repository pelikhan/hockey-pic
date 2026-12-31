import type { PhotoFeatures } from "./contracts";

export function featureSpace(features: PhotoFeatures): string {
  return JSON.stringify([features.featureVersion, features.encoderId, features.preprocessingVersion]);
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let sum = 0;
  for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
  return sum;
}

export function unit(vector?: Float32Array): Float32Array | undefined {
  if (!vector?.length) return;
  const norm = Math.sqrt(dot(vector, vector));
  if (!Number.isFinite(norm) || !norm) return;
  return vector.map((value) => value / norm);
}
