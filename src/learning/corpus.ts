import type { PhotoRecord } from "../types";
import { resolveCaptureTime } from "../lib/captureTime";
import type { CullingDecision, HistoricalObservation, PhotoFeatures, TrainingSample } from "./contracts";
import { applyLabels } from "./decisions";
import {
  ENCODER_ID,
  FEATURE_VERSION,
  LEGACY_FEATURE_VERSION,
  migratePhotoFeatures,
  numericalFeatures,
  PREPROCESSING_VERSION,
} from "./features";
import type { LibraryEntry } from "./library";
import type { PersonalModel } from "./registry";
import type { ReviewItem } from "./ranking";

export interface Frame {
  gameId: string;
  photoId: string;
  burstId?: string;
  capturedAt: number;
  stage: string;
  team: string;
  rink?: string;
  baseline: number;
  suggested: boolean;
  frozenScore?: number;
  frozenModel?: string;
  frozenAt?: string;
  frozenStrength?: number;
  frozenBlend?: string;
}

export interface Visit {
  gameId: string;
  photoId: string;
  started: number;
  duration: number;
  sampling?: ReviewItem;
}

export type Keeper = HistoricalObservation & { thumbnail: Uint8Array };

export const gameKey = (p: PhotoRecord) => p.learningGameId ?? p.sessionId;
export const pendingKey = (p: PhotoRecord) => `pending:${p.learningKey ?? `${p.sessionId}:${p.id}`}`;
export const burstKey = (p: PhotoRecord) => p.burstSize > 1 ? `${gameKey(p)}:${p.burstId}` : undefined;
const compatible = (f?: PhotoFeatures): f is PhotoFeatures =>
  (f?.featureVersion === FEATURE_VERSION || f?.featureVersion === LEGACY_FEATURE_VERSION) &&
  f.encoderId === ENCODER_ID &&
  f.preprocessingVersion === PREPROCESSING_VERSION;

export function frameEntries(
  p: PhotoRecord, team: string, existing: Corpus, rink?: string,
): LibraryEntry[] {
  if (!p.learningId || !p.layer1) return [];
  const id = p.learningId;
  const previous = existing.frames.get(id);
  const gameId = previous?.gameId ?? gameKey(p);
  const frame: Frame = {
    ...previous, gameId, photoId: id,
    burstId: p.burstSize > 1 ? `${gameId}:${p.burstId}` : undefined,
    capturedAt: resolveCaptureTime(p).timestampMs ?? 0,
    stage: p.stageStatus, team: previous?.team ?? team, rink: rink || previous?.rink,
    baseline: previous?.baseline ?? p.personalization?.baselineScore ?? p.finalScore,
    suggested: previous?.suggested ?? (p.selectedForGame && p.operatorDecision === "auto"),
  };
  const cached = existing.features.get(id);
  const features = numericalFeatures(p);
  features.photoId = id;
  if (compatible(cached)) {
    features.fullFrameEmbedding = cached.fullFrameEmbedding;
    features.playerEmbedding = cached.playerEmbedding;
    features.provenance.playerCropAvailable = cached.provenance.playerCropAvailable;
    features.provenance.editedDerivative = cached.provenance.editedDerivative;
  }
  return [
    { kind: "games", gameId, id, data: frame },
    { kind: "features", gameId, id, data: features },
    { kind: "snapshots", gameId, id: pendingKey(p), data: id },
  ];
}

export class Corpus {
  frames = new Map<string, Frame>();
  features = new Map<string, PhotoFeatures>();
  keepers = new Map<string, Keeper>();
  events: CullingDecision[] = [];
  models: PersonalModel[] = [];
  aliases = new Map<string, string>();
  visits: Visit[] = [];
  reviews = new Map<string, ReviewItem[]>();
  completed = new Set<string>();
  duplicates = 0;

  constructor(entries: LibraryEntry[] = []) {
    for (const { kind, id, data, gameId } of entries) {
      if (kind === "games") this.frames.set(id, data as Frame);
      if (kind === "historical") this.keepers.set(id, data as Keeper);
      if (kind === "features") this.features.set(id, migratePhotoFeatures(data as PhotoFeatures));
      if (kind === "decisions") this.events.push(data as CullingDecision);
      if (kind === "models") this.models.push(data as PersonalModel);
      if (kind !== "snapshots") continue;
      if (id.startsWith("pending:")) this.aliases.set(id, String(data));
      if (id.startsWith("visit:")) this.visits.push(data as Visit);
      if (id.startsWith("review:") && gameId) this.reviews.set(gameId, data as ReviewItem[]);
      if (id.startsWith("completed:") && gameId) this.completed.add(gameId);
      if (id === "duplicates") this.duplicates = Number(data);
    }
    this.models.sort((a, b) => b.createdAt.localeCompare(a.createdAt));
  }

  resolve = (id: string) => this.aliases.get(id) ?? id;

  decisions() {
    return this.events.map((event) => {
      const photoId = this.resolve(event.photoId);
      const frame = this.frames.get(photoId);
      return {
        ...event, photoId, gameId: frame?.gameId ?? event.gameId,
        burstId: frame ? frame.burstId : event.burstId,
        preferredOver: event.preferredOver?.map(this.resolve),
      };
    });
  }

  samples() {
    const rows = new Map<string, TrainingSample>();
    for (const [id, features] of this.features) {
      if (!compatible(features)) continue;
      const frame = this.frames.get(id);
      if (frame) rows.set(id, { ...frame, features, weight: 1 });
    }
    for (const keeper of this.keepers.values()) {
      // A linked export and its original must never land in different folds.
      const id = keeper.originalPhotoId ?? keeper.photoId;
      const features = this.features.get(id);
      if (!compatible(features)) continue;
      const row = rows.get(id);
      if (row?.historical && id !== keeper.photoId) continue;
      rows.set(id, {
        gameId: keeper.gameId, photoId: id, features, ...row,
        historical: true, editorial: 1,
        weight: keeper.source === "retained_original" || keeper.originalPhotoId ? 0.65 : 0.25,
      });
    }
    const sorted = [...rows.values()].sort((a, b) => a.photoId.localeCompare(b.photoId));
    return applyLabels(sorted, this.decisions());
  }

  trainingSet() {
    return this.samples().filter((s) => this.completed.has(s.gameId) ||
      (s.historical && !this.frames.has(s.photoId)));
  }
}

/** Prioritize feedback and the tails of the funnel, not just the finalists. */
export function extractionQueue(photos: PhotoRecord[], corpus: Corpus, gate: number, random = Math.random) {
  const decisions = new Set(corpus.decisions().flatMap((d) => [d.photoId, ...d.preferredOver ?? []]));
  const priority: PhotoRecord[] = [];
  const alternatives: PhotoRecord[] = [];
  const samples = new Map<string, PhotoRecord[]>();
  const counts = new Map<string, number>();
  for (const p of photos) {
    if (!p.learningId || !p.layer1) continue;
    const cached = corpus.features.get(p.learningId);
    if (compatible(cached) && cached.fullFrameEmbedding) continue;
    if (decisions.has(p.learningId) || p.layer3 || p.selectedForGame ||
      Math.abs(p.sharpnessSubScore - gate) <= 3) {
      priority.push(p);
    } else if (p.burstSize > 1 && !p.isBurstLeader) {
      alternatives.push(p);
    } else {
      const stage = p.stageStatus;
      const group = samples.get(stage) ?? [];
      const n = (counts.get(stage) ?? 0) + 1;
      counts.set(stage, n);
      const i = group.length < 25 ? group.length : Math.floor(random() * n);
      if (i < 25) group[i] = p;
      samples.set(stage, group);
    }
  }
  return [...priority, ...[...samples.values()].flat(), ...alternatives];
}
