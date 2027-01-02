import { groupCategoryLabel } from "../lib/groupInteraction";
import { operatorVerdict, VERDICT_LABELS } from "../lib/operatorEdits";
import { isPhotoBlurry, isProcessed, measuredPlayerSharpness } from "../lib/photoAnalysis";
import type { Layer2PoseAnalysis, PhotoRecord, SelectionReason } from "../types";
import { FUNNEL_LABELS, FUNNEL_STEPS, keptAt } from "./filterFunnel";
import {
  activeGroupSubjectCount,
  FACE_LABELS,
  formatPlayer,
  FRAMING_LABELS,
  photoMatchesGroupFilter,
  PLAYER_FOCUS_LABELS,
  POSE_ARCHETYPE_LABELS,
  primaryAction,
  resolvePhotoPlayer,
} from "./photoPresentation";

export interface CategoryStats {
  rows: Array<{ label: string; count: number }>;
  /** Photos with a value. Shares are relative to this, not to all photos. */
  measured: number;
  missing: number;
}

export interface HistogramBin {
  from: number;
  to: number;
  count: number;
  /** Photos of the bin that are in Best. */
  best: number;
}

export interface Histogram {
  bins: HistogramBin[];
  measured: number;
  missing: number;
  mean: number | null;
  median: number | null;
}

export interface RankBand {
  from: number;
  to: number;
  count: number;
  best: number;
  meanScore: number | null;
}

const SCORE_BINS = 20;
const MAX_RANK_BANDS = 20;
const TOP_ROWS = 10;

const SELECTION_LABELS: Record<SelectionReason, string> = {
  top_ranked: "Best: top ranked",
  player_quota_1: "Best: player's required photos",
  player_quota_2: "Best: player's extra photos",
  manual_pick: "Best: favorited",
  not_selected: "Not chosen",
  excluded_blurry: "Left out: blurry",
  excluded_review: "Left out: needs a check",
  excluded_wrong_team: "Left out: wrong team",
  excluded_manual: "Left out: excluded by you",
};

/** A pixel silhouette estimate can't tell how many players there are or how they stand. */
function measuredPose(photo: PhotoRecord): Layer2PoseAnalysis | null {
  return photo.layer2 && !photo.layer2.fallbackReason ? photo.layer2 : null;
}

/**
 * Counts photos per label. A null label means the value was not measured. Without
 * `order`, the most common labels come first and the rest are combined.
 */
export function countCategories(
  photos: readonly PhotoRecord[],
  labelOf: (photo: PhotoRecord) => string | null,
  order?: readonly string[],
): CategoryStats {
  const counts = new Map<string, number>(order?.map((label) => [label, 0]));
  let measured = 0;
  for (const photo of photos) {
    const label = labelOf(photo);
    if (label === null) continue;
    measured++;
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  let rows = [...counts].map(([label, count]) => ({ label, count }));
  if (!order) {
    rows.sort((a, b) => b.count - a.count || a.label.localeCompare(b.label));
    if (rows.length > TOP_ROWS) {
      const rest = rows.slice(TOP_ROWS - 1);
      rows = [
        ...rows.slice(0, TOP_ROWS - 1),
        { label: `${rest.length} others`, count: rest.reduce((sum, row) => sum + row.count, 0) },
      ];
    }
  }
  return { rows, measured, missing: photos.length - measured };
}

/** Bins 0 to 100 scores. Each bin includes its lower edge, and the last one includes 100. */
export function scoreHistogram(
  photos: readonly PhotoRecord[],
  scoreOf: (photo: PhotoRecord) => number | null | undefined,
): Histogram {
  const width = 100 / SCORE_BINS;
  const bins: HistogramBin[] = Array.from({ length: SCORE_BINS }, (_, i) => ({
    from: i * width, to: (i + 1) * width, count: 0, best: 0,
  }));
  const values: number[] = [];
  for (const photo of photos) {
    const score = scoreOf(photo);
    if (score == null || !Number.isFinite(score)) continue;
    const value = Math.max(0, Math.min(100, score));
    values.push(value);
    const bin = bins[Math.min(SCORE_BINS - 1, Math.floor(value / width))]!;
    bin.count++;
    if (photo.selectedForGame) bin.best++;
  }
  values.sort((a, b) => a - b);
  const middle = values.length >> 1;
  return {
    bins,
    measured: values.length,
    missing: photos.length - values.length,
    mean: values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : null,
    median: !values.length ? null
      : values.length % 2 ? values[middle]! : (values[middle - 1]! + values[middle]!) / 2,
  };
}

const isRanked = (photo: PhotoRecord) => photo.globalRank > 0 && photo.layer1 !== null;

/** Splits the ranking into equal bands. Games are ranked separately, so they share bands. */
export function rankBands(photos: readonly PhotoRecord[]): RankBand[] {
  const ranked = photos.filter(isRanked);
  const last = ranked.reduce((max, photo) => Math.max(max, photo.globalRank), 0);
  if (last === 0) return [];
  const size = Math.ceil(last / MAX_RANK_BANDS);
  const bands = Array.from({ length: Math.ceil(last / size) }, (_, i) => ({
    from: i * size + 1, to: Math.min(last, (i + 1) * size), count: 0, best: 0, total: 0,
  }));
  for (const photo of ranked) {
    const band = bands[Math.floor((photo.globalRank - 1) / size)]!;
    band.count++;
    band.total += photo.finalScore;
    if (photo.selectedForGame) band.best++;
  }
  return bands.map(({ total, ...band }) => ({
    ...band, meanScore: band.count ? total / band.count : null,
  }));
}

/** Labels a value by the first limit it does not exceed. */
function band(value: number | null, limits: ReadonlyArray<readonly [number, string]>): string | null {
  if (value === null || !Number.isFinite(value) || value <= 0) return null;
  return limits.find(([limit]) => value <= limit)![1];
}

const ISO_BANDS = [
  [400, "Up to 400"], [800, "401–800"], [1600, "801–1600"], [3200, "1601–3200"],
  [6400, "3201–6400"], [Infinity, "Over 6400"],
] as const;
// Cameras round shutter times, so the limits are slightly wider than the labels.
const SHUTTER_BANDS = [
  [1.02 / 2000, "1/2000 or faster"], [1.02 / 1000, "1/1000 to 1/2000"],
  [1.02 / 500, "1/500 to 1/1000"], [1.02 / 250, "1/250 to 1/500"], [Infinity, "Slower than 1/250"],
] as const;
const FOCAL_BANDS = [
  [35, "Up to 35 mm"], [70, "36–70 mm"], [135, "71–135 mm"], [200, "136–200 mm"],
  [Infinity, "Over 200 mm"],
] as const;
const labels = (bands: ReadonlyArray<readonly [number, string]>) => bands.map(([, label]) => label);

const PLAYER_COUNTS = ["No player", "1 player", "2 players", "3 or more"];
const SUBJECTS = ["One main player", "2 players together", "3 players together"];
const BURST_SIZES = ["Single photo", "2–3", "4–6", "7–12", "13 or more"];
const STARS = ["No stars", "1 star", "2 stars", "3 stars", "4 stars", "5 stars"];

/** Everything the Statistics dialog shows for `photos`. */
export function summarizePhotos(photos: readonly PhotoRecord[], minSharpnessGate: number) {
  const sharpness = countCategories(photos, (photo) => {
    if (photo.operatorBlurry || isPhotoBlurry(photo, minSharpnessGate)) return "Blurry";
    return measuredPlayerSharpness(photo) !== null || photo.layer2?.playerFocusQuality ? "Sharp enough" : null;
  }, ["Sharp enough", "Blurry"]);
  const interaction = (photo: PhotoRecord) => photoMatchesGroupFilter(photo, "groups_only");
  const reasons = Object.keys(SELECTION_LABELS) as SelectionReason[];

  return {
    total: photos.length,
    analyzed: photos.filter((photo) => photo.layer2).length,
    best: photos.filter((photo) => photo.selectedForGame).length,
    sharpness,
    focus: countCategories(photos, (photo) => {
      const quality = photo.layer2?.playerFocusQuality;
      return quality ? PLAYER_FOCUS_LABELS[quality] : null;
    }, Object.values(PLAYER_FOCUS_LABELS)),
    playerCount: countCategories(photos, (photo) => {
      const pose = measuredPose(photo);
      return pose ? PLAYER_COUNTS[Math.min(3, Math.max(0, pose.playerCount))]! : null;
    }, PLAYER_COUNTS),
    subjects: countCategories(photos, (photo) => {
      const pose = measuredPose(photo);
      if (!pose || pose.playerCount < 1) return null;
      return interaction(photo) ? SUBJECTS[Math.min(3, activeGroupSubjectCount(photo)) - 1]! : SUBJECTS[0]!;
    }, SUBJECTS),
    interactions: countCategories(photos.filter(interaction), (photo) =>
      groupCategoryLabel(photo.manualGroupCategory ?? photo.layer2!.groupInteraction!.primaryCategory)),
    framing: countCategories(photos, (photo) => {
      const pose = measuredPose(photo);
      return pose ? FRAMING_LABELS[pose.framingType] : null;
    }),
    pose: countCategories(photos, (photo) => {
      const archetype = measuredPose(photo)?.poseArchetype;
      return archetype && archetype !== "unknown" ? POSE_ARCHETYPE_LABELS[archetype] : null;
    }),
    face: countCategories(photos, (photo) => {
      const pose = measuredPose(photo);
      return pose ? FACE_LABELS[pose.faceOrientation] : null;
    }, Object.values(FACE_LABELS)),
    eyes: countCategories(photos, (photo) => {
      const pose = measuredPose(photo);
      return pose ? (pose.eyesVisible ? "Visible" : "Not visible") : null;
    }, ["Visible", "Not visible"]),
    jersey: countCategories(photos, (photo) => {
      const color = photo.layer2?.jerseyColor;
      return color ? (color === "white" ? "White" : "Dark / color") : null;
    }, ["White", "Dark / color"]),
    action: countCategories(photos, primaryAction),
    player: countCategories(photos, (photo) => {
      const player = resolvePhotoPlayer(photo);
      return player ? formatPlayer(player) : null;
    }),
    finalScore: scoreHistogram(photos, (photo) => (isRanked(photo) ? photo.finalScore : null)),
    scores: [
      { label: "Player sharpness", gate: minSharpnessGate, data: scoreHistogram(photos, measuredPlayerSharpness) },
      { label: "Face and eyes", data: scoreHistogram(photos, (p) => (p.layer2 ? p.faceEyeSubScore : null)) },
      { label: "Movement", data: scoreHistogram(photos, (p) => (p.layer2 ? p.movementSubScore : null)) },
      { label: "Framing", data: scoreHistogram(photos, (p) => (p.layer2 ? p.framingSubScore : null)) },
      { label: "Editorial", data: scoreHistogram(photos, (p) => (p.layer1 ? p.editorialSubScore : null)) },
      { label: "Action model", data: scoreHistogram(photos, (p) => p.layer3?.siglipActionScore) },
      { label: "Exposure", data: scoreHistogram(photos, (p) => p.layer1?.exposureScore) },
    ] as Array<{ label: string; gate?: number; data: Histogram }>,
    ranks: rankBands(photos),
    funnel: {
      rows: FUNNEL_STEPS.map((step) => ({
        label: FUNNEL_LABELS[step], count: photos.filter((photo) => keptAt(photo, step)).length,
      })),
      measured: photos.length,
      missing: 0,
    } satisfies CategoryStats,
    selection: countCategories(photos, (photo) => (isRanked(photo) ? SELECTION_LABELS[photo.selectionReason] : null),
      reasons.map((reason) => SELECTION_LABELS[reason])),
    burstSize: countCategories(photos, (photo) => {
      if (!isProcessed(photo)) return null;
      const size = photo.burstSize;
      return BURST_SIZES[size <= 1 ? 0 : size <= 3 ? 1 : size <= 6 ? 2 : size <= 12 ? 3 : 4]!;
    }, BURST_SIZES),
    decisions: countCategories(photos, (photo) => {
      const verdict = operatorVerdict(photo);
      return verdict === "auto" ? "No decision" : VERDICT_LABELS[verdict];
    }, ["No decision", VERDICT_LABELS.pick, VERDICT_LABELS.reject, VERDICT_LABELS.blurry, VERDICT_LABELS.wrong_team]),
    stars: countCategories(photos, (photo) => STARS[photo.starRating] ?? null, STARS),
    iso: countCategories(photos, (photo) => band(photo.exif.iso, ISO_BANDS), labels(ISO_BANDS)),
    shutter: countCategories(photos, (photo) => band(photo.exif.exposureTimeSec, SHUTTER_BANDS), labels(SHUTTER_BANDS)),
    focalLength: countCategories(photos, (photo) => band(photo.exif.focalLengthMm, FOCAL_BANDS), labels(FOCAL_BANDS)),
  };
}

/** Ranks from 1, where equal values share their average rank. */
function averageRanks(values: readonly number[]): number[] {
  const order = values.map((_, i) => i).sort((a, b) => values[a]! - values[b]!);
  const ranks = new Array<number>(values.length);
  for (let start = 0; start < order.length;) {
    let end = start;
    while (end < order.length && values[order[end]!] === values[order[start]!]) end++;
    for (let i = start; i < end; i++) ranks[order[i]!] = (start + end + 1) / 2;
    start = end;
  }
  return ranks;
}

/** Spearman correlation from -1 to 1, or null when there is nothing to compare. */
export function rankCorrelation(a: readonly number[], b: readonly number[]): number | null {
  if (a.length < 3) return null;
  const x = averageRanks(a);
  const y = averageRanks(b);
  const mean = (a.length + 1) / 2;
  let xy = 0, xx = 0, yy = 0;
  for (let i = 0; i < x.length; i++) {
    xy += (x[i]! - mean) * (y[i]! - mean);
    xx += (x[i]! - mean) ** 2;
    yy += (y[i]! - mean) ** 2;
  }
  return xx && yy ? xy / Math.sqrt(xx * yy) : null;
}

export interface ScoreEffect {
  label: string;
  bestMean: number | null;
  otherMean: number | null;
  /** How closely the final score follows this score. */
  correlation: number | null;
}

const FILTER_RESULTS = ["Passed every step", "Rated blurry", "Burst repeat", "Skipped by the action model", "Not analyzed"];

/** Where the pipeline would have left a photo if the operator had not chosen it. */
function filterResult(photo: PhotoRecord, minSharpnessGate: number): string {
  if (!photo.layer1 || !photo.layer2) return FILTER_RESULTS[4]!;
  if (isPhotoBlurry(photo, minSharpnessGate)) return FILTER_RESULTS[1]!;
  if (photo.stageStatus === "burst_duplicate") return FILTER_RESULTS[2]!;
  return photo.layer3?.siglipActionScore != null || photo.layer3?.burstActionScreened
    ? FILTER_RESULTS[0]! : FILTER_RESULTS[3]!;
}

/** Measures how the ranking behaves, and how well it matches the operator's decisions. */
export function evaluateRanking(photos: readonly PhotoRecord[], minSharpnessGate: number) {
  const ranked = photos.filter(isRanked);
  // Blurry and empty photos have a score cap, and decided photos skip the automatic selection.
  const automatic = ranked.filter((photo) =>
    photo.operatorDecision === "auto" && photo.layer2?.playerCount !== 0 &&
    !isPhotoBlurry(photo, minSharpnessGate));
  const effect = (label: string, scoreOf: (photo: PhotoRecord) => number | null | undefined): ScoreEffect => {
    const rows = automatic.flatMap((photo) => {
      const score = scoreOf(photo);
      return score != null && Number.isFinite(score) ? [{ score, photo }] : [];
    });
    const mean = (best: boolean) => {
      const scores = rows.filter((row) => row.photo.selectedForGame === best);
      return scores.length ? scores.reduce((sum, row) => sum + row.score, 0) / scores.length : null;
    };
    return {
      label,
      bestMean: mean(true),
      otherMean: mean(false),
      correlation: rankCorrelation(rows.map((row) => row.score), rows.map((row) => row.photo.finalScore)),
    };
  };

  const favorites = ranked.filter((photo) => photo.operatorDecision === "pick");
  const excluded = ranked.filter((photo) => photo.operatorDecision === "reject");
  // These decisions change the score itself, so they would always seem to agree with it.
  const comparedFavorites = favorites.filter((photo) => photo.layer2?.playerCount !== 0);
  const comparedExcluded = excluded.filter((photo) => !photo.operatorWrongTeam);
  let wins = 0;
  for (const favorite of comparedFavorites) {
    for (const other of comparedExcluded) {
      wins += favorite.finalScore > other.finalScore ? 1 : favorite.finalScore === other.finalScore ? 0.5 : 0;
    }
  }
  const pairs = comparedFavorites.length * comparedExcluded.length;

  return {
    compared: automatic.length,
    effects: [
      effect("Final score", (photo) => photo.finalScore),
      effect("Player sharpness", (photo) => (measuredPlayerSharpness(photo) === null ? null : photo.sharpnessSubScore)),
      effect("Face and eyes", (photo) => (photo.layer2 ? photo.faceEyeSubScore : null)),
      effect("Movement", (photo) => (photo.layer2 ? photo.movementSubScore : null)),
      effect("Framing", (photo) => (photo.layer2 ? photo.framingSubScore : null)),
      effect("Editorial", (photo) => photo.editorialSubScore),
      effect("Action model", (photo) => photo.layer3?.siglipActionScore),
    ],
    /** Chance that a favorite scores higher than an excluded photo. 0.5 is a coin flip. */
    agreement: pairs ? wins / pairs : null,
    favoriteScores: scoreHistogram(comparedFavorites, (photo) => photo.finalScore),
    excludedScores: scoreHistogram(comparedExcluded, (photo) => photo.finalScore),
    favoriteResults: countCategories(favorites, (photo) => filterResult(photo, minSharpnessGate), FILTER_RESULTS),
    poseSource: countCategories(photos, (photo) =>
      !photo.layer2 ? "Not analyzed" : photo.layer2.fallbackReason ? "Estimated without the model" : "Model",
    ["Model", "Estimated without the model", "Not analyzed"]),
    actionSource: countCategories(photos, (photo) =>
      photo.layer3?.siglipActionScore != null
        ? (photo.layer3.siglipFallbackReason ? "Estimated without the model" : "Model")
        : photo.layer3?.burstActionScreened ? "Checked as part of a burst" : "Not scored",
    ["Model", "Checked as part of a burst", "Estimated without the model", "Not scored"]),
  };
}
