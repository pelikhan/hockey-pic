import type { OperatorDecision, PhotoRecord } from "../types";
import { savedFileFields } from "./photoAnalysis";

/** The fields the operator controls. Everything else comes from the pipeline. */
export type OperatorFields = Pick<
  PhotoRecord,
  "operatorDecision" | "operatorBlurry" | "starRating" | "manualJerseyNumber" | "manualPlayerName"
>;

/** A decision as the operator sees it. "blurry" is stored as a "reject" with a reason. */
export type OperatorVerdict = OperatorDecision | "blurry";

export const VERDICT_LABELS: Record<OperatorVerdict, string> = {
  auto: "Cleared",
  pick: "Favorited",
  reject: "Excluded",
  blurry: "Flagged as blurry",
};

export const operatorVerdict = (photo: OperatorFields): OperatorVerdict =>
  photo.operatorDecision === "reject" && photo.operatorBlurry ? "blurry" : photo.operatorDecision;

export interface OperatorEdit {
  photoId: string;
  patch: Partial<OperatorFields>;
}

export interface OperatorHistoryEntry {
  label: string;
  changes: Array<{ photoId: string; before: OperatorFields; after: OperatorFields }>;
}

export interface OperatorHistory {
  past: readonly OperatorHistoryEntry[];
  future: readonly OperatorHistoryEntry[];
}

export interface OperatorHistoryStep {
  history: OperatorHistory;
  entry: OperatorHistoryEntry;
  /** Field values to write to the photos. */
  edits: OperatorEdit[];
}

export const EMPTY_OPERATOR_HISTORY: OperatorHistory = { past: [], future: [] };

const MAX_ENTRIES = 1000;

export const operatorFields = (photo: OperatorFields): OperatorFields => ({
  operatorDecision: photo.operatorDecision,
  operatorBlurry: photo.operatorBlurry,
  starRating: photo.starRating,
  manualJerseyNumber: photo.manualJerseyNumber,
  manualPlayerName: photo.manualPlayerName,
});

/** Preserve edits and JPEG writes made since the worker received its copy. */
export function livePhotoFields(analysis: PhotoRecord, current: PhotoRecord | OperatorFields) {
  const edits = operatorFields(current);
  if (!("cameraLastModified" in current) || current.cameraLastModified === undefined) return edits;
  return { ...edits, ...savedFileFields(analysis, current, current.cameraLastModified) };
}

/** A favorite rates the photo at least 4 stars, and an exclusion removes its stars. */
export function decisionEdit(photo: PhotoRecord, verdict: OperatorVerdict): OperatorEdit {
  const operatorBlurry = verdict === "blurry";
  const decision = operatorBlurry ? "reject" : verdict;
  const starRating =
    decision === "pick"
      ? Math.max(photo.starRating, 4)
      : decision === "reject"
        ? 0
        : photo.starRating;
  return { photoId: photo.id, patch: { operatorDecision: decision, operatorBlurry, starRating } };
}

const isSame = (a: OperatorFields, b: OperatorFields) =>
  a.operatorDecision === b.operatorDecision &&
  Boolean(a.operatorBlurry) === Boolean(b.operatorBlurry) &&
  a.starRating === b.starRating &&
  a.manualJerseyNumber === b.manualJerseyNumber &&
  a.manualPlayerName === b.manualPlayerName;

/** Records one undoable action. Returns null when it would change nothing. */
export function recordEdits(
  history: OperatorHistory,
  findPhoto: (photoId: string) => PhotoRecord | undefined,
  label: string,
  edits: readonly OperatorEdit[],
): OperatorHistoryStep | null {
  const changes = edits.flatMap(({ photoId, patch }) => {
    const photo = findPhoto(photoId);
    if (!photo) return [];
    const before = operatorFields(photo);
    const after = { ...before, ...patch };
    return isSame(before, after) ? [] : [{ photoId, before, after }];
  });
  if (changes.length === 0) return null;
  const entry = { label, changes };
  return {
    history: { past: [...history.past, entry].slice(-MAX_ENTRIES), future: [] },
    entry,
    edits: changes.map((c) => ({ photoId: c.photoId, patch: c.after })),
  };
}

export function undoEdits(history: OperatorHistory): OperatorHistoryStep | null {
  const entry = history.past[history.past.length - 1];
  if (!entry) return null;
  return {
    history: { past: history.past.slice(0, -1), future: [entry, ...history.future] },
    entry,
    edits: entry.changes.map((c) => ({ photoId: c.photoId, patch: c.before })),
  };
}

export function redoEdits(history: OperatorHistory): OperatorHistoryStep | null {
  const entry = history.future[0];
  if (!entry) return null;
  return {
    history: { past: [...history.past, entry], future: history.future.slice(1) },
    entry,
    edits: entry.changes.map((c) => ({ photoId: c.photoId, patch: c.after })),
  };
}

/** `resolvePlayers` runs for photos whose manual player changed. */
export function applyEdits(
  photos: readonly PhotoRecord[],
  edits: readonly OperatorEdit[],
  resolvePlayers: (photo: PhotoRecord) => PhotoRecord["matchedPlayers"],
): PhotoRecord[] {
  const patches = new Map(edits.map((e) => [e.photoId, e.patch]));
  return photos.map((photo) => {
    const patch = patches.get(photo.id);
    if (!patch) return photo;
    const edited = { ...photo, ...patch };
    const samePlayer =
      edited.manualJerseyNumber === photo.manualJerseyNumber &&
      edited.manualPlayerName === photo.manualPlayerName;
    return samePlayer ? edited : { ...edited, matchedPlayers: resolvePlayers(edited) };
  });
}
