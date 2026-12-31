import type { CullingDecision } from "../learning/contracts";
import type {
  GroupInteractionCategory,
  OperatorDecision,
  PanoramicOperatorOverride,
  PhotoRecord,
} from "../types";
import { savedFileFields } from "./photoAnalysis";

/** The fields the operator controls. Everything else comes from the pipeline. */
export type OperatorFields = Pick<
  PhotoRecord,
  | "operatorDecision"
  | "operatorBlurry"
  | "disableAutoCrop"
  | "disableGroupAutoCrop"
  | "panoramicOverride"
  | "starRating"
  | "manualJerseyNumber"
  | "manualPlayerName"
  | "manualGroupCategory"
  | "manualExcludedSubjectIds"
  | "manualPrimarySubjectId"
  | "exceptionalGroup"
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

type Surface = CullingDecision["context"]["surface"];

/** Explicit input only. IDs here are local until the history step is captured. */
interface OperatorIntent {
  surface: Surface;
  action: Exclude<CullingDecision["action"], "undo" | "redo">;
  preferredOver?: string[];
  rating?: number;
  tie?: boolean;
  groupCategory?: string;
}

export interface OperatorEdit {
  photoId: string;
  patch: Partial<OperatorFields>;
  intents?: OperatorIntent[];
}

export interface OperatorHistoryEntry {
  label: string;
  changes: Array<{
    photoId: string;
    before: OperatorFields;
    after: OperatorFields;
    intents?: OperatorIntent[];
  }>;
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
  disableAutoCrop: photo.disableAutoCrop,
  disableGroupAutoCrop: photo.disableGroupAutoCrop,
  panoramicOverride: photo.panoramicOverride,
  starRating: photo.starRating,
  manualJerseyNumber: photo.manualJerseyNumber,
  manualPlayerName: photo.manualPlayerName,
  manualGroupCategory: photo.manualGroupCategory,
  manualExcludedSubjectIds: photo.manualExcludedSubjectIds
    ? [...photo.manualExcludedSubjectIds]
    : undefined,
  manualPrimarySubjectId: photo.manualPrimarySubjectId,
  exceptionalGroup: photo.exceptionalGroup,
});

export function autoCropEdit(photo: PhotoRecord, disabled: boolean): OperatorEdit {
  return {
    photoId: photo.id,
    patch: { disableAutoCrop: disabled || undefined },
  };
}

export function groupAutoCropEdit(
  photo: PhotoRecord,
  disabled: boolean,
  surface: Surface = "loupe",
): OperatorEdit {
  return {
    photoId: photo.id,
    patch: { disableGroupAutoCrop: disabled || undefined },
    intents: [{ surface, action: "group_crop_disable" }],
  };
}

export function groupCategoryEdit(
  photo: PhotoRecord,
  category: GroupInteractionCategory | null,
  action: "group_confirm" | "group_relabel" | "group_reject" = "group_relabel",
  surface: Surface = "loupe",
): OperatorEdit {
  return {
    photoId: photo.id,
    patch: { manualGroupCategory: category ?? undefined },
    intents: [{ surface, action, groupCategory: category ?? undefined }],
  };
}

export function groupExcludeSubjectEdit(
  photo: PhotoRecord,
  subjectId: string,
  exclude: boolean,
  surface: Surface = "loupe",
): OperatorEdit {
  const existing = new Set(photo.manualExcludedSubjectIds ?? []);
  if (exclude) existing.add(subjectId);
  else existing.delete(subjectId);
  const next = [...existing];
  return {
    photoId: photo.id,
    patch: {
      manualExcludedSubjectIds: next.length > 0 ? next : undefined,
      manualPrimarySubjectId:
        exclude && photo.manualPrimarySubjectId === subjectId
          ? undefined
          : photo.manualPrimarySubjectId,
    },
    intents: [{ surface, action: "group_remove_subject" }],
  };
}

export function groupSetPrimaryEdit(
  photo: PhotoRecord,
  subjectId: string | null,
  surface: Surface = "loupe",
): OperatorEdit {
  return {
    photoId: photo.id,
    patch: { manualPrimarySubjectId: subjectId ?? undefined },
    intents: [{ surface, action: "group_set_primary" }],
  };
}

export function groupExceptionalEdit(
  photo: PhotoRecord,
  exceptional: boolean,
  surface: Surface = "loupe",
): OperatorEdit {
  return {
    photoId: photo.id,
    patch: { exceptionalGroup: exceptional || undefined },
    intents: [{ surface, action: "group_exceptional" }],
  };
}

export function panoramicOverrideEdit(
  photo: PhotoRecord,
  overridePatch: Partial<PanoramicOperatorOverride> | null,
  action?: "confirm_panoramic" | "reject_panoramic" | "disable_panoramic_crop" | "adjust_panoramic_crop",
  surface: CullingDecision["context"]["surface"] = "loupe",
): OperatorEdit {
  const nextOverride: PanoramicOperatorOverride | undefined =
    overridePatch === null
      ? undefined
      : {
          ...(photo.panoramicOverride ?? {}),
          ...overridePatch,
        };
  return {
    photoId: photo.id,
    patch: { panoramicOverride: nextOverride },
    intents: action ? [{ surface, action }] : undefined,
  };
}

/** Preserve edits and JPEG writes made since the worker received its copy. */
export function livePhotoFields(analysis: PhotoRecord, current: PhotoRecord | OperatorFields) {
  const edits = operatorFields(current);
  if (!("cameraLastModified" in current) || current.cameraLastModified === undefined) return edits;
  return { ...edits, ...savedFileFields(analysis, current, current.cameraLastModified) };
}

/** A favorite rates the photo at least 4 stars, and an exclusion removes its stars. */
export function decisionEdit(
  photo: PhotoRecord,
  verdict: OperatorVerdict,
  surface: Surface = "gallery",
): OperatorEdit {
  const operatorBlurry = verdict === "blurry";
  const decision = operatorBlurry ? "reject" : verdict;
  const starRating =
    decision === "pick"
      ? Math.max(photo.starRating, 4)
      : decision === "reject"
        ? 0
        : photo.starRating;
  const action = verdict === "blurry" ? "reject_blurry" : verdict === "auto" ? "restore" : verdict;
  return {
    photoId: photo.id,
    patch: { operatorDecision: decision, operatorBlurry, starRating },
    intents: [{ surface, action }],
  };
}

export function ratingEdit(photo: PhotoRecord, rating: number, surface: Surface = "loupe"): OperatorEdit {
  return {
    photoId: photo.id,
    patch: { starRating: rating },
    intents: [{ surface, action: "rate", rating }],
  };
}

/** Only the frames the operator compared. For best/replace the first frame wins. */
export function burstEdits(
  action: "best" | "tie" | "none" | "keep" | "replace" | "duplicate",
  frames: readonly PhotoRecord[],
): OperatorEdit[] {
  const [first, ...others] = frames;
  if (!first || frames.some((p) => p.burstId !== first.burstId)) return [];
  const surface = "burst";
  const duplicate = (photo: PhotoRecord): OperatorEdit => ({
    ...decisionEdit(photo, "reject", surface),
    intents: [{ surface, action: "reject_duplicate" }],
  });
  if (action === "duplicate") return [duplicate(first)];
  if (action === "none" || action === "keep") {
    return frames.map((p) => decisionEdit(p, action === "none" ? "reject" : "pick", surface));
  }
  if (!others.length) return [];
  if (action === "tie") {
    return frames.slice(0, -1).map((p, i) => ({
      photoId: p.id,
      patch: {},
      intents: [{
        surface, action: "prefer", tie: true,
        preferredOver: frames.slice(i + 1).map((other) => other.id),
      }],
    }));
  }
  const preferredOver = others.map((p) => p.id);
  if (action === "replace") {
    return [
      { ...decisionEdit(first, "pick", surface), intents: [{ surface, action, preferredOver }] },
      ...others.map((p) =>
        operatorVerdict(p) === "blurry" ? decisionEdit(p, "blurry", surface) : duplicate(p),
      ),
    ];
  }
  // A preference within a burst isn't necessarily an album pick.
  return [{ photoId: first.id, patch: {}, intents: [{ surface, action: "prefer", preferredOver }] }];
}

const sameIdList = (a?: readonly string[], b?: readonly string[]) => {
  const aa = a ?? [];
  const bb = b ?? [];
  return aa.length === bb.length && aa.every((v, i) => v === bb[i]);
};

const samePanoramicOverride = (
  a?: PanoramicOperatorOverride,
  b?: PanoramicOperatorOverride,
) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);

const isSame = (a: OperatorFields, b: OperatorFields) =>
  a.operatorDecision === b.operatorDecision &&
  Boolean(a.operatorBlurry) === Boolean(b.operatorBlurry) &&
  a.starRating === b.starRating &&
  a.manualJerseyNumber === b.manualJerseyNumber &&
  a.manualPlayerName === b.manualPlayerName &&
  Boolean(a.disableAutoCrop) === Boolean(b.disableAutoCrop) &&
  Boolean(a.disableGroupAutoCrop) === Boolean(b.disableGroupAutoCrop) &&
  samePanoramicOverride(a.panoramicOverride, b.panoramicOverride) &&
  a.manualGroupCategory === b.manualGroupCategory &&
  sameIdList(a.manualExcludedSubjectIds, b.manualExcludedSubjectIds) &&
  a.manualPrimarySubjectId === b.manualPrimarySubjectId &&
  Boolean(a.exceptionalGroup) === Boolean(b.exceptionalGroup);

/** Records one undoable action. Returns null when it would change nothing. */
export function recordEdits(
  history: OperatorHistory,
  findPhoto: (photoId: string) => PhotoRecord | undefined,
  label: string,
  edits: readonly OperatorEdit[],
): OperatorHistoryStep | null {
  const changes = edits.flatMap(({ photoId, patch, intents }) => {
    const photo = findPhoto(photoId);
    if (!photo) return [];
    const before = operatorFields(photo);
    const after = { ...before, ...patch };
    // Comparisons need not change the displayed verdict. An explicit rating or group confirmation can
    // also equal a value set automatically by a favorite, pipeline, or loaded from XMP.
    const explicit = intents?.some((i) =>
      i.surface === "burst" || i.action === "rate" || i.action === "confirm" || i.action === "group_confirm",
    );
    return !explicit && isSame(before, after) ? [] : [{ photoId, before, after, intents }];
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
