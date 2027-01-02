import { deleteDB, openDB, type DBSchema, type IDBPDatabase } from "idb";
import {
  DEFAULT_CROP_AGGRESSIVENESS,
  DEFAULT_EXPORT_OPTIONS,
  DEFAULT_PIPELINE_CONFIG,
  DEFAULT_PORTFOLIO_CONFIG,
  DEFAULT_SCORING_WEIGHTS,
  type BackgroundBlurMode,
  type CropAggressiveness,
  type EnhanceCropMode,
  type ExportOptions,
  type MetricsWorkerAnalyzeSuccess,
  type PhotoRecord,
  type PipelineConfig,
  type PipelineProgress,
  type PortfolioConfig,
  type ScoringWeights,
} from "../types";
import { previewQuality } from "./imageMetrics";
import { captureFields } from "./photoAnalysis";
import { normalizeJerseyNumber } from "./roster";

export const DEFAULT_REPO_SLUG = "hockey-pic";
export const STUDIO_DB_VERSION = 1;
/** IndexedDB schema version; the database name stays `studio-v1`. */
const STUDIO_DB_SCHEMA_VERSION = 2;

/**
 * Extracts the repository slug from a GitHub Pages pathname (e.g. "/hockey-pic/index.html" -> "hockey-pic")
 * with a safe fallback to "hockey-pic" for root/local origins.
 */
export function resolveRepoSlug(pathname?: string): string {
  const rawPath =
    pathname ??
    (typeof globalThis.location !== "undefined" &&
    typeof globalThis.location?.pathname === "string"
      ? globalThis.location.pathname
      : "");

  const segments = rawPath
    .split("/")
    .map((s) => s.trim())
    .filter(Boolean);

  const first = segments[0];
  if (first && !first.includes(".")) {
    const sanitized = first
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, "-")
      .replace(/^-+|-+$/g, "");
    if (sanitized) {
      return sanitized;
    }
  }

  return DEFAULT_REPO_SLUG;
}

/**
 * Returns the repo-scoped storage prefix (e.g. "hockey-pic:") so IndexedDB databases
 * and localStorage keys never collide across GitHub Pages repos sharing <owner>.github.io.
 */
export function resolveRepoStoragePrefix(pathname?: string): string {
  return `${resolveRepoSlug(pathname)}:`;
}

/**
 * Builds a repo-prefixed IndexedDB database name (e.g. "hockey-pic:studio-v1").
 */
export function resolveStudioDbName(pathname?: string): string {
  return `${resolveRepoStoragePrefix(pathname)}studio-v${STUDIO_DB_VERSION}`;
}

/**
 * Prefixes an IndexedDB record key with the active repo prefix (idempotent).
 */
export function scopedStorageKey(key: string, pathname?: string): string {
  const prefix = resolveRepoStoragePrefix(pathname);
  return key.startsWith(prefix) ? key : `${prefix}${key}`;
}

export const STUDIO_DB_NAME = resolveStudioDbName();

export interface SessionMeta {
  id: string;
  name: string;
  sourceFolderName: string;
  outputFolderName?: string | null;
  totalPhotos: number;
  selectedCount: number;
  phase: PipelineProgress["phase"];
  capturePaused?: boolean;
  /** Version of pose-based player learning & inference last applied to this session. */
  poseCorpusVersion?: number;
  /** Number of target-team players with learned pose prototypes in the latest pass. */
  learnedPosePlayers?: number;
  /** Number of unnumbered photos currently inferred via learned player poses. */
  poseInferredCount?: number;
  createdAtMs: number;
  updatedAtMs: number;
}

export type DirectoryHandleKey = "source" | "output" | (string & {});

export interface UserSettingsRecord {
  pipelineConfig: PipelineConfig;
  scoringWeights: ScoringWeights;
  portfolioConfig: PortfolioConfig;
  exportOptions: ExportOptions;
  enhanceCropMode?: EnhanceCropMode;
  cropAggressiveness?: CropAggressiveness;
  backgroundBlur: BackgroundBlurMode;
  updatedAtMs: number;
}

interface HockeyPicStudioDbSchema extends DBSchema {
  sessions: {
    key: string;
    value: SessionMeta;
    indexes: {
      "by-updated": number;
    };
  };
  photos: {
    key: string;
    value: PhotoRecord;
    indexes: {
      "by-session": string;
    };
  };
  thumbnails: {
    key: string;
    value: Blob;
  };
  analysisPreviews: {
    key: string;
    value: Blob;
  };
  handles: {
    key: string;
    value: FileSystemDirectoryHandle;
  };
  settings: {
    key: string;
    value: UserSettingsRecord;
  };
  preferences: {
    key: string;
    value: unknown;
  };
}

const dbPromises = new Map<
  string,
  Promise<IDBPDatabase<HockeyPicStudioDbSchema>>
>();

// In-memory fallback for non-browser environments (e.g., Node Vitest runner without IndexedDB)
const memoryStore = {
  sessions: new Map<string, SessionMeta>(),
  photos: new Map<string, PhotoRecord>(),
  thumbnails: new Map<string, Blob>(),
  analysisPreviews: new Map<string, Blob>(),
  handles: new Map<string, FileSystemDirectoryHandle>(),
  settings: new Map<string, UserSettingsRecord>(),
  preferences: new Map<string, unknown>(),
};

// Set once the databases are being deleted, so late saves can't recreate them before the reload.
let studioDbDeleted = false;

function hasIndexedDbSupport(): boolean {
  return typeof indexedDB !== "undefined" && indexedDB !== null;
}

export function getStudioDb(
  pathname?: string,
): Promise<IDBPDatabase<HockeyPicStudioDbSchema>> {
  const dbName =
    pathname !== undefined ? resolveStudioDbName(pathname) : resolveStudioDbName();
  if (studioDbDeleted) {
    return Promise.reject(new Error("Browser data was cleared. Reload the page."));
  }
  let existing = dbPromises.get(dbName);
  if (!existing) {
    existing = openDB<HockeyPicStudioDbSchema>(dbName, STUDIO_DB_SCHEMA_VERSION, {
      upgrade(db) {
        if (!db.objectStoreNames.contains("sessions")) {
          const sessionsStore = db.createObjectStore("sessions", {
            keyPath: "id",
          });
          sessionsStore.createIndex("by-updated", "updatedAtMs");
        }
        if (!db.objectStoreNames.contains("photos")) {
          const photosStore = db.createObjectStore("photos", {
            keyPath: "id",
          });
          photosStore.createIndex("by-session", "sessionId");
        }
        if (!db.objectStoreNames.contains("thumbnails")) {
          db.createObjectStore("thumbnails");
        }
        if (!db.objectStoreNames.contains("analysisPreviews")) {
          db.createObjectStore("analysisPreviews");
        }
        if (!db.objectStoreNames.contains("handles")) {
          db.createObjectStore("handles");
        }
        if (!db.objectStoreNames.contains("settings")) {
          db.createObjectStore("settings");
        }
        if (!db.objectStoreNames.contains("preferences")) {
          db.createObjectStore("preferences");
        }
      },
      // Another tab upgrading or deleting the database must not wait for this one.
      blocking(_current, next, event) {
        // A null version means another tab is deleting the database; never recreate it here.
        if (next === null) studioDbDeleted = true;
        (event.target as IDBDatabase).close();
        dbPromises.delete(dbName);
      },
      terminated() {
        dbPromises.delete(dbName);
      },
    }).catch((error) => {
      dbPromises.delete(dbName);
      throw error;
    });
    dbPromises.set(dbName, existing);
  }
  return existing;
}

export async function deleteStudioDatabase(blocked: () => void) {
  studioDbDeleted = true;
  const db = await dbPromises.get(STUDIO_DB_NAME)?.catch(() => undefined);
  db?.close();
  dbPromises.delete(STUDIO_DB_NAME);
  await deleteDB(STUDIO_DB_NAME, { blocked });
}

const LEGACY_LOCAL_STORAGE_PREFERENCES: Record<string, (raw: string) => unknown> = {
  "review-auto-advance": (raw) => raw !== "off",
  "stage-speeds": (raw) => JSON.parse(raw),
  "learning-v1": (raw) => JSON.parse(raw),
};

/**
 * Earlier versions kept some preferences in localStorage. Moves them into IndexedDB once,
 * then removes every localStorage key that belongs to this deployment.
 */
export async function migrateLegacyLocalStorage(): Promise<void> {
  let ls: Storage;
  try {
    ls = globalThis.localStorage;
    if (!ls) return;
  } catch {
    return;
  }
  const prefix = resolveRepoStoragePrefix();
  for (const [key, parse] of Object.entries(LEGACY_LOCAL_STORAGE_PREFERENCES)) {
    const raw = ls.getItem(prefix + key);
    if (raw === null) continue;
    try {
      if ((await loadPreference(key)) === undefined) await savePreference(key, parse(raw));
    } catch {
      // A damaged legacy value is dropped below.
    }
  }
  removeLegacyLocalStorage();
}

export function removeLegacyLocalStorage(): void {
  try {
    const ls = globalThis.localStorage;
    if (!ls) return;
    const prefix = resolveRepoStoragePrefix();
    const keys = Array.from({ length: ls.length }, (_, i) => ls.key(i));
    for (const key of keys) {
      if (key?.startsWith(prefix)) ls.removeItem(key);
    }
  } catch {
    // Storage can be unavailable in sandboxed frames.
  }
}

/** Small UI preferences (auto-advance, stage speeds, learning settings) kept in IndexedDB. */
export async function loadPreference<T>(key: string): Promise<T | undefined> {
  if (!hasIndexedDbSupport()) {
    return memoryStore.preferences.get(key) as T | undefined;
  }
  const db = await getStudioDb();
  return (await db.get("preferences", key)) as T | undefined;
}

export async function savePreference(key: string, value: unknown): Promise<void> {
  if (!hasIndexedDbSupport()) {
    memoryStore.preferences.set(key, value);
    return;
  }
  const db = await getStudioDb();
  await db.put("preferences", value, key);
}

export function createDefaultUserSettings(): UserSettingsRecord {
  return {
    pipelineConfig: {
      ...DEFAULT_PIPELINE_CONFIG,
      teamDescriptions: [...DEFAULT_PIPELINE_CONFIG.teamDescriptions],
    },
    scoringWeights: { ...DEFAULT_SCORING_WEIGHTS },
    portfolioConfig: { ...DEFAULT_PORTFOLIO_CONFIG },
    exportOptions: { ...DEFAULT_EXPORT_OPTIONS },
    enhanceCropMode: "original",
    cropAggressiveness: DEFAULT_CROP_AGGRESSIVENESS,
    backgroundBlur: "off",
    updatedAtMs: Date.now(),
  };
}

export async function saveSessionMeta(meta: SessionMeta): Promise<void> {
  const normalized: SessionMeta = {
    ...meta,
    updatedAtMs: meta.updatedAtMs || Date.now(),
  };
  if (!hasIndexedDbSupport()) {
    memoryStore.sessions.set(normalized.id, normalized);
    return;
  }
  const db = await getStudioDb();
  await db.put("sessions", normalized);
}

export async function loadSessionMeta(
  sessionId: string,
): Promise<SessionMeta | null> {
  if (!hasIndexedDbSupport()) {
    return memoryStore.sessions.get(sessionId) ?? null;
  }
  const db = await getStudioDb();
  return (await db.get("sessions", sessionId)) ?? null;
}

export async function loadLatestSessionMeta(): Promise<SessionMeta | null> {
  if (!hasIndexedDbSupport()) {
    let latest: SessionMeta | null = null;
    for (const s of memoryStore.sessions.values()) {
      if (!latest || s.updatedAtMs > latest.updatedAtMs) {
        latest = s;
      }
    }
    return latest;
  }
  const db = await getStudioDb();
  const all = await db.getAll("sessions");
  if (all.length === 0) {
    return null;
  }
  all.sort((a, b) => b.updatedAtMs - a.updatedAtMs);
  return all[0] ?? null;
}

export async function savePhotosBatch(photos: PhotoRecord[], deferred = false): Promise<void> {
  if (photos.length === 0) {
    return;
  }
  if (!hasIndexedDbSupport()) {
    for (const photo of photos) {
      const saved = memoryStore.photos.get(photo.id);
      if (deferred && saved && (saved.layer1 || saved.sessionId !== photo.sessionId)) continue;
      memoryStore.photos.set(photo.id, structuredClone(photo));
    }
    return;
  }
  const db = await getStudioDb();
  const tx = db.transaction("photos", "readwrite");
  // Unread photos can already have a newer worker result or belong to another card.
  const existing = deferred ? await Promise.all(photos.map((photo) => tx.store.get(photo.id))) : [];
  for (const [index, photo] of photos.entries()) {
    const saved = existing[index];
    if (saved && (saved.layer1 || saved.sessionId !== photo.sessionId)) continue;
    void tx.store.put(photo);
  }
  await tx.done;
}

export const captureRunKey = (sessionId: string) => `capture-run:${sessionId}`;
export const LEARNING_SETTINGS_KEY = "learning-v1";

export function collectionEnabled(value: unknown): boolean {
  return !!value && typeof value === "object" && "collect" in value && value.collect === true;
}

export async function loadCapturePhoto(sessionId: string, id: string) {
  const photo = hasIndexedDbSupport() ? await (await getStudioDb()).get("photos", id) : memoryStore.photos.get(id);
  return photo?.sessionId === sessionId ? photo : undefined;
}

export async function saveBackgroundCapture(
  source: PhotoRecord,
  result: MetricsWorkerAnalyzeSuccess,
  collectIdentity: boolean,
  runId: string,
  signal: AbortSignal,
) {
  const db = await getStudioDb();
  if (signal.aborted) return;
  const tx = db.transaction(["photos", "thumbnails", "analysisPreviews", "preferences"], "readwrite");
  const photos = tx.objectStore("photos");
  const preferences = tx.objectStore("preferences");
  // The page may have edited, ranked or replaced this record during decoding.
  const [current, activeRun, settings] = await Promise.all([
    photos.get(source.id),
    preferences.get(captureRunKey(source.sessionId)),
    collectIdentity ? preferences.get(LEARNING_SETTINGS_KEY) : undefined,
  ]);
  if (!signal.aborted && activeRun === runId &&
      current && !current.layer1 && current.sessionId === source.sessionId &&
      current.relativePath === source.relativePath && current.fileSize === source.fileSize &&
      current.lastModified === source.lastModified) {
    await Promise.all([
      photos.put({ ...current, ...captureFields(result, collectIdentity && collectionEnabled(settings)) }),
      tx.objectStore("thumbnails").put(result.thumbnailBlob, source.id),
      tx.objectStore("analysisPreviews").put(result.analysisBlob, source.id),
    ]);
  }
  await tx.done;
}

function restorePhoto(photo: PhotoRecord): PhotoRecord {
  if (photo.manualJerseyNumber) {
    const number = normalizeJerseyNumber(photo.manualJerseyNumber);
    const manual = photo.matchedPlayers.find((player) =>
      player.isPrimary && player.isTargetTeam && normalizeJerseyNumber(player.jerseyNumber) === number &&
      (player.source === "manual" || (!player.source && player.confidence === 1)),
    );
    if (manual) {
      // Older edits saved the manual match without a source and sometimes kept its name only here.
      manual.source = "manual";
      photo.manualPlayerName ??= manual.playerName;
    }
  }
  const frame = photo.layer1;
  if (frame && "isBlurry" in frame) {
    // Older checkpoints gated previews before a player could be measured.
    if (frame.isBlurry && photo.stageStatus === "rejected_blur" && !photo.layer2) {
      photo.stageStatus = "layer1_passed";
    }
    frame.technicalQuality = previewQuality(frame.exposureScore, frame.opticalMotionScore);
    delete frame.isBlurry;
    if ("sharpnessScore" in frame) delete frame.sharpnessScore;
    if ("globalSharpnessScore" in frame) delete frame.globalSharpnessScore;
    if ("backgroundBlurRatio" in frame) delete frame.backgroundBlurRatio;
  }
  return photo;
}

export async function loadSessionPhotos(
  sessionId: string,
): Promise<PhotoRecord[]> {
  if (!hasIndexedDbSupport()) {
    const result: PhotoRecord[] = [];
    for (const photo of memoryStore.photos.values()) {
      if (photo.sessionId === sessionId) {
        result.push(restorePhoto(structuredClone(photo)));
      }
    }
    return result;
  }
  const db = await getStudioDb();
  return (await db.getAllFromIndex("photos", "by-session", sessionId)).map(restorePhoto);
}

export async function savePhotoThumbnail(
  photoId: string,
  blob: Blob,
): Promise<void> {
  if (!hasIndexedDbSupport()) {
    memoryStore.thumbnails.set(photoId, blob);
    return;
  }
  const db = await getStudioDb();
  await db.put("thumbnails", blob, photoId);
}

export async function loadPhotoThumbnail(
  photoId: string,
): Promise<Blob | null> {
  if (!hasIndexedDbSupport()) {
    return memoryStore.thumbnails.get(photoId) ?? null;
  }
  const db = await getStudioDb();
  return (await db.get("thumbnails", photoId)) ?? null;
}

export async function saveAnalysisPreview(
  photoId: string,
  blob: Blob,
  pathname?: string,
): Promise<void> {
  if (!hasIndexedDbSupport()) {
    memoryStore.analysisPreviews.set(photoId, blob);
    return;
  }
  const db = await getStudioDb(pathname);
  await db.put("analysisPreviews", blob, photoId);
}

export async function savePhotoPreviews(
  photoId: string,
  thumbnailBlob: Blob,
  analysisBlob: Blob,
): Promise<void> {
  if (!hasIndexedDbSupport()) {
    memoryStore.thumbnails.set(photoId, thumbnailBlob);
    memoryStore.analysisPreviews.set(photoId, analysisBlob);
    return;
  }
  const db = await getStudioDb();
  const tx = db.transaction(["thumbnails", "analysisPreviews"], "readwrite");
  await Promise.all([
    tx.objectStore("thumbnails").put(thumbnailBlob, photoId),
    tx.objectStore("analysisPreviews").put(analysisBlob, photoId),
    tx.done,
  ]);
}

export async function loadAnalysisPreview(
  photoId: string,
  pathname?: string,
): Promise<Blob | null> {
  if (!hasIndexedDbSupport()) {
    return memoryStore.analysisPreviews.get(photoId) ?? null;
  }
  const db = await getStudioDb(pathname);
  return (await db.get("analysisPreviews", photoId)) ?? null;
}

export async function saveDirectoryHandle(
  key: DirectoryHandleKey,
  handle: FileSystemDirectoryHandle,
): Promise<void> {
  const scopedKey = scopedStorageKey(key);
  if (!hasIndexedDbSupport()) {
    memoryStore.handles.set(scopedKey, handle);
    return;
  }
  const db = await getStudioDb();
  await db.put("handles", handle, scopedKey);
}

export async function loadDirectoryHandle(
  key: DirectoryHandleKey,
): Promise<FileSystemDirectoryHandle | null> {
  const scopedKey = scopedStorageKey(key);
  if (!hasIndexedDbSupport()) {
    return memoryStore.handles.get(scopedKey) ?? null;
  }
  const db = await getStudioDb();
  return (await db.get("handles", scopedKey)) ?? null;
}

export function restoreScoringWeights(saved: Partial<ScoringWeights> & { sharpness?: number } = {}): ScoringWeights {
  const { sharpness, ...weights } = saved;
  // Only pre-split settings used "sharpness" for player focus.
  return {
    ...DEFAULT_SCORING_WEIGHTS,
    ...weights,
    playerSharpness: weights.playerSharpness ?? sharpness ?? DEFAULT_SCORING_WEIGHTS.playerSharpness,
  };
}

function restoreBackgroundBlur(value: unknown): BackgroundBlurMode {
  if (value === "auto") return "auto";
  if (value === "on" || value === true) return "on";
  return "off";
}

const LEGACY_BURST_GAP_MS = 450;

export async function loadUserSettings(): Promise<UserSettingsRecord> {
  const defaults = createDefaultUserSettings();
  const settingsKey = scopedStorageKey("settings:default");
  let stored: (Omit<Partial<UserSettingsRecord>, "pipelineConfig"> & {
    pipelineConfig?: Partial<PipelineConfig> & {
      maxVlmCandidates?: number;
      jerseyOcrModelId?: string | null;
      vlmModelId?: string;
      enableRosterRecoveryPass?: boolean;
    };
  }) | undefined;

  if (!hasIndexedDbSupport()) {
    stored = memoryStore.settings.get(settingsKey);
  } else {
    const db = await getStudioDb();
    stored = await db.get("settings", settingsKey);
  }

  if (!stored) {
    return defaults;
  }

  const {
    maxVlmCandidates,
    jerseyOcrModelId: _jerseyOcrModelId,
    vlmModelId: _vlmModelId,
    enableRosterRecoveryPass: _enableRosterRecoveryPass,
    ...pipelineConfig
  } = stored.pipelineConfig ?? {};
  return {
    pipelineConfig: {
      ...defaults.pipelineConfig,
      ...pipelineConfig,
      maxActionCandidates: pipelineConfig.maxActionCandidates ??
        maxVlmCandidates ?? defaults.pipelineConfig.maxActionCandidates,
      // 450 ms was the previous default; it split half-press taps into separate bursts.
      ...(pipelineConfig.burstGapMs === LEGACY_BURST_GAP_MS
        ? { burstGapMs: defaults.pipelineConfig.burstGapMs } : {}),
      targetTeamName: defaults.pipelineConfig.targetTeamName,
      teamDescriptions: defaults.pipelineConfig.teamDescriptions,
    },
    scoringWeights: restoreScoringWeights(stored.scoringWeights),
    portfolioConfig: {
      ...defaults.portfolioConfig,
      ...(stored.portfolioConfig ?? {}),
    },
    exportOptions: {
      ...defaults.exportOptions,
      ...(stored.exportOptions ?? {}),
    },
    enhanceCropMode: stored.enhanceCropMode ?? "original",
    cropAggressiveness: stored.cropAggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS,
    backgroundBlur: restoreBackgroundBlur(stored.backgroundBlur),
    updatedAtMs: stored.updatedAtMs ?? defaults.updatedAtMs,
  };
}

export async function saveUserSettings(
  settings: Partial<UserSettingsRecord>,
): Promise<UserSettingsRecord> {
  const current = await loadUserSettings();
  const merged: UserSettingsRecord = {
    pipelineConfig: settings.pipelineConfig
      ? {
          ...current.pipelineConfig,
          ...settings.pipelineConfig,
          teamDescriptions: settings.pipelineConfig.teamDescriptions
            ? [...settings.pipelineConfig.teamDescriptions]
            : current.pipelineConfig.teamDescriptions,
        }
      : current.pipelineConfig,
    scoringWeights: settings.scoringWeights
      ? { ...current.scoringWeights, ...settings.scoringWeights }
      : current.scoringWeights,
    portfolioConfig: settings.portfolioConfig
      ? { ...current.portfolioConfig, ...settings.portfolioConfig }
      : current.portfolioConfig,
    exportOptions: settings.exportOptions
      ? { ...current.exportOptions, ...settings.exportOptions }
      : current.exportOptions,
    enhanceCropMode: settings.enhanceCropMode ?? current.enhanceCropMode ?? "original",
    cropAggressiveness:
      settings.cropAggressiveness ?? current.cropAggressiveness ?? DEFAULT_CROP_AGGRESSIVENESS,
    backgroundBlur: settings.backgroundBlur ?? current.backgroundBlur,
    updatedAtMs: Date.now(),
  };

  const settingsKey = scopedStorageKey("settings:default");
  if (!hasIndexedDbSupport()) {
    memoryStore.settings.set(settingsKey, merged);
    return merged;
  }
  const db = await getStudioDb();
  await db.put("settings", merged, settingsKey);
  return merged;
}

export async function clearSession(sessionId?: string): Promise<void> {
  if (!hasIndexedDbSupport()) {
    if (!sessionId) {
      memoryStore.sessions.clear();
      memoryStore.photos.clear();
      memoryStore.thumbnails.clear();
      memoryStore.analysisPreviews.clear();
      return;
    }
    memoryStore.sessions.delete(sessionId);
    for (const [photoId, photo] of memoryStore.photos.entries()) {
      if (photo.sessionId === sessionId) {
        memoryStore.photos.delete(photoId);
        memoryStore.thumbnails.delete(photoId);
        memoryStore.analysisPreviews.delete(photoId);
      }
    }
    for (const key of memoryStore.analysisPreviews.keys()) {
      if (key.startsWith('["rendered-jpeg-v1",')) memoryStore.analysisPreviews.delete(key);
    }
    return;
  }

  const db = await getStudioDb();
  if (!sessionId) {
    const tx = db.transaction(
      ["sessions", "photos", "thumbnails", "analysisPreviews"],
      "readwrite",
    );
    await Promise.all([
      tx.objectStore("sessions").clear(),
      tx.objectStore("photos").clear(),
      tx.objectStore("thumbnails").clear(),
      tx.objectStore("analysisPreviews").clear(),
    ]);
    await tx.done;
    return;
  }

  const photoIds = await db.getAllKeysFromIndex(
    "photos",
    "by-session",
    sessionId,
  );
  const tx = db.transaction(
    ["sessions", "photos", "thumbnails", "analysisPreviews"],
    "readwrite",
  );
  const sessionsStore = tx.objectStore("sessions");
  const photosStore = tx.objectStore("photos");
  const thumbsStore = tx.objectStore("thumbnails");
  const previewsStore = tx.objectStore("analysisPreviews");

  void sessionsStore.delete(sessionId);
  for (const photoId of photoIds) {
    void photosStore.delete(photoId);
    void thumbsStore.delete(photoId);
    void previewsStore.delete(photoId);
  }
  // Rendered entries are source-keyed and may predate any saved photo record.
  const prefix = '["rendered-jpeg-v1",';
  let cursor = await previewsStore.openCursor(IDBKeyRange.bound(prefix, `${prefix}\uffff`));
  while (cursor) {
    await cursor.delete();
    cursor = await cursor.continue();
  }
  await tx.done;
}
