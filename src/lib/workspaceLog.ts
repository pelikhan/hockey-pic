import type { ExportEdits, JerseyColor, PhotoRecord, RankedGameOutput } from "../types";
import { operatorFields, type OperatorFields, type OperatorHistoryEntry } from "./operatorEdits";
import { loadPreference, savePreference } from "./storage";
import {
  appendJsonl,
  gameFolderOf,
  photoKey,
  readJsonl,
  withWorkspaceLock,
  type PhotoWorkspace,
} from "./workspace";

const LOG_FILES = { annotations: "annotations.jsonl", results: "results.jsonl" } as const;
type LogFile = keyof typeof LOG_FILES;

type AnnotatedFields = OperatorFields & Pick<PhotoRecord, "teamJersey">;
type Values = Record<string, unknown>;

/** One line of `data/annotations.jsonl`. Lines are only added, also for an undo. */
export interface AnnotationRow {
  v: 1;
  id: string;
  /** Shared by all lines of one action. */
  transaction: string;
  at: string;
  type: "edit" | "jersey" | "reset" | "game" | "import" | "run" | "export";
  action?: "apply" | "undo" | "redo";
  label?: string;
  game: string | null;
  photo: string | null;
  /** Identity of the photo content, when it is known. */
  contentId?: string;
  /** Changed fields only. A cleared field is null. */
  before?: Values;
  after?: Values;
  intents?: unknown[];
  details?: Values;
}

/** One line of `data/results.jsonl`: a photo in one completed run. */
interface ResultRow extends Values {
  v: 1;
  id: string;
}

type PendingRow = { file: LogFile; row: AnnotationRow | ResultRow };

export interface LogStatus {
  /** Rows that are not in the workspace yet. */
  pending: number;
  error: string | null;
  /** Rows exist only in this page, so closing it would lose them. */
  atRisk: boolean;
}

const annotatedFields = (photo: PhotoRecord): AnnotatedFields => ({
  ...operatorFields(photo),
  teamJersey: photo.teamJersey,
});

const transactionBase = (type: AnnotationRow["type"], transaction: string = crypto.randomUUID()) => {
  const at = new Date().toISOString();
  return (): Pick<AnnotationRow, "v" | "id" | "transaction" | "at" | "type"> => ({
    v: 1, id: crypto.randomUUID(), transaction, at, type,
  });
};

const photoColumns = (photo: PhotoRecord) => ({
  game: gameFolderOf(photo),
  photo: photoKey(photo),
  ...(photo.learningId ? { contentId: photo.learningId } : {}),
});

/** One line for each photo whose annotations differ, or that has an explicit choice. */
export function photoChangeRows({ type, action, label, before, after, intents, details }: {
  type: "edit" | "jersey" | "reset";
  action?: AnnotationRow["action"];
  label?: string;
  before: readonly PhotoRecord[];
  after: readonly PhotoRecord[];
  intents?: OperatorHistoryEntry["changes"];
  /** Adds a line about the whole action. */
  details?: Values;
}): AnnotationRow[] {
  const base = transactionBase(type);
  const common = { ...(action ? { action } : {}), ...(label ? { label } : {}) };
  const previous = new Map(before.map((photo) => [photo.id, photo]));
  const intentsById = new Map(intents?.map((change) => [change.photoId, change.intents]));
  const jerseys = new Map<string, JerseyColor | null>();
  const rows = after.flatMap((photo): AnnotationRow[] => {
    const old = previous.get(photo.id);
    if (!old) return [];
    const from = annotatedFields(old);
    const to = annotatedFields(photo);
    const changed = (Object.keys(to) as Array<keyof AnnotatedFields>).filter(
      (key) => JSON.stringify(from[key] ?? null) !== JSON.stringify(to[key] ?? null),
    );
    const photoIntents = intentsById.get(photo.id);
    if (changed.length === 0 && !photoIntents?.length) return [];
    if (type === "jersey" && changed.includes("teamJersey")) {
      jerseys.set(gameFolderOf(photo), photo.teamJersey ?? null);
    }
    const pick = (fields: AnnotatedFields) =>
      Object.fromEntries(changed.map((key) => [key, fields[key] ?? null]));
    return [{
      ...base(), ...common, ...photoColumns(photo), before: pick(from), after: pick(to),
      ...(photoIntents?.length ? {
        intents: photoIntents.map((intent) => intent.preferredOver ? {
          ...intent,
          preferredOver: intent.preferredOver.flatMap((id) => {
            const other = previous.get(id);
            return other ? [photoKey(other)] : [];
          }),
        } : intent),
      } : {}),
    }];
  });
  // A game default also applies to photos imported after this transaction.
  for (const [game, teamJersey] of jerseys) {
    rows.push({ ...base(), ...common, game, photo: null, after: { teamJersey } });
  }
  return details ? [{ ...base(), ...common, game: null, photo: null, details }, ...rows] : rows;
}

export function gameRows(changes: ReadonlyMap<string, boolean>): AnnotationRow[] {
  const base = transactionBase("game");
  return [...changes].map(([game, included]) => ({
    ...base(), label: included ? "Included game" : "Excluded game", game, photo: null,
    before: { included: !included }, after: { included },
  }));
}

export const importRow = (transaction: string, details: Values): AnnotationRow => ({
  ...transactionBase("import", transaction)(), game: null, photo: null, details,
});

export const exportRow = (
  transaction: string,
  photo: PhotoRecord,
  file: string,
  edits: ExportEdits,
): AnnotationRow => ({
  ...transactionBase("export", transaction)(), ...photoColumns(photo),
  details: {
    file, rank: photo.selectionRank ?? photo.globalRank, score: photo.finalScore, edits,
  },
});

export function runRows(ranked: RankedGameOutput, settings: Values): {
  annotations: AnnotationRow[];
  results: ResultRow[];
} {
  const run = crypto.randomUUID();
  const row = transactionBase("run", run)();
  return {
    annotations: [{
      ...row, game: null, photo: null,
      details: { photos: ranked.photos.length, selected: ranked.selectedPhotos.length, settings },
    }],
    results: ranked.photos.map((photo) => ({
      v: 1, id: `${run}:${photo.id}`, run, at: row.at, ...photoColumns(photo),
      captureTime: photo.exif.captureTimeMs === null ? null : new Date(photo.exif.captureTimeMs).toISOString(),
      stage: photo.stageStatus,
      score: photo.finalScore,
      scores: {
        sharpness: photo.sharpnessSubScore, faceEyes: photo.faceEyeSubScore,
        movement: photo.movementSubScore, framing: photo.framingSubScore, editorial: photo.editorialSubScore,
      },
      rank: photo.globalRank,
      selected: photo.selectedForGame,
      selectionRank: photo.selectionRank,
      reason: photo.selectionReason,
      burst: photo.burstId,
      burstSize: photo.burstSize,
      decision: photo.operatorDecision,
      stars: photo.starRating,
    })),
  };
}

/** Annotations after all transactions, by upper-case photo key and game folder. */
export interface SavedAnnotations {
  photos: Map<string, Partial<AnnotatedFields>>;
  excludedGames: Set<string>;
  jerseys: Map<string, JerseyColor | null>;
}

// Other cleared fields are absent from a photo record.
const NULL_WHEN_CLEARED = new Set(["manualJerseyNumber", "manualPlayerName"]);
const FIELD_NAMES = new Set([
  "humanReview", "reviewNote", "reviewReconsider", "burstChoice",
  "operatorDecision", "operatorBlurry", "operatorWrongTeam", "disableAutoCrop", "cropAdjustment",
  "cropModeOverride", "disableGroupAutoCrop", "panoramicOverride", "scoreboardOverride", "starRating",
  "manualJerseyNumber", "manualPlayerName", "manualGroupCategory", "manualExcludedSubjectIds",
  "manualPrimarySubjectId", "exceptionalGroup", "teamJersey",
] satisfies Array<keyof AnnotatedFields>);

export function replayAnnotations(rows: Iterable<AnnotationRow>): SavedAnnotations {
  const photos = new Map<string, Values>();
  const excludedGames = new Set<string>();
  const jerseys = new Map<string, JerseyColor | null>();
  for (const { type, photo, game, after } of rows) {
    if (!after) continue;
    // Older workspaces have only per-photo jersey rows.
    if (type === "jersey" && game &&
        (after.teamJersey === "white" || after.teamJersey === "color" || after.teamJersey === null)) {
      jerseys.set(game, after.teamJersey);
    }
    if (type === "game" && game) {
      if (after.included === false) excludedGames.add(game);
      else excludedGames.delete(game);
    } else if (photo) {
      const key = photo.toUpperCase();
      const fields = photos.get(key) ?? {};
      for (const [name, value] of Object.entries(after)) {
        if (!(FIELD_NAMES as Set<string>).has(name)) continue;
        fields[name] = value === null && !NULL_WHEN_CLEARED.has(name) ? undefined : value;
      }
      photos.set(key, fields);
    }
  }
  return { photos: photos as SavedAnnotations["photos"], excludedGames, jerseys };
}

/**
 * Adds rows to the workspace files. Rows wait in the browser while the folder is
 * disconnected or cannot be written, and survive a page reload.
 */
export class WorkspaceLog {
  private pending: PendingRow[] = [];
  private data: FileSystemDirectoryHandle | null = null;
  private queue: Promise<void> = Promise.resolve();
  private unstored = false;
  private error: string | null = null;
  /** Waiting rows from an earlier page may already be in the files. */
  private mayBeWritten = new Set<string>();
  private readonly restored: Promise<void>;

  constructor(readonly workspaceId: string, private readonly onStatus: (status: LogStatus) => void = () => {}) {
    this.restored = loadPreference<PendingRow[]>(this.preferenceKey).then((saved) => {
      if (!Array.isArray(saved) || saved.length === 0) return;
      for (const { row } of saved) this.mayBeWritten.add(row.id);
      this.pending = [...saved, ...this.pending];
      this.report();
    }).catch(() => {});
  }

  /** Starts writing. Resolves when the waiting rows are written or have failed. */
  connect(workspace: Pick<PhotoWorkspace, "data">): Promise<void> {
    this.data = workspace.data;
    return this.flush();
  }

  append(annotations: readonly AnnotationRow[], results: readonly ResultRow[] = []): void {
    if (annotations.length + results.length === 0) return;
    this.pending.push(
      ...annotations.map((row): PendingRow => ({ file: "annotations", row })),
      ...results.map((row): PendingRow => ({ file: "results", row })),
    );
    this.unstored = true;
    this.report();
    void this.flush();
  }

  flush(): Promise<void> {
    this.queue = this.queue.then(async () => {
      await this.restored;
      if (!this.pending.length && !this.data) return;
      try {
        await withWorkspaceLock(this.workspaceId, async () => {
          // Another tab may have queued decisions or flushed our earlier batch.
          const data = this.data;
          const saved = await loadPreference<PendingRow[]>(this.preferenceKey).catch((error) => {
            if (!data) throw error;
            // Browser storage may be unavailable even when the drive is writable.
            return null;
          });
          const byId = new Map(saved?.map((entry) => [entry.row.id, entry]));
          for (const entry of this.pending) byId.set(entry.row.id, entry);
          const batch = [...byId.values()];
          if (!batch.length) return;
          this.pending = [...batch];
          for (const entry of saved ?? []) this.mayBeWritten.add(entry.row.id);
          if (this.unstored && saved !== null) {
            try {
              await savePreference(this.preferenceKey, batch);
              this.unstored = this.pending.length > batch.length;
              this.report();
            } catch (error) {
              if (!data) throw error;
            }
          }
          if (!data) {
            for (const id of byId.keys()) this.mayBeWritten.add(id);
            return;
          }
          for (const file of Object.keys(LOG_FILES) as LogFile[]) {
            let rows = batch.filter((entry) => entry.file === file).map((entry) => entry.row);
            if (rows.some((row) => this.mayBeWritten.has(row.id))) {
              const written = new Set((await readJsonl<{ id?: string }>(data, LOG_FILES[file])).map((row) => row.id));
              rows = rows.filter((row) => !written.has(row.id));
            }
            // A failure in the next file must not write these rows twice.
            for (const row of rows) this.mayBeWritten.add(row.id);
            await appendJsonl(data, LOG_FILES[file], rows);
          }
          if (saved !== null) await savePreference(this.preferenceKey, []);
          this.pending = this.pending.filter((entry) => !byId.has(entry.row.id));
          this.unstored = this.pending.length > 0;
          for (const id of byId.keys()) this.mayBeWritten.delete(id);
          this.error = null;
        });
      } catch (error) {
        this.error = error instanceof Error ? error.message : String(error);
      }
      this.report();
    });
    return this.queue;
  }

  /** All annotations, including those that are not written yet. */
  async read(): Promise<SavedAnnotations> {
    await this.flush();
    const rows = this.data ? await readJsonl<AnnotationRow>(this.data, LOG_FILES.annotations) : [];
    const waiting = this.pending.filter((entry) => entry.file === "annotations")
      .map((entry) => entry.row as AnnotationRow);
    return replayAnnotations([...rows, ...waiting]);
  }

  private get preferenceKey() {
    return `workspace_pending_${this.workspaceId}`;
  }

  get status(): LogStatus {
    return { pending: this.pending.length, error: this.error, atRisk: this.unstored };
  }

  private report() {
    this.onStatus(this.status);
  }
}
