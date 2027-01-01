import { useCallback, useRef, useState } from "react";
import { scanDirectoryHandle } from "../lib/sdScanner";
import { loadDirectoryHandle, saveDirectoryHandle } from "../lib/storage";
import { forecastCompletion, SpeedMeter } from "../lib/timeForecast";
import {
  importPhotos,
  openWorkspace,
  type ImportProgress,
  type ImportSummary,
  type PhotoWorkspace,
} from "../lib/workspace";
import { importRow, WorkspaceLog, type LogStatus } from "../lib/workspaceLog";

const HANDLE_KEY = "workspace_dir";
const PICKER_OPTIONS = { id: "hockey-pic-workspace", mode: "readwrite" } as const;
const EMPTY_LOG: LogStatus = { pending: 0, error: null, atRisk: false };
const IMPORT_PROGRESS_INTERVAL_MS = 200;

/** The open photo workspace, its annotation log and its photo import. */
export function useWorkspace() {
  const [workspace, setWorkspace] = useState<PhotoWorkspace | null>(null);
  /** The restored workspace needs permission before the app can write to it again. */
  const [isDisconnected, setIsDisconnected] = useState(false);
  const [logStatus, setLogStatus] = useState(EMPTY_LOG);
  const [importProgress, setImportProgress] = useState<ImportProgress | null>(null);
  const [importSummary, setImportSummary] = useState<ImportSummary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const logRef = useRef<WorkspaceLog | null>(null);
  const importAbortRef = useRef<AbortController | null>(null);

  const logFor = useCallback((id: string) => {
    if (logRef.current?.workspaceId === id) return logRef.current;
    const log: WorkspaceLog = new WorkspaceLog(id, (status) => {
      if (logRef.current === log) setLogStatus(status);
    });
    return log;
  }, []);

  /** Makes this the open workspace. */
  const attach = useCallback((next: PhotoWorkspace, log: WorkspaceLog) => {
    logRef.current = log;
    setLogStatus(log.status);
    setWorkspace(next);
    setIsDisconnected(false);
    setError(null);
    setImportSummary(null);
    void saveDirectoryHandle(HANDLE_KEY, next.root).catch(() => {});
  }, []);

  const close = useCallback(() => {
    logRef.current = null;
    setLogStatus(EMPTY_LOG);
    setWorkspace(null);
    setIsDisconnected(false);
    setError(null);
    setImportSummary(null);
  }, []);

  const pick = useCallback(
    async () => openWorkspace(await window.showDirectoryPicker!(PICKER_OPTIONS)),
    [],
  );

  /** After a page reload: keeps rows in the browser until the folder can be written. */
  const restore = useCallback(async (id: string): Promise<PhotoWorkspace | null> => {
    const log = logFor(id);
    logRef.current = log;
    setLogStatus(log.status);
    setIsDisconnected(true);
    try {
      const root = await loadDirectoryHandle(HANDLE_KEY);
      if (!root || ((await root.queryPermission?.(PICKER_OPTIONS)) ?? "granted") !== "granted") return null;
      const found = await openWorkspace(root);
      return found.id === id ? found : null;
    } catch {
      return null;
    }
  }, [logFor]);

  /** Needs a click, because the browser may ask for permission. */
  const reconnect = useCallback(async (id: string): Promise<PhotoWorkspace> => {
    const saved = await loadDirectoryHandle(HANDLE_KEY).catch(() => null);
    if (saved && ((await saved.requestPermission?.(PICKER_OPTIONS)) ?? "granted") === "granted") {
      const found = await openWorkspace(saved).catch(() => null);
      if (found?.id === id) return found;
    }
    const found = await pick();
    if (found.id !== id) {
      throw new Error(`"${found.name}" is another workspace. Choose the workspace you used before.`);
    }
    return found;
  }, [pick]);

  const importFrom = useCallback(async (
    target: PhotoWorkspace,
    source: FileSystemDirectoryHandle,
  ): Promise<ImportSummary> => {
    const controller = new AbortController();
    importAbortRef.current = controller;
    setError(null);
    setImportSummary(null);
    setImportProgress({ completed: 0, total: 0, currentFile: "" });
    try {
      const { signal } = controller;
      const assets = await scanDirectoryHandle(source, undefined, { signal }).catch((error: unknown) => {
        if (!signal.aborted || error !== signal.reason) throw error;
        return [];
      });
      if (assets.length === 0 && !signal.aborted) throw new Error(`Found no photos in "${source.name}".`);
      const meter = new SpeedMeter();
      let lastUpdate = -Infinity;
      const summary = await importPhotos({
        workspace: target, source, assets, signal,
        onProgress: (next) => {
          const now = performance.now();
          if (next.completed > 1 && now - lastUpdate < IMPORT_PROGRESS_INTERVAL_MS) return;
          lastUpdate = now;
          setImportProgress({ ...next, estimate: forecastCompletion(next, meter.add(next.completed, now)) });
        },
      });
      logRef.current?.append([importRow(summary.transaction, {
        source: summary.source, photos: summary.photos, files: summary.files, games: summary.games,
        alreadyImported: summary.alreadyImported, failed: summary.failedFiles.length, stopped: summary.stopped,
      })]);
      return summary;
    } finally {
      importAbortRef.current = null;
      setImportProgress(null);
    }
  }, []);

  return {
    workspace, isDisconnected, logStatus, importProgress, importSummary, error,
    logRef, logFor, attach, close, pick, restore, reconnect, importFrom,
    showImport: setImportSummary,
    showError: setError,
    stopImport: useCallback(() => importAbortRef.current?.abort(), []),
    dismiss: useCallback(() => {
      setError(null);
      setImportSummary(null);
    }, []),
  };
}
