import type { MediaStatus } from "../grpc/protocol";

export type StorageErrorClass =
  | "media_removed"
  | "permission_required"
  | "corrupt_file"
  | "transient"
  | "fatal";

export interface MediaProbeResult {
  status: MediaStatus;
  detail: string;
  checkedAtMs: number;
}

const MEDIA_REMOVED_NAMES = new Set([
  "NotFoundError",
  "NotReadableError",
  "InvalidStateError",
]);

const PERMISSION_ERROR_NAMES = new Set([
  "NotAllowedError",
  "SecurityError",
]);

const MEDIA_REMOVED_PATTERNS = [
  /not found/i,
  /no such file/i,
  /enoent/i,
  /enodev/i,
  /eio\b/i,
  /not readable/i,
  /could not be read/i,
  /requested file could not be read/i,
  /device.*removed/i,
  /volume.*unmounted/i,
  /disconnected/i,
  /invalidated/i,
];

const PERMISSION_PATTERNS = [
  /permission/i,
  /not allowed/i,
  /user activation/i,
  /access denied/i,
  /eacces/i,
];

const CORRUPT_FILE_PATTERNS = [
  /corrupt/i,
  /invalid jpeg/i,
  /invalid cr2/i,
  /could not be decoded/i,
  /unsupported container/i,
  /truncated/i,
  /bad exif/i,
];

/**
 * Classifies errors encountered while reading or processing photos so that
 * SD card removal / permission loss pauses media reads cleanly instead of
 * burning task retries or dead-lettering healthy photos.
 */
export function classifyStorageError(err: unknown): StorageErrorClass {
  const name = err instanceof Error ? err.name : "";
  const message = err instanceof Error ? err.message : String(err ?? "");

  if (PERMISSION_ERROR_NAMES.has(name) || PERMISSION_PATTERNS.some((p) => p.test(message))) {
    return "permission_required";
  }
  if (MEDIA_REMOVED_NAMES.has(name) || MEDIA_REMOVED_PATTERNS.some((p) => p.test(message))) {
    return "media_removed";
  }
  if (CORRUPT_FILE_PATTERNS.some((p) => p.test(message))) {
    return "corrupt_file";
  }
  if (
    name === "AbortError" ||
    name === "TimeoutError" ||
    name === "QuotaExceededError" ||
    /timeout|temporarily|busy|unavailable|locked|network/i.test(message)
  ) {
    return "transient";
  }
  return "fatal";
}

export function isMediaUnavailableClass(cls: StorageErrorClass): boolean {
  return cls === "media_removed" || cls === "permission_required";
}

interface PermissionQueryHandle {
  queryPermission?: (descriptor: { mode: "read" | "readwrite" }) => Promise<PermissionState>;
}

/**
 * Resolves a relative path (e.g. "DCIM/100CANON/IMG_0001.JPG") against a FileSystemDirectoryHandle.
 */
export async function resolveFileHandleByRelativePath(
  root: FileSystemDirectoryHandle,
  relativePath: string,
): Promise<FileSystemFileHandle> {
  const parts = relativePath
    .split("/")
    .map((p) => p.trim())
    .filter((p) => p.length > 0 && p !== ".");
  if (parts.length === 0) {
    throw new DOMException("Empty relative photo path", "NotFoundError");
  }
  let dir = root;
  for (let i = 0; i < parts.length - 1; i += 1) {
    dir = await dir.getDirectoryHandle(parts[i]!);
  }
  return dir.getFileHandle(parts[parts.length - 1]!);
}

/**
 * Non-destructively probes a FileSystemDirectoryHandle to determine whether
 * the SD card is mounted, readable, needs re-authorization, or was swapped
 * for a different card.
 */
export async function probeDirectoryHandle(
  handle: FileSystemDirectoryHandle | null | undefined,
  expectedSamplePath?: string,
): Promise<MediaProbeResult> {
  const checkedAtMs = Date.now();
  if (!handle) {
    return {
      status: "MEDIA_STATUS_DISCONNECTED",
      detail: "No source directory handle is available.",
      checkedAtMs,
    };
  }

  try {
    const permHandle = handle as unknown as PermissionQueryHandle;
    if (typeof permHandle.queryPermission === "function") {
      const state = await permHandle.queryPermission({ mode: "read" });
      if (state === "denied") {
        return {
          status: "MEDIA_STATUS_REAUTH_REQUIRED",
          detail: "Read permission for the SD card folder was revoked. Re-open the folder to resume.",
          checkedAtMs,
        };
      }
      if (state === "prompt") {
        return {
          status: "MEDIA_STATUS_REAUTH_REQUIRED",
          detail: "Browser needs permission re-confirmation after SD card reinsertion.",
          checkedAtMs,
        };
      }
    }

    if (expectedSamplePath) {
      try {
        const fileHandle = await resolveFileHandleByRelativePath(handle, expectedSamplePath);
        // Reading the File metadata verifies the volume is actually mounted & readable.
        await fileHandle.getFile();
        return {
          status: "MEDIA_STATUS_AVAILABLE",
          detail: `SD card "${handle.name}" is mounted and verified.`,
          checkedAtMs,
        };
      } catch (sampleErr) {
        const cls = classifyStorageError(sampleErr);
        if (cls === "permission_required") {
          return {
            status: "MEDIA_STATUS_REAUTH_REQUIRED",
            detail: "Read permission required after SD card reinsertion.",
            checkedAtMs,
          };
        }
        // Distinguish "volume mounted but different card" from "volume unmounted".
        const dirReadable = await canIterateDirectory(handle);
        if (dirReadable) {
          return {
            status: "MEDIA_STATUS_WRONG_CARD",
            detail: `Expected photo "${expectedSamplePath}" was not found on "${handle.name}".`,
            checkedAtMs,
          };
        }
        return {
          status: "MEDIA_STATUS_DISCONNECTED",
          detail: `SD card "${handle.name}" is disconnected.`,
          checkedAtMs,
        };
      }
    }

    const dirReadable = await canIterateDirectory(handle);
    if (!dirReadable) {
      return {
        status: "MEDIA_STATUS_DISCONNECTED",
        detail: `SD card "${handle.name}" is not readable.`,
        checkedAtMs,
      };
    }

    return {
      status: "MEDIA_STATUS_AVAILABLE",
      detail: `SD card "${handle.name}" is mounted and readable.`,
      checkedAtMs,
    };
  } catch (err) {
    const cls = classifyStorageError(err);
    if (cls === "permission_required") {
      return {
        status: "MEDIA_STATUS_REAUTH_REQUIRED",
        detail: err instanceof Error ? err.message : "Permission required to read SD card.",
        checkedAtMs,
      };
    }
    return {
      status: "MEDIA_STATUS_DISCONNECTED",
      detail: err instanceof Error ? err.message : "SD card is disconnected.",
      checkedAtMs,
    };
  }
}

async function canIterateDirectory(handle: FileSystemDirectoryHandle): Promise<boolean> {
  try {
    const iter = (
      handle as unknown as { values?: () => AsyncIterableIterator<FileSystemHandle> }
    ).values?.();
    if (!iter) return true;
    await iter.next();
    return true;
  } catch {
    return false;
  }
}

export interface MediaMonitorOptions {
  initialIntervalMs?: number;
  maxIntervalMs?: number;
  backoffFactor?: number;
}

/**
 * Adaptive polling monitor that watches for SD card reinsertion while jobs are
 * in JOB_STATE_WAITING_FOR_MEDIA and fires `onReconnected` as soon as the
 * volume becomes readable again.
 */
export class MediaMonitor {
  private timer: ReturnType<typeof setTimeout> | null = null;
  private running = false;
  private currentIntervalMs: number;
  private readonly initialIntervalMs: number;
  private readonly maxIntervalMs: number;
  private readonly backoffFactor: number;

  constructor(
    private readonly probe: () => Promise<MediaProbeResult>,
    private readonly onReconnected: (result: MediaProbeResult) => void,
    private readonly onProbeUpdate?: (result: MediaProbeResult) => void,
    options: MediaMonitorOptions = {},
  ) {
    this.initialIntervalMs = options.initialIntervalMs ?? 1_500;
    this.maxIntervalMs = options.maxIntervalMs ?? 15_000;
    this.backoffFactor = options.backoffFactor ?? 1.5;
    this.currentIntervalMs = this.initialIntervalMs;
  }

  get active(): boolean {
    return this.running;
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.currentIntervalMs = this.initialIntervalMs;
    this.scheduleNext();
  }

  stop(): void {
    this.running = false;
    if (this.timer) {
      clearTimeout(this.timer);
      this.timer = null;
    }
  }

  /** Triggers an immediate probe (e.g. on focus, visibilitychange, or Background Sync). */
  async probeNow(): Promise<MediaProbeResult> {
    const result = await this.probe();
    if (result.status === "MEDIA_STATUS_AVAILABLE") {
      this.stop();
      this.onReconnected({
        ...result,
        status: "MEDIA_STATUS_RECONNECTED",
      });
      return { ...result, status: "MEDIA_STATUS_RECONNECTED" };
    }
    this.onProbeUpdate?.(result);
    return result;
  }

  private scheduleNext(): void {
    if (!this.running) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      if (!this.running) return;
      void this.probe()
        .then((result) => {
          if (!this.running) return;
          if (result.status === "MEDIA_STATUS_AVAILABLE") {
            this.stop();
            this.onReconnected({
              ...result,
              status: "MEDIA_STATUS_RECONNECTED",
            });
            return;
          }
          this.onProbeUpdate?.(result);
          this.currentIntervalMs = Math.min(
            this.maxIntervalMs,
            Math.round(this.currentIntervalMs * this.backoffFactor),
          );
          this.scheduleNext();
        })
        .catch(() => {
          if (!this.running) return;
          this.currentIntervalMs = Math.min(
            this.maxIntervalMs,
            Math.round(this.currentIntervalMs * this.backoffFactor),
          );
          this.scheduleNext();
        });
    }, this.currentIntervalMs);
  }
}
