export interface ScannedPhotoEntry {
  /** Unique directory-scoped stem ID, e.g. "DCIM/101EOS7D/0Q2A0001" */
  id: string;
  fileName: string;
  relativePath: string;
  lastModified: number;
  sizeBytes: number;
}

export interface DetectedGameSession {
  id: string;
  index: number;
  label: string;
  startTimeMs: number;
  endTimeMs: number;
  photoCount: number;
  totalBytes: number;
  firstRelativePath: string;
  lastRelativePath: string;
  photoIds: Set<string>;
}

const PHOTO_EXT_RE = /\.(jpe?g|cr3|cr2)$/i;
const MIN_VALID_PHOTO_BYTES = 8 * 1024; // Rejects 4 KB macOS AppleDouble ._ stubs

/**
 * Filters out macOS AppleDouble resource forks (`._0Q2A7934.JPG`), hidden dotfiles,
 * Canon `.CTG`/`.THM` catalog files, and truncated stubs (< 8 KB).
 */
export function isValidCanonPhotoCandidate(
  fileName: string,
  sizeBytes?: number,
): boolean {
  const base = fileName.split("/").pop() ?? fileName;
  if (!base || base.startsWith(".") || base.startsWith("._")) {
    return false;
  }
  if (!PHOTO_EXT_RE.test(base)) {
    return false;
  }
  if (typeof sizeBytes === "number" && sizeBytes < MIN_VALID_PHOTO_BYTES) {
    return false;
  }
  return true;
}

/**
 * Builds a collision-proof photo group key scoped by parent folder + uppercase stem
 * so Canon 9999 -> 0001 folder rollovers (`101EOS7D/0Q2A0001.JPG` vs `102EOS7D/0Q2A0001.JPG`)
 * never collide.
 */
export function buildDirectoryScopedPhotoId(relativePath: string): string {
  const normalized = relativePath.replace(/\\/g, "/").replace(/^\/+/, "");
  const lastDot = normalized.lastIndexOf(".");
  const lastSlash = normalized.lastIndexOf("/");
  const withoutExt =
    lastDot > lastSlash ? normalized.slice(0, lastDot) : normalized;
  return withoutExt.toUpperCase();
}

/**
 * Partitions an SD card's discovered photos into chronological game sessions
 * separated by >= `gapThresholdMs` (default 45 minutes). Handles games that
 * cross Canon's 9,999-photo folder boundary (`100EOS7D` -> `101EOS7D`).
 */
export function detectGameSessions<T extends ScannedPhotoEntry>(
  entries: readonly T[],
  gapThresholdMs = 45 * 60 * 1000,
): DetectedGameSession[] {
  const valid = entries.filter((e) =>
    isValidCanonPhotoCandidate(e.fileName, e.sizeBytes),
  );
  if (valid.length === 0) {
    return [];
  }

  const sorted = [...valid].sort((a, b) => {
    if (a.lastModified !== b.lastModified) {
      return a.lastModified - b.lastModified;
    }
    return a.relativePath.localeCompare(b.relativePath);
  });

  const rawGroups: T[][] = [];
  let current: T[] = [];

  for (const item of sorted) {
    if (
      current.length === 0 ||
      item.lastModified - current[current.length - 1].lastModified <=
        gapThresholdMs
    ) {
      current.push(item);
    } else {
      rawGroups.push(current);
      current = [item];
    }
  }
  if (current.length > 0) {
    rawGroups.push(current);
  }

  return rawGroups.map((group, idx) => {
    const first = group[0];
    const last = group[group.length - 1];
    const totalBytes = group.reduce((acc, item) => acc + item.sizeBytes, 0);
    const dateLabel = formatGameTimestamp(first.lastModified);
    const index = idx + 1;
    return {
      id: `game_${index}_${first.lastModified}`,
      index,
      label: `Game ${index} · ${dateLabel} (${group.length.toLocaleString()} photos)`,
      startTimeMs: first.lastModified,
      endTimeMs: last.lastModified,
      photoCount: group.length,
      totalBytes,
      firstRelativePath: first.relativePath,
      lastRelativePath: last.relativePath,
      photoIds: new Set(group.map((g) => g.id)),
    };
  });
}

/**
 * Picks the best default game session on a multi-game SD card:
 * defaults to the most recent session with >= 100 photos (or the largest session).
 */
export function pickDefaultGameSession(
  sessions: readonly DetectedGameSession[],
): DetectedGameSession | null {
  if (sessions.length === 0) return null;
  for (let i = sessions.length - 1; i >= 0; i -= 1) {
    if (sessions[i].photoCount >= 100) {
      return sessions[i];
    }
  }
  return [...sessions].sort((a, b) => b.photoCount - a.photoCount)[0];
}

function formatGameTimestamp(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return "Unknown Date";
  const d = new Date(ms);
  return d.toLocaleString("en-US", {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

/**
 * Computes Hamming distance between two 16-hex-character (64-bit) dHash strings.
 */
export function dHashHammingDistance(hashA: string, hashB: string): number {
  if (!hashA || !hashB || hashA.length !== hashB.length) {
    return 64;
  }
  let dist = 0;
  for (let i = 0; i < hashA.length; i += 1) {
    const a = parseInt(hashA[i], 16);
    const b = parseInt(hashB[i], 16);
    if (Number.isNaN(a) || Number.isNaN(b)) return 64;
    let xor = a ^ b;
    while (xor > 0) {
      dist += xor & 1;
      xor >>= 1;
    }
  }
  return dist;
}

export interface BurstClusterCandidate {
  id: string;
  captureTimeMs: number;
  relativePath: string;
  dHashHex?: string;
}

/**
 * Groups high-speed continuous bursts (e.g. Canon EOS 7D Mark II 10 fps) into
 * `burstGroupId`s using capture timestamp proximity and optional perceptual dHash
 * continuity so camera pans to a new player start a fresh burst cluster.
 */
export function assignBurstGroupIds<T extends BurstClusterCandidate>(
  photos: readonly T[],
  burstWindowMs = 450,
  maxDHashDistance = 18,
): Map<string, { burstGroupId: string; burstIndex: number; burstSize: number }> {
  const sorted = [...photos].sort((a, b) => {
    if (a.captureTimeMs !== b.captureTimeMs) {
      return a.captureTimeMs - b.captureTimeMs;
    }
    return a.relativePath.localeCompare(b.relativePath);
  });

  const clusters: T[][] = [];
  let current: T[] = [];

  for (const item of sorted) {
    if (current.length === 0) {
      current.push(item);
      continue;
    }
    const prev = current[current.length - 1];
    const dt = Math.abs(item.captureTimeMs - prev.captureTimeMs);
    const withinTime = dt <= burstWindowMs;
    const withinVisual =
      !item.dHashHex ||
      !prev.dHashHex ||
      dHashHammingDistance(item.dHashHex, prev.dHashHex) <= maxDHashDistance;

    // Note: Canon JPEG EXIF DateTimeOriginal without SubSecTime has 1,000ms granularity.
    // When two sequential filenames share the exact same second (dt === 0) and similar dHash,
    // they belong to the same 10fps burst!
    if (withinTime && withinVisual && current.length < 16) {
      current.push(item);
    } else {
      clusters.push(current);
      current = [item];
    }
  }
  if (current.length > 0) {
    clusters.push(current);
  }

  const assignments = new Map<
    string,
    { burstGroupId: string; burstIndex: number; burstSize: number }
  >();
  clusters.forEach((cluster, idx) => {
    const burstGroupId = `burst_${String(idx + 1).padStart(4, "0")}`;
    cluster.forEach((photo, burstIndex) => {
      assignments.set(photo.id, {
        burstGroupId,
        burstIndex,
        burstSize: cluster.length,
      });
    });
  });

  return assignments;
}
