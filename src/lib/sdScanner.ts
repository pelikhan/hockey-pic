import {
  DEFAULT_PIPELINE_CONFIG,
  type DiscoveredAsset,
  type PhotoRecord,
} from "../types.ts";
import { hammingDistanceHex } from "./imageMetrics.ts";
import { hasPreview, isPhotoBlurry, measuredPlayerSharpness } from "./photoAnalysis.ts";
import { hasTargetTeamPanoramicAnchor, isActivePanoramicPhoto } from "./panoramicDetection.ts";

const SKIPPED_NAMES_UPPER = new Set([
  "MISC",
  "EOSMISC",
  "THM",
  "SYSTEM VOLUME INFORMATION",
  "THUMBS.DB",
  "DESKTOP.INI",
]);

const RAW_EXTENSIONS = new Map<string, number>([
  ["cr3", 2],
  ["cr2", 1],
]);

const RASTER_EXTENSIONS = new Map<string, number>([
  ["jpg", 5],
  ["jpeg", 4],
  ["png", 3],
  ["webp", 2],
  ["heic", 1],
  ["heif", 1],
]);

const STAT_CONCURRENCY = 32;

export function shouldSkipEntryName(name: string): boolean {
  const trimmed = name.trim();
  if (!trimmed) return true;
  if (trimmed.startsWith(".")) return true; // Covers ._*, .DS_Store, .Spotlight-V100, .Trashes, .fseventsd
  if (SKIPPED_NAMES_UPPER.has(trimmed.toUpperCase())) return true;
  return false;
}

function normalizeRelativePath(rawPath: string): string {
  return rawPath
    .replace(/\\/g, "/")
    .replace(/^\/+/, "")
    .replace(/^\.\//, "");
}

function shouldSkipRelativePath(relPath: string): boolean {
  const parts = normalizeRelativePath(relPath).split("/").filter(Boolean);
  if (parts.length === 0) return true;
  for (const part of parts) {
    if (shouldSkipEntryName(part)) return true;
  }
  return false;
}

function splitDirStemExt(relPath: string): {
  dirNormalized: string;
  stem: string;
  stemKey: string;
  fileName: string;
  extLower: string;
} | null {
  const normalized = normalizeRelativePath(relPath);
  const slashIdx = normalized.lastIndexOf("/");
  const dirPart = slashIdx >= 0 ? normalized.slice(0, slashIdx) : "";
  const fileName = slashIdx >= 0 ? normalized.slice(slashIdx + 1) : normalized;
  const dotIdx = fileName.lastIndexOf(".");
  if (dotIdx <= 0 || dotIdx === fileName.length - 1) {
    return null;
  }
  const stem = fileName.slice(0, dotIdx);
  const extLower = fileName.slice(dotIdx + 1).toLowerCase();
  const dirNormalized = dirPart.toLowerCase();
  const stemNormalized = stem.toLowerCase();
  const stemKey = dirNormalized
    ? `${dirNormalized}/${stemNormalized}`
    : stemNormalized;

  return {
    dirNormalized,
    stem,
    stemKey,
    fileName,
    extLower,
  };
}

interface PendingPairEntry {
  stemKey: string;
  raw?: {
    extPriority: number;
    fileName: string;
    relativePath: string;
    file?: File;
    handle?: FileSystemFileHandle;
  };
  raster?: {
    extPriority: number;
    isJpeg: boolean;
    fileName: string;
    relativePath: string;
    file?: File;
    handle?: FileSystemFileHandle;
  };
}

function makeAssetId(stemKey: string): string {
  return `asset_${stemKey.replace(/[^a-z0-9/_-]+/gi, "_")}`;
}

async function resolveHandleFileSafe(
  handle: FileSystemFileHandle | undefined,
): Promise<File | undefined> {
  if (!handle || typeof handle.getFile !== "function") {
    return undefined;
  }
  try {
    return await handle.getFile();
  } catch {
    return undefined;
  }
}

async function finalizePairedEntries(
  pairMap: Map<string, PendingPairEntry>,
): Promise<DiscoveredAsset[]> {
  const entries = Array.from(pairMap.values());
  const assets: DiscoveredAsset[] = new Array(entries.length);

  let cursor = 0;
  const workerCount = Math.min(STAT_CONCURRENCY, Math.max(1, entries.length));

  const runWorker = async (): Promise<void> => {
    while (cursor < entries.length) {
      const idx = cursor++;
      const item = entries[idx]!;

      const rasterFile =
        item.raster?.file ?? (await resolveHandleFileSafe(item.raster?.handle));
      const rawFile =
        item.raw?.file ?? (await resolveHandleFileSafe(item.raw?.handle));

      const preferRaster = Boolean(item.raster);
      const primaryFile = preferRaster ? rasterFile : rawFile;
      const primaryHandle = preferRaster
        ? item.raster?.handle
        : item.raw?.handle;
      const fileName = preferRaster
        ? item.raster!.fileName
        : item.raw!.fileName;
      const relativePath = preferRaster
        ? item.raster!.relativePath
        : item.raw!.relativePath;

      const asset: DiscoveredAsset = {
        id: makeAssetId(item.stemKey),
        stemKey: item.stemKey,
        fileName,
        relativePath,
        fileSize: primaryFile?.size ?? rawFile?.size ?? 0,
        lastModified: primaryFile?.lastModified ?? rawFile?.lastModified ?? 0,
      };

      if (primaryFile) asset.primaryFile = primaryFile;
      if (primaryHandle) asset.primaryHandle = primaryHandle;

      if (item.raw) {
        asset.rawFileName = item.raw.fileName;
        if (rawFile) asset.rawFile = rawFile;
        if (item.raw.handle) asset.rawHandle = item.raw.handle;
      }

      if (item.raster?.isJpeg) {
        if (rasterFile) asset.jpegFile = rasterFile;
        if (item.raster.handle) asset.jpegHandle = item.raster.handle;
      }

      assets[idx] = asset;
    }
  };

  await Promise.all(Array.from({ length: workerCount }, () => runWorker()));

  assets.sort((a, b) =>
    a.relativePath.localeCompare(b.relativePath, undefined, {
      numeric: true,
      sensitivity: "base",
    }),
  );

  return assets;
}

function registerCandidateInPairMap(
  pairMap: Map<string, PendingPairEntry>,
  relativePath: string,
  file?: File,
  handle?: FileSystemFileHandle,
): boolean {
  const normalized = normalizeRelativePath(relativePath);
  if (shouldSkipRelativePath(normalized)) {
    return false;
  }

  const parsed = splitDirStemExt(normalized);
  if (!parsed) return false;

  const rawPriority = RAW_EXTENSIONS.get(parsed.extLower);
  const rasterPriority = RASTER_EXTENSIONS.get(parsed.extLower);
  if (rawPriority === undefined && rasterPriority === undefined) {
    return false;
  }

  let group = pairMap.get(parsed.stemKey);
  let createdNewGroup = false;
  if (!group) {
    group = { stemKey: parsed.stemKey };
    pairMap.set(parsed.stemKey, group);
    createdNewGroup = true;
  }

  if (rawPriority !== undefined) {
    if (!group.raw || rawPriority > group.raw.extPriority) {
      group.raw = {
        extPriority: rawPriority,
        fileName: parsed.fileName,
        relativePath: normalized,
        file,
        handle,
      };
    }
  } else if (rasterPriority !== undefined) {
    if (!group.raster || rasterPriority > group.raster.extPriority) {
      group.raster = {
        extPriority: rasterPriority,
        isJpeg: parsed.extLower === "jpg" || parsed.extLower === "jpeg",
        fileName: parsed.fileName,
        relativePath: normalized,
        file,
        handle,
      };
    }
  }

  return createdNewGroup;
}

/**
 * Recursively scan a FileSystemDirectoryHandle (e.g. EOS_DIGITAL SD card or DCIM folder),
 * skipping AppleDouble/macOS/Canon junk entries and pairing RAW + JPEG stems.
 */
export async function scanDirectoryHandle(
  dirHandle: FileSystemDirectoryHandle,
  onProgress?: (count: number) => void,
): Promise<DiscoveredAsset[]> {
  const pairMap = new Map<string, PendingPairEntry>();

  const walkDirectory = async (
    currentDir: FileSystemDirectoryHandle,
    prefix: string,
  ): Promise<void> => {
    const iterateEntries = async function* (): AsyncGenerator<
      [string, FileSystemFileHandle | FileSystemDirectoryHandle]
    > {
      if (typeof currentDir.entries === "function") {
        for await (const [entryName, entryHandle] of currentDir.entries()) {
          yield [entryName, entryHandle];
        }
      } else if (typeof currentDir.values === "function") {
        for await (const entryHandle of currentDir.values()) {
          yield [entryHandle.name, entryHandle];
        }
      }
    };

    for await (const [entryName, entryHandle] of iterateEntries()) {
      if (shouldSkipEntryName(entryName)) {
        continue;
      }
      const relPath = prefix ? `${prefix}/${entryName}` : entryName;
      if (entryHandle.kind === "directory") {
        await walkDirectory(entryHandle as FileSystemDirectoryHandle, relPath);
      } else if (entryHandle.kind === "file") {
        const added = registerCandidateInPairMap(
          pairMap,
          relPath,
          undefined,
          entryHandle as FileSystemFileHandle,
        );
        if (added && onProgress) {
          onProgress(pairMap.size);
        }
      }
    }
  };

  await walkDirectory(dirHandle, "");
  return finalizePairedEntries(pairMap);
}

/**
 * Scan a browser File[] array (e.g. `<input webkitdirectory>` fallback),
 * skipping AppleDouble/macOS/Canon junk paths and pairing RAW + JPEG stems.
 */
export async function scanFileList(files: File[]): Promise<DiscoveredAsset[]> {
  const pairMap = new Map<string, PendingPairEntry>();

  for (const file of files) {
    const webkitRel = (file as File & { webkitRelativePath?: string })
      .webkitRelativePath;
    const rawRelPath =
      webkitRel && webkitRel.trim().length > 0 ? webkitRel : file.name;
    registerCandidateInPairMap(pairMap, rawRelPath, file, undefined);
  }

  return finalizePairedEntries(pairMap);
}

function getEffectiveTimestampMs(photo: PhotoRecord): number {
  return photo.exif.captureTimeMs ?? photo.lastModified;
}

/**
 * Chronologically sorts photos, clusters consecutive shots within `burstGapMs`,
 * splits sub-bursts when `dHashHex` Hamming distance exceeds `maxHashDistance`,
 * and marks the top-K player focus candidates vs `"burst_duplicate"` frames.
 */
export function assignBursts(
  photos: PhotoRecord[],
  burstGapMs: number = DEFAULT_PIPELINE_CONFIG.burstGapMs,
  maxHashDistance: number = DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
  maxSurvivorsPerSubBurst: number = DEFAULT_PIPELINE_CONFIG.maxSurvivorsPerSubBurst,
): PhotoRecord[] {
  if (photos.length === 0) return [];

  const sorted = photos
    .map((p) => ({ ...p }))
    .sort((a, b) => {
      const dt = getEffectiveTimestampMs(a) - getEffectiveTimestampMs(b);
      if (dt !== 0) return dt;
      const relCmp = a.relativePath.localeCompare(b.relativePath, undefined, {
        numeric: true,
        sensitivity: "base",
      });
      if (relCmp !== 0) return relCmp;
      return a.fileName.localeCompare(b.fileName, undefined, {
        numeric: true,
        sensitivity: "base",
      });
    });

  const subBursts: PhotoRecord[][] = [];
  let currentGroup: PhotoRecord[] = [sorted[0]!];
  subBursts.push(currentGroup);

  for (let i = 1; i < sorted.length; i++) {
    const prev = sorted[i - 1]!;
    const curr = sorted[i]!;
    const deltaMs = getEffectiveTimestampMs(curr) - getEffectiveTimestampMs(prev);

    let sameBurst = deltaMs >= 0 && deltaMs <= burstGapMs;
    if (sameBurst) {
      const prevHash = prev.layer1?.dHashHex;
      const currHash = curr.layer1?.dHashHex;
      if (prevHash && currHash && prevHash.length === 16 && currHash.length === 16) {
        const dist = hammingDistanceHex(prevHash, currHash);
        if (dist > maxHashDistance) {
          sameBurst = false;
        }
      }
    }

    if (sameBurst) {
      currentGroup.push(curr);
    } else {
      currentGroup = [curr];
      subBursts.push(currentGroup);
    }
  }

  const kSurvivors = Math.max(1, Math.floor(maxSurvivorsPerSubBurst));

  for (let bIdx = 0; bIdx < subBursts.length; bIdx++) {
    const group = subBursts[bIdx]!;
    const burstId = `burst_${String(bIdx + 1).padStart(4, "0")}`;
    const burstSize = group.length;

    const eligibleIndices: number[] = [];
    for (let i = 0; i < group.length; i++) {
      const frame = group[i]!;
      frame.burstId = burstId;
      frame.burstIndex = i;
      frame.burstSize = burstSize;
      frame.isBurstLeader = false;

      if (frame.stageStatus === "burst_duplicate") {
        frame.stageStatus = frame.layer3 ? "layer3_scored" : frame.layer2 ? "layer2_scored" : "layer1_passed";
      }
      if (hasPreview(frame) && frame.layer2 && frame.operatorDecision !== "reject" && !isPhotoBlurry(frame)) {
        eligibleIndices.push(i);
      }
    }

    eligibleIndices.sort((idxA, idxB) => {
      const a = group[idxA]!;
      const b = group[idxB]!;
      const focusDiff = (measuredPlayerSharpness(b) ?? -1) - (measuredPlayerSharpness(a) ?? -1);
      if (focusDiff !== 0) return focusDiff;
      const posedDiff = Number(!!b.layer2?.playerCount) - Number(!!a.layer2?.playerCount);
      if (posedDiff !== 0) return posedDiff;
      const techDiff =
        (b.layer1?.technicalQuality ?? 0) - (a.layer1?.technicalQuality ?? 0);
      if (Math.abs(techDiff) > 1e-6) return techDiff;
      return idxA - idxB;
    });

    // When keeping >= 2 survivors from a sub-burst of >= 3 sharp frames, keep slot 1 as the
    // sharpest leader; if slot 2 is immediately adjacent (|idx2 - idx1| <= 1), promote the best
    // non-adjacent sharp frame within 5 player-focus points so downstream action scoring sees
    // temporally distinct moments from the burst.
    if (kSurvivors >= 2 && eligibleIndices.length >= 3) {
      const slot1Idx = eligibleIndices[0]!;
      const slot2Idx = eligibleIndices[1]!;
      if (Math.abs(slot2Idx - slot1Idx) <= 1) {
        const slot2Focus = measuredPlayerSharpness(group[slot2Idx]!);
        if (slot2Focus !== null) {
          const minFocus = slot2Focus - 5;
          const promotedPos = eligibleIndices.findIndex(
            (candIdx, pos) =>
              pos >= 2 &&
              Math.abs(candIdx - slot1Idx) >= 2 &&
              (measuredPlayerSharpness(group[candIdx]!) ?? -Infinity) >= minFocus,
          );
          if (promotedPos >= 2) {
            const [promotedIdx] = eligibleIndices.splice(promotedPos, 1);
            eligibleIndices.splice(1, 0, promotedIdx!);
          }
        }
      }
    }

    for (let rank = 0; rank < eligibleIndices.length; rank++) {
      const frame = group[eligibleIndices[rank]!]!;
      if (rank === 0) {
        frame.isBurstLeader = true;
      }
      if (rank >= kSurvivors && frame.operatorDecision !== "pick") {
        frame.stageStatus = "burst_duplicate";
      }
    }

    // Panoramic phase-preserving survival (`specs/panoramic-action.md` §9):
    // Within a shot-on-goal burst, preserve at most 1 best shooter-phase frame
    // (`windup`/`release`/`puck_in_flight`) and 1 best goalie-phase frame (`save`/`rebound`/`goal`)
    // when they would otherwise be hidden as `burst_duplicate`.
    const survivorSet = new Set<number>(
      eligibleIndices.filter((_, r) => r < kSurvivors || group[eligibleIndices[r]!]!.operatorDecision === "pick"),
    );
    const hasPhaseSurvived = (groupTag: "shot" | "save") =>
      [...survivorSet].some((idx) => {
        const p = group[idx]!.panoramicAction;
        if (!p || !p.isCandidate) return false;
        return groupTag === "shot"
          ? p.phase === "windup" || p.phase === "release" || p.phase === "puck_in_flight" || p.phase === "deflection"
          : p.phase === "save" || p.phase === "goalie_reaction" || p.phase === "goal" || p.phase === "aftermath";
      });

    const rescueBestPanoPhase = (groupTag: "shot" | "save") => {
      if (hasPhaseSurvived(groupTag)) return;
      let bestIdx = -1;
      let bestScore = -1;
      for (const idx of eligibleIndices) {
        if (survivorSet.has(idx)) continue;
        const cand = group[idx]!;
        const p = cand.panoramicAction;
        if (!p || !p.isCandidate) continue;
        if (cand.teamJersey && !hasTargetTeamPanoramicAnchor(cand) && p.perspective === "opponent_only") {
          continue;
        }
        const matchesGroup =
          groupTag === "shot"
            ? p.phase === "windup" || p.phase === "release" || p.phase === "puck_in_flight" || p.phase === "approach" || p.phase === "deflection"
            : p.phase === "save" || p.phase === "goalie_reaction" || p.phase === "goal" || p.phase === "aftermath";
        if (!matchesGroup) continue;
        const s = (p.scoreBreakdown?.panoramicScore ?? (p.geomScore ?? 0) * 100) + (isActivePanoramicPhoto(cand) ? 10 : 0);
        if (s > bestScore) {
          bestScore = s;
          bestIdx = idx;
        }
      }
      if (bestIdx >= 0) {
        const rescued = group[bestIdx]!;
        rescued.stageStatus = rescued.layer3 ? "layer3_scored" : rescued.layer2 ? "layer2_scored" : "layer1_passed";
        survivorSet.add(bestIdx);
      }
    };

    rescueBestPanoPhase("shot");
    rescueBestPanoPhase("save");
  }

  return sorted;
}
