import {
  DEFAULT_PIPELINE_CONFIG,
  type BurstSelectionPolicy,
  type DiscoveredAsset,
  type PhotoRecord,
} from "../types.ts";
import {
  getControlEligibleIndices,
  selectBurstSurvivors,
  type BurstSelectionOptions,
} from "./burstSelection.ts";
import { resolveCaptureTime } from "./captureTime";
import { reconstructBursts, type BurstConfig } from "./burstReconstruction";
import { hasPreview, isPhotoBlurry, measuredPlayerSharpness } from "./photoAnalysis.ts";
import { hasTargetTeamPanoramicAnchor, isActivePanoramicPhoto } from "./panoramicDetection.ts";
import { rawExtensionPriority } from "./rawFormats";

const SKIPPED_NAMES_UPPER = new Set([
  "MISC",
  "EOSMISC",
  "THM",
  "SYSTEM VOLUME INFORMATION",
  "THUMBS.DB",
  "DESKTOP.INI",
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

export function comparePhotoPaths(a: string, b: string): number {
  return a.localeCompare(b, undefined, { numeric: true, sensitivity: "base" });
}

async function entryMetadata(
  entry: PendingPairEntry["raw"] | PendingPairEntry["raster"],
): Promise<{ size: number; lastModified: number } | undefined> {
  try {
    const file = entry?.file ?? await entry?.handle?.getFile();
    return file && { size: file.size, lastModified: file.lastModified };
  } catch {
    return undefined;
  }
}

async function finalizePairedEntries(
  pairMap: Map<string, PendingPairEntry>,
  signal?: AbortSignal,
): Promise<DiscoveredAsset[]> {
  const entries = Array.from(pairMap.values());
  const assets: DiscoveredAsset[] = new Array(entries.length);

  let cursor = 0;
  const workerCount = Math.min(STAT_CONCURRENCY, Math.max(1, entries.length));

  const runWorker = async (): Promise<void> => {
    while (cursor < entries.length && !signal?.aborted) {
      const idx = cursor++;
      const item = entries[idx]!;

      const rasterMetadata = await entryMetadata(item.raster);
      const rawMetadata = await entryMetadata(item.raw);

      const preferRaster = Boolean(item.raster);
      const primaryMetadata = preferRaster ? rasterMetadata : rawMetadata;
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
        fileSize: primaryMetadata?.size ?? rawMetadata?.size ?? 0,
        lastModified: primaryMetadata?.lastModified ?? rawMetadata?.lastModified ?? 0,
      };

      // Folder sources only retain handles; getFile() snapshots are opened on demand.
      const selectedFile = preferRaster ? item.raster?.file : item.raw?.file;
      if (selectedFile) asset.primaryFile = selectedFile;
      if (primaryHandle) asset.primaryHandle = primaryHandle;
      if (!primaryMetadata) asset.primaryReadFailed = true;

      if (item.raw) {
        asset.rawFileName = item.raw.fileName;
        if (item.raw.file) asset.rawFile = item.raw.file;
        if (rawMetadata) {
          asset.rawFileSize = rawMetadata.size;
          asset.rawLastModified = rawMetadata.lastModified;
        }
        if (item.raw.handle) asset.rawHandle = item.raw.handle;
      }

      if (item.raster?.isJpeg) {
        if (item.raster.file) asset.jpegFile = item.raster.file;
        if (item.raster.handle) asset.jpegHandle = item.raster.handle;
      }

      assets[idx] = asset;
    }
  };

  await Promise.all(Array.from({ length: workerCount }, () => runWorker()));
  signal?.throwIfAborted();

  assets.sort((a, b) => comparePhotoPaths(a.relativePath, b.relativePath));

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

  const rawPriority = rawExtensionPriority(parsed.extLower);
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
  options?: { maxPhotos?: number; signal: AbortSignal },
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
      options?.signal.throwIfAborted();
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
  options?.signal.throwIfAborted();
  if (options?.maxPhotos !== undefined) {
    // Pair and order filenames before opening any files, so only the small sample is read.
    const path = (entry: PendingPairEntry) => (entry.raster ?? entry.raw)!.relativePath;
    const first = [...pairMap.values()]
      .sort((a, b) => comparePhotoPaths(path(a), path(b)))
      .slice(0, options.maxPhotos);
    return finalizePairedEntries(new Map(first.map(entry => [entry.stemKey, entry])), options.signal);
  }
  return finalizePairedEntries(pairMap, options?.signal);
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

export function getEffectiveTimestampMs(photo: PhotoRecord): number {
  return resolveCaptureTime(photo).timestampMs ?? 0;
}

export function burstIdForIndex(index: number): string {
  return `burst_${String(index + 1).padStart(4, "0")}`;
}

/**
 * Applies burst metadata and survivor selection (`isBurstLeader` / `burst_duplicate`)
 * in place to a single chronologically ordered sub-burst group.
 */
export function applyBurstSelectionToGroup(
  group: PhotoRecord[],
  burstId: string,
  maxSurvivorsPerSubBurst: number = DEFAULT_PIPELINE_CONFIG.maxSurvivorsPerSubBurst,
  policy: BurstSelectionPolicy = DEFAULT_PIPELINE_CONFIG.burstSelectionPolicy ?? "distinct-v1",
  options?: BurstSelectionOptions,
): void {
  const burstSize = group.length;
  const kSurvivors = Math.max(1, Math.floor(maxSurvivorsPerSubBurst));

  for (let i = 0; i < group.length; i++) {
    const frame = group[i]!;
    frame.burstId = burstId;
    frame.burstIndex = i;
    frame.burstSize = burstSize;
    frame.isBurstLeader = false;

    if (frame.stageStatus === "burst_duplicate") {
      frame.stageStatus = frame.layer3
        ? "layer3_scored"
        : frame.layer2
          ? "layer2_scored"
          : "layer1_passed";
    }

    if (options?.minSharpnessGate !== undefined && hasPreview(frame) && frame.layer2) {
      if (isPhotoBlurry(frame, options.minSharpnessGate)) {
        frame.stageStatus = "rejected_blur";
      } else if (frame.stageStatus === "rejected_blur") {
        frame.stageStatus = frame.layer3 ? "layer3_scored" : "layer2_scored";
      }
    }
  }

  const eligibleIndices = getControlEligibleIndices(group, options?.minSharpnessGate);
  if (eligibleIndices.length === 0) return;

  const decision = selectBurstSurvivors(
    group,
    eligibleIndices,
    kSurvivors,
    policy,
    options,
  );
  const keptIndices = [...decision.keptIndices];

  // When keeping 1..k survivors from a sub-burst of >= 3 sharp frames under active policies,
  // preserve a qualifying multi-subject group upgrade in slot 2 (replacing the final non-pinned
  // survivor slot or filling slot 2 when Distinct collapsed to 1) if not already included.
  if (
    policy !== "control" &&
    policy !== "shadow" &&
    kSurvivors >= 2 &&
    eligibleIndices.length >= 3 &&
    decision.leaderIndex !== null &&
    keptIndices.length >= 1
  ) {
    const leaderFrame = group[decision.leaderIndex]!;
    const keptSetSoFar = new Set(keptIndices);
    const hasQualifyingGroup = (frame: PhotoRecord): boolean => {
      const gi = frame.layer2?.groupInteraction;
      return Boolean(
        gi &&
          gi.subjects.length >= 2 &&
          gi.primaryCategory !== "incidental_group" &&
          gi.primaryCategory !== "unknown",
      );
    };
    const alreadyKeptGroup = keptIndices.some((idx) => hasQualifyingGroup(group[idx]!));
    const replacingExistingSlot = keptIndices.length >= 2;
    const replaceSlotPos = keptIndices.length - 1;
    const referenceFrame = replacingExistingSlot
      ? group[keptIndices[replaceSlotPos]!]!
      : leaderFrame;
    const referenceFocus = measuredPlayerSharpness(referenceFrame);

    if (
      !alreadyKeptGroup &&
      (!replacingExistingSlot || referenceFrame.operatorDecision !== "pick") &&
      referenceFocus !== null
    ) {
      const s1Group = leaderFrame.layer2?.groupInteraction ?? null;
      const s1Subjects = s1Group?.subjects.length ?? 1;
      const s1SharpFaces =
        s1Group?.sharpness.sharpVisibleFaceCount ?? (leaderFrame.layer2?.eyesVisible ? 1 : 0);
      const s1Embrace = s1Group?.geometry.contactEmbraceScore ?? 0;

      let bestGroupIdx = -1;
      let bestGroupScore = -1;
      const focusMargin = replacingExistingSlot ? 6 : 8;
      for (const candIdx of eligibleIndices) {
        if (keptSetSoFar.has(candIdx)) continue;
        const cand = group[candIdx]!;
        if (!hasQualifyingGroup(cand)) continue;
        const gi = cand.layer2!.groupInteraction!;
        const primarySharp = measuredPlayerSharpness(cand);
        const geoBest = gi.categories[0]?.geometricScore ?? 0;
        const weightedSharp = gi.sharpness.weightedSharpness ?? primarySharp ?? 0;
        if (
          primarySharp === null ||
          primarySharp < referenceFocus - focusMargin ||
          geoBest < 55 ||
          weightedSharp < 52
        ) {
          continue;
        }
        const upgradesComposition =
          gi.subjects.length > s1Subjects ||
          gi.sharpness.sharpVisibleFaceCount > s1SharpFaces ||
          gi.geometry.contactEmbraceScore >= s1Embrace + 15 ||
          !s1Group ||
          s1Group.primaryCategory === "incidental_group" ||
          s1Group.primaryCategory === "unknown";
        if (!upgradesComposition) continue;

        if (gi.groupInteractionScore > bestGroupScore) {
          bestGroupScore = gi.groupInteractionScore;
          bestGroupIdx = candIdx;
        }
      }

      if (bestGroupIdx >= 0) {
        if (replacingExistingSlot) {
          keptIndices[replaceSlotPos] = bestGroupIdx;
        } else {
          keptIndices.push(bestGroupIdx);
        }
      }
    }
  }

  const keptSet = new Set(keptIndices);
  if (decision.leaderIndex !== null) {
    group[decision.leaderIndex]!.isBurstLeader = true;
  }

  for (const idx of eligibleIndices) {
    const frame = group[idx]!;
    if (!keptSet.has(idx) && frame.operatorDecision !== "pick") {
      frame.stageStatus = "burst_duplicate";
    }
  }

  // Panoramic phase-preserving survival (`specs/panoramic-action.md` §9):
  // Within a shot-on-goal burst, preserve at most 1 best shooter-phase frame
  // (`windup`/`release`/`puck_in_flight`/`deflection`) and 1 best goalie-phase frame
  // (`save`/`goalie_reaction`/`goal`/`aftermath`) when they would otherwise be hidden as `burst_duplicate`.
  const survivorSet = new Set<number>(
    eligibleIndices.filter((idx) => keptSet.has(idx) || group[idx]!.operatorDecision === "pick"),
  );
  const hasPhaseSurvived = (groupTag: "shot" | "save") =>
    [...survivorSet].some((idx) => {
      const p = group[idx]!.panoramicAction;
      if (!p || !p.isCandidate) return false;
      return groupTag === "shot"
        ? p.phase === "windup" || p.phase === "release" || p.phase === "puck_in_flight" || p.phase === "deflection"
        : p.phase === "save" || p.phase === "goalie_reaction" || p.phase === "goal" || p.phase === "aftermath";
    });

  const maxNonPinnedSurvivors = Math.max(2, kSurvivors);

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
      const s =
        (p.scoreBreakdown?.panoramicScore ?? (p.geomScore ?? 0) * 100) +
        (isActivePanoramicPhoto(cand) ? 10 : 0);
      if (s > bestScore) {
        bestScore = s;
        bestIdx = idx;
      }
    }
    if (bestIdx < 0) return;

    const nonPinnedSurvivors = [...survivorSet].filter((idx) => {
      const p = group[idx]!;
      return !(
        p.starRating > 0 ||
        p.operatorDecision === "pick" ||
        Boolean(p.manualJerseyNumber || p.manualPlayerName)
      );
    });

    if (nonPinnedSurvivors.length >= maxNonPinnedSurvivors) {
      // Replace a non-leader, non-pinned, non-panoramic survivor instead of exceeding the burst cap.
      const replaceable = nonPinnedSurvivors
        .filter((idx) => {
          if (idx === decision.leaderIndex) return false;
          const p = group[idx]!.panoramicAction;
          return !p?.isCandidate;
        })
        .sort(
          (a, b) =>
            (measuredPlayerSharpness(group[a]!) ?? 0) -
            (measuredPlayerSharpness(group[b]!) ?? 0),
        );

      const evictIdx = replaceable[0];
      if (evictIdx === undefined) return;
      survivorSet.delete(evictIdx);
      group[evictIdx]!.stageStatus = "burst_duplicate";
    }

    const rescued = group[bestIdx]!;
    rescued.stageStatus = rescued.layer3
      ? "layer3_scored"
      : rescued.layer2
        ? "layer2_scored"
        : "layer1_passed";
    survivorSet.add(bestIdx);
  };

  rescueBestPanoPhase("shot");
  rescueBestPanoPhase("save");
}

/** Reconstruct capture groups without changing the caller's array. */
export function groupBursts(
  photos: readonly PhotoRecord[],
  burstGapMs: number,
  maxHashDistance: number,
  config: BurstConfig = {},
): PhotoRecord[][] {
  return reconstructBursts(photos, { ...config, burstGapMs, maxHashDistance });
}

export function assignBursts(
  photos: PhotoRecord[],
  burstGapMs: number = DEFAULT_PIPELINE_CONFIG.burstGapMs,
  maxHashDistance: number = DEFAULT_PIPELINE_CONFIG.burstHashSplitDistance,
  maxSurvivorsPerSubBurst: number = DEFAULT_PIPELINE_CONFIG.maxSurvivorsPerSubBurst,
  policy: BurstSelectionPolicy = DEFAULT_PIPELINE_CONFIG.burstSelectionPolicy ?? "distinct-v1",
  options?: BurstSelectionOptions,
  config?: BurstConfig,
): PhotoRecord[] {
  const sorted = photos.map((p) => ({ ...p }));
  const subBursts = groupBursts(sorted, burstGapMs, maxHashDistance, config);
  for (let bIdx = 0; bIdx < subBursts.length; bIdx++) {
    const group = subBursts[bIdx]!;
    applyBurstSelectionToGroup(
      group,
      burstIdForIndex(bIdx),
      maxSurvivorsPerSubBurst,
      policy,
      options,
    );
  }

  return subBursts.flat();
}
