import type {
  ExportOptions,
  OperatorDecision,
  PhotoRecord,
  PortfolioConfig,
  RosterPlayer,
  ScoringWeights,
} from "../types";
import { formatFinderFileName } from "../lib/exporter";
import { scoreAndRankAllPhotos } from "../lib/portfolioRanker";
import { normalizeJerseyNumber, resolvePhotoPlayers } from "../lib/roster";

export type GalleryFilterTab =
  | "selected_200"
  | "all_ranked"
  | "burst_leaders"
  | "needs_review"
  | "picks"
  | "rejects"
  | "blurry";

export type GallerySortKey =
  | "rank"
  | "final_score"
  | "sharpness"
  | "face_eye"
  | "movement"
  | "capture_time"
  | "file_name";

export interface GalleryFilterState {
  tab: GalleryFilterTab;
  sortBy: GallerySortKey;
  sortDirection: "asc" | "desc";
  jerseyFilter: string | null; // null = all, "__unmatched__" = no target player
  gamePhotoIds: ReadonlySet<string> | null;
  searchQuery: string;
  minScore: number;
}

export const DEFAULT_GALLERY_FILTER: GalleryFilterState = {
  tab: "selected_200",
  sortBy: "rank",
  sortDirection: "asc",
  jerseyFilter: null,
  gamePhotoIds: null,
  searchQuery: "",
  minScore: 0,
};

function matchesSearch(photo: PhotoRecord, query: string): boolean {
  if (!query) return true;
  const q = query.toLowerCase();
  if (photo.fileName.toLowerCase().includes(q)) return true;
  if (photo.relativePath.toLowerCase().includes(q)) return true;
  if (photo.exif.cameraModel?.toLowerCase().includes(q)) return true;
  if (photo.layer2?.framingType.toLowerCase().includes(q)) return true;
  if (photo.layer3?.caption.toLowerCase().includes(q)) return true;
  if (photo.layer3?.actions.some((a) => a.toLowerCase().includes(q))) return true;
  if (photo.manualJerseyNumber && `#${photo.manualJerseyNumber}`.includes(q)) return true;
  if (photo.manualPlayerName?.toLowerCase().includes(q)) return true;
  for (const player of photo.matchedPlayers) {
    if (`#${player.jerseyNumber}`.includes(q)) return true;
    if (player.jerseyNumber.includes(q)) return true;
    if (player.playerName?.toLowerCase().includes(q)) return true;
  }
  return false;
}

function matchesJersey(photo: PhotoRecord, jerseyFilter: string | null): boolean {
  if (!jerseyFilter) return true;
  const targetPlayers = photo.matchedPlayers.filter((p) => p.isTargetTeam);
  if (jerseyFilter === "__unmatched__") {
    return targetPlayers.length === 0;
  }
  const normalized = normalizeJerseyNumber(jerseyFilter);
  if (photo.manualJerseyNumber && normalizeJerseyNumber(photo.manualJerseyNumber) === normalized) {
    return true;
  }
  return targetPlayers.some((p) => normalizeJerseyNumber(p.jerseyNumber) === normalized);
}

function comparePhotos(
  a: PhotoRecord,
  b: PhotoRecord,
  sortBy: GallerySortKey,
  direction: "asc" | "desc",
): number {
  const dir = direction === "asc" ? 1 : -1;
  switch (sortBy) {
    case "rank": {
      const ra = a.selectionRank ?? (a.globalRank ?? Number.MAX_SAFE_INTEGER) + 100_000;
      const rb = b.selectionRank ?? (b.globalRank ?? Number.MAX_SAFE_INTEGER) + 100_000;
      if (ra !== rb) return (ra - rb) * dir;
      return b.finalScore - a.finalScore;
    }
    case "final_score":
      return (a.finalScore - b.finalScore) * dir;
    case "sharpness":
      return (a.sharpnessSubScore - b.sharpnessSubScore) * dir;
    case "face_eye":
      return (a.faceEyeSubScore - b.faceEyeSubScore) * dir;
    case "movement":
      return (a.movementSubScore - b.movementSubScore) * dir;
    case "capture_time": {
      const ta = a.exif.captureTimeMs ?? a.lastModified;
      const tb = b.exif.captureTimeMs ?? b.lastModified;
      return (ta - tb) * dir;
    }
    case "file_name":
      return a.fileName.localeCompare(b.fileName) * dir;
  }
}

export function filterAndSortPhotos(
  photos: readonly PhotoRecord[],
  filter: GalleryFilterState,
): PhotoRecord[] {
  const query = filter.searchQuery.trim();
  const filtered = photos.filter((photo) => {
    if (filter.gamePhotoIds && !filter.gamePhotoIds.has(photo.id)) return false;
    if (filter.minScore > 0 && photo.finalScore < filter.minScore) return false;
    if (!matchesJersey(photo, filter.jerseyFilter)) return false;
    if (!matchesSearch(photo, query)) return false;

    switch (filter.tab) {
      case "selected_200":
        return photo.selectedForGame;
      case "all_ranked":
        return photo.stageStatus !== "rejected_blur";
      case "burst_leaders":
        return photo.isBurstLeader && photo.stageStatus !== "rejected_blur";
      case "needs_review":
        return (
          photo.stageStatus !== "rejected_blur" &&
          photo.operatorDecision === "auto" &&
          ((photo.layer3?.needsJerseyReview ?? false) ||
            (photo.selectedForGame &&
              photo.matchedPlayers.filter((p) => p.isTargetTeam).length === 0))
        );
      case "picks":
        return photo.operatorDecision === "pick";
      case "rejects":
        return photo.operatorDecision === "reject";
      case "blurry":
        return photo.stageStatus === "rejected_blur" || Boolean(photo.layer1?.isBlurry);
    }
  });

  return filtered.sort((a, b) =>
    comparePhotos(a, b, filter.sortBy, filter.sortDirection),
  );
}

export function applyOperatorDecision(
  photos: readonly PhotoRecord[],
  photoId: string,
  decision: OperatorDecision,
  weights: ScoringWeights,
  roster: RosterPlayer[],
  portfolioConfig: PortfolioConfig,
  targetTeamName: string,
) {
  const updated = photos.map((photo) =>
    photo.id === photoId
      ? {
          ...photo,
          operatorDecision: decision,
          starRating:
            decision === "pick"
              ? Math.max(photo.starRating, 4)
              : decision === "reject"
                ? 0
                : photo.starRating,
        }
      : photo,
  );
  return scoreAndRankAllPhotos(
    updated,
    weights,
    roster,
    portfolioConfig,
    targetTeamName,
  );
}

export function applyManualJerseyOverride(
  photos: readonly PhotoRecord[],
  photoId: string,
  jerseyNumber: string | null,
  playerName: string | null,
  weights: ScoringWeights,
  roster: RosterPlayer[],
  portfolioConfig: PortfolioConfig,
  targetTeamName: string,
) {
  const normalized = jerseyNumber ? normalizeJerseyNumber(jerseyNumber) : null;
  const updated = photos.map((photo) => {
    if (photo.id !== photoId) return photo;
    const matchedPlayers = resolvePhotoPlayers(
      photo.layer3?.detectedPlayers ?? [],
      roster,
      targetTeamName,
      normalized,
      playerName,
    );
    return {
      ...photo,
      manualJerseyNumber: normalized,
      manualPlayerName: playerName,
      matchedPlayers,
    };
  });
  return scoreAndRankAllPhotos(
    updated,
    weights,
    roster,
    portfolioConfig,
    targetTeamName,
  );
}

export function stepSelectionIndex(
  currentId: string | null,
  visiblePhotos: readonly PhotoRecord[],
  delta: number,
): string | null {
  if (visiblePhotos.length === 0) return null;
  if (!currentId) return visiblePhotos[0].id;
  const idx = visiblePhotos.findIndex((p) => p.id === currentId);
  if (idx === -1) return visiblePhotos[0].id;
  const next = Math.max(0, Math.min(visiblePhotos.length - 1, idx + delta));
  return visiblePhotos[next].id;
}

export interface ExportPreviewPlan {
  photoCount: number;
  totalEstimatedBytes: number;
  sampleFileNames: string[];
  missingRosterPlayers: RosterPlayer[];
  underTargetPlayers: RosterPlayer[];
}

export function summarizeExportPlan(
  photos: readonly PhotoRecord[],
  roster: readonly RosterPlayer[],
  targetTeamName: string,
  options: ExportOptions,
  portfolioConfig: PortfolioConfig,
): ExportPreviewPlan {
  const nonBlurry = photos.filter(
    (p) => p.operatorDecision !== "reject" && p.stageStatus !== "rejected_blur",
  );
  const candidates =
    options.exportScope === "selected_only"
      ? photos.filter((p) => p.selectedForGame)
      : options.exportScope === "selected_plus_alternates"
        ? nonBlurry
            .slice()
            .sort((a, b) => a.globalRank - b.globalRank)
            .slice(0, portfolioConfig.targetCount * 2)
        : nonBlurry;

  const sorted = [...candidates].sort((a, b) => {
    const ra = a.selectionRank ?? a.globalRank ?? Number.MAX_SAFE_INTEGER;
    const rb = b.selectionRank ?? b.globalRank ?? Number.MAX_SAFE_INTEGER;
    return ra - rb;
  });

  const namingMode =
    options.writeMode === "in_place_rename" ? "bracket_prefix" : "rank_first";
  const sampleFileNames = sorted.slice(0, 6).map((photo) => {
    const extMatch = photo.fileName.match(/\.[^.]+$/);
    const ext = extMatch ? extMatch[0].toLowerCase() : ".jpg";
    return options.renameWithRankAndPlayer
      ? formatFinderFileName(photo, ext, namingMode)
      : photo.fileName;
  });

  const counts = new Map<string, number>();
  for (const photo of sorted) {
    for (const mp of photo.matchedPlayers) {
      if (!mp.isTargetTeam) continue;
      const num = normalizeJerseyNumber(mp.jerseyNumber);
      counts.set(num, (counts.get(num) ?? 0) + 1);
    }
  }

  const targetRoster = roster.filter(
    (p) =>
      !targetTeamName ||
      p.team.toLowerCase().includes(targetTeamName.toLowerCase()) ||
      targetTeamName.toLowerCase().includes(p.team.toLowerCase()),
  );
  const missingRosterPlayers: RosterPlayer[] = [];
  const underTargetPlayers: RosterPlayer[] = [];
  for (const player of targetRoster) {
    const count = counts.get(normalizeJerseyNumber(player.jerseyNumber)) ?? 0;
    if (count < portfolioConfig.hardMinPerPlayer) {
      missingRosterPlayers.push(player);
    } else if (count < portfolioConfig.preferredMinPerPlayer) {
      underTargetPlayers.push(player);
    }
  }

  const totalEstimatedBytes = sorted.reduce((acc, p) => acc + p.fileSize, 0);

  return {
    photoCount: sorted.length,
    totalEstimatedBytes,
    sampleFileNames,
    missingRosterPlayers,
    underTargetPlayers,
  };
}
