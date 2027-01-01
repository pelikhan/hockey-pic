import { groupCategoryLabel } from "../lib/groupInteraction";
import { evaluateOffBalance } from "../lib/offBalance";
import { isPhotoBlurry } from "../lib/photoAnalysis";
import { isActivePanoramicPhoto } from "../lib/panoramicDetection";
import { isConfirmedMatch } from "../lib/roster";
import { captureTime, droppedAt, keptAt, type DroppableStepId, type TimeRange } from "./filterFunnel";
import type {
  ExifMetadata,
  FramingType,
  GroupInteractionCategory,
  HockeyPoseArchetype,
  OffBalanceCue,
  PanoramicActionType,
  PanoramicNarrativePerspective,
  PhotoRecord,
  PlayerFocusQuality,
  PoseArchetypeScores,
  RosterCoverageSummary,
  RosterPlayer,
  ScoreboardBacktrackEventKind,
  ShotOnGoalPhase,
} from "../types";

/** "all", "unassigned", or a key from `playerKey`. */
/** For example "1 portrait and 2 whole-body photos", or "" when nothing is missing. */
export function missingFramingText({
  missingPortraits,
  missingBody,
}: Pick<RosterCoverageSummary, "missingPortraits" | "missingBody">): string {
  return [
    missingPortraits > 0 && `${missingPortraits} ${missingPortraits === 1 ? "portrait" : "portraits"}`,
    missingBody > 0 && `${missingBody} whole-body ${missingBody === 1 ? "photo" : "photos"}`,
  ]
    .filter(Boolean)
    .join(" and ");
}

export type PlayerFilter = string;

export type GalleryTab = "selected" | "panoramic" | "off_balance" | "all" | "assigned" | "favorites" | "rejected";

/** A step shows survivors; `dropped:` shows only photos that left at that step. */
export type GalleryFilter = GalleryTab | DroppableStepId | `dropped:${DroppableStepId}`;

export type GallerySort =
  | "rank"
  | "panoramic"
  | "capture_time"
  | "sharpness"
  | "face_eyes"
  | "movement"
  | "framing"
  | "group_interaction"
  | "file_name";

export type GroupFilter =
  | "all"
  | "groups_only"
  | "celebrations"
  | "portraits"
  | "teammates"
  | "duels";

export const PANORAMIC_TYPE_LABELS: Record<PanoramicActionType, string> = {
  shot_on_goal: "Shot on Goal",
  breakaway: "Breakaway",
  one_timer: "One-Timer",
  cross_ice_pass: "Cross-Ice Pass",
  goalie_save: "Goalie Save",
  goal_scored: "Goal Scored",
  offensive_rush: "Offensive Rush",
  unknown: "Panoramic",
};

export const PANORAMIC_PHASE_LABELS: Record<ShotOnGoalPhase, string> = {
  approach: "Approach",
  windup: "Windup",
  release: "Release",
  puck_in_flight: "Puck in Flight",
  deflection: "Deflection",
  goalie_reaction: "Goalie Reaction",
  save: "Save",
  goal: "Goal",
  aftermath: "Aftermath",
  unknown: "Action",
};

export const PANORAMIC_PERSPECTIVE_LABELS: Record<PanoramicNarrativePerspective, string> = {
  offensive: "Offensive (Our Shot)",
  defensive: "Defensive (Our Save)",
  neutral: "Neutral",
  opponent_only: "Opponent Play",
};

export const SCOREBOARD_EVENT_LABELS: Record<ScoreboardBacktrackEventKind, string> = {
  goal_shot: "Goal Shot",
  goal_celebration: "Goal Celebration",
  penalty: "Penalty",
};

export function formatScoreboardSecondsBefore(deltaMs: number): string {
  const sec = Math.max(0, Math.round(deltaMs / 1000));
  if (sec < 60) return `${sec}s`;
  const mins = Math.floor(sec / 60);
  const rem = sec % 60;
  return rem === 0 ? `${mins}m` : `${mins}m ${rem}s`;
}

export interface GalleryView {
  filter: GalleryFilter;
  sort: GallerySort;
  query: string;
  player: PlayerFilter;
  /** Set by choosing a slot on the game timeline. */
  time: TimeRange | null;
  /** Optional multi-player group interaction filter. */
  group?: GroupFilter;
}

export const DEFAULT_GALLERY_VIEW: GalleryView = {
  filter: "selected",
  sort: "rank",
  query: "",
  player: "all",
  time: null,
  group: "all",
};

/** Thumbnails for cards and strips, analysis previews for fast Loupe navigation. */
export type LoadPhotoImage = (
  photo: PhotoRecord,
  variant: "thumbnail" | "preview",
) => Promise<Blob | null>;

export const FRAMING_LABELS: Record<FramingType, string> = {
  whole_body: "Whole Body",
  portrait_closeup: "Portrait",
  three_quarter: "Three-Quarter",
  distant_wide: "Wide",
  awkward_crop: "Awkward Crop",
  no_subject: "No Player Found",
};

export const POSE_ARCHETYPE_LABELS: Record<HockeyPoseArchetype, string> = {
  flying: "Flying / Dive",
  falling: "Falling / Ice",
  collision: "Collision / Scrum",
  goalie_save: "Goalie Save",
  celebration: "Celebration",
  shooting_reach: "Shot / Reach",
  skating_stride: "Skating Stride",
  gliding_upright: "Gliding",
  portrait_upper: "Upper Portrait",
  unknown: "Unknown",
};

const PLAYER_FOCUS_LABELS: Record<PlayerFocusQuality, string> = {
  tack_sharp: "Ultra sharp",
  sharp: "Sharp",
  soft: "Soft focus",
  back_focused: "Back-focused",
  blurry: "Blurry player",
};

export function formatPlayerFocus(layer2: NonNullable<PhotoRecord["layer2"]>): string {
  const quality = layer2.playerFocusQuality;
  // Cached results predating the separate torso check have not earned the new grade.
  if (quality === "tack_sharp" && layer2.torsoSharpnessScore === undefined) return "Tack sharp";
  return quality ? PLAYER_FOCUS_LABELS[quality] : "";
}

export const POSE_SCORE_ENTRIES: ReadonlyArray<{
  key: keyof PoseArchetypeScores;
  label: string;
}> = [
  { key: "onSkates", label: "On skates" },
  { key: "skatingStride", label: "Skating stride" },
  { key: "shootingReach", label: "Shot / stick reach" },
  { key: "collision", label: "Collision / scrum" },
  { key: "falling", label: "Falling / on ice" },
  { key: "flying", label: "Flying / diving" },
  { key: "goalieSave", label: "Goalie save" },
  { key: "celebration", label: "Celebration" },
];

const normalizeTeam = (team: string) => team.trim().toLowerCase().replace(/\s+/g, " ");

export function playerKey(player: Pick<RosterPlayer, "team" | "jerseyNumber">): string {
  return `${normalizeTeam(player.team)}::${player.jerseyNumber}`;
}

export interface DisplayPlayer {
  jerseyNumber: string;
  playerName: string | null;
  isManual: boolean;
  isPoseInferred?: boolean;
  isUnconfirmed?: boolean;
  source?: PhotoRecord["matchedPlayers"][number]["source"];
}

/** The player shown for a photo. A manual assignment wins over detection. */
export function resolvePhotoPlayer(photo: PhotoRecord): DisplayPlayer | null {
  if (photo.manualJerseyNumber !== null) {
    const matchedPrimary = photo.matchedPlayers.find(
      (p) => p.isPrimary && p.isTargetTeam && p.jerseyNumber === photo.manualJerseyNumber,
    );
    return {
      jerseyNumber: photo.manualJerseyNumber,
      playerName: photo.manualPlayerName ?? matchedPrimary?.playerName ?? null,
      isManual: true,
      isPoseInferred: false,
      source: "manual",
    };
  }
  const targets = photo.matchedPlayers.filter((p) => p.isTargetTeam && p.jerseyNumber);
  const match =
    targets.find((p) => p.isPrimary) ??
    [...targets].sort((a, b) => b.confidence - a.confidence)[0];
  return match
    ? {
        jerseyNumber: match.jerseyNumber,
        playerName: match.playerName,
        isManual: false,
        isPoseInferred: match.source === "pose_inference",
        isUnconfirmed: !isConfirmedMatch(photo, match),
        ...(match.source ? { source: match.source } : {}),
      }
    : null;
}

/** The photo and its sharp burst neighbors in shooting order, best `limit` by score. */
export function burstAlternatives(
  photos: readonly PhotoRecord[],
  photo: PhotoRecord,
  limit = 12,
): PhotoRecord[] {
  if (photo.burstSize <= 1) return [photo];
  return photos
    .filter((p) => p.burstId === photo.burstId && p.id !== photo.id && p.layer1 !== null && !isPhotoBlurry(p))
    .sort((a, b) => b.finalScore - a.finalScore)
    .slice(0, limit - 1)
    .concat(photo)
    .sort((a, b) => a.burstIndex - b.burstIndex);
}

export function formatPlayer(player: DisplayPlayer | null): string {
  if (!player?.jerseyNumber) return "Unassigned";
  if (!player.playerName && player.isManual) return `#${player.jerseyNumber}`;
  return `#${player.jerseyNumber} ${player.playerName ?? "Unknown player"}${player.isUnconfirmed ? " (unconfirmed)" : ""}`;
}

export function photoMatchesPlayer(photo: PhotoRecord, filter: PlayerFilter): boolean {
  if (filter === "all") return true;
  if (filter === "unassigned") return resolvePhotoPlayer(photo) === null;
  if (photo.manualJerseyNumber !== null) {
    // Manual assignments store no team; they always refer to the target roster.
    return filter.endsWith(`::${photo.manualJerseyNumber}`);
  }
  return photo.matchedPlayers.some((p) => p.isTargetTeam && playerKey(p) === filter);
}

const SHORT_GROUP_LABELS: Partial<Record<GroupInteractionCategory, string>> = {
  group_celebration: "Celebration",
  shared_portrait: "Portrait",
  player_connection: "Connection",
  duel: "Duel",
  coordinated_play: "Team play",
  goal_mouth_action: "Crease",
  group_reaction: "Reaction",
};

function activeGroupSubjectCount(photo: PhotoRecord): number {
  const gi = photo.layer2?.groupInteraction;
  if (!gi) return 0;
  const excluded = new Set(photo.manualExcludedSubjectIds ?? []);
  if (excluded.size === 0) return gi.subjects.length;
  return gi.subjects.filter((s) => !excluded.has(s.subjectId)).length;
}

/** Compact gallery badge text (e.g. "2P · Celebration") for genuine multi-subject interactions. */
export function formatGroupBadge(photo: PhotoRecord): string | null {
  const gi = photo.layer2?.groupInteraction;
  const count = activeGroupSubjectCount(photo);
  if (!gi || count < 2) return null;
  const cat = photo.manualGroupCategory ?? gi.primaryCategory;
  if (cat === "incidental_group" || cat === "unknown") return null;
  const short = SHORT_GROUP_LABELS[cat] ?? groupCategoryLabel(cat);
  return `${count}P · ${short}`;
}

export function photoMatchesGroupFilter(
  photo: PhotoRecord,
  groupFilter: GroupFilter = "all",
): boolean {
  if (groupFilter === "all") return true;
  const gi = photo.layer2?.groupInteraction;
  if (!gi || activeGroupSubjectCount(photo) < 2) return false;
  const cat = photo.manualGroupCategory ?? gi.primaryCategory;
  if (cat === "incidental_group" || cat === "unknown") return false;
  switch (groupFilter) {
    case "groups_only":
      return true;
    case "celebrations":
      return cat === "group_celebration" || cat === "group_reaction";
    case "portraits":
      return cat === "shared_portrait";
    case "teammates":
      return (
        cat === "player_connection" ||
        cat === "group_celebration" ||
        cat === "shared_portrait" ||
        cat === "coordinated_play" ||
        cat === "group_reaction"
      );
    case "duels":
      return cat === "duel" || cat === "goal_mouth_action";
  }
}

export function isRejected(photo: PhotoRecord): boolean {
  if (photo.operatorDecision === "pick") return false;
  return (
    photo.operatorDecision === "reject" ||
    photo.stageStatus === "error" ||
    isPhotoBlurry(photo)
  );
}

const OFF_BALANCE_LABELS: Record<OffBalanceCue["kind"], string> = {
  fall: "Fall / slide",
  airborne: "Airborne",
  bracing: "Bracing for a fall",
  stumble: "Stumble",
};

export function offBalanceLabel(photo: PhotoRecord): string | null {
  if (isRejected(photo) || photo.selectionReason === "excluded_blurry") return null;
  const kind = evaluateOffBalance(photo);
  return kind && kind !== "review" ? OFF_BALANCE_LABELS[kind] : null;
}

function matchesFilter(photo: PhotoRecord, filter: GalleryFilter): boolean {
  switch (filter) {
    case "selected":
      return photo.selectedForGame;
    case "panoramic":
      return isActivePanoramicPhoto(photo) && !isRejected(photo);
    case "off_balance":
      return offBalanceLabel(photo) !== null;
    case "assigned":
      return resolvePhotoPlayer(photo) !== null;
    case "favorites":
      return photo.operatorDecision === "pick";
    case "rejected":
      return isRejected(photo);
    case "all":
      return true;
    case "distinct":
    case "pose":
    case "player_sharp":
    case "jersey_ocr":
    case "action":
      return keptAt(photo, filter);
    default:
      return droppedAt(photo, filter.slice("dropped:".length) as DroppableStepId);
  }
}

const isInRange = (photo: PhotoRecord, range: TimeRange | null) =>
  range === null || (captureTime(photo) >= range.startMs && captureTime(photo) < range.endMs);

export function formatTimeRange({ startMs, endMs }: TimeRange): string {
  const format = new Intl.DateTimeFormat("en-US", {
    hour: "numeric",
    minute: "2-digit",
    second: endMs - startMs < 60_000 ? "2-digit" : undefined,
  });
  return format.formatRange(startMs, endMs);
}

export function countByFilter(
  photos: readonly PhotoRecord[],
  player: PlayerFilter = "all",
  time: TimeRange | null = null,
): Record<GalleryTab, number> {
  const counts: Record<GalleryTab, number> = {
    selected: 0,
    panoramic: 0,
    off_balance: 0,
    all: 0,
    assigned: 0,
    favorites: 0,
    rejected: 0,
  };
  for (const photo of photos) {
    if (!photoMatchesPlayer(photo, player) || !isInRange(photo, time)) continue;
    for (const key of Object.keys(counts) as GalleryTab[]) {
      if (matchesFilter(photo, key)) counts[key] += 1;
    }
  }
  return counts;
}

export function displayRank(photo: PhotoRecord, filter: GalleryFilter): number {
  return filter === "selected" ? (photo.selectionRank ?? photo.globalRank) : photo.globalRank;
}

export function filterAndSortPhotos(
  photos: readonly PhotoRecord[],
  view: GalleryView,
): PhotoRecord[] {
  const terms = view.query.toLowerCase().split(/\s+/).filter(Boolean);
  const groupFilter = view.group ?? "all";
  const visible = photos.filter((photo) => {
    if (
      !matchesFilter(photo, view.filter) ||
      !photoMatchesPlayer(photo, view.player) ||
      !photoMatchesGroupFilter(photo, groupFilter) ||
      !isInRange(photo, view.time)
    ) {
      return false;
    }
    if (terms.length === 0) return true;
    const gi = photo.layer2?.groupInteraction;
    const activeGroupCount = activeGroupSubjectCount(photo);
    const groupCat = photo.manualGroupCategory ?? gi?.primaryCategory;
    const balance = offBalanceLabel(photo);
    const haystack = [
      photo.relativePath,
      photo.fileName,
      formatPlayer(resolvePhotoPlayer(photo)),
      ...photo.matchedPlayers.map((p) => `#${p.jerseyNumber} ${p.playerName ?? ""}`),
      photo.layer2 ? FRAMING_LABELS[photo.layer2.framingType] : "",
      balance ? `off balance ${balance}` : "",
      photo.layer2?.poseArchetype && photo.layer2.poseArchetype !== "unknown"
        ? `${photo.layer2.poseArchetype} ${POSE_ARCHETYPE_LABELS[photo.layer2.poseArchetype]}`
        : "",
      photo.layer2?.playerFocusQuality
        ? `${photo.layer2.playerFocusQuality} ${formatPlayerFocus(photo.layer2)}`
        : "",
      gi && activeGroupCount >= 2 && groupCat && groupCat !== "incidental_group" && groupCat !== "unknown"
        ? `group ${activeGroupCount} players ${activeGroupCount}p ${groupCat} ${groupCategoryLabel(groupCat)}`
        : "",
      ...(photo.layer3?.actions ?? []),
      photo.layer3?.caption ?? "",
      photo.operatorWrongTeam ? "wrong team opponent" : "",
      isActivePanoramicPhoto(photo) && photo.panoramicAction
        ? `panoramic pano ${photo.panoramicAction.type} ${PANORAMIC_TYPE_LABELS[photo.panoramicAction.type]} ${photo.panoramicAction.phase} ${PANORAMIC_PHASE_LABELS[photo.panoramicAction.phase]} ${photo.panoramicAction.perspective}`
        : "",
      photo.scoreboardAnchor ? "scoreboard anchor bookmark" : "",
      photo.scoreboardBacktrack
        ? `scoreboard event ${photo.scoreboardBacktrack.eventKind} ${SCOREBOARD_EVENT_LABELS[photo.scoreboardBacktrack.eventKind]} ${photo.scoreboardBacktrack.anchorFileName}`
        : "",
    ]
      .join(" ")
      .replace(/_/g, " ")
      .toLowerCase();
    const compact = photo.fileName.toLowerCase();
    return terms.every((term) => haystack.includes(term) || compact.includes(term));
  });

  const byRank = (a: PhotoRecord, b: PhotoRecord) =>
    displayRank(a, view.filter) - displayRank(b, view.filter);
  const compare: Record<GallerySort, (a: PhotoRecord, b: PhotoRecord) => number> = {
    rank: byRank,
    panoramic: (a, b) =>
      (b.panoramicAction?.scoreBreakdown?.panoramicScore ?? 0) -
      (a.panoramicAction?.scoreBreakdown?.panoramicScore ?? 0),
    capture_time: (a, b) => captureTime(a) - captureTime(b),
    sharpness: (a, b) => b.sharpnessSubScore - a.sharpnessSubScore,
    face_eyes: (a, b) => b.faceEyeSubScore - a.faceEyeSubScore,
    movement: (a, b) => b.movementSubScore - a.movementSubScore,
    framing: (a, b) => b.framingSubScore - a.framingSubScore,
    group_interaction: (a, b) =>
      (b.layer2?.groupInteraction?.groupInteractionScore ?? -1) -
      (a.layer2?.groupInteraction?.groupInteractionScore ?? -1),
    file_name: (a, b) =>
      a.relativePath.localeCompare(b.relativePath, "en", { numeric: true }),
  };
  return visible.sort((a, b) => compare[view.sort](a, b) || byRank(a, b));
}

export function formatExif(exif: ExifMetadata): string {
  let shutter = exif.shutterLabel;
  if (!shutter && exif.exposureTimeSec) {
    shutter =
      exif.exposureTimeSec >= 0.5
        ? String(exif.exposureTimeSec)
        : `1/${Math.round(1 / exif.exposureTimeSec)}`;
  }
  return [
    shutter && (shutter.endsWith("s") ? shutter : `${shutter}s`),
    exif.fNumber && `f/${exif.fNumber}`,
    exif.iso && `ISO ${exif.iso}`,
  ]
    .filter(Boolean)
    .join(" · ");
}

export function formatAction(action: string): string {
  return action.replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());
}

/** The most specific detected action, or null when only generic labels exist. */
export function primaryAction(photo: PhotoRecord): string | null {
  const action = photo.layer3?.actions.find(
    (a) => a !== "unknown" && a !== "portrait" && a !== "team",
  );
  return action ? formatAction(action) : null;
}
