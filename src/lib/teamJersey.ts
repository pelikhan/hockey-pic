import type {
  DetectedJerseyPlayer,
  JerseyColor,
  Keypoint2D,
  MatchedPlayer,
  PhotoRecord,
  RosterPlayer,
} from "../types";
import { resolvePhotoPlayers } from "./roster";

export const OPPONENT = "Opponent";
const LEFT_SHOULDER = 5;
const RIGHT_SHOULDER = 6;
const LEFT_HIP = 11;
const RIGHT_HIP = 12;
const MIN_KEYPOINT_SCORE = 0.3;
const SAMPLES_PER_AXIS = 21;

/**
 * Tuned on 126 hand-labeled players from two games on a real card. Between the two limits
 * the jersey is unclear, for example when arms or a dark number cover a white jersey.
 */
const WHITE_SHARE_MIN = 0.36;
const COLOR_SHARE_MAX = 0.28;
const BRIGHT_LEVEL = 0.6;

interface Point {
  x: number;
  y: number;
}

/** Shoulder and hip midpoints in pixels, with the half-width of the torso around that line. */
export function locateTorso(
  keypoints: readonly Keypoint2D[] | null,
  width: number,
  height: number,
): { top: Point; bottom: Point; across: Point; halfWidth: number } | null {
  if (!keypoints) return null;
  const pick = (indices: number[]) =>
    indices
      .map((index) => keypoints[index])
      .filter((point) => point && point.score >= MIN_KEYPOINT_SCORE)
      .map((point) => ({ x: point.x * width, y: point.y * height }));
  const shoulders = pick([LEFT_SHOULDER, RIGHT_SHOULDER]);
  const hips = pick([LEFT_HIP, RIGHT_HIP]);
  if (shoulders.length === 0 || hips.length === 0) return null;

  const middle = (points: Point[]) => ({
    x: points.reduce((sum, point) => sum + point.x, 0) / points.length,
    y: points.reduce((sum, point) => sum + point.y, 0) / points.length,
  });
  const top = middle(shoulders);
  const bottom = middle(hips);
  const length = Math.hypot(bottom.x - top.x, bottom.y - top.y);
  if (length < 12) return null;

  const across = { x: -(bottom.y - top.y) / length, y: (bottom.x - top.x) / length };
  const spread = (points: Point[]) =>
    points.length === 2
      ? Math.abs(
          (points[0].x - points[1].x) * across.x + (points[0].y - points[1].y) * across.y,
        ) / 2
      : 0;
  // Stay inside the body, because the ice behind a player is as bright as a white jersey.
  const halfWidth = Math.max(
    length * 0.2,
    Math.min(length * 0.5, Math.max(spread(shoulders), spread(hips))),
  );
  return { top, bottom, across, halfWidth };
}

/** Luma of the brightest surfaces in the frame (ice and boards), as the white reference. */
function measureWhiteReference(rgba: Uint8ClampedArray, width: number, height: number): number {
  const histogram = new Uint32Array(256);
  const step = Math.max(1, Math.floor(Math.sqrt((width * height) / 20_000)));
  let count = 0;
  for (let y = 0; y < height; y += step) {
    for (let x = 0; x < width; x += step) {
      histogram[lumaAt(rgba, (y * width + x) * 4)] += 1;
      count += 1;
    }
  }
  let remaining = count * 0.1;
  for (let level = 255; level > 0; level -= 1) {
    remaining -= histogram[level];
    if (remaining <= 0) return level;
  }
  return 0;
}

export function lumaAt(rgba: Uint8ClampedArray, index: number): number {
  return Math.round(0.299 * rgba[index] + 0.587 * rgba[index + 1] + 0.114 * rgba[index + 2]);
}

/** Compares the torso with the ice. Returns null when it can't be measured or is unclear. */
export function measureJerseyColor(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  keypoints: readonly Keypoint2D[] | null,
): JerseyColor | null {
  const torso = locateTorso(keypoints, width, height);
  if (!torso) return null;
  const reference = measureWhiteReference(rgba, width, height);
  if (reference < 60) return null;

  let samples = 0;
  let bright = 0;
  for (let row = 0; row < SAMPLES_PER_AXIS; row += 1) {
    // Only the upper part, because the hem has stripes and the pants are dark for both teams.
    const along = (0.6 * row) / (SAMPLES_PER_AXIS - 1);
    for (let column = 0; column < SAMPLES_PER_AXIS; column += 1) {
      const offset = ((2 * column) / (SAMPLES_PER_AXIS - 1) - 1) * torso.halfWidth;
      const x = Math.round(
        torso.top.x + (torso.bottom.x - torso.top.x) * along + torso.across.x * offset,
      );
      const y = Math.round(
        torso.top.y + (torso.bottom.y - torso.top.y) * along + torso.across.y * offset,
      );
      if (x < 0 || y < 0 || x >= width || y >= height) continue;
      samples += 1;
      if (lumaAt(rgba, (y * width + x) * 4) >= reference * BRIGHT_LEVEL) bright += 1;
    }
  }
  if (samples < (SAMPLES_PER_AXIS * SAMPLES_PER_AXIS) / 2) return null;
  const share = bright / samples;
  if (share >= WHITE_SHARE_MIN) return "white";
  return share < COLOR_SHARE_MAX ? "color" : null;
}

const COLOR_WORD =
  /\b(white|navy|blue|black|red|crimson|maroon|burgundy|green|teal|purple|orange|gold|yellow|gr[ae]y|silver|brown|pink)\b/i;

/** Reads the main color, which comes first, from a description such as "navy and kelly green". */
export function parseJerseyColor(description: string): JerseyColor | null {
  const main = COLOR_WORD.exec(description)?.[1].toLowerCase();
  if (!main || /^(gr[ae]y|silver)$/.test(main)) return null;
  return main === "white" ? "white" : "color";
}

type JerseyEvidence = Pick<PhotoRecord, "teamJersey" | "layer2" | "layer3">;

/** The main player wears the other team's jersey, by the operator's setting. */
export function isMainPlayerOpponentByJersey(photo: JerseyEvidence): boolean {
  const observed = photo.layer2?.jerseyColor;
  return Boolean(photo.teamJersey && observed && observed !== photo.teamJersey);
}

/**
 * Applies the operator's jersey setting to the players that the vision model found. The
 * measured color of the main player decides in both directions. The model's own description
 * of another player can only rule that player out.
 */
export function applyTeamJersey(
  players: readonly DetectedJerseyPlayer[],
  teamJersey: JerseyColor | null | undefined,
  mainPlayerColor: JerseyColor | null | undefined,
  targetTeamName: string,
): DetectedJerseyPlayer[] {
  if (!teamJersey) return [...players];
  return players.map((player) => {
    const measured = player.isPrimary ? mainPlayerColor : null;
    const observed = measured ?? player.jerseyColor;
    if (!observed) return player;
    if (observed !== teamJersey) return { ...player, team: OPPONENT };
    return measured ? { ...player, team: targetTeamName } : player;
  });
}

/** The players in a photo, with their team corrected by the operator's jersey setting. */
export function playersByJersey(
  photo: JerseyEvidence,
  targetTeamName: string,
): DetectedJerseyPlayer[] {
  const detected = photo.layer3?.detectedPlayers ?? [];
  if (detected.length > 0) {
    return applyTeamJersey(
      detected,
      photo.teamJersey,
      photo.layer2?.jerseyColor,
      targetTeamName,
    );
  }
  return isMainPlayerOpponentByJersey(photo)
    ? [{ team: OPPONENT, jerseyNumber: null, confidence: 0.9, isPrimary: true }]
    : [];
}

/** Matches the players in a photo with the roster. Manual assignments always win. */
export function matchPhotoPlayers(
  photo: PhotoRecord,
  roster: RosterPlayer[],
  targetTeamName: string,
): MatchedPlayer[] {
  return resolvePhotoPlayers(
    playersByJersey(photo, targetTeamName),
    roster,
    targetTeamName,
    photo.manualJerseyNumber,
    photo.manualPlayerName,
  );
}

/** The setting shared by all photos, "mixed" when games differ, or null when it is not set. */
export function sharedTeamJersey(
  photos: readonly PhotoRecord[],
): JerseyColor | "mixed" | null {
  if (photos.length === 0) return null;
  const first = photos[0].teamJersey;
  return photos.every((photo) => photo.teamJersey === first) ? (first ?? null) : "mixed";
}
