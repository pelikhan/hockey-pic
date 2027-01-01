import type {
  DetectedJerseyPlayer,
  JerseyColor,
  Keypoint2D,
  MatchedPlayer,
  PhotoRecord,
  RosterPlayer,
} from "../types";
import { resolvePhotoPlayers } from "./roster";
import { hasTargetTeamPanoramicAnchor, selectPanoramicVlmAnchor } from "./panoramicDetection";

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

/** Sample along the shoulder-to-hip axis and across it, even when the skater leans. */
export function locateTorso(
  keypoints: readonly Keypoint2D[] | null,
  width: number,
  height: number,
) {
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
  function pixelIndex(along: number, offset: number): number {
    const x = Math.round(top.x + (bottom.x - top.x) * along + across.x * offset);
    const y = Math.round(top.y + (bottom.y - top.y) * along + across.y * offset);
    return x < 0 || y < 0 || x >= width || y >= height ? -1 : (y * width + x) * 4;
  }
  return { top, bottom, across, length, halfWidth, pixelIndex };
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

/** Officials have repeated black/white bands running down most of the torso, not just trim. */
export function hasRefereeStripes(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  keypoints: readonly Keypoint2D[],
): boolean {
  const torso = locateTorso(keypoints, width, height);
  if (!torso || torso.halfWidth < 12) return false;

  // Square sample spacing makes changes across and along the jersey comparable.
  const columns = Math.min(48, Math.round(2 * torso.halfWidth));
  const step = (2 * torso.halfWidth) / columns;
  const rows = Math.round((0.72 * torso.length) / step);
  const upperRows = Math.ceil(rows / 4);
  const above = new Int8Array(columns);
  let stripedRows = 0;
  let stripedUpperRows = 0;
  let acrossChanges = 0;
  let alongChanges = 0;
  for (let row = 0; row < rows; row++) {
    const along = 0.06 + (row * step) / torso.length;
    let previous = 0;
    let changes = 0;
    let firstEdge = columns;
    let lastEdge = 0;
    let black = 0;
    let white = 0;
    for (let col = 0; col < columns; col++) {
      const index = torso.pixelIndex(along, (col + 0.5) * step - torso.halfWidth);
      if (index < 0) continue;
      const r = rgba[index];
      const g = rgba[index + 1];
      const b = rgba[index + 2];
      if (Math.max(r, g, b) - Math.min(r, g, b) > 40) continue;

      // Skip midtones so a soft edge or a fabric fold doesn't count as another stripe.
      const luma = lumaAt(rgba, index);
      const tone = luma <= 90 ? -1 : luma >= 155 ? 1 : 0;
      if (!tone) continue;
      if (tone < 0) black++;
      else white++;
      if (previous === -tone) {
        changes++;
        firstEdge = Math.min(firstEdge, col);
        lastEdge = col;
      }
      if (above[col] === -tone) alongChanges++;
      previous = tone;
      above[col] = tone;
    }
    acrossChanges += changes;
    // Require at least six alternating bands spread across the chest, not a small logo.
    if (
      changes >= 5 &&
      lastEdge - firstEdge >= columns * 0.55 &&
      Math.min(black, white) >= columns * 0.2 &&
      black + white >= columns * 0.6
    ) {
      stripedRows++;
      if (row < upperRows) stripedUpperRows++;
    }
  }
  // Large back numbers like 00 and 88 can mimic stripes below the shoulder yoke.
  return (
    stripedUpperRows >= upperRows / 2 &&
    stripedRows >= rows * 0.6 &&
    acrossChanges > 2 * alongChanges
  );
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

  const rowShares: number[] = [];
  for (let row = 0; row < SAMPLES_PER_AXIS; row += 1) {
    // Sample the core body (25%..75%) so white/dark shoulder yokes near the collar
    // and hem stripes or dark pants near the hips don't flip the jersey color.
    const along = 0.25 + (0.5 * row) / (SAMPLES_PER_AXIS - 1);
    let rowSamples = 0;
    let rowBright = 0;
    for (let column = 0; column < SAMPLES_PER_AXIS; column += 1) {
      const offset = ((2 * column) / (SAMPLES_PER_AXIS - 1) - 1) * torso.halfWidth;
      const index = torso.pixelIndex(along, offset);
      if (index < 0) continue;
      rowSamples += 1;
      if (lumaAt(rgba, index) >= reference * BRIGHT_LEVEL) rowBright += 1;
    }
    if (rowSamples >= SAMPLES_PER_AXIS / 2) {
      rowShares.push(rowBright / rowSamples);
    }
  }
  if (rowShares.length < SAMPLES_PER_AXIS / 2) return null;
  // Interquartile trimmed mean across torso rows drops opposite-color shoulder yokes,
  // chest stripes, or hem bands while preserving continuous precision on textured jerseys.
  rowShares.sort((a, b) => a - b);
  const trim = Math.floor(rowShares.length / 4);
  const core = rowShares.slice(trim, rowShares.length - trim);
  const share = core.reduce((sum, value) => sum + value, 0) / core.length;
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

type JerseyEvidence = Pick<
  PhotoRecord,
  "teamJersey" | "layer2" | "layer3" | "panoramicAction" | "panoramicOverride" | "matchedPlayers"
>;

/**
 * The main player wears the other team's jersey, by the operator's setting.
 * Panoramic action frames where either principal anchor (shooter OR goalie)
 * belongs to the target team are never suppressed as opponent-only.
 */
export function isMainPlayerOpponentByJersey(photo: JerseyEvidence): boolean {
  if (hasTargetTeamPanoramicAnchor(photo)) return false;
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
    const panoAnchorColor = selectPanoramicVlmAnchor(photo)?.jerseyColor ?? null;
    return applyTeamJersey(
      detected,
      photo.teamJersey,
      panoAnchorColor ?? photo.layer2?.jerseyColor,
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

export function missingTeamJersey(photo: Pick<PhotoRecord, "teamJersey">): boolean {
  return photo.teamJersey !== "white" && photo.teamJersey !== "color";
}

/** The setting shared by all photos, "mixed" when games differ, or null when it is not set. */
export function sharedTeamJersey(
  photos: readonly PhotoRecord[],
): JerseyColor | "mixed" | null {
  if (photos.length === 0) return null;
  const first = photos[0].teamJersey;
  return photos.every((photo) => photo.teamJersey === first) ? (first ?? null) : "mixed";
}

/** Short header label summarizing jersey settings across multiple games. */
export function summarizeGameJerseys(
  jerseys: ReadonlyArray<JerseyColor | "mixed" | null>,
): string {
  if (jerseys.length === 0) return "Not set";
  if (jerseys.includes("mixed")) return "Varies";
  let white = 0;
  let color = 0;
  for (const jersey of jerseys) {
    if (jersey === "white") white += 1;
    else if (jersey === "color") color += 1;
  }
  const setCount = white + color;
  if (setCount === 0) return "Not set";
  if (white === jerseys.length) return "All white";
  if (color === jerseys.length) return "All color";
  if (setCount === jerseys.length) return `${white} white, ${color} color`;
  return `${setCount} of ${jerseys.length} set`;
}
