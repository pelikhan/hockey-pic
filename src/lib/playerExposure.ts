import type { BoundingBoxNormalized, Keypoint2D } from "../types";
import { percentileFromHistogram } from "./imageMetrics";
import { locateTorso, lumaAt } from "./teamJersey";

const SAMPLE_RADIUS = 7; // 15 x 15 samples per region, independent of preview size

/** Sample the head and jersey separately so a bright shirt can't hide a face in shadow. */
export function measurePlayerExposure(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  keypoints: readonly Keypoint2D[],
  eyeBox: BoundingBoxNormalized | null,
): number | null {
  if (rgba.length < width * height * 4) return null;

  const histogram = new Uint32Array(256);
  function regionScore(
    cx: number, cy: number,
    acrossX: number, acrossY: number,
    alongX: number, alongY: number,
    face: boolean,
  ): number | null {
    histogram.fill(0);
    let count = 0;
    let lost = 0;
    for (let row = -SAMPLE_RADIUS; row <= SAMPLE_RADIUS; row++) {
      for (let col = -SAMPLE_RADIUS; col <= SAMPLE_RADIUS; col++) {
        const x = Math.floor(cx + (acrossX * col + alongX * row) / SAMPLE_RADIUS);
        const y = Math.floor(cy + (acrossY * col + alongY * row) / SAMPLE_RADIUS);
        if (x < 0 || x >= width || y < 0 || y >= height) continue;
        const luma = lumaAt(rgba, (y * width + x) * 4);
        histogram[luma]++;
        count++;
        // Allow navy fabric, white numbers and glints; charge for detail nearing black/white.
        if (luma < 22) lost += Math.min(1, (22 - luma) / 15);
        if (luma > 246) lost += Math.min(1, (luma - 246) / 8);
      }
    }
    if (count < (2 * SAMPLE_RADIUS + 1) ** 2 / 2) return null;
    let penalty = Math.max(0, lost / count - 0.04) * 145;
    if (face) {
      // Look for readable highlights and tonal separation through the cage.
      const p10 = percentileFromHistogram(histogram, count, 0.1);
      const p90 = percentileFromHistogram(histogram, count, 0.9);
      penalty += Math.max(0, 120 - p90) * 0.55 + Math.max(0, 45 - (p90 - p10)) * 0.8;
    }
    return Math.max(0, 100 - penalty);
  }

  const torso = locateTorso(keypoints, width, height);
  let jersey: number | null = null;
  if (torso) {
    const { top, bottom, across, halfWidth } = torso;
    const dx = bottom.x - top.x;
    const dy = bottom.y - top.y;
    jersey = regionScore(
      top.x + 0.4 * dx, top.y + 0.4 * dy,
      across.x * halfWidth * 0.8, across.y * halfWidth * 0.8,
      0.35 * dx, 0.35 * dy, false,
    );
  }
  let head: number | null = null;
  if (eyeBox) {
    const w = (eyeBox.x2 - eyeBox.x1) * width;
    const h = (eyeBox.y2 - eyeBox.y1) * height;
    if (w >= 12 && h >= 12) {
      head = regionScore(
        eyeBox.x1 * width + w / 2, eyeBox.y1 * height + h / 2,
        w * 0.4, 0, 0, h * 0.4, true,
      );
    }
  }
  const score = head !== null && jersey !== null
    ? 0.6 * Math.min(head, jersey) + 0.4 * Math.max(head, jersey)
    : head ?? jersey;
  return score === null ? null : Math.round(score * 10) / 10;
}
