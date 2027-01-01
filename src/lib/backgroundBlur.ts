import type { BackgroundBlurMode, BlurSubject, BoundingBoxNormalized, PhotoRecord } from "../types";
import { pointToSegmentDistPx, POSE_SKELETON_EDGES } from "./poseScoring";
import { lumaAt } from "./teamJersey";

function validBox(box: BoundingBoxNormalized | null | undefined): box is BoundingBoxNormalized {
  return !!box && box.x1 >= 0 && box.x1 < box.x2 && box.x2 <= 1 &&
    box.y1 >= 0 && box.y1 < box.y2 && box.y2 <= 1;
}

export function resolveBlurSubject(photo: PhotoRecord, mode: BackgroundBlurMode = "auto"): BlurSubject | undefined {
  if (mode === "off") return;
  const pose = photo.layer2;
  if (!pose || !pose.playerCount || pose.framingType === "no_subject" || pose.fallbackReason) return;
  const subjects = pose.groupInteraction?.subjects;
  const primary = subjects?.find((s) => s.subjectId === photo.manualPrimarySubjectId) ?? subjects?.[0];
  const box = primary?.box ?? pose.primarySubjectBox;
  if (!validBox(box)) return;
  return {
    mode,
    box,
    keypoints: primary ? primary.keypoints : pose.primaryKeypoints,
    eyeFocusBox: primary ? primary.eyeFocusBox : pose.eyeFocusBox,
  };
}

/** Look for pale ice/boards and distracting edges outside the player, not on a white jersey. */
export function hasDetailedRinkBackground(
  data: Uint8ClampedArray, width: number, height: number, box: BoundingBoxNormalized,
): boolean {
  const columns = Math.min(96, width);
  const rows = Math.min(64, height);
  const dx = Math.max(1, Math.round(width / 240));
  const dy = Math.max(1, Math.round(height / 240));
  let samples = 0, rink = 0, edges = 0;
  for (let row = 0; row < rows; row++) {
    const y = Math.floor((row + 0.5) * height / rows);
    for (let col = 0; col < columns; col++) {
      const x = Math.floor((col + 0.5) * width / columns);
      if (x + dx >= width || y + dy >= height) continue;
      if (x + dx >= box.x1 * width && x <= box.x2 * width &&
          y + dy >= box.y1 * height && y <= box.y2 * height) continue;
      const i = (y * width + x) * 4;
      const luma = lumaAt(data, i);
      const max = Math.max(data[i], data[i + 1], data[i + 2]);
      const min = Math.min(data[i], data[i + 1], data[i + 2]);
      samples++;
      if (luma > 162 && min > max * 0.62) rink++;
      if (Math.abs(luma - lumaAt(data, i + dx * 4)) > 24 ||
          Math.abs(luma - lumaAt(data, i + dy * width * 4)) > 24) edges++;
    }
  }
  // Skip tight portraits with little visible background and already smooth ice.
  return samples >= columns * rows * 0.1 && rink >= samples * 0.2 && edges >= samples * 0.01;
}

/** Zero over the player, fading to one in the background. All distances use oriented pixels. */
function backgroundMask(subject: BlurSubject, width: number, height: number): Float32Array {
  const { box, keypoints, eyeFocusBox } = subject;
  const mask = new Float32Array(width * height).fill(1);
  const bw = (box.x2 - box.x1) * width;
  const bh = (box.y2 - box.y1) * height;
  const points = (keypoints ?? []).map((p) =>
    p.score >= 0.3 && p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1
      ? { x: p.x * width, y: p.y * height } : null,
  );
  const feather = Math.max(2, Math.max(bw, bh) * 0.065);
  const protect = (i: number, distance: number) => {
    if (distance >= feather) return;
    const t = Math.max(0, distance / feather);
    mask[i] = Math.min(mask[i], t * t * (3 - 2 * t));
  };
  type Point = { x: number; y: number };
  function stroke(a: Point, b: Point, radius: number) {
    const pad = radius + feather;
    const left = Math.max(0, Math.floor(Math.min(a.x, b.x) - pad));
    const top = Math.max(0, Math.floor(Math.min(a.y, b.y) - pad));
    const right = Math.min(width, Math.max(a.x, b.x) + pad);
    const bottom = Math.min(height, Math.max(a.y, b.y) + pad);
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        protect(y * width + x, pointToSegmentDistPx(x + 0.5, y + 0.5, a.x, a.y, b.x, b.y) - radius);
      }
    }
  }

  const midpoint = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const ls = points[5], rs = points[6], lh = points[11], rh = points[12];
  const radius = Math.max(1, Math.max(bw, bh) * 0.085);
  if (ls && rs && lh && rh && points[13] && points[14]) {
    const shoulders = midpoint(ls, rs);
    const hips = midpoint(lh, rh);
    const span = Math.hypot(ls.x - rs.x, ls.y - rs.y);
    stroke(shoulders, hips, Math.max(1.65 * radius, span * 0.55));
    const head = points[0] ?? points[1] ?? points[2] ?? points[3] ?? points[4];
    stroke(shoulders, head ?? { x: shoulders.x, y: box.y1 * height + radius }, radius * 1.25);
  } else {
    // Sparse poses and close-ups need a continuous focus area, not isolated sharp joints.
    const cx = (box.x1 + box.x2) * width / 2;
    const cy = (box.y1 + box.y2) * height / 2;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const d = Math.hypot((x + 0.5 - cx) / bw, (y + 0.5 - cy) / bh);
        protect(y * width + x, (d - 0.5) * Math.min(bw, bh));
      }
    }
  }
  for (const [a, b] of POSE_SKELETON_EDGES) {
    const start = points[a];
    const end = points[b];
    if (start && end) stroke(start, end, radius);
    else if (start) stroke(start, start, radius);
    else if (end) stroke(end, end, radius);
  }
  if (validBox(eyeFocusBox)) {
    const { x1, y1, x2, y2 } = eyeFocusBox;
    const eye = { x: (x1 + x2) * width / 2, y: (y1 + y2) * height / 2 };
    stroke(eye, eye, Math.max(radius, (x2 - x1) * width * 0.65, (y2 - y1) * height * 0.65));
  }
  return mask;
}

/** Blur only the background, with bounded scratch space even on full-size camera images. */
export function blurBackground(
  data: Uint8ClampedArray, width: number, height: number, subject: BlurSubject,
): void {
  if (!validBox(subject.box)) return;
  const step = Math.ceil(Math.max(width, height) / 384);
  const w = Math.ceil(width / step);
  const h = Math.ceil(height / step);
  const mask = backgroundMask(subject, w, h);
  const grid = new Float32Array(w * h * 4);
  const temp = new Float32Array(grid.length);

  // Accumulate premultiplied background color and weight so jerseys don't bleed onto ice.
  for (let y = 0; y < height; y++) {
    const row = Math.floor(y / step) * w;
    for (let x = 0, i = y * width * 4; x < width; x++, i += 4) {
      const p = row + Math.floor(x / step);
      const weight = mask[p];
      grid[4 * p] += data[i] * weight;
      grid[4 * p + 1] += data[i + 1] * weight;
      grid[4 * p + 2] += data[i + 2] * weight;
      grid[4 * p + 3] += weight;
    }
  }

  const sigma = Math.max(1, Math.max(w, h) * 0.006);
  const radius = Math.ceil(3 * sigma);
  const kernel = Array.from({ length: radius + 1 }, (_, i) => Math.exp(-0.5 * (i / sigma) ** 2));
  for (const horizontal of [true, false]) {
    const from = horizontal ? grid : temp;
    const to = horizontal ? temp : grid;
    const stride = horizontal ? 4 : w * 4;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const i = (y * w + x) * 4;
        const start = -Math.min(radius, horizontal ? x : y);
        const end = Math.min(radius, horizontal ? w - x - 1 : h - y - 1);
        for (let c = 0; c < 4; c++) {
          let sum = 0;
          for (let k = start; k <= end; k++) sum += from[i + c + k * stride] * kernel[Math.abs(k)];
          to[i + c] = sum;
        }
      }
    }
  }

  // Interpolate the premultiplied overlay so neither the mask nor the blur shows block edges.
  for (let p = 0; p < mask.length; p++) {
    const i = p * 4;
    const scale = grid[i + 3] > 0 ? mask[p] / grid[i + 3] : 0;
    for (let c = 0; c < 3; c++) grid[i + c] *= scale;
    grid[i + 3] = mask[p];
  }
  for (let y = 0; y < height; y++) {
    const gy = Math.max(0, (y + 0.5) / step - 0.5);
    const top = Math.floor(gy);
    const dy = gy - top;
    const down = top + 1 < h ? w * 4 : 0;
    for (let x = 0, i = y * width * 4; x < width; x++, i += 4) {
      const gx = Math.max(0, (x + 0.5) / step - 0.5);
      const left = Math.floor(gx);
      const dx = gx - left;
      const a = (top * w + left) * 4;
      const b = left + 1 < w ? a + 4 : a;
      let keep = 0;
      for (let c = 3; c >= 0; c--) {
        const sample = (grid[a + c] * (1 - dx) + grid[b + c] * dx) * (1 - dy) +
          (grid[a + down + c] * (1 - dx) + grid[b + down + c] * dx) * dy;
        if (c === 3) keep = 1 - sample;
        else data[i + c] = data[i + c] * keep + sample;
      }
    }
  }
}
