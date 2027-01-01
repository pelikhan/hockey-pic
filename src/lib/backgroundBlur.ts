import type {
  BackgroundBlurMode,
  BlurPlayerMask,
  BlurSubject,
  BoundingBoxNormalized,
  PhotoRecord,
} from "../types";
import { pointToSegmentDistPx, POSE_SKELETON_EDGES } from "./poseScoring";
import { lumaAt } from "./teamJersey";

function validBox(box: BoundingBoxNormalized | null | undefined): box is BoundingBoxNormalized {
  return !!box && box.x1 >= 0 && box.x1 < box.x2 && box.x2 <= 1 &&
    box.y1 >= 0 && box.y1 < box.y2 && box.y2 <= 1;
}

export function isPortraitFaceCloseup(pose: PhotoRecord["layer2"]): boolean {
  if (!pose || pose.playerCount !== 1 || pose.fallbackReason) return false;
  if (pose.framingType !== "portrait_closeup") return false;
  const subjects = pose.groupInteraction?.subjects;
  if ((subjects?.length ?? 0) > 1 || (pose.candidatePoses?.length ?? 0) > 1) return false;
  return Boolean(
    pose.eyesVisible ||
    pose.faceOrientation === "frontal" ||
    pose.faceOrientation === "three_quarter",
  );
}

export function resolveBlurSubject(photo: PhotoRecord, mode: BackgroundBlurMode = "auto"): BlurSubject | undefined {
  if (mode === "off") return;
  const pose = photo.layer2;
  if (!pose || !isPortraitFaceCloseup(pose)) return;
  const subjects = pose.groupInteraction?.subjects;
  const primary = subjects?.find((s) => s.subjectId === photo.manualPrimarySubjectId) ?? subjects?.[0];
  const box = primary?.box ?? pose.primarySubjectBox;
  if (!validBox(box)) return;
  const otherPlayers: BlurPlayerMask[] = [];
  for (const other of pose.otherPlayerBoxes ?? []) {
    if (validBox(other.box)) otherPlayers.push({ box: other.box });
  }
  return {
    mode,
    box,
    keypoints: primary ? primary.keypoints : pose.primaryKeypoints,
    eyeFocusBox: primary ? primary.eyeFocusBox : pose.eyeFocusBox,
    ...(otherPlayers.length > 0 ? { otherPlayers } : {}),
  };
}

/** Look for pale ice/boards and distracting edges outside detected players, not on a white jersey. */
export function hasDetailedRinkBackground(
  data: Uint8ClampedArray,
  width: number,
  height: number,
  box: BoundingBoxNormalized,
  otherBoxes: BoundingBoxNormalized[] = [],
): boolean {
  const columns = Math.min(96, width);
  const rows = Math.min(64, height);
  const dx = Math.max(1, Math.round(width / 240));
  const dy = Math.max(1, Math.round(height / 240));
  const excluded = [box, ...otherBoxes].filter(validBox);
  let samples = 0, rink = 0, edges = 0;
  for (let row = 0; row < rows; row++) {
    const y = Math.floor((row + 0.5) * height / rows);
    for (let col = 0; col < columns; col++) {
      const x = Math.floor((col + 0.5) * width / columns);
      if (x + dx >= width || y + dy >= height) continue;
      if (excluded.some((b) =>
        x + dx >= b.x1 * width && x <= b.x2 * width &&
        y + dy >= b.y1 * height && y <= b.y2 * height,
      )) continue;
      const i = (y * width + x) * 4;
      const luma = lumaAt(data, i);
      const max = Math.max(data[i], data[i + 1], data[i + 2]);
      const min = Math.min(data[i], data[i + 1], data[i + 2]);
      samples++;
      if (luma > 162 && min > max * 0.72) rink++;
      if (Math.abs(luma - lumaAt(data, i + dx * 4)) > 24 ||
          Math.abs(luma - lumaAt(data, i + dy * width * 4)) > 24) edges++;
    }
  }
  // Skip tight portraits with little visible background and already smooth ice.
  return samples >= columns * rows * 0.1 && rink >= samples * 0.2 && edges >= samples * 0.01;
}

type Point = { x: number; y: number };

function sampleLuma(gridLuma: Float32Array, width: number, height: number, x: number, y: number): number {
  const ix = Math.max(0, Math.min(width - 1, Math.round(x)));
  const iy = Math.max(0, Math.min(height - 1, Math.round(y)));
  return gridLuma[iy * width + ix];
}

function protectPlayerMask(
  mask: Float32Array,
  player: BlurPlayerMask,
  width: number,
  height: number,
  gridLuma?: Float32Array,
): void {
  if (!validBox(player.box)) return;
  const { box, keypoints, eyeFocusBox } = player;
  const bw = (box.x2 - box.x1) * width;
  const bh = (box.y2 - box.y1) * height;
  const scale = Math.max(bw, bh);
  const points = (keypoints ?? []).map((p) =>
    p.score >= 0.3 && p.x >= 0 && p.x <= 1 && p.y >= 0 && p.y <= 1
      ? { x: p.x * width, y: p.y * height } : null,
  );
  const feather = Math.max(2, scale * 0.08);
  const protect = (i: number, distance: number) => {
    if (distance >= feather) return;
    const t = Math.max(0, distance / feather);
    mask[i] = Math.min(mask[i], t * t * (3 - 2 * t));
  };
  function stroke(a: Point, b: Point, radius: number) {
    const pad = radius + feather;
    const left = Math.max(0, Math.floor(Math.min(a.x, b.x) - pad));
    const top = Math.max(0, Math.floor(Math.min(a.y, b.y) - pad));
    const right = Math.min(width, Math.ceil(Math.max(a.x, b.x) + pad));
    const bottom = Math.min(height, Math.ceil(Math.max(a.y, b.y) + pad));
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        protect(y * width + x, pointToSegmentDistPx(x + 0.5, y + 0.5, a.x, a.y, b.x, b.y) - radius);
      }
    }
  }

  const midpoint = (a: Point, b: Point) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  const ls = points[5], rs = points[6], lh = points[11], rh = points[12];
  // Generous radius for bulky hockey gear (pads, loose jersey, gloves, skates).
  const radius = Math.max(1.5, scale * 0.11);
  if (ls && rs && lh && rh && points[13] && points[14]) {
    const shoulders = midpoint(ls, rs);
    const hips = midpoint(lh, rh);
    const span = Math.hypot(ls.x - rs.x, ls.y - rs.y);
    stroke(shoulders, hips, Math.max(1.9 * radius, span * 0.72));
    stroke(ls, lh, radius * 1.15);
    stroke(rs, rh, radius * 1.15);
    stroke(ls, rs, radius * 1.15);
    stroke(lh, rh, radius * 1.2);
    const head = points[0] ?? points[1] ?? points[2] ?? points[3] ?? points[4];
    const headTop = { x: (head ?? shoulders).x, y: Math.min((head ?? shoulders).y, box.y1 * height + radius * 0.7) };
    stroke(shoulders, headTop, radius * 1.35);
  } else {
    // Sparse poses and close-ups need a continuous focus area, not isolated sharp joints.
    const cx = (box.x1 + box.x2) * width / 2;
    const cy = (box.y1 + box.y2) * height / 2;
    const rx = bw * 0.56;
    const ry = bh * 0.56;
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const d = Math.hypot((x + 0.5 - cx) / rx, (y + 0.5 - cy) / ry);
        protect(y * width + x, (d - 1) * Math.min(rx, ry));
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

  // Extend beyond wrist keypoints for bulky hockey gloves.
  for (const [elbowIdx, wristIdx] of [[7, 9], [8, 10]] as const) {
    const elbow = points[elbowIdx], wrist = points[wristIdx];
    if (!elbow || !wrist) continue;
    const edx = wrist.x - elbow.x, edy = wrist.y - elbow.y;
    const len = Math.hypot(edx, edy);
    if (len > 0.5) {
      const ext = Math.min(radius * 0.75, len * 0.4);
      stroke(wrist, { x: wrist.x + (edx / len) * ext, y: wrist.y + (edy / len) * ext }, radius * 0.95);
    }
  }

  // Extend below ankle keypoints so skate boots, toe caps, heels and blades stay sharp.
  const boxBottomY = box.y2 * height;
  for (const [kneeIdx, ankleIdx] of [[13, 15], [14, 16]] as const) {
    const knee = points[kneeIdx], ankle = points[ankleIdx];
    if (!ankle) continue;
    const footDrop = Math.max(radius * 1.15, boxBottomY - ankle.y);
    const skateY = Math.min(height - 1, ankle.y + footDrop);
    const dirX = knee ? Math.sign(ankle.x - knee.x) : 0;
    const heelX = Math.max(0, Math.min(width - 1, ankle.x - radius * 0.85));
    const toeX = Math.max(0, Math.min(width - 1, ankle.x + radius * 0.85 + dirX * radius * 0.35));
    stroke(ankle, { x: ankle.x, y: skateY }, radius * 1.1);
    stroke({ x: heelX, y: skateY }, { x: toeX, y: skateY }, radius * 0.95);
  }

  if (validBox(eyeFocusBox)) {
    const { x1, y1, x2, y2 } = eyeFocusBox;
    const eye = { x: (x1 + x2) * width / 2, y: (y1 + y2) * height / 2 };
    stroke(eye, eye, Math.max(radius * 1.15, (x2 - x1) * width * 0.7, (y2 - y1) * height * 0.7));
  }

  // Protect the hockey stick shaft & blade extending from the player's wrists onto the ice.
  const lw = points[9], rw = points[10];
  if (lw && rw) {
    const upper = lw.y <= rw.y ? lw : rw;
    const lower = lw.y <= rw.y ? rw : lw;
    const sdx = lower.x - upper.x;
    const sdy = lower.y - upper.y;
    const sdist = Math.hypot(sdx, sdy);
    const stickRadius = Math.max(2, scale * 0.048);
    stroke(upper, lower, stickRadius * 1.15);

    if (sdist >= 1.5 && gridLuma) {
      const baseUx = sdx / sdist;
      const baseUy = sdy / sdist;
      const maxAnkleY = Math.max(
        boxBottomY,
        points[15]?.y ?? 0,
        points[16]?.y ?? 0,
      );
      const iceFloorY = Math.min(height - 1, maxAnkleY + bh * 0.14);
      const maxLen = scale * 1.15;
      const stepPx = Math.max(1.5, stickRadius * 0.45);
      const traceRay = (start: Point, ux0: number, uy0: number, rayMaxLen: number) => {
        let cur = { ...start };
        let ux = ux0, uy = uy0;
        let traveled = 0;
        let gapSteps = 0;
        const baseAngle = Math.atan2(uy0, ux0);
        while (traveled < rayMaxLen) {
          let bestPt: Point | null = null;
          let bestScore = 0;
          const angles = [-0.42, -0.28, -0.14, 0, 0.14, 0.28, 0.42];
          for (const da of angles) {
            const a = Math.atan2(uy, ux) + da;
            // Keep tracking within ±38 deg of the wrist-to-wrist shaft direction.
            const diff = Math.atan2(Math.sin(a - baseAngle), Math.cos(a - baseAngle));
            if (Math.abs(diff) > 0.66) continue;
            const nx = cur.x + Math.cos(a) * stepPx;
            const ny = cur.y + Math.sin(a) * stepPx;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height || ny > iceFloorY) continue;
            const l = sampleLuma(gridLuma, width, height, nx, ny);
            const px = -Math.sin(a), py = Math.cos(a);
            const side = Math.max(2, stickRadius * 1.3);
            const bg1 = sampleLuma(gridLuma, width, height, nx + px * side, ny + py * side);
            const bg2 = sampleLuma(gridLuma, width, height, nx - px * side, ny - py * side);
            const localBg = Math.max(bg1, bg2);
            const contrast = localBg - l;
            if (contrast >= 18 && l < 165) {
              const score = contrast - Math.abs(da) * 18;
              if (score > bestScore) {
                bestScore = score;
                bestPt = { x: nx, y: ny };
              }
            }
          }
          if (bestPt) {
            const nearIce = bestPt.y >= maxAnkleY - bh * 0.08;
            stroke(cur, bestPt, nearIce ? stickRadius * 1.45 : stickRadius);
            const mdx = bestPt.x - cur.x, mdy = bestPt.y - cur.y;
            const mlen = Math.hypot(mdx, mdy) || 1;
            ux = ux * 0.65 + (mdx / mlen) * 0.35;
            uy = uy * 0.65 + (mdy / mlen) * 0.35;
            const nlen = Math.hypot(ux, uy) || 1;
            ux /= nlen;
            uy /= nlen;
            cur = bestPt;
            gapSteps = 0;
          } else {
            const nx = cur.x + ux * stepPx;
            const ny = cur.y + uy * stepPx;
            if (nx < 0 || nx >= width || ny < 0 || ny >= height || ny > iceFloorY) break;
            // Allow crossing the player's own body/pads or brief white tape highlights.
            const insidePlayer = mask[Math.round(ny) * width + Math.round(nx)] < 0.5;
            if (!insidePlayer && ++gapSteps > 3) break;
            if (insidePlayer || gapSteps <= 2) {
              stroke(cur, { x: nx, y: ny }, stickRadius);
            }
            cur = { x: nx, y: ny };
          }
          traveled += stepPx;
        }
      };

      traceRay(lower, baseUx, baseUy, maxLen);
      // If wrists are nearly horizontal, also check the opposite direction for the blade end.
      if (Math.abs(sdy) < sdist * 0.25) {
        traceRay(upper, -baseUx, -baseUy, maxLen * 0.85);
      }
    }
  }
}

/** Zero over all detected players and sticks, fading to one in the background. */
function backgroundMask(
  subject: BlurSubject,
  width: number,
  height: number,
  gridLuma?: Float32Array,
): Float32Array {
  const mask = new Float32Array(width * height).fill(1);
  protectPlayerMask(mask, subject, width, height, gridLuma);
  for (const other of subject.otherPlayers ?? []) {
    protectPlayerMask(mask, other, width, height, gridLuma);
  }
  return mask;
}

/** Subtly blur only the background, with bounded scratch space even on full-size camera images. */
export function blurBackground(
  data: Uint8ClampedArray, width: number, height: number, subject: BlurSubject,
): void {
  if (!validBox(subject.box)) return;
  const step = Math.ceil(Math.max(width, height) / 640);
  const w = Math.ceil(width / step);
  const h = Math.ceil(height / step);

  // Build a lightweight downsampled luma map for pixel-guided stick protection.
  const gridLuma = new Float32Array(w * h);
  const gridCounts = new Uint32Array(w * h);
  for (let y = 0; y < height; y++) {
    const row = Math.floor(y / step) * w;
    for (let x = 0, i = y * width * 4; x < width; x++, i += 4) {
      const p = row + Math.floor(x / step);
      gridLuma[p] += lumaAt(data, i);
      gridCounts[p]++;
    }
  }
  for (let p = 0; p < gridLuma.length; p++) {
    if (gridCounts[p] > 0) gridLuma[p] /= gridCounts[p];
  }

  const mask = backgroundMask(subject, w, h, gridLuma);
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

  // Keep the blur radius small and subtle, like gentle optical defocus.
  const sigma = Math.max(0.65, Math.max(w, h) * 0.0016);
  const radius = Math.ceil(2.5 * sigma);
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
