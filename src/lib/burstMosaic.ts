/**
 * Bounded worker-side subject-normalized cropping and chronological burst mosaic
 * composition for SigLIP-2 Action inference evaluation.
 *
 * Uses existing Layer 2 pose detections, group interaction hulls, panoramic
 * action corridors, and burst subject continuity — never runs additional models.
 */

import type {
  BoundingBoxNormalized,
  Layer2PoseAnalysis,
  PanoramicActionAnalysis,
  PhotoRecord,
} from "../types";

export const MAX_MOSAIC_CANVAS_PX = 512;
export const DEFAULT_MOSAIC_2X2_CANVAS_PX = 384;
export const DEFAULT_MOSAIC_3X3_CANVAS_PX = 456;
export const DEFAULT_MOSAIC_DIVIDER_PX = 2;

export type SubjectCropKind =
  | "player"
  | "group"
  | "goalie"
  | "panoramic"
  | "full_frame";

export interface RgbImageBuffer {
  width: number;
  height: number;
  data: Uint8ClampedArray;
}

export interface PlannedSubjectCrop {
  photoId: string;
  kind: SubjectCropKind;
  box: BoundingBoxNormalized;
  /** Ratio of subject box height to crop height (normalized subject scale). */
  subjectScaleInCrop: number;
  continuitySmoothed: boolean;
}

export interface MosaicCellLayout {
  slotIndex: number;
  row: number;
  col: number;
  photoId: string | null;
  cropKind: SubjectCropKind | "empty";
  sourceBox: BoundingBoxNormalized | null;
  destX: number;
  destY: number;
  destWidth: number;
  destHeight: number;
}

export interface BurstWindowPlan {
  windowId: string;
  burstId: string;
  gridCols: number;
  gridRows: number;
  stride: number;
  overlapRatio: number;
  frameIds: string[];
  /** Indices within the burst's eligible chronological frame list. */
  burstFrameIndices: number[];
  filledSlots: number;
  emptySlots: number;
  totalSlots: number;
  incompleteGrid: boolean;
  isSingleFrameBurst: boolean;
  useSubjectCrops: boolean;
  crops: PlannedSubjectCrop[];
}

export interface ComposedMosaicResult {
  image: RgbImageBuffer;
  cells: MosaicCellLayout[];
  filledSlots: number;
  emptySlots: number;
  totalSlots: number;
  incompleteGrid: boolean;
  compositionMs: number;
  estimatedBytes: number;
}

function clamp01(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.max(0, Math.min(1, value));
}

function boxWidth(box: BoundingBoxNormalized): number {
  return Math.max(0, box.x2 - box.x1);
}

function boxHeight(box: BoundingBoxNormalized): number {
  return Math.max(0, box.y2 - box.y1);
}

function boxArea(box: BoundingBoxNormalized): number {
  return boxWidth(box) * boxHeight(box);
}

export function computeBoxIoU(
  a: BoundingBoxNormalized | null | undefined,
  b: BoundingBoxNormalized | null | undefined,
): number {
  if (!a || !b) return 0;
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  if (x2 <= x1 || y2 <= y1) return 0;
  const inter = (x2 - x1) * (y2 - y1);
  const union = boxArea(a) + boxArea(b) - inter;
  return union > 1e-6 ? inter / union : 0;
}

function unionBoxes(boxes: readonly BoundingBoxNormalized[]): BoundingBoxNormalized | null {
  if (boxes.length === 0) return null;
  let x1 = 1;
  let y1 = 1;
  let x2 = 0;
  let y2 = 0;
  for (const b of boxes) {
    x1 = Math.min(x1, clamp01(b.x1));
    y1 = Math.min(y1, clamp01(b.y1));
    x2 = Math.max(x2, clamp01(b.x2));
    y2 = Math.max(y2, clamp01(b.y2));
  }
  if (x2 <= x1 || y2 <= y1) return null;
  return { x1, y1, x2, y2 };
}

function fitNormalizedBoxWithContext(
  subject: BoundingBoxNormalized,
  padLeft: number,
  padRight: number,
  padTop: number,
  padBottom: number,
  minCropSpan = 0.22,
  targetAspect?: number,
): BoundingBoxNormalized {
  const sw = Math.max(0.04, boxWidth(subject));
  const sh = Math.max(0.04, boxHeight(subject));
  let x1 = subject.x1 - sw * padLeft;
  let x2 = subject.x2 + sw * padRight;
  let y1 = subject.y1 - sh * padTop;
  let y2 = subject.y2 + sh * padBottom;

  let w = Math.max(minCropSpan, x2 - x1);
  let h = Math.max(minCropSpan, y2 - y1);
  const cx = (x1 + x2) / 2;
  const cy = (y1 + y2) / 2;

  if (targetAspect !== undefined && targetAspect > 0) {
    const currentAspect = w / Math.max(1e-4, h);
    if (currentAspect < targetAspect) {
      w = Math.min(1, h * targetAspect);
    } else if (currentAspect > targetAspect) {
      h = Math.min(1, w / targetAspect);
    }
  }

  w = Math.min(1, Math.max(minCropSpan, w));
  h = Math.min(1, Math.max(minCropSpan, h));

  x1 = cx - w / 2;
  x2 = cx + w / 2;
  y1 = cy - h / 2;
  y2 = cy + h / 2;

  if (x1 < 0) {
    x2 = Math.min(1, x2 - x1);
    x1 = 0;
  }
  if (x2 > 1) {
    x1 = Math.max(0, x1 - (x2 - 1));
    x2 = 1;
  }
  if (y1 < 0) {
    y2 = Math.min(1, y2 - y1);
    y1 = 0;
  }
  if (y2 > 1) {
    y1 = Math.max(0, y1 - (y2 - 1));
    y2 = 1;
  }

  return {
    x1: clamp01(x1),
    y1: clamp01(y1),
    x2: clamp01(Math.max(x1 + 0.05, x2)),
    y2: clamp01(Math.max(y1 + 0.05, y2)),
  };
}

function isGoaliePhoto(layer2: Layer2PoseAnalysis | null): boolean {
  if (!layer2 || layer2.fallbackReason) return false;
  if (layer2.poseArchetype === "goalie_save") return true;
  if ((layer2.poseScores?.goalieSave ?? 0) >= 62) return true;
  return false;
}

function hasActiveGroupContext(layer2: Layer2PoseAnalysis | null): boolean {
  if (!layer2 || layer2.fallbackReason) return false;
  const gi = layer2.groupInteraction;
  if (gi && gi.subjects.length >= 2 && gi.primaryCategory !== "incidental_group") {
    return true;
  }
  return false;
}

function hasPanoramicContext(
  panoramicAction: PanoramicActionAnalysis | null | undefined,
): boolean {
  return Boolean(panoramicAction && panoramicAction.isCandidate && panoramicAction.confidence >= 0.55);
}

/**
 * Computes a subject-normalized crop box using existing pose boxes, group
 * interaction subjects, goalie cues, panoramic corridors, and optional
 * previous-frame box continuity within the same burst.
 */
export function planSubjectNormalizedCrop(
  photo: Pick<PhotoRecord, "id" | "layer2" | "panoramicAction">,
  previousCrop?: PlannedSubjectCrop | null,
): PlannedSubjectCrop {
  const fullFrame: BoundingBoxNormalized = { x1: 0, y1: 0, x2: 1, y2: 1 };
  const l2 = photo.layer2;

  // 1. Panoramic action corridor (preserve shooter-to-goalie / wide story context)
  if (hasPanoramicContext(photo.panoramicAction)) {
    const pano = photo.panoramicAction!;
    const boxes: BoundingBoxNormalized[] = [];
    if (pano.corridor?.bounds) boxes.push(pano.corridor.bounds);
    if (pano.shooter?.box) boxes.push(pano.shooter.box);
    if (pano.goalie?.box) boxes.push(pano.goalie.box);
    if (pano.goalStructure?.box) boxes.push(pano.goalStructure.box);
    const hull = unionBoxes(boxes);
    if (hull) {
      const box = fitNormalizedBoxWithContext(hull, 0.14, 0.14, 0.24, 0.24, 0.35);
      return {
        photoId: photo.id,
        kind: "panoramic",
        box,
        subjectScaleInCrop: clamp01(boxHeight(hull) / Math.max(0.05, boxHeight(box))),
        continuitySmoothed: false,
      };
    }
  }

  if (!l2 || l2.fallbackReason || !l2.primarySubjectBox || l2.playerCount === 0) {
    return {
      photoId: photo.id,
      kind: "full_frame",
      box: fullFrame,
      subjectScaleInCrop: 0,
      continuitySmoothed: false,
    };
  }

  // 2. Goalie crop (retain crease, net posts, and incoming shooter context)
  if (isGoaliePhoto(l2)) {
    const boxes: BoundingBoxNormalized[] = [l2.primarySubjectBox];
    for (const sec of l2.otherPlayerBoxes ?? []) {
      if (sec.isReferee) continue;
      // Include nearby skater attacking the crease.
      const dx = Math.abs(
        (sec.box.x1 + sec.box.x2) / 2 -
          (l2.primarySubjectBox.x1 + l2.primarySubjectBox.x2) / 2,
      );
      if (dx <= 0.36) boxes.push(sec.box);
    }
    const hull = unionBoxes(boxes) ?? l2.primarySubjectBox;
    const box = fitNormalizedBoxWithContext(hull, 0.35, 0.35, 0.30, 0.26, 0.38, 1.15);
    return {
      photoId: photo.id,
      kind: "goalie",
      box,
      subjectScaleInCrop: clamp01(boxHeight(l2.primarySubjectBox) / Math.max(0.05, boxHeight(box))),
      continuitySmoothed: false,
    };
  }

  // 3. Multi-player group interaction crop (celebrations, battles, team hugs)
  if (hasActiveGroupContext(l2)) {
    const groupBoxes = l2.groupInteraction!.subjects.map((s) => s.box);
    const hull = unionBoxes(groupBoxes) ?? l2.primarySubjectBox;
    const box = fitNormalizedBoxWithContext(hull, 0.20, 0.20, 0.22, 0.22, 0.34, 1.1);
    return {
      photoId: photo.id,
      kind: "group",
      box,
      subjectScaleInCrop: clamp01(boxHeight(hull) / Math.max(0.05, boxHeight(box))),
      continuitySmoothed: false,
    };
  }

  // 4. Single-player subject-normalized crop with hockey context & burst continuity
  const primary = l2.primarySubjectBox;
  // Normalize subject height toward ~58-68% of crop height while keeping stick/puck/ice room.
  const padLeft = 0.42;
  const padRight = 0.42;
  let box = fitNormalizedBoxWithContext(primary, padLeft, padRight, 0.24, 0.30, 0.26, 1.0);

  let continuitySmoothed = false;
  if (
    previousCrop &&
    previousCrop.kind === "player" &&
    computeBoxIoU(previousCrop.box, box) >= 0.35
  ) {
    // Light temporal damping prevents jitter across consecutive burst frames
    // while preserving the current primary subject inside the crop.
    const alpha = 0.72;
    const blended: BoundingBoxNormalized = {
      x1: Math.min(primary.x1, alpha * box.x1 + (1 - alpha) * previousCrop.box.x1),
      y1: Math.min(primary.y1, alpha * box.y1 + (1 - alpha) * previousCrop.box.y1),
      x2: Math.max(primary.x2, alpha * box.x2 + (1 - alpha) * previousCrop.box.x2),
      y2: Math.max(primary.y2, alpha * box.y2 + (1 - alpha) * previousCrop.box.y2),
    };
    box = {
      x1: clamp01(blended.x1),
      y1: clamp01(blended.y1),
      x2: clamp01(Math.max(blended.x1 + 0.05, blended.x2)),
      y2: clamp01(Math.max(blended.y1 + 0.05, blended.y2)),
    };
    continuitySmoothed = true;
  }

  return {
    photoId: photo.id,
    kind: "player",
    box,
    subjectScaleInCrop: clamp01(boxHeight(primary) / Math.max(0.05, boxHeight(box))),
    continuitySmoothed,
  };
}

export interface PlanBurstWindowsOptions {
  burstId: string;
  gridCols: number;
  gridRows: number;
  /** Step size in frames between consecutive windows (defaults to gridCols * gridRows). */
  stride?: number;
  useSubjectCrops: boolean;
}

/**
 * Plans chronological mosaic windows strictly within a single burst.
 * Never mixes frames from unrelated bursts. Explicitly handles single-frame
 * bursts (1x1) and incomplete trailing grids.
 */
export function planBurstWindows(
  burstFrames: readonly Pick<PhotoRecord, "id" | "layer2" | "panoramicAction">[],
  options: PlanBurstWindowsOptions,
): BurstWindowPlan[] {
  if (burstFrames.length === 0) return [];

  const gridCols = Math.max(1, Math.floor(options.gridCols));
  const gridRows = Math.max(1, Math.floor(options.gridRows));
  const slotsPerWindow = gridCols * gridRows;
  const stride = Math.max(1, Math.min(slotsPerWindow, Math.floor(options.stride ?? slotsPerWindow)));
  const overlapRatio = slotsPerWindow > 1 ? Math.max(0, 1 - stride / slotsPerWindow) : 0;

  // Plan subject crops in chronological order so temporal continuity stays strictly inside this burst.
  const cropsByFrame: PlannedSubjectCrop[] = [];
  let prevCrop: PlannedSubjectCrop | null = null;
  for (const frame of burstFrames) {
    const crop: PlannedSubjectCrop = options.useSubjectCrops
      ? planSubjectNormalizedCrop(frame, prevCrop)
      : {
          photoId: frame.id,
          kind: "full_frame",
          box: { x1: 0, y1: 0, x2: 1, y2: 1 },
          subjectScaleInCrop: 0,
          continuitySmoothed: false,
        };
    cropsByFrame.push(crop);
    prevCrop = crop;
  }

  // Single-frame burst: emit a 1x1 window directly so we don't shrink a solo frame into 1/4 or 1/9 area.
  if (burstFrames.length === 1) {
    return [
      {
        windowId: `${options.burstId}_w000`,
        burstId: options.burstId,
        gridCols: 1,
        gridRows: 1,
        stride: 1,
        overlapRatio: 0,
        frameIds: [burstFrames[0]!.id],
        burstFrameIndices: [0],
        filledSlots: 1,
        emptySlots: 0,
        totalSlots: 1,
        incompleteGrid: false,
        isSingleFrameBurst: true,
        useSubjectCrops: options.useSubjectCrops,
        crops: [cropsByFrame[0]!],
      },
    ];
  }

  const windows: BurstWindowPlan[] = [];
  let start = 0;
  let winIdx = 0;

  while (start < burstFrames.length) {
    const end = Math.min(burstFrames.length, start + slotsPerWindow);
    const frameIds: string[] = [];
    const burstFrameIndices: number[] = [];
    const crops: PlannedSubjectCrop[] = [];

    for (let i = start; i < end; i += 1) {
      frameIds.push(burstFrames[i]!.id);
      burstFrameIndices.push(i);
      crops.push(cropsByFrame[i]!);
    }

    const filledSlots = frameIds.length;
    const emptySlots = slotsPerWindow - filledSlots;

    windows.push({
      windowId: `${options.burstId}_w${String(winIdx).padStart(3, "0")}`,
      burstId: options.burstId,
      gridCols,
      gridRows,
      stride,
      overlapRatio,
      frameIds,
      burstFrameIndices,
      filledSlots,
      emptySlots,
      totalSlots: slotsPerWindow,
      incompleteGrid: emptySlots > 0,
      isSingleFrameBurst: false,
      useSubjectCrops: options.useSubjectCrops,
      crops,
    });

    winIdx += 1;
    if (end >= burstFrames.length) break;
    start += stride;
  }

  return windows;
}

/**
 * Crops and bilinearly resizes a normalized sub-rectangle from `src` directly
 * into a destination rectangle inside `dst` (in-place, zero intermediate copies).
 */
export function blitCroppedRgbInto(
  src: RgbImageBuffer,
  cropBox: BoundingBoxNormalized,
  dst: RgbImageBuffer,
  destX: number,
  destY: number,
  destWidth: number,
  destHeight: number,
): void {
  const sx1 = clamp01(cropBox.x1) * src.width;
  const sy1 = clamp01(cropBox.y1) * src.height;
  const sx2 = Math.max(sx1 + 1, clamp01(cropBox.x2) * src.width);
  const sy2 = Math.max(sy1 + 1, clamp01(cropBox.y2) * src.height);
  const cropW = sx2 - sx1;
  const cropH = sy2 - sy1;

  const srcData = src.data;
  const dstData = dst.data;
  const srcMaxX = src.width - 1;
  const srcMaxY = src.height - 1;

  for (let dy = 0; dy < destHeight; dy += 1) {
    const fy = sy1 + ((dy + 0.5) * cropH) / destHeight - 0.5;
    const y0 = Math.max(0, Math.min(srcMaxY, Math.floor(fy)));
    const y1 = Math.min(srcMaxY, y0 + 1);
    const wy = Math.max(0, Math.min(1, fy - y0));
    const row0 = y0 * src.width;
    const row1 = y1 * src.width;
    const dstRow = (destY + dy) * dst.width;

    for (let dx = 0; dx < destWidth; dx += 1) {
      const fx = sx1 + ((dx + 0.5) * cropW) / destWidth - 0.5;
      const x0 = Math.max(0, Math.min(srcMaxX, Math.floor(fx)));
      const x1 = Math.min(srcMaxX, x0 + 1);
      const wx = Math.max(0, Math.min(1, fx - x0));

      const i00 = (row0 + x0) * 3;
      const i10 = (row0 + x1) * 3;
      const i01 = (row1 + x0) * 3;
      const i11 = (row1 + x1) * 3;

      const w00 = (1 - wx) * (1 - wy);
      const w10 = wx * (1 - wy);
      const w01 = (1 - wx) * wy;
      const w11 = wx * wy;

      const dstIdx = (dstRow + destX + dx) * 3;
      dstData[dstIdx] = Math.round(
        srcData[i00]! * w00 +
          srcData[i10]! * w10 +
          srcData[i01]! * w01 +
          srcData[i11]! * w11,
      );
      dstData[dstIdx + 1] = Math.round(
        srcData[i00 + 1]! * w00 +
          srcData[i10 + 1]! * w10 +
          srcData[i01 + 1]! * w01 +
          srcData[i11 + 1]! * w11,
      );
      dstData[dstIdx + 2] = Math.round(
        srcData[i00 + 2]! * w00 +
          srcData[i10 + 2]! * w10 +
          srcData[i01 + 2]! * w01 +
          srcData[i11 + 2]! * w11,
      );
    }
  }
}

/**
 * Extracts a bounded single-frame RGB crop (for `player-crop` strategy).
 */
export function extractBoundedCropRgb(
  src: RgbImageBuffer,
  cropBox: BoundingBoxNormalized,
  maxDim = 384,
): { image: RgbImageBuffer; compositionMs: number; estimatedBytes: number } {
  const started = performance.now();
  const boundedMax = Math.max(64, Math.min(MAX_MOSAIC_CANVAS_PX, Math.floor(maxDim)));
  const cropW = Math.max(1, (clamp01(cropBox.x2) - clamp01(cropBox.x1)) * src.width);
  const cropH = Math.max(1, (clamp01(cropBox.y2) - clamp01(cropBox.y1)) * src.height);
  const scale = Math.min(1, boundedMax / Math.max(cropW, cropH));
  const outW = Math.max(32, Math.min(boundedMax, Math.round(cropW * scale)));
  const outH = Math.max(32, Math.min(boundedMax, Math.round(cropH * scale)));
  const data = new Uint8ClampedArray(outW * outH * 3);
  const dst: RgbImageBuffer = { width: outW, height: outH, data };
  blitCroppedRgbInto(src, cropBox, dst, 0, 0, outW, outH);
  return {
    image: dst,
    compositionMs: performance.now() - started,
    estimatedBytes: data.byteLength,
  };
}

/**
 * Composes a bounded chronological RGB mosaic directly into a single
 * pre-allocated RGB buffer (`<= MAX_MOSAIC_CANVAS_PX`). Empty trailing slots
 * in incomplete grids are filled with neutral dark-ice padding (`#141920`).
 */
export function composeMosaicRgb(
  plan: BurstWindowPlan,
  framesByPhotoId: ReadonlyMap<string, RgbImageBuffer>,
  options: { canvasPx?: number; dividerPx?: number } = {},
): ComposedMosaicResult {
  const started = performance.now();
  const defaultPx =
    plan.gridCols >= 3 || plan.gridRows >= 3
      ? DEFAULT_MOSAIC_3X3_CANVAS_PX
      : DEFAULT_MOSAIC_2X2_CANVAS_PX;
  const targetCanvasPx = Math.max(
    64,
    Math.min(MAX_MOSAIC_CANVAS_PX, Math.floor(options.canvasPx ?? defaultPx)),
  );
  const dividerPx =
    plan.gridCols === 1 && plan.gridRows === 1
      ? 0
      : Math.max(0, Math.min(6, Math.floor(options.dividerPx ?? DEFAULT_MOSAIC_DIVIDER_PX)));

  const cellWidth = Math.max(
    16,
    Math.floor((targetCanvasPx - dividerPx * (plan.gridCols - 1)) / plan.gridCols),
  );
  const cellHeight = Math.max(
    16,
    Math.floor((targetCanvasPx - dividerPx * (plan.gridRows - 1)) / plan.gridRows),
  );
  const width = cellWidth * plan.gridCols + dividerPx * (plan.gridCols - 1);
  const height = cellHeight * plan.gridRows + dividerPx * (plan.gridRows - 1);

  const data = new Uint8ClampedArray(width * height * 3);
  // Neutral dark-ice background for dividers and explicit incomplete-grid empty cells.
  for (let i = 0; i < data.length; i += 3) {
    data[i] = 20;
    data[i + 1] = 25;
    data[i + 2] = 32;
  }

  const canvas: RgbImageBuffer = { width, height, data };
  const cells: MosaicCellLayout[] = [];
  let filledSlots = 0;

  for (let slot = 0; slot < plan.totalSlots; slot += 1) {
    const row = Math.floor(slot / plan.gridCols);
    const col = slot % plan.gridCols;
    const destX = col * (cellWidth + dividerPx);
    const destY = row * (cellHeight + dividerPx);
    const photoId = plan.frameIds[slot] ?? null;
    const crop = plan.crops[slot] ?? null;
    const src = photoId ? framesByPhotoId.get(photoId) : undefined;

    if (photoId && crop && src) {
      blitCroppedRgbInto(src, crop.box, canvas, destX, destY, cellWidth, cellHeight);
      filledSlots += 1;
      cells.push({
        slotIndex: slot,
        row,
        col,
        photoId,
        cropKind: crop.kind,
        sourceBox: crop.box,
        destX,
        destY,
        destWidth: cellWidth,
        destHeight: cellHeight,
      });
    } else {
      cells.push({
        slotIndex: slot,
        row,
        col,
        photoId: null,
        cropKind: "empty",
        sourceBox: null,
        destX,
        destY,
        destWidth: cellWidth,
        destHeight: cellHeight,
      });
    }
  }

  const emptySlots = plan.totalSlots - filledSlots;
  return {
    image: canvas,
    cells,
    filledSlots,
    emptySlots,
    totalSlots: plan.totalSlots,
    incompleteGrid: emptySlots > 0,
    compositionMs: performance.now() - started,
    estimatedBytes: data.byteLength,
  };
}
