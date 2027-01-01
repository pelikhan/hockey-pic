import type { ExifMetadata, Layer1Metrics } from "../types.ts";

const GRID_DIM = 8;
const OBSTRUCTION_SCAN_LINES = 32;
const NIBBLE_POPCOUNT = [0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4] as const;

function clamp(val: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, val));
}

function round1(val: number): number {
  return Math.round(val * 10) / 10;
}

function round2(val: number): number {
  return Math.round(val * 100) / 100;
}

/**
 * Hamming distance (0..64) between two hexadecimal dHash strings.
 */
export function hammingDistanceHex(a: string, b: string): number {
  const cleanA = a.trim().toLowerCase();
  const cleanB = b.trim().toLowerCase();
  const len = Math.max(cleanA.length, cleanB.length);
  let dist = 0;

  for (let i = 0; i < len; i++) {
    const na = i < cleanA.length ? parseInt(cleanA[i]!, 16) : 0;
    const nb = i < cleanB.length ? parseInt(cleanB[i]!, 16) : 0;
    const va = Number.isNaN(na) ? 0 : na & 0xf;
    const vb = Number.isNaN(nb) ? 0 : nb & 0xf;
    dist += NIBBLE_POPCOUNT[va ^ vb]!;
  }

  return dist;
}

/**
 * Compute 64-bit horizontal difference hash (9x8 box-averaged luminance grid -> 16-char lowercase hex).
 */
export function computeDHashHexFromLuma(
  luma: Float32Array | Uint8Array,
  width: number,
  height: number,
): string {
  if (width <= 0 || height <= 0 || luma.length < width * height) {
    return "0000000000000000";
  }

  const cols = 9;
  const rows = 8;
  const grid = new Float64Array(cols * rows);

  for (let ry = 0; ry < rows; ry++) {
    const y0 = Math.floor((ry * height) / rows);
    const y1 = Math.max(y0 + 1, Math.floor(((ry + 1) * height) / rows));
    for (let cx = 0; cx < cols; cx++) {
      const x0 = Math.floor((cx * width) / cols);
      const x1 = Math.max(x0 + 1, Math.floor(((cx + 1) * width) / cols));
      let sum = 0;
      let count = 0;
      for (let y = y0; y < y1 && y < height; y++) {
        const rowOff = y * width;
        for (let x = x0; x < x1 && x < width; x++) {
          sum += luma[rowOff + x]!;
          count++;
        }
      }
      grid[ry * cols + cx] = count > 0 ? sum / count : 0;
    }
  }

  let hex = "";
  for (let ry = 0; ry < rows; ry++) {
    let rowByte = 0;
    for (let cx = 0; cx < 8; cx++) {
      const left = grid[ry * cols + cx]!;
      const right = grid[ry * cols + cx + 1]!;
      if (left > right) {
        rowByte |= 1 << (7 - cx);
      }
    }
    hex += rowByte.toString(16).padStart(2, "0");
  }

  return hex;
}

export function percentileFromHistogram(
  hist: Uint32Array,
  total: number,
  p: number,
): number {
  if (total <= 0) return 0;
  const target = total * p;
  let acc = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i]!;
    if (acc >= target) return i;
  }
  return 255;
}

function computeShutterMotionPrior(exposureTimeSec: number | null): number {
  if (exposureTimeSec === null || exposureTimeSec <= 0) {
    return 0.35;
  }
  // Deliberate horizontal panning zone: ~1/50s .. 1/320s
  if (exposureTimeSec >= 0.003 && exposureTimeSec <= 0.02) {
    return 0.88;
  }
  // Fast action-freezing hockey shutter zone: ~1/400s .. 1/2500s
  if (exposureTimeSec >= 0.0004 && exposureTimeSec < 0.003) {
    return 0.62;
  }
  // Very fast shutter > 1/2500s
  if (exposureTimeSec < 0.0004) {
    return 0.5;
  }
  // Slow shutter > 1/50s (often bench/static or camera shake)
  return 0.22;
}

function rgbToHex(r: number, g: number, b: number): string {
  const cr = clamp(Math.round(r), 0, 255).toString(16).padStart(2, "0");
  const cg = clamp(Math.round(g), 0, 255).toString(16).padStart(2, "0");
  const cb = clamp(Math.round(b), 0, 255).toString(16).padStart(2, "0");
  return `#${cr}${cg}${cb}`;
}

interface TileStats {
  isPeripheral: boolean;
  isIceLike: boolean;
  subjectWeight: number;
  meanGx2: number;
  meanGy2: number;
}

/**
 * A dark jersey can have a smooth interior too. Look for a broad rise
 * towards the rink before any crisp contour, averaging across each scan
 * to suppress grain without softening the boundary.
 */
function softEdgeArea(
  luma: Float32Array,
  width: number,
  height: number,
  side: "left" | "right" | "bottom",
): number {
  const bottom = side === "bottom";
  const start = bottom ? (height - 1) * width : side === "right" ? width - 1 : 0;
  const step = bottom ? -width : side === "right" ? -1 : 1;
  const across = bottom ? 1 : width;
  const length = bottom ? height : width;
  const breadth = bottom ? width : height;
  const lines = OBSTRUCTION_SCAN_LINES;
  let confirmed = 0;
  let depthSum = 0;
  const darkCores: number[] = [];
  for (let i = 0; i < lines; i++) {
    const origin = start + Math.floor(((i + 0.5) * breadth) / lines) * across;
    const edge = (luma[origin - across]! + luma[origin]! + luma[origin + across]!) / 3;
    if (edge > 150) continue;
    const target = edge + 70;
    let previous = edge;
    let depth = 1;
    for (; depth < length / 2; depth++) {
      const p = origin + depth * step;
      const level = (luma[p - across]! + luma[p]! + luma[p + across]!) / 3;
      if (Math.abs(level - previous) > 22 || level < edge - 45) break;
      previous = level;
      if (level >= target) break;
    }
    // Require local contrast too: a slow lighting gradient isn't an edge.
    const before = Math.max(0, depth - Math.round(length / 8));
    if (previous >= target && previous - luma[origin + before * step]! >= 45) {
      confirmed++;
      depthSum += depth;
    } else if (edge < 100 && previous < 110) {
      darkCores.push(depth);
    }
  }
  // Where the silhouette meets a dark player instead of ice the boundary
  // can disappear. Extend only as far as the visible soft edges support.
  if (!confirmed) return 0;
  const meanDepth = depthSum / confirmed;
  for (const depth of darkCores) depthSum += Math.min(depth, meanDepth);
  const confidence = Math.min(1, confirmed / (lines / 4));
  return (depthSum / (length * lines)) * confidence;
}

function foregroundObstructionRatio(luma: Float32Array, width: number, height: number): number {
  if (Math.min(width, height) < OBSTRUCTION_SCAN_LINES * 2) return 0;

  // Compare opposing sides along the same rows so a soft backdrop around
  // the player doesn't count. Ignore upper stands; bottom intrusions cover ice.
  const left = softEdgeArea(luma, width, height, "left");
  const right = softEdgeArea(luma, width, height, "right");
  const bottom = softEdgeArea(luma, width, height, "bottom");
  return round2(Math.max(Math.abs(left - right), bottom));
}

export function previewQuality(exposureScore: number, opticalMotionScore: number): number {
  return round1((5 * exposureScore + 2 * opticalMotionScore) / 7);
}

const NUM_COLOR_BINS = 512;
const NUM_TILES = GRID_DIM * GRID_DIM;
let scratchLuma: Float32Array<ArrayBuffer> = new Float32Array(0);
let scratchXTile: Uint8Array<ArrayBuffer> = new Uint8Array(0);
let scratchYTileOffset: Uint8Array<ArrayBuffer> = new Uint8Array(0);
const scratchLumaHist = new Uint32Array(256);
const scratchBinWeight = new Float64Array(NUM_COLOR_BINS);
const scratchBinSumR = new Float64Array(NUM_COLOR_BINS);
const scratchBinSumG = new Float64Array(NUM_COLOR_BINS);
const scratchBinSumB = new Float64Array(NUM_COLOR_BINS);
const scratchTileSumL = new Float64Array(NUM_TILES);
const scratchTileSumL2 = new Float64Array(NUM_TILES);
const scratchTileSumChroma = new Float64Array(NUM_TILES);
const scratchTileSumSat = new Float64Array(NUM_TILES);
const scratchTileDarkCount = new Uint32Array(NUM_TILES);
const scratchTilePixCount = new Uint32Array(NUM_TILES);
const scratchTilePanelDarkCount = new Uint32Array(NUM_TILES);
const scratchTileLedCount = new Uint32Array(NUM_TILES);
const scratchTileBrightWhiteCount = new Uint32Array(NUM_TILES);

/**
 * Pure pixel-buffer Layer 1 metrics analyzer (100% deterministic & testable in Node without DOM).
 * Tuned specifically for 14UAA indoor ice hockey photography.
 */
export function computeLayer1MetricsFromRgba(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  exif: ExifMetadata,
): Layer1Metrics {
  const totalPixels = width * height;
  if (width < 4 || height < 4 || rgba.length < totalPixels * 4) {
    return {
      width: Math.max(0, width),
      height: Math.max(0, height),
      foregroundObstructionRatio: 0,
      scoreboardLikelihood: 0,
      opticalMotionScore: 0,
      exposureScore: 0,
      technicalQuality: 0,
      dHashHex: "0000000000000000",
      dominantSwatchHex: "#808080",
    };
  }

  if (scratchLuma.length < totalPixels) {
    scratchLuma = new Float32Array(totalPixels);
  }
  if (scratchXTile.length < width) {
    scratchXTile = new Uint8Array(width);
  }
  if (scratchYTileOffset.length < height) {
    scratchYTileOffset = new Uint8Array(height);
  }

  const luma = scratchLuma.subarray(0, totalPixels);
  const xTile = scratchXTile.subarray(0, width);
  const yTileOffset = scratchYTileOffset.subarray(0, height);
  const lumaHist = scratchLumaHist;
  lumaHist.fill(0);

  // 8x8x8 RGB color quantization bins for dominant foreground jersey swatch
  const binWeight = scratchBinWeight;
  const binSumR = scratchBinSumR;
  const binSumG = scratchBinSumG;
  const binSumB = scratchBinSumB;
  binWeight.fill(0);
  binSumR.fill(0);
  binSumG.fill(0);
  binSumB.fill(0);

  // Precompute exact 8x8 tile indices so tile stats fuse into Pass 1 with 0 ULP drift
  const tileSumL = scratchTileSumL;
  const tileSumL2 = scratchTileSumL2;
  const tileSumChroma = scratchTileSumChroma;
  const tileSumSat = scratchTileSumSat;
  const tileDarkCount = scratchTileDarkCount;
  const tilePixCount = scratchTilePixCount;
  const tilePanelDarkCount = scratchTilePanelDarkCount;
  const tileLedCount = scratchTileLedCount;
  const tileBrightWhiteCount = scratchTileBrightWhiteCount;
  tileSumL.fill(0);
  tileSumL2.fill(0);
  tileSumChroma.fill(0);
  tileSumSat.fill(0);
  tileDarkCount.fill(0);
  tilePixCount.fill(0);
  tilePanelDarkCount.fill(0);
  tileLedCount.fill(0);
  tileBrightWhiteCount.fill(0);

  for (let tx = 0; tx < GRID_DIM; tx++) {
    const x0 = Math.floor((tx * width) / GRID_DIM);
    const x1 = Math.floor(((tx + 1) * width) / GRID_DIM);
    xTile.fill(tx, x0, x1);
  }
  for (let ty = 0; ty < GRID_DIM; ty++) {
    const y0 = Math.floor((ty * height) / GRID_DIM);
    const y1 = Math.floor(((ty + 1) * height) / GRID_DIM);
    yTileOffset.fill(ty * GRID_DIM, y0, y1);
  }

  let fallbackFgR = 0;
  let fallbackFgG = 0;
  let fallbackFgB = 0;
  let fallbackFgCount = 0;

  let totalLumaSum = 0;
  let clippedHighWeight = 0;
  let crushedDarkCount = 0;
  let deepShadowCount = 0;
  let panelDarkCount = 0;

  for (let y = 0; y < height; y++) {
    const ny = (y + 0.5) / height;
    const dy = (ny - 0.52) / 0.5;
    const rowOff = y * width;
    const rowTileOff = yTileOffset[y]!;

    for (let x = 0; x < width; x++) {
      const i = rowOff + x;
      const p = i * 4;
      const r = rgba[p]!;
      const g = rgba[p + 1]!;
      const b = rgba[p + 2]!;

      const l = 0.299 * r + 0.587 * g + 0.114 * b;
      const lf = Math.fround(l);
      luma[i] = lf;
      totalLumaSum += l;

      const lBin = clamp(Math.round(l), 0, 255);
      lumaHist[lBin]!++;

      // A single saturated blue channel is common on ice under rink LEDs.
      if (l > 248) {
        clippedHighWeight += l > 252 ? 1 : 0.2;
      } else if (l < 10) {
        crushedDarkCount++;
      }
      if (l < 30) {
        deepShadowCount++;
      }

      const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
      const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
      const chroma = maxC - minC;
      const sat = maxC > 0 ? chroma / maxC : 0;
      const satf = Math.fround(sat);

      const tileIdx = rowTileOff + xTile[x]!;
      tileSumL[tileIdx]! += lf;
      tileSumL2[tileIdx]! += lf * lf;
      tileSumChroma[tileIdx]! += chroma;
      tileSumSat[tileIdx]! += satf;
      if (lf < 140) tileDarkCount[tileIdx]!++;
      if (lf < 68) {
        tilePanelDarkCount[tileIdx]!++;
        panelDarkCount++;
      } else if (maxC >= 160 && sat >= 0.44 && (r >= 155 || g >= 160)) {
        tileLedCount[tileIdx]!++;
      } else if (lf >= 200 && sat < 0.28) {
        tileBrightWhiteCount[tileIdx]!++;
      }
      tilePixCount[tileIdx]!++;

      // Foreground swatch sampling: exclude bright/cool-tinted LED rink ice,
      // cool-lavender shadowed plexiglass/boards (#7773a8 family), & crushed black
      const isTintedIcePixel = l > 162 && sat < 0.38;
      const isCoolBoardShadow =
        l > 95 && sat < 0.36 && b > r + 14 && Math.abs(r - g) < 20;
      if (
        !isTintedIcePixel &&
        !isCoolBoardShadow &&
        chroma >= 26 &&
        sat >= 0.2 &&
        l >= 16 &&
        l <= 238
      ) {
        const nx = (x + 0.5) / width;
        const dx = (nx - 0.5) / 0.5;
        const centerBoost = clamp(1.25 - 0.45 * (dx * dx + dy * dy), 0.45, 1.25);
        const w = Math.pow(sat, 1.5) * (chroma / 255) * centerBoost;
        const bin = ((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5);
        binWeight[bin]! += w;
        binSumR[bin]! += r * w;
        binSumG[bin]! += g * w;
        binSumB[bin]! += b * w;
      } else if (l >= 20 && l <= 150 && !isCoolBoardShadow) {
        fallbackFgR += r;
        fallbackFgG += g;
        fallbackFgB += b;
        fallbackFgCount++;
      }
    }
  }

  let bestBin = -1;
  let bestBinW = 0;
  for (let b = 0; b < NUM_COLOR_BINS; b++) {
    if (binWeight[b]! > bestBinW) {
      bestBinW = binWeight[b]!;
      bestBin = b;
    }
  }

  let dominantSwatchHex: string;
  if (bestBin >= 0 && bestBinW > 0) {
    dominantSwatchHex = rgbToHex(
      binSumR[bestBin]! / bestBinW,
      binSumG[bestBin]! / bestBinW,
      binSumB[bestBin]! / bestBinW,
    );
  } else if (fallbackFgCount > 0) {
    dominantSwatchHex = rgbToHex(
      fallbackFgR / fallbackFgCount,
      fallbackFgG / fallbackFgCount,
      fallbackFgB / fallbackFgCount,
    );
  } else {
    const avgL = totalLumaSum / totalPixels;
    dominantSwatchHex = rgbToHex(avgL, avgL, avgL);
  }

  // Tile analysis (8x8 grid) + lower-third ice spray detection + LED scoreboard cues
  const tiles: TileStats[] = [];
  const lowerThirdStartY = Math.max(1, Math.floor(height * 0.62));
  let lowerThirdPixels = 0;
  let iceSpraySparklePixels = 0;
  let iceTileCount = 0;
  let mixedDisplayTiles = 0;
  let ledDisplayTiles = 0;
  let totalDigitEdges = 0;
  let totalGradPixels = 0;

  for (let ty = 0; ty < GRID_DIM; ty++) {
    const y0 = Math.floor((ty * height) / GRID_DIM);
    const y1 = Math.floor(((ty + 1) * height) / GRID_DIM);
    const cy = (ty + 0.5) / GRID_DIM;

    for (let tx = 0; tx < GRID_DIM; tx++) {
      const x0 = Math.floor((tx * width) / GRID_DIM);
      const x1 = Math.floor(((tx + 1) * width) / GRID_DIM);
      const cx = (tx + 0.5) / GRID_DIM;
      const tileIdx = ty * GRID_DIM + tx;

      const pixCount = tilePixCount[tileIdx]!;
      const safeCount = Math.max(1, pixCount);
      const meanL = tileSumL[tileIdx]! / safeCount;
      const varL = Math.max(0, tileSumL2[tileIdx]! / safeCount - meanL * meanL);
      const stdL = Math.sqrt(varL);
      const meanChroma = tileSumChroma[tileIdx]! / safeCount;
      const meanSat = tileSumSat[tileIdx]! / safeCount;
      const darkRatio = tileDarkCount[tileIdx]! / safeCount;

      // Directional gradients for panning, with ice spray in the lower third.
      const iy0 = Math.max(1, y0);
      const iy1 = Math.min(height - 1, y1);
      const ix0 = Math.max(1, x0);
      const ix1 = Math.min(width - 1, x1);

      let sumGx2 = 0;
      let sumGy2 = 0;
      let gradCount = 0;
      let tileDigitEdges = 0;

      for (let y = iy0; y < iy1; y++) {
        const prevRow = (y - 1) * width;
        const currRow = y * width;
        const nextRow = (y + 1) * width;
        const inLowerThird = y >= lowerThirdStartY;

        for (let x = ix0; x < ix1; x++) {
          const tl = luma[prevRow + x - 1]!;
          const tc = luma[prevRow + x]!;
          const tr = luma[prevRow + x + 1]!;
          const ml = luma[currRow + x - 1]!;
          const mc = luma[currRow + x]!;
          const mr = luma[currRow + x + 1]!;
          const bl = luma[nextRow + x - 1]!;
          const bc = luma[nextRow + x]!;
          const br = luma[nextRow + x + 1]!;

          const gx = (-tl + tr - 2 * ml + 2 * mr - bl + br) * 0.25;
          const gy = (-tl - 2 * tc - tr + bl + 2 * bc + br) * 0.25;

          sumGx2 += gx * gx;
          sumGy2 += gy * gy;
          gradCount++;

          if (mc >= 145 && (tc <= 68 || bc <= 68 || ml <= 68 || mr <= 68)) {
            tileDigitEdges++;
          }

          if (inLowerThird) {
            lowerThirdPixels++;
            const lap = 4 * mc - tc - bc - ml - mr;
            if (mc >= 190 && Math.abs(lap) >= 26) {
              const p = (currRow + x) * 4;
              const r = rgba[p]!;
              const g = rgba[p + 1]!;
              const b = rgba[p + 2]!;
              const maxC = r > g ? (r > b ? r : b) : g > b ? g : b;
              const minC = r < g ? (r < b ? r : b) : g < b ? g : b;
              const satf = maxC > 0 ? Math.fround((maxC - minC) / maxC) : 0;
              if (satf < 0.26) {
                iceSpraySparklePixels++;
              }
            }
          }
        }
      }

      const safeGradCount = Math.max(1, gradCount);
      totalGradPixels += gradCount;
      totalDigitEdges += tileDigitEdges;
      const meanGx2 = sumGx2 / safeGradCount;
      const meanGy2 = sumGy2 / safeGradCount;

      const isIceLike =
        meanL > 168 &&
        meanSat < 0.3 &&
        meanChroma < 64 &&
        stdL < 24 &&
        darkRatio < 0.07;

      if (isIceLike) {
        iceTileCount++;
      } else {
        const tilePanelDarkRatio = tilePanelDarkCount[tileIdx]! / safeCount;
        const tileLedRatio = tileLedCount[tileIdx]! / safeCount;
        const tileGlowRatio =
          (tileLedCount[tileIdx]! + tileBrightWhiteCount[tileIdx]!) / safeCount;
        const tileDigitEdgeRatio = tileDigitEdges / safeGradCount;
        if (
          tilePanelDarkRatio >= 0.24 &&
          tileGlowRatio >= 0.008 &&
          tileGlowRatio <= 0.55 &&
          tileDigitEdgeRatio >= 0.005
        ) {
          mixedDisplayTiles++;
          if (tileLedRatio >= 0.005) {
            ledDisplayTiles++;
          }
        }
      }

      const dist2 =
        Math.pow((cx - 0.5) / 0.5, 2) + Math.pow((cy - 0.52) / 0.5, 2);
      const spatialPrior = clamp(1.25 - 0.52 * dist2, 0.45, 1.25);

      const chromaSig = clamp(meanChroma / 42, 0, 1.4);
      const darkSig = clamp(darkRatio * 2.3, 0, 1.35);
      const contrastSig = clamp(stdL / 40, 0, 1.35);
      const visualForeground =
        (0.18 + 0.45 * chromaSig + 0.45 * darkSig + 0.35 * contrastSig) *
        (isIceLike ? 0.12 : 1.0);

      const subjectWeight = spatialPrior * visualForeground;
      const isPeripheral =
        tx === 0 || tx === GRID_DIM - 1 || ty === 0 || ty === GRID_DIM - 1;

      tiles.push({
        isPeripheral,
        isIceLike,
        subjectWeight,
        meanGx2,
        meanGy2,
      });
    }
  }

  // Rank tiles by subjectWeight to separate foreground subject from rink ice / background
  const bySubject = [...tiles].sort((a, b) => b.subjectWeight - a.subjectWeight);
  const nonIceCandidates = bySubject.filter((t) => !t.isIceLike);
  const subjectPool =
    nonIceCandidates.length >= 6
      ? nonIceCandidates.slice(0, Math.min(18, Math.max(8, Math.ceil(nonIceCandidates.length * 0.45))))
      : bySubject.slice(0, 12);

  // Peripheral / background tiles for panning motion estimation
  const subjectSet = new Set(subjectPool);
  const bgTiles = tiles.filter((t) => t.isPeripheral && !subjectSet.has(t));
  const effectiveBgTiles =
    bgTiles.length >= 4 ? bgTiles : tiles.filter((t) => !subjectSet.has(t));

  // Panning anisotropy on background tiles (horizontal camera pan -> horizontal edges gy >> vertical edges gx)
  let anisoSum = 0;
  let anisoCount = 0;
  for (const t of effectiveBgTiles) {
    const energy = t.meanGx2 + t.meanGy2;
    if (energy > 3.0) {
      const axisDiff = Math.abs(t.meanGy2 - t.meanGx2);
      const horizontalPanBoost = t.meanGy2 > t.meanGx2 ? 1.18 : 0.85;
      anisoSum += (axisDiff / (energy + 6.0)) * horizontalPanBoost;
      anisoCount++;
    }
  }
  const meanAniso = anisoCount > 0 ? anisoSum / anisoCount : 0;
  const panningComponent = clamp(meanAniso * 1.45, 0, 1);

  const sprayDensity =
    lowerThirdPixels > 0 ? iceSpraySparklePixels / lowerThirdPixels : 0;
  const iceSprayComponent = clamp(sprayDensity / 0.025, 0, 1);
  const shutterComponent = computeShutterMotionPrior(exif.exposureTimeSec);

  const opticalMotionScore = round1(
    clamp(
      100 *
        (0.45 * panningComponent +
          0.35 * iceSprayComponent +
          0.2 * shutterComponent),
      0,
      100,
    ),
  );

  // Ice-rink-tuned exposure score calibrated against real Canon EOS 7D Mark II hockey frames:
  // preserves unclipped white ice (L=195..244) and -0.7 EV highlight-protected rink exposures
  // while separating dark/underexposed bench shots and washed-out empty-ice frames instead of saturating at 100.
  const meanLuma = totalLumaSum / totalPixels;
  const clippedHighRatio = clippedHighWeight / totalPixels;
  const crushedDarkRatio = crushedDarkCount / totalPixels;
  const deepShadowRatio = deepShadowCount / totalPixels;
  // A white jersey against ice may leave only a few percent of dark equipment.
  const shadowAnchor = percentileFromHistogram(lumaHist, totalPixels, 0.02);
  const p90Luma = percentileFromHistogram(lumaHist, totalPixels, 0.9);
  const dynamicRange = Math.max(0, p90Luma - Math.max(24, shadowAnchor));

  let exposureRaw = 84;

  exposureRaw -= Math.max(0, clippedHighRatio - 0.03) * 145;

  // Dim ice/boards are stronger evidence than a low mean (dark stands or uniforms).
  // Add the ramps so getting darker can never remove a penalty at a breakpoint.
  exposureRaw -= Math.max(0, 185 - p90Luma) * 0.45;
  exposureRaw -= Math.max(0, 86 - meanLuma) * 0.35;
  exposureRaw -= Math.max(0, 52 - meanLuma) * 1.1;
  exposureRaw -= Math.max(0, crushedDarkRatio - 0.05) * 90;
  exposureRaw -= Math.max(0, deepShadowRatio - 0.28) * 38;

  // Penalize empty washed-out ice frames lacking any dark subject anchor.
  if (shadowAnchor > 135 && dynamicRange < 85) {
    exposureRaw -= (shadowAnchor - 135) * 0.28;
  }

  // Penalize ultra-bright washed-out haze even below hard clip (> 245 mean across entire frame)
  if (meanLuma > 245) {
    exposureRaw -= (meanLuma - 245) * 4.5;
  }

  // Stop rewarding contrast once the tones separate: deeper shadows aren't better.
  if (dynamicRange >= 40) {
    exposureRaw += Math.min(14, (dynamicRange - 40) * 0.095);
  } else if (dynamicRange < 15) {
    exposureRaw -= (15 - dynamicRange) * 1.1;
  }

  const exposureScore = round1(clamp(exposureRaw, 0, 100));
  const dHashHex = computeDHashHexFromLuma(luma, width, height);

  const iceTileRatio = iceTileCount / NUM_TILES;
  const panelDarkRatio = panelDarkCount / totalPixels;
  const digitEdgeRatio = totalDigitEdges / Math.max(1, totalGradPixels);
  const noIceFactor = clamp((0.3 - iceTileRatio) / 0.24, 0, 1);
  const darkCabinetScore =
    clamp((panelDarkRatio - 0.2) / 0.35, 0, 1) *
    (panelDarkRatio > 0.96 ? clamp((0.995 - panelDarkRatio) / 0.035, 0, 1) : 1);
  const tileClusterScore = clamp(mixedDisplayTiles / 5, 0, 1);
  const digitEdgeScore = clamp(digitEdgeRatio / 0.01, 0, 1);
  const ledColorBonus = clamp(ledDisplayTiles / 3, 0, 1);
  const scoreboardLikelihood = round1(
    clamp(
      100 *
        noIceFactor *
        darkCabinetScore *
        (0.42 * tileClusterScore + 0.33 * digitEdgeScore + 0.25 * ledColorBonus),
      0,
      100,
    ),
  );

  return {
    width,
    height,
    foregroundObstructionRatio: foregroundObstructionRatio(luma, width, height),
    scoreboardLikelihood,
    opticalMotionScore,
    exposureScore,
    technicalQuality: previewQuality(exposureScore, opticalMotionScore),
    dHashHex,
    dominantSwatchHex,
  };
}

interface CanvasSurface {
  canvas: OffscreenCanvas | HTMLCanvasElement;
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D;
}

export function createCanvasSurface(width: number, height: number): CanvasSurface {
  if (typeof OffscreenCanvas !== "undefined") {
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context on OffscreenCanvas");
    }
    return { canvas, ctx };
  }
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Failed to acquire 2D context on HTMLCanvasElement");
    }
    return { canvas, ctx };
  }
  throw new Error(
    "Neither OffscreenCanvas nor HTMLCanvasElement is available in this environment",
  );
}

export async function encodeSurfaceToJpeg(
  canvas: OffscreenCanvas | HTMLCanvasElement,
  quality: number,
): Promise<Blob> {
  if ("convertToBlob" in canvas && typeof canvas.convertToBlob === "function") {
    return canvas.convertToBlob({ type: "image/jpeg", quality });
  }
  const htmlCanvas = canvas as HTMLCanvasElement;
  return new Promise<Blob>((resolve, reject) => {
    htmlCanvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error("Canvas toBlob returned null"));
      },
      "image/jpeg",
      quality,
    );
  });
}

function applyExifOrientationTransform(
  ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D,
  orientation: number,
  drawW: number,
  drawH: number,
): void {
  switch (orientation) {
    case 2:
      ctx.setTransform(-1, 0, 0, 1, drawW, 0);
      break;
    case 3:
      ctx.setTransform(-1, 0, 0, -1, drawW, drawH);
      break;
    case 4:
      ctx.setTransform(1, 0, 0, -1, 0, drawH);
      break;
    case 5:
      ctx.setTransform(0, 1, 1, 0, 0, 0);
      break;
    case 6:
      ctx.setTransform(0, 1, -1, 0, drawH, 0);
      break;
    case 7:
      ctx.setTransform(0, -1, -1, 0, drawH, drawW);
      break;
    case 8:
      ctx.setTransform(0, -1, 1, 0, 0, drawW);
      break;
    case 1:
    default:
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      break;
  }
}

/** Apply an outer RAW orientation only when the embedded image lacks its own. */
export async function drawOrientedImage(blob: Blob, orientation: number): Promise<CanvasSurface> {
  const bitmap = await createImageBitmap(blob, {
    imageOrientation: orientation > 1 ? "none" : "from-image",
  });
  try {
    const { width, height } = bitmap;
    const swap = orientation >= 5 && orientation <= 8;
    const surface = createCanvasSurface(swap ? height : width, swap ? width : height);
    applyExifOrientationTransform(surface.ctx, orientation, width, height);
    surface.ctx.drawImage(bitmap, 0, 0);
    return surface;
  } finally {
    bitmap.close();
  }
}

export async function orientEmbeddedJpeg(blob: Blob, orientation: number): Promise<Blob> {
  const { canvas } = await drawOrientedImage(blob, orientation);
  try {
    return await encodeSurfaceToJpeg(canvas, 0.98);
  } finally {
    canvas.width = 0;
  }
}

/**
 * Decode a preview/photo Blob in Browser or Web Worker via `createImageBitmap` + `OffscreenCanvas`,
 * applying EXIF orientation 1..8 cleanly without double-rotation, measuring Layer 1 metrics,
 * and generating resized `analysisBlob` and `thumbnailBlob` JPEGs.
 */
export async function decodeAndMeasureBlob(
  previewBlob: Blob,
  exif: ExifMetadata,
  applyOuterOrientation: boolean,
  thumbnailMaxDim = 320,
  analysisMaxDim = 768,
): Promise<{
  layer1: Layer1Metrics;
  thumbnailBlob: Blob;
  analysisBlob: Blob;
}> {
  if (typeof createImageBitmap !== "function") {
    throw new Error("createImageBitmap is not available in this runtime");
  }

  const effectiveOrientation =
    applyOuterOrientation && exif.orientation >= 1 && exif.orientation <= 8
      ? exif.orientation
      : 1;

  let bitmap: ImageBitmap;
  let analysisSurface: CanvasSurface | undefined;
  let thumbSurface: CanvasSurface | undefined;
  try {
    bitmap = await createImageBitmap(
      previewBlob,
      effectiveOrientation > 1
        ? { imageOrientation: "none" }
        : { imageOrientation: "from-image" },
    );
  } catch {
    bitmap = await createImageBitmap(previewBlob);
  }

  try {
    const srcW = Math.max(1, bitmap.width);
    const srcH = Math.max(1, bitmap.height);
    const scale = Math.min(1, analysisMaxDim / Math.max(srcW, srcH));
    const drawW = Math.max(1, Math.round(srcW * scale));
    const drawH = Math.max(1, Math.round(srcH * scale));

    const swapAxes = effectiveOrientation >= 5 && effectiveOrientation <= 8;
    const analysisW = swapAxes ? drawH : drawW;
    const analysisH = swapAxes ? drawW : drawH;

    analysisSurface = createCanvasSurface(analysisW, analysisH);
    applyExifOrientationTransform(
      analysisSurface.ctx,
      effectiveOrientation,
      drawW,
      drawH,
    );
    analysisSurface.ctx.drawImage(bitmap, 0, 0, drawW, drawH);
    analysisSurface.ctx.setTransform(1, 0, 0, 1, 0, 0);

    const imageData = analysisSurface.ctx.getImageData(
      0,
      0,
      analysisW,
      analysisH,
    );
    const layer1 = computeLayer1MetricsFromRgba(
      imageData.data,
      analysisW,
      analysisH,
      exif,
    );

    const thumbScale = Math.min(
      1,
      thumbnailMaxDim / Math.max(analysisW, analysisH),
    );
    const thumbW = Math.max(1, Math.round(analysisW * thumbScale));
    const thumbH = Math.max(1, Math.round(analysisH * thumbScale));
    thumbSurface = createCanvasSurface(thumbW, thumbH);
    thumbSurface.ctx.drawImage(
      analysisSurface.canvas,
      0,
      0,
      analysisW,
      analysisH,
      0,
      0,
      thumbW,
      thumbH,
    );

    const [analysisBlob, thumbnailBlob] = await Promise.all([
      encodeSurfaceToJpeg(analysisSurface.canvas, 0.86),
      encodeSurfaceToJpeg(thumbSurface.canvas, 0.78),
    ]);

    return {
      layer1,
      thumbnailBlob,
      analysisBlob,
    };
  } finally {
    bitmap.close();
    if (analysisSurface) analysisSurface.canvas.width = 0;
    if (thumbSurface) thumbSurface.canvas.width = 0;
  }
}

/**
 * Decode an oriented JPEG/preview Blob to raw RGBA pixel bytes off the main thread
 * for secondary pose-guided Player Sharp inspection.
 */
export async function decodeBlobToRgba(
  imageBlob: Blob,
  maxDim = 1024,
  outerOrientation = 1,
): Promise<{ rgba: Uint8ClampedArray; width: number; height: number }> {
  if (typeof createImageBitmap !== "function") {
    throw new Error("createImageBitmap is not available in this runtime");
  }

  const effectiveOrientation =
    outerOrientation >= 1 && outerOrientation <= 8 ? outerOrientation : 1;

  let bitmap: ImageBitmap;
  let surface: CanvasSurface | undefined;
  try {
    bitmap = await createImageBitmap(
      imageBlob,
      effectiveOrientation > 1
        ? { imageOrientation: "none" }
        : { imageOrientation: "from-image" },
    );
  } catch {
    bitmap = await createImageBitmap(imageBlob);
  }

  try {
    const srcW = Math.max(1, bitmap.width);
    const srcH = Math.max(1, bitmap.height);
    const scale = Math.min(1, maxDim / Math.max(srcW, srcH));
    const drawW = Math.max(1, Math.round(srcW * scale));
    const drawH = Math.max(1, Math.round(srcH * scale));
    const swapAxes = effectiveOrientation >= 5 && effectiveOrientation <= 8;
    const width = swapAxes ? drawH : drawW;
    const height = swapAxes ? drawW : drawH;
    surface = createCanvasSurface(width, height);
    applyExifOrientationTransform(surface.ctx, effectiveOrientation, drawW, drawH);
    surface.ctx.drawImage(bitmap, 0, 0, drawW, drawH);
    surface.ctx.setTransform(1, 0, 0, 1, 0, 0);
    const imageData = surface.ctx.getImageData(0, 0, width, height);
    return {
      rgba: imageData.data,
      width,
      height,
    };
  } finally {
    bitmap.close();
    if (surface) surface.canvas.width = 0;
  }
}
