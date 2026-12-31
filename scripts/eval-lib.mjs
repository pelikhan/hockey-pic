import { existsSync, readdirSync, statSync } from "node:fs";
import { registerHooks } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const IMAGE_EXTENSIONS = new Set([".jpg", ".jpeg", ".png", ".webp"]);

let tsHooksRegistered = false;

/**
 * Registers a lightweight Node ESM resolver hook so offline scripts under
 * `scripts/` can import TypeScript modules from `src/` that use extensionless
 * relative specifiers without requiring an external bundler or runner.
 */
export function registerSrcTsHooks() {
  if (tsHooksRegistered) return;
  if (typeof registerHooks !== "function") {
    throw new Error(
      "Node.js 22.15+ (with module.registerHooks and native TypeScript stripping) is required to run eval scripts.",
    );
  }
  registerHooks({
    resolve(specifier, context, nextResolve) {
      if (
        (specifier.startsWith("./") || specifier.startsWith("../")) &&
        !path.extname(specifier) &&
        context.parentURL?.startsWith("file:")
      ) {
        const base = path.resolve(
          path.dirname(fileURLToPath(context.parentURL)),
          specifier,
        );
        for (const ext of [".ts", ".tsx", ".mts", "/index.ts"]) {
          const candidate = base + ext;
          if (existsSync(candidate)) {
            return nextResolve(pathToFileURL(candidate).href, context);
          }
        }
      }
      return nextResolve(specifier, context);
    },
  });
  tsHooksRegistered = true;
}

/**
 * Recursively collects regular image files under `rootDir`, skipping hidden
 * entries and macOS AppleDouble (`._*`) forks, sorted deterministically by
 * relative path.
 */
export function collectImageFiles(rootDir) {
  const root = path.resolve(rootDir);
  const results = [];

  function walk(dir) {
    const entries = readdirSync(dir, { withFileTypes: true }).sort((a, b) =>
      a.name.localeCompare(b.name),
    );
    for (const entry of entries) {
      if (entry.name.startsWith(".")) continue;
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(fullPath);
      } else if (entry.isFile()) {
        const ext = path.extname(entry.name).toLowerCase();
        if (IMAGE_EXTENSIONS.has(ext)) {
          results.push(fullPath);
        }
      }
    }
  }

  walk(root);
  return results.sort((a, b) =>
    path.relative(root, a).localeCompare(path.relative(root, b)),
  );
}

/**
 * Deterministic round-robin stratified sample across immediate subdirectories
 * (typically one subfolder per game) so evaluations balance all games evenly
 * rather than over-sampling the first folder alphabetically.
 */
export function stratifiedSample(files, limit, rootDir) {
  const maxCount = Math.max(0, Math.floor(limit));
  if (maxCount === 0 || files.length === 0) return [];
  if (files.length <= maxCount) return [...files];

  const root = path.resolve(rootDir);
  const buckets = new Map();
  for (const file of files) {
    const rel = path.relative(root, file);
    const parts = rel.split(path.sep);
    const group = parts.length > 1 ? parts[0] : ".";
    if (!buckets.has(group)) buckets.set(group, []);
    buckets.get(group).push(file);
  }

  const groups = [...buckets.keys()].sort((a, b) => a.localeCompare(b));
  const cursors = groups.map((g) => ({
    list: buckets.get(g),
    step: 0,
    picked: 0,
  }));

  // Pick evenly spaced items within each game bucket via round-robin across buckets.
  const quotaPerBucket = new Array(groups.length).fill(0);
  let assigned = 0;
  let round = 0;
  while (assigned < maxCount) {
    let progressed = false;
    for (let i = 0; i < groups.length && assigned < maxCount; i++) {
      if (quotaPerBucket[i] < cursors[i].list.length) {
        quotaPerBucket[i]++;
        assigned++;
        progressed = true;
      }
    }
    round++;
    if (!progressed || round > maxCount + 1) break;
  }

  const selected = [];
  for (let i = 0; i < groups.length; i++) {
    const list = cursors[i].list;
    const take = quotaPerBucket[i];
    if (take <= 0) continue;
    if (take >= list.length) {
      selected.push(...list);
      continue;
    }
    for (let j = 0; j < take; j++) {
      const idx = Math.floor(((j + 0.5) * list.length) / take);
      selected.push(list[Math.min(list.length - 1, idx)]);
    }
  }
  return selected;
}

export function quantile(values, q) {
  const finite = values.filter(Number.isFinite).sort((a, b) => a - b);
  if (finite.length === 0) return null;
  const clampedQ = Math.max(0, Math.min(1, q));
  const pos = (finite.length - 1) * clampedQ;
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return finite[lo];
  const frac = pos - lo;
  return finite[lo] * (1 - frac) + finite[hi] * frac;
}

export function median(values) {
  return quantile(values, 0.5);
}

export function mean(values) {
  const finite = values.filter(Number.isFinite);
  if (finite.length === 0) return null;
  let sum = 0;
  for (const v of finite) sum += v;
  return sum / finite.length;
}

export function pearsonCorrelation(xs, ys) {
  const n = Math.min(xs.length, ys.length);
  const pairs = [];
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(xs[i]) && Number.isFinite(ys[i])) {
      pairs.push([xs[i], ys[i]]);
    }
  }
  if (pairs.length < 2) return null;
  let meanX = 0;
  let meanY = 0;
  for (const [x, y] of pairs) {
    meanX += x;
    meanY += y;
  }
  meanX /= pairs.length;
  meanY /= pairs.length;

  let cov = 0;
  let varX = 0;
  let varY = 0;
  for (const [x, y] of pairs) {
    const dx = x - meanX;
    const dy = y - meanY;
    cov += dx * dy;
    varX += dx * dx;
    varY += dy * dy;
  }
  const denom = Math.sqrt(varX * varY);
  return denom > 0 ? cov / denom : null;
}

export function formatNumber(value, digits = 1) {
  return value == null || !Number.isFinite(value) ? "—" : value.toFixed(digits);
}

export function formatMarkdownTable(headers, rows) {
  const sep = headers.map(() => "---");
  const lines = [
    `| ${headers.join(" | ")} |`,
    `| ${sep.join(" | ")} |`,
    ...rows.map((row) => `| ${row.map((cell) => String(cell)).join(" | ")} |`),
  ];
  return lines.join("\n");
}

/**
 * Simple `--key value` / `--flag` CLI argument parser.
 */
export function parseCliArgs(argv, defaults = {}) {
  const out = { ...defaults };
  for (let i = 0; i < argv.length; i++) {
    const token = argv[i];
    if (!token.startsWith("--")) continue;
    const eq = token.indexOf("=");
    if (eq !== -1) {
      const key = token.slice(2, eq);
      const raw = token.slice(eq + 1);
      out[key] = raw;
      continue;
    }
    const key = token.slice(2);
    const next = argv[i + 1];
    if (next == null || next.startsWith("--")) {
      out[key] = true;
    } else {
      out[key] = next;
      i++;
    }
  }
  return out;
}

/**
 * Decodes a local image file via `@huggingface/transformers` RawImage and resizes
 * proportionally so the longest edge is `<= maxDim`. Returns `{ rawImage, rgba, width, height, fileSize, mtimeMs }`.
 */
export async function decodeLocalImage(filePath, maxDim = 768) {
  const { RawImage } = await import("@huggingface/transformers");
  const stat = statSync(filePath);
  let raw = await RawImage.read(filePath);
  const longest = Math.max(raw.width, raw.height);
  if (maxDim > 0 && longest > maxDim) {
    const scale = maxDim / longest;
    const targetW = Math.max(1, Math.round(raw.width * scale));
    const targetH = Math.max(1, Math.round(raw.height * scale));
    raw = await raw.resize(targetW, targetH);
  }
  const rgbaImg = raw.clone().rgba();
  return {
    rawImage: raw.clone().rgb(),
    rgba: new Uint8ClampedArray(rgbaImg.data),
    width: raw.width,
    height: raw.height,
    fileSize: stat.size,
    mtimeMs: stat.mtimeMs,
  };
}
