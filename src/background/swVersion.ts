declare const __SW_BUILD_VERSION__: string | undefined;

export const SW_PROTOCOL_VERSION = "1.0.0" as const;

export const SW_BUILD_VERSION: string =
  typeof __SW_BUILD_VERSION__ === "string" && __SW_BUILD_VERSION__.length > 0
    ? __SW_BUILD_VERSION__
    : "dev";

export const SW_CACHE_PREFIX = "hockeypic-sw-cache-" as const;
export const SW_CACHE_NAME = `${SW_CACHE_PREFIX}${SW_BUILD_VERSION}`;

export const SW_MSG_SKIP_WAITING = "hockeypic:sw:skip-waiting" as const;
export const SW_MSG_ACTIVATED = "hockeypic:sw:activated" as const;
export const SW_MSG_RESUME = "hockeypic:sw:resume" as const;
export const SW_MSG_CAPTURE = "rinkrank:sw:capture" as const;
export const SW_MSG_RESET = "hockeypic:sw:reset" as const;

// A tab can hand work to the active worker while a new build waits for the tab.
// Take the page lock first on upgrade so the handoff can still acquire the worker lock.
function runLock(kind: "page" | "worker") {
  return `rinkrank:${new URL("./", location.href).href}:${kind}`;
}

export async function duringRun<T>(kind: "page" | "worker", work: () => Promise<T>): Promise<T> {
  if (typeof location === "undefined" || !navigator.locks) return work();
  return await navigator.locks.request(runLock(kind), { mode: "shared" }, work);
}

export async function whenRunsFinish(upgrade: () => Promise<void>): Promise<void> {
  if (!navigator.locks) return;
  await navigator.locks.request(runLock("page"), () =>
    navigator.locks.request(runLock("worker"), upgrade));
}

export interface CaptureMessage {
  type: typeof SW_MSG_CAPTURE;
  sessionId: string;
  runId: string;
  items: Array<{ id: string; handle: FileSystemFileHandle }>;
  collectIdentity: boolean;
}

/**
 * Append a cache-busting `?v=<buildVersion>` query parameter to the Service Worker URL
 * so CDNs, proxies, and browsers always fetch the exact SW matching this frontend build.
 */
export function buildCacheBustedSwUrl(
  baseUrl = "./sw.js",
  version: string = SW_BUILD_VERSION,
): string {
  if (!version || version === "dev") return baseUrl;
  const sep = baseUrl.includes("?") ? "&" : "?";
  return `${baseUrl}${sep}v=${encodeURIComponent(version)}`;
}

/**
 * Returns true when frontend and Service Worker build versions match.
 * Dev builds ("dev") are treated as compatible with any dev build.
 */
export function isVersionInSync(
  frontendVersion: string,
  backendVersion: string,
): boolean {
  if (!frontendVersion || !backendVersion) return false;
  if (frontendVersion === "dev" && backendVersion === "dev") return true;
  return frontendVersion === backendVersion;
}

/**
 * Delete obsolete builds only within this deployment's namespace.
 */
export async function purgeObsoleteCaches(
  cacheStorage: Pick<CacheStorage, "keys" | "delete"> | undefined,
  currentCacheName: string | null = SW_CACHE_NAME,
  prefix: string = SW_CACHE_PREFIX,
): Promise<string[]> {
  if (!cacheStorage) return [];
  const keys = await cacheStorage.keys();
  const deleted: string[] = [];
  for (const key of keys) {
    if (key.startsWith(prefix) && key !== currentCacheName) {
      const ok = await cacheStorage.delete(key);
      if (ok) deleted.push(key);
    }
  }
  return deleted;
}
