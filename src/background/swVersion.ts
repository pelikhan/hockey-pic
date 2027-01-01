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
export const SW_MSG_RESET = "hockeypic:sw:reset" as const;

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
 * Delete all Cache Storage entries managed by this app (or legacy versions)
 * that do not match `currentCacheName`. Returns the list of deleted cache keys.
 */
export async function purgeObsoleteCaches(
  cacheStorage: Pick<CacheStorage, "keys" | "delete"> | undefined,
  currentCacheName: string = SW_CACHE_NAME,
): Promise<string[]> {
  if (!cacheStorage) return [];
  const keys = await cacheStorage.keys();
  const deleted: string[] = [];
  for (const key of keys) {
    if (key !== currentCacheName) {
      const ok = await cacheStorage.delete(key);
      if (ok) deleted.push(key);
    }
  }
  return deleted;
}
