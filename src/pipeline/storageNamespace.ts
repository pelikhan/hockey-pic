/**
 * GitHub Pages deployments under `https://<owner>.github.io/<repo>/` share the
 * same browser origin (`https://<owner>.github.io`) across all repositories owned
 * by `<owner>`. Every IndexedDB database name and `localStorage` key must therefore
 * be prefixed with the repository slug to prevent cross-project collisions.
 */

export const DEFAULT_REPO_STORAGE_SLUG = "hockey-pic";

export interface LocationHint {
  hostname?: string;
  pathname?: string;
}

function sanitizeSegment(raw: string): string {
  return raw
    .trim()
    .toLowerCase()
    .replace(/[^a-z0-9._-]+/g, "-")
    .replace(/^-+|-+$/g, "");
}

/**
 * Resolves a deterministic repository namespace prefix from a URL/Location.
 * - On `https://pelikhan.github.io/hockey-pic/...` -> `"pelikhan__hockey-pic"`
 * - On subpath preview `/my-fork-name/index.html` -> `"my-fork-name"`
 * - On root localhost `http://localhost:5173/` -> `"hockey-pic"`
 */
export function resolveRepoStorageNamespace(
  loc?: LocationHint | null,
  fallbackRepoSlug: string = DEFAULT_REPO_STORAGE_SLUG,
): string {
  const effectiveLoc: LocationHint | undefined =
    loc ??
    (typeof globalThis !== "undefined" && "location" in globalThis
      ? (globalThis.location as LocationHint)
      : undefined);

  const fallback = sanitizeSegment(fallbackRepoSlug) || DEFAULT_REPO_STORAGE_SLUG;
  if (!effectiveLoc) return fallback;

  const host = (effectiveLoc.hostname ?? "").trim().toLowerCase();
  const segments = (effectiveLoc.pathname ?? "")
    .split("/")
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && !/\.[a-z0-9]+$/i.test(s));

  const firstPathRepo = segments.length > 0 ? sanitizeSegment(segments[0]) : "";

  if (host.endsWith(".github.io")) {
    const owner = sanitizeSegment(host.slice(0, -".github.io".length));
    const repo = firstPathRepo || fallback;
    return owner ? `${owner}__${repo}` : repo;
  }

  return firstPathRepo || fallback;
}

export function buildRepoIndexedDbName(
  databaseKey = "studio-v1",
  loc?: LocationHint | null,
): string {
  const ns = resolveRepoStorageNamespace(loc);
  const cleanKey = sanitizeSegment(databaseKey) || "studio-v1";
  return `${ns}:idb:${cleanKey}`;
}

export const MODEL_DB_NAME = buildRepoIndexedDbName("models-v1");

export function buildRepoLocalStorageKey(
  key: string,
  loc?: LocationHint | null,
): string {
  const ns = resolveRepoStorageNamespace(loc);
  const cleanKey = sanitizeSegment(key) || "state";
  return `${ns}:ls:${cleanKey}`;
}
