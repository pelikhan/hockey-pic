import { deleteDB } from "idb";
import { disposeSharedBackgroundClient } from "../background/backgroundClient";
import { deleteBackgroundJobsDatabase } from "../background/jobStore";
import { SW_MSG_RESET } from "../background/swVersion";
import { deleteLearningDatabase } from "../learning/library";
import {
  MODEL_DB_NAME,
  resolveRepoStorageNamespace,
  type LocationHint,
} from "../pipeline/storageNamespace";
import {
  deleteStudioDatabase,
  removeLegacyLocalStorage,
  resolveRepoStoragePrefix,
} from "./storage";

/** True for IndexedDB databases that belong to this deployment, including older versions. */
export function isOwnDatabase(name: string, loc?: LocationHint): boolean {
  return (
    name.startsWith(resolveRepoStoragePrefix(loc?.pathname)) ||
    name.startsWith(`${resolveRepoStorageNamespace(loc)}:idb:`)
  );
}

/**
 * Unregisters all Service Workers and clears Cache Storage for this origin
 * so a running worker cannot hold open IndexedDB handles or serve stale caches during reset.
 */
async function teardownServiceWorkersAndCaches(): Promise<void> {
  disposeSharedBackgroundClient();

  if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
    try {
      const registrations = await navigator.serviceWorker.getRegistrations();
      for (const reg of registrations) {
        try {
          reg.active?.postMessage({ type: SW_MSG_RESET });
          reg.waiting?.postMessage({ type: SW_MSG_RESET });
        } catch {
          // ignore worker postMessage failures during reset
        }
        await reg.unregister().catch(() => {});
      }
    } catch {
      // ignore if serviceWorker API is restricted
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const keys = await caches.keys();
      await Promise.all(keys.map((key) => caches.delete(key).catch(() => false)));
    } catch {
      // ignore cache storage errors
    }
  }
}

/**
 * Resets the entire website's local state: unregisters Service Workers, clears Cache Storage,
 * deletes every IndexedDB database of this deployment (sessions, photos, previews,
 * background jobs, folder handles, settings, preferences, learning library, cached models),
 * and clears session/legacy local storage.
 */
export async function clearBrowserData(blocked: () => void): Promise<void> {
  await teardownServiceWorkersAndCaches();
  await deleteStudioDatabase(blocked);
  await deleteLearningDatabase(blocked);
  await deleteBackgroundJobsDatabase(blocked);
  await deleteDB(MODEL_DB_NAME, { blocked });
  const listed = (await indexedDB.databases?.().catch(() => [])) ?? [];
  for (const { name } of listed) {
    if (name && isOwnDatabase(name)) await deleteDB(name, { blocked });
  }
  removeLegacyLocalStorage();
  try {
    if (typeof sessionStorage !== "undefined") sessionStorage.clear();
  } catch {
    // ignore storage access errors
  }
}
