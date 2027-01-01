import { deleteDB } from "idb";
import { deleteBackgroundJobsDatabase } from "../background/jobStore";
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
 * Deletes every IndexedDB database of this deployment: sessions, photos, previews,
 * folder handles, settings, preferences, the learning library and cached models.
 */
export async function clearBrowserData(blocked: () => void): Promise<void> {
  await deleteStudioDatabase(blocked);
  await deleteLearningDatabase(blocked);
  await deleteBackgroundJobsDatabase(blocked);
  await deleteDB(MODEL_DB_NAME, { blocked });
  const listed = (await indexedDB.databases?.().catch(() => [])) ?? [];
  for (const { name } of listed) {
    if (name && isOwnDatabase(name)) await deleteDB(name, { blocked });
  }
  removeLegacyLocalStorage();
}
