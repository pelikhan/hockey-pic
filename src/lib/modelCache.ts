import { openDB, type DBSchema, type IDBPDatabase } from "idb";

interface ModelDB extends DBSchema {
  files: {
    key: string;
    value: { body: Blob; headers: [string, string][] };
  };
}

/** Transformers.js keys files by their full URL, including the model revision. */
export function createModelCache(name: string) {
  let connection: Promise<IDBPDatabase<ModelDB>> | undefined;

  function database() {
    return connection ??= openDB<ModelDB>(name, 1, {
      upgrade(db) { db.createObjectStore("files"); },
      blocking() {
        void connection?.then((db) => db.close());
        connection = undefined;
      },
      terminated() { connection = undefined; },
    }).catch((error) => {
      connection = undefined;
      throw error;
    });
  }

  return {
    async match(url: string) {
      try {
        const file = await (await database()).get("files", url);
        if (file) return new Response(file.body, { headers: file.headers });
      } catch (error) {
        console.warn("[hockey-pic] Could not read the model cache; downloading instead.", error);
      }
    },
    async put(url: string, response: Response) {
      if (response.status !== 200) return;
      try {
        // Keep large weights out of IndexedDB's structured-clone buffer.
        const body = await response.blob();
        const headers = new Headers(response.headers);
        headers.set("content-length", String(body.size));
        await (await database()).put("files", { body, headers: [...headers] }, url);
      } catch (error) {
        console.warn("[hockey-pic] Could not cache the model file; continuing without saving it.", error);
      }
    },
  };
}
