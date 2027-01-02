/// <reference lib="webworker" />

import {
  GrpcServer,
  isGrpcConnectHandshake,
  MessagePortGrpcTransport,
  registerBackgroundProcessorService,
} from "../grpc";
import { BackgroundProcessorEngine } from "../background/processorEngine";
import {
  captureRunKey,
  collectionEnabled,
  LEARNING_SETTINGS_KEY,
  loadCapturePhoto,
  loadPreference,
  saveBackgroundCapture,
} from "../lib/storage";
import { isSameFile } from "../lib/photoAnalysis";
import { handleMetricsWorkerRequest } from "./metricsWorker";
import {
  BACKGROUND_SYNC_TAG,
  PERIODIC_SYNC_TAG,
} from "../background/backgroundClient";
import {
  duringRun,
  purgeObsoleteCaches,
  SW_BUILD_VERSION,
  SW_CACHE_PREFIX,
  SW_MSG_ACTIVATED,
  SW_MSG_CAPTURE,
  SW_MSG_RESET,
  SW_MSG_RESUME,
  SW_MSG_SKIP_WAITING,
  type CaptureMessage,
  whenRunsFinish,
} from "../background/swVersion";
import { closeBackgroundJobsDatabase } from "../background/jobStore";
import { createSwLogger } from "../background/swLogger";

const log = createSwLogger("lifecycle");

interface ExtendableEventLike extends Event {
  waitUntil(promise: Promise<unknown>): void;
}

interface FetchEventLike extends ExtendableEventLike {
  readonly request: Request;
  respondWith(response: Promise<Response> | Response): void;
}

interface SyncEventLike extends ExtendableEventLike {
  readonly tag: string;
}

interface WindowClientLike {
  postMessage(message: unknown): void;
}

interface ServiceWorkerScopeLike {
  registration: ServiceWorkerRegistration;
  skipWaiting(): Promise<void>;
  clients: {
    claim(): Promise<void>;
    matchAll(options?: { type?: string; includeUncontrolled?: boolean }): Promise<WindowClientLike[]>;
  };
  addEventListener(type: string, listener: (event: Event) => void): void;
}

const sw = self as unknown as ServiceWorkerScopeLike;
declare const __OFFLINE_FILES__: string[];
const scope = sw.registration.scope;
const cachePrefix = `${SW_CACHE_PREFIX}${scope}:`;
const cacheName = `${cachePrefix}${SW_BUILD_VERSION}`;
const offlineFiles = typeof __OFFLINE_FILES__ === "undefined" ? [] : __OFFLINE_FILES__;
const offlineUrls = new Set(offlineFiles.map((file) => new URL(file, scope).href));

const keepAlivePromises = new Set<Promise<unknown>>();

const engine = new BackgroundProcessorEngine({
  onKeepAlive: (promise) => {
    keepAlivePromises.add(promise);
    void promise.finally(() => {
      keepAlivePromises.delete(promise);
    });
  },
});

const grpcServer = new GrpcServer();
registerBackgroundProcessorService(grpcServer, engine.createGrpcHandlers());

sw.addEventListener("install", (event) => {
  const extendable = event as ExtendableEventLike;
  log.info("install:start", { version: SW_BUILD_VERSION, cacheName });
  extendable.waitUntil(
    (async () => {
      if (offlineUrls.size) {
        const cache = await caches.open(cacheName);
        // Install atomically so a failed download leaves the previous worker in control.
        await cache.addAll(Array.from(offlineUrls, (href) => {
          const url = new URL(href);
          // Vite hashes bundled assets, but the HTML and public files keep stable names.
          if (!href.startsWith(`${scope}assets/`)) url.searchParams.set("v", SW_BUILD_VERSION);
          return new Request(url, { cache: "reload" });
        }));
        // Pages can publish the worker and HTML at different times across CDN edges.
        const entry = offlineFiles.find((file) => file.startsWith("assets/main-") && file.endsWith(".js"));
        const html = await cache.match(new URL("index.html", scope), { ignoreSearch: true });
        if (!entry || !html || !(await html.text()).includes(entry)) {
          throw new Error("Offline HTML does not match the installed app bundle");
        }
      }
      if (sw.registration.active) {
        await whenRunsFinish(() => sw.skipWaiting());
      } else {
        await sw.skipWaiting();
      }
    })(),
  );
});

sw.addEventListener("activate", (event) => {
  const extendable = event as ExtendableEventLike;
  log.info("activate:start", { version: SW_BUILD_VERSION });
  extendable.waitUntil(
    (async () => {
      // Bust any caches from previous builds before claiming clients.
      const purged = await purgeObsoleteCaches(
        typeof caches !== "undefined" ? caches : undefined,
        offlineUrls.size ? cacheName : null,
        cachePrefix,
      ).catch((err) => {
        log.warn("activate:purge_caches_failed", { error: String(err) });
        return [] as string[];
      });
      log.info("activate:caches_purged", { purged, activeCache: cacheName });

      await sw.clients.claim();
      log.info("activate:clients_claimed");

      // Notify open tabs of the newly active SW version so they can rebind gRPC channels seamlessly.
      try {
        const windowClients = await sw.clients.matchAll({
          type: "window",
          includeUncontrolled: true,
        });
        log.info("activate:broadcasting_version", {
          clientCount: windowClients.length,
          version: SW_BUILD_VERSION,
        });
        for (const client of windowClients) {
          client.postMessage({
            type: SW_MSG_ACTIVATED,
            version: SW_BUILD_VERSION,
          });
        }
      } catch (err) {
        log.warn("activate:broadcast_failed", { error: String(err) });
      }
      // Seamlessly resume any durable jobs persisted in IndexedDB by the previous SW version.
      await engine.recoverAndResume();
      log.info("activate:complete", { version: SW_BUILD_VERSION });
    })(),
  );
});

async function cachedResponse(key: string): Promise<Response | undefined> {
  try {
    return await caches.match(key, { cacheName, ignoreSearch: true });
  } catch (error) {
    log.warn("fetch:cache_read_failed", { error: String(error) });
    return undefined;
  }
}

// Network-first with cache-busting on HTML navigations so the frontend document
// always stays in sync with the latest deployed Service Worker build.
sw.addEventListener("fetch", (event) => {
  const fetchEvent = event as FetchEventLike;
  const { request } = fetchEvent;
  if (request.method !== "GET" || request.headers.has("range")) return;
  const url = new URL(request.url);
  const navigate = request.mode === "navigate";
  const updating = navigate && url.searchParams.get("rinkrank-update") === SW_BUILD_VERSION;
  const bypass = url.search !== "" || ["reload", "no-store", "no-cache"].includes(request.cache);
  url.search = "";
  url.hash = "";
  const key = url.href === scope ? new URL("index.html", scope).href : url.href;
  const known = offlineUrls.has(key);
  if (updating && known) {
    // A CDN can still serve the previous HTML after its scripts have disappeared.
    fetchEvent.respondWith(cachedResponse(key).then((cached) => cached ?? fetch(request, { cache: "no-store" })));
  } else if (navigate || (known && bypass)) {
    // Keep the original query on the wire. Only fall back to the bundled path when offline.
    fetchEvent.respondWith(
      fetch(request, { cache: "no-store" }).catch(async (err) => {
        if (known) {
          const cached = await cachedResponse(key);
          if (cached) return cached;
          throw err;
        }
        return fetch(request);
      }),
    );
  } else if (known) {
    fetchEvent.respondWith(cachedResponse(key).then((cached) => cached ?? fetch(request)));
  }
});

sw.addEventListener("sync", (event) => {
  const syncEvent = event as SyncEventLike;
  log.info("sync:event", { tag: syncEvent.tag });
  if (syncEvent.tag === BACKGROUND_SYNC_TAG) {
    syncEvent.waitUntil(engine.recoverAndResume());
  }
});

sw.addEventListener("periodicsync", (event) => {
  const syncEvent = event as SyncEventLike;
  log.info("periodicsync:event", { tag: syncEvent.tag });
  if (syncEvent.tag === PERIODIC_SYNC_TAG) {
    syncEvent.waitUntil(engine.recoverAndResume());
  }
});

const captures = new Map<string, AbortController>();
let resetting = false;

async function captureRemaining(
  { sessionId, runId, items, collectIdentity }: CaptureMessage,
  port: MessagePort,
) {
  const controller = new AbortController();
  const { signal } = controller;
  port.onmessage = () => controller.abort();
  const currentRun = async () =>
    await loadPreference(captureRunKey(sessionId)) === runId && !signal.aborted && !resetting;
  try {
    if (resetting || !runId || !await currentRun()) return;
    captures.get(sessionId)?.abort();
    captures.set(sessionId, controller);
    // Work backwards so an unfrozen page can keep feeding inference from the front.
    for (const { id, handle } of items.reverse()) {
      if (signal.aborted) break;
      const photo = await loadCapturePhoto(sessionId, id);
      if (signal.aborted) break;
      if (!photo || photo.layer1) continue;
      try {
        if (!await currentRun()) break;
        const file = await handle.getFile();
        if (signal.aborted) break;
        if (file.name !== photo.fileName ||
            !isSameFile(photo, { fileSize: file.size, lastModified: file.lastModified })) continue;
        if (collectIdentity) {
          collectIdentity = collectionEnabled(await loadPreference(LEARNING_SETTINGS_KEY));
        }
        if (!await currentRun()) break;
        const result = await handleMetricsWorkerRequest({
          type: "analyze_file", requestId: id, file, fileName: file.name,
          relativePath: photo.relativePath, lastModified: photo.cameraLastModified ?? file.lastModified,
          collectIdentity,
        });
        if (signal.aborted) break;
        if (result.ok && result.type === "analyze_result") {
          await saveBackgroundCapture(photo, result, collectIdentity, runId, signal);
        } else if (!result.ok) {
          log.warn("capture:decode_failed", { error: result.error });
        }
      } catch (error) {
        log.warn("capture:failed", { error: String(error) });
        if (error instanceof DOMException && ["NotAllowedError", "QuotaExceededError"].includes(error.name)) break;
      }
    }
  } finally {
    if (captures.get(sessionId) === controller) captures.delete(sessionId);
    port.close();
  }
}

sw.addEventListener("message", (event) => {
  const msgEvent = event as MessageEvent & Partial<ExtendableEventLike>;
  const data = msgEvent.data;

  // Accept gRPC MessagePort handoffs from page tabs or dedicated workers.
  if (isGrpcConnectHandshake(data)) {
    const port = data.port ?? msgEvent.ports?.[0];
    if (port) {
      log.info("message:grpc_port_attached", {
        role: data.role,
        clientId: data.clientId,
      });
      const transport = new MessagePortGrpcTransport(port);
      grpcServer.attachTransport(transport);
    } else {
      log.warn("message:grpc_handshake_missing_port", { role: data.role });
    }
    return;
  }

  if (data && typeof data === "object") {
    const msgType = (data as { type?: string }).type;
    if (msgType === SW_MSG_CAPTURE && msgEvent.ports[0]) {
      msgEvent.waitUntil?.(duringRun("worker", () => captureRemaining(data, msgEvent.ports[0]!)));
      return;
    }
    if (msgType === SW_MSG_SKIP_WAITING) {
      log.info("message:skip_waiting_requested");
      const skipPromise = whenRunsFinish(() => sw.skipWaiting());
      if (typeof msgEvent.waitUntil === "function") {
        msgEvent.waitUntil(skipPromise);
      }
      return;
    }
    if (msgType === SW_MSG_RESET) {
      log.warn("message:reset_requested");
      resetting = true;
      for (const capture of captures.values()) capture.abort();
      captures.clear();
      engine.dispose();
      grpcServer.closeAll();
      const closePromise = closeBackgroundJobsDatabase();
      if (typeof msgEvent.waitUntil === "function") {
        msgEvent.waitUntil(closePromise);
      }
      return;
    }

    // Allow explicit wake-up trigger via postMessage if Background Sync is unavailable.
    if (msgType === SW_MSG_RESUME) {
      log.info("message:resume_requested");
      const resumePromise = engine.recoverAndResume();
      if (typeof msgEvent.waitUntil === "function") {
        msgEvent.waitUntil(resumePromise);
      }
    }
  }
});
