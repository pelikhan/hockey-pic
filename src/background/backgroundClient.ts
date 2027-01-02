import {
  BackgroundProcessorClient,
  connectGrpcMessageChannel,
  createInMemoryGrpcPair,
  GrpcChannel,
  GrpcServer,
  registerBackgroundProcessorService,
  type EnqueueJobRequest,
  type EnqueueJobResponse,
  type HealthCheckResponse,
  type JobProgressEvent,
  type JobStatus,
  type NotifyMediaReinsertedResponse,
  type ProbeMediaResponse,
  type WorkerKind,
} from "../grpc";
import { BackgroundProcessorEngine } from "./processorEngine";
import {
  buildCacheBustedSwUrl,
  isVersionInSync,
  SW_BUILD_VERSION,
  SW_MSG_ACTIVATED,
  SW_MSG_SKIP_WAITING,
} from "./swVersion";

export const BACKGROUND_SYNC_TAG = "hockey-pic-background-process" as const;
export const PERIODIC_SYNC_TAG = "hockey-pic-periodic-process" as const;
const RELOAD_GUARD_KEY = "hockeypic:sw:reloaded_version";

interface SyncManagerLike {
  register(tag: string): Promise<void>;
}

interface PeriodicSyncManagerLike {
  register(tag: string, options?: { minInterval?: number }): Promise<void>;
}

interface ExtendedServiceWorkerRegistration extends ServiceWorkerRegistration {
  sync?: SyncManagerLike;
  periodicSync?: PeriodicSyncManagerLike;
}

export interface BackgroundServiceClientOptions {
  swUrl?: string;
  /** Disable Service Worker registration and use local in-process gRPC fallback (useful in tests). */
  forceLocalFallback?: boolean;
  /** Automatically reload the page (at most once per target version) if the SW is newer than the loaded frontend. */
  autoReloadOnVersionMismatch?: boolean;
  onProgressEvent?: (event: JobProgressEvent) => void;
  onVersionMismatch?: (info: { frontendVersion: string; backendVersion: string }) => void;
}

/**
 * Page-side resilient client for the background Service Worker.
 *
 * - Registers `./sw.js` and opens a dedicated full-duplex gRPC `MessageChannel`.
 * - Automatically reconnects if the Service Worker restarts or updates (`controllerchange`).
 * - Registers Background Sync & Periodic Sync on handoff / `pagehide` so processing continues
 *   even after the browser tab or window is closed.
 * - Gracefully degrades to an in-process `BackgroundProcessorEngine` over an in-memory gRPC
 *   channel if Service Workers are unavailable (e.g., private mode, insecure context, Node).
 */
export class BackgroundServiceClient {
  private registration: ExtendedServiceWorkerRegistration | null = null;
  private client: BackgroundProcessorClient | null = null;
  private localEngine: BackgroundProcessorEngine | null = null;
  private localServer: GrpcServer | null = null;
  private mode: "uninitialized" | "service_worker" | "local_fallback" = "uninitialized";
  private initPromise: Promise<void> | null = null;
  private watchAbort: AbortController | null = null;
  private readonly progressListeners = new Set<(event: JobProgressEvent) => void>();
  private readonly swUrl: string;
  private readonly forceLocalFallback: boolean;
  private readonly autoReloadOnVersionMismatch: boolean;
  private readonly onVersionMismatch?: (info: {
    frontendVersion: string;
    backendVersion: string;
  }) => void;
  private controllerChangeHandler: (() => void) | null = null;
  private swMessageHandler: ((event: MessageEvent) => void) | null = null;
  private updateTimer: number | null = null;
  private pageHideHandler: (() => void) | null = null;
  private disposed = false;
  private reloadBlocker: (() => boolean) | null = null;
  private pendingReload: string | null = null;
  private readonly pendingReloadListeners = new Set<(version: string | null) => void>();

  constructor(options: BackgroundServiceClientOptions = {}) {
    this.swUrl = options.swUrl ?? "./sw.js";
    this.forceLocalFallback = Boolean(options.forceLocalFallback);
    this.autoReloadOnVersionMismatch = options.autoReloadOnVersionMismatch ?? true;
    this.onVersionMismatch = options.onVersionMismatch;
    if (options.onProgressEvent) {
      this.progressListeners.add(options.onProgressEvent);
    }
  }

  get transportMode(): "uninitialized" | "service_worker" | "local_fallback" {
    return this.mode;
  }

  onProgress(listener: (event: JobProgressEvent) => void): () => void {
    this.progressListeners.add(listener);
    return () => {
      this.progressListeners.delete(listener);
    };
  }

  async ensureConnected(): Promise<BackgroundProcessorClient> {
    if (this.disposed) {
      throw new Error("BackgroundServiceClient has been disposed");
    }
    if (this.client && !this.client.channel.closed) {
      return this.client;
    }
    if (!this.initPromise) {
      this.initPromise = this.connectInternal().finally(() => {
        this.initPromise = null;
      });
    }
    await this.initPromise;
    if (!this.client) {
      throw new Error("Unable to establish gRPC channel to background processor");
    }
    return this.client;
  }

  private async connectInternal(): Promise<void> {
    const canUseSw =
      !this.forceLocalFallback &&
      typeof navigator !== "undefined" &&
      "serviceWorker" in navigator &&
      typeof MessageChannel !== "undefined" &&
      (typeof window === "undefined" || window.isSecureContext);

    if (canUseSw) {
      this.watchForUpdates();
      try {
        const reg = await this.registerWorker();
        this.registration = reg;
        this.watchRegistrationUpdates(reg);
        if (!reg.installing) void reg.update().catch(() => {});
        // If a waiting SW is already queued from a prior visit, promote it immediately.
        if (reg.waiting) {
          reg.waiting.postMessage({ type: SW_MSG_SKIP_WAITING });
        }
        const activeSw = await this.waitForActiveWorker(reg, 6_000);
        if (activeSw) {
          this.bindServiceWorkerChannel(activeSw);
          this.attachLifecycleHooks();
          this.mode = "service_worker";
          this.startProgressWatcher();
          void this.verifyVersionSync();
          return;
        }
      } catch {
        // Fall back transparently to local in-process gRPC engine
      }
    }

    this.setupLocalFallback();
  }

  private waitForActiveWorker(
    reg: ServiceWorkerRegistration,
    timeoutMs: number,
  ): Promise<ServiceWorker | null> {
    if (reg.active) return Promise.resolve(reg.active);
    const candidate = reg.installing ?? reg.waiting;
    if (!candidate) return Promise.resolve(null);

    return new Promise<ServiceWorker | null>((resolve) => {
      const timer = setTimeout(() => {
        candidate.removeEventListener("statechange", onState);
        resolve(reg.active ?? null);
      }, timeoutMs);
      const onState = () => {
        if (candidate.state === "activated") {
          clearTimeout(timer);
          candidate.removeEventListener("statechange", onState);
          resolve(reg.active ?? candidate);
        } else if (candidate.state === "redundant") {
          clearTimeout(timer);
          candidate.removeEventListener("statechange", onState);
          resolve(reg.active ?? null);
        }
      };
      candidate.addEventListener("statechange", onState);
    });
  }

  private bindServiceWorkerChannel(sw: ServiceWorker): void {
    this.client?.channel.close("Rebinding Service Worker gRPC channel");
    const transport = connectGrpcMessageChannel(sw, "page");
    const channel = new GrpcChannel(transport, {
      senderRole: "page",
      defaultDeadlineMs: 30_000,
    });
    this.client = new BackgroundProcessorClient(channel);
  }

  private setupLocalFallback(): void {
    if (!this.localEngine) {
      this.localEngine = new BackgroundProcessorEngine();
      this.localServer = new GrpcServer();
      registerBackgroundProcessorService(
        this.localServer,
        this.localEngine.createGrpcHandlers(),
      );
    }
    const [clientTransport, serverTransport] = createInMemoryGrpcPair();
    this.localServer!.attachTransport(serverTransport);
    const channel = new GrpcChannel(clientTransport, {
      senderRole: "page",
      defaultDeadlineMs: 30_000,
    });
    this.client = new BackgroundProcessorClient(channel);
    this.mode = "local_fallback";
    this.startProgressWatcher();
  }

  private watchRegistrationUpdates(reg: ServiceWorkerRegistration): void {
    reg.addEventListener("updatefound", () => {
      const installing = reg.installing;
      if (!installing) return;
      installing.addEventListener("statechange", () => {
        if (installing.state === "installed" && navigator.serviceWorker.controller) {
          // Promote the newly installed SW immediately for seamless upgrade.
          installing.postMessage({ type: SW_MSG_SKIP_WAITING });
        }
      });
    });
  }

  /**
   * Checks that the active Service Worker's build version matches this frontend's build version.
   * If out of sync, reloads the page (at most once per version) so
   * frontend and backend never diverge across deploys.
   */
  async verifyVersionSync(): Promise<boolean> {
    if (!this.client || this.disposed) return true;
    try {
      const health = await this.client.healthCheck({});
      const backendVersion = health.serviceVersion;
      if (!backendVersion || isVersionInSync(SW_BUILD_VERSION, backendVersion)) {
        if (backendVersion && typeof sessionStorage !== "undefined" &&
            sessionStorage.getItem(RELOAD_GUARD_KEY) === backendVersion) {
          sessionStorage.removeItem(RELOAD_GUARD_KEY);
        }
        return true;
      }
      // A fresh page can briefly be controlled by the previous deployment.
      if (this.registration?.installing || this.registration?.waiting) return false;

      this.onVersionMismatch?.({
        frontendVersion: SW_BUILD_VERSION,
        backendVersion,
      });

      if (
        this.autoReloadOnVersionMismatch &&
        typeof window !== "undefined" &&
        typeof sessionStorage !== "undefined"
      ) {
        const lastReloaded = sessionStorage.getItem(RELOAD_GUARD_KEY);
        if (lastReloaded !== backendVersion) {
          this.requestReload(backendVersion);
        }
      }
      return false;
    } catch {
      return true;
    }
  }

  /**
   * Registers a check that returns true while the page has work that a reload would interrupt,
   * such as an import or a run. Version-mismatch reloads wait until it returns false.
   */
  setReloadBlocker(isBlocked: (() => boolean) | null): void {
    this.reloadBlocker = isBlocked;
  }

  /** The SW version the page is waiting to reload into, or null when no reload is pending. */
  get pendingReloadVersion(): string | null {
    return this.pendingReload;
  }

  onPendingReloadChange(listener: (version: string | null) => void): () => void {
    this.pendingReloadListeners.add(listener);
    return () => {
      this.pendingReloadListeners.delete(listener);
    };
  }

  /** Reloads now if a reload is pending and nothing blocks it. Returns true when it reloaded. */
  applyPendingReload(): boolean {
    if (!this.pendingReload || this.disposed || this.reloadBlocker?.()) return false;
    const version = this.pendingReload;
    this.setPendingReload(null);
    this.reloadNow(version);
    return true;
  }

  private requestReload(version: string): void {
    if (this.reloadBlocker?.()) {
      this.setPendingReload(version);
      return;
    }
    this.setPendingReload(null);
    this.reloadNow(version);
  }

  private reloadNow(version: string): void {
    sessionStorage.setItem(RELOAD_GUARD_KEY, version);
    const url = new URL(window.location.href);
    url.searchParams.set("rinkrank-update", version);
    window.location.replace(url);
  }

  private setPendingReload(version: string | null): void {
    if (this.pendingReload === version) return;
    this.pendingReload = version;
    for (const listener of this.pendingReloadListeners) listener(version);
  }

  private registerWorker(): Promise<ExtendedServiceWorkerRegistration> {
    return navigator.serviceWorker.register(buildCacheBustedSwUrl(this.swUrl, SW_BUILD_VERSION), {
      type: "module",
      scope: "./",
      updateViaCache: "none",
    });
  }

  private readonly checkForUpdate = async (): Promise<void> => {
    if (this.disposed || this.reloadBlocker?.() || document.visibilityState !== "visible" || !navigator.onLine) return;
    try {
      const reg = await navigator.serviceWorker.getRegistration("./");
      if (this.disposed) return;
      if (!reg || reg.scope !== new URL("./", window.location.href).href) {
        await this.registerWorker();
      } else if (!reg.installing && !reg.waiting) {
        await reg.update();
      }
    } catch (error) {
      console.warn("Service worker update check failed; will retry", error);
    }
  };

  private watchForUpdates(): void {
    if (typeof window === "undefined" || this.updateTimer !== null) return;
    window.addEventListener("online", this.checkForUpdate);
    document.addEventListener("visibilitychange", this.checkForUpdate);
    this.updateTimer = window.setInterval(this.checkForUpdate, 15 * 60_000);
    // A large offline install may finish after startup chose the local processor.
    // Keep that processor running until it is safe to reload.
    this.swMessageHandler = (event: MessageEvent) => {
      const data = event.data as { type?: string; version?: string } | null;
      if (this.disposed || !event.source || event.source !== navigator.serviceWorker.controller ||
          data?.type !== SW_MSG_ACTIVATED || !data.version) return;
      if (isVersionInSync(SW_BUILD_VERSION, data.version)) {
        this.setPendingReload(null);
      } else if (this.autoReloadOnVersionMismatch && sessionStorage.getItem(RELOAD_GUARD_KEY) !== data.version) {
        this.requestReload(data.version);
      }
    };
    navigator.serviceWorker.addEventListener("message", this.swMessageHandler);
  }

  private attachLifecycleHooks(): void {
    if (typeof navigator !== "undefined" && "serviceWorker" in navigator) {
      if (!this.controllerChangeHandler) {
        this.controllerChangeHandler = () => {
          const nextSw = navigator.serviceWorker.controller ?? this.registration?.active;
          if (nextSw && !this.disposed) {
            this.bindServiceWorkerChannel(nextSw);
            this.startProgressWatcher();
            void this.verifyVersionSync();
          }
        };
        navigator.serviceWorker.addEventListener("controllerchange", this.controllerChangeHandler);
      }
    }

    if (typeof window !== "undefined" && !this.pageHideHandler) {
      this.pageHideHandler = () => {
        void this.requestBackgroundSync();
      };
      window.addEventListener("pagehide", this.pageHideHandler);
    }
  }

  private startProgressWatcher(): void {
    this.watchAbort?.abort();
    if (!this.client || this.disposed) return;
    const abort = new AbortController();
    this.watchAbort = abort;
    const stream = this.client.watchJobProgress(
      { includeInitialSnapshot: true },
      { signal: abort.signal },
    );

    void (async () => {
      try {
        for await (const env of stream) {
          if (abort.signal.aborted) break;
          for (const listener of this.progressListeners) {
            try {
              listener(env.payload);
            } catch {
              // isolate listener errors
            }
          }
        }
      } catch {
        // Reconnect watcher if SW evicted/restarted and client is not disposed
        if (!this.disposed && !abort.signal.aborted && this.mode === "service_worker") {
          setTimeout(() => {
            if (!this.disposed && this.registration?.active) {
              this.bindServiceWorkerChannel(this.registration.active);
              this.startProgressWatcher();
            }
          }, 1_500);
        }
      }
    })();
  }

  /**
   * Registers Background Sync (and Periodic Sync when permitted) so Chrome/Edge
   * wakes the Service Worker to finish queued photo jobs even after the browser closes.
   */
  async requestBackgroundSync(): Promise<boolean> {
    if (!this.registration) return false;
    let registered = false;
    try {
      if (this.registration.sync) {
        await this.registration.sync.register(BACKGROUND_SYNC_TAG);
        registered = true;
      }
    } catch {
      // Background Sync may be disabled by user settings
    }
    try {
      if (this.registration.periodicSync) {
        await this.registration.periodicSync.register(PERIODIC_SYNC_TAG, {
          minInterval: 15 * 60 * 1_000,
        });
      }
    } catch {
      // Periodic Sync requires installed PWA permission; optional
    }
    return registered;
  }

  async enqueueJob(req: EnqueueJobRequest): Promise<EnqueueJobResponse> {
    const client = await this.ensureConnected();
    const res = await client.enqueueJob(req);
    void this.requestBackgroundSync();
    return res;
  }

  async listJobs(sessionId?: string): Promise<JobStatus[]> {
    const client = await this.ensureConnected();
    const res = await client.listJobs(sessionId ? { sessionId } : {});
    return res.jobs;
  }

  async pauseJob(jobId: string, reason?: string): Promise<JobStatus> {
    const client = await this.ensureConnected();
    return client.pauseJob({ jobId, reason });
  }

  async resumeJob(jobId: string): Promise<JobStatus> {
    const client = await this.ensureConnected();
    const status = await client.resumeJob({ jobId });
    void this.requestBackgroundSync();
    return status;
  }

  async cancelJob(jobId: string, reason?: string): Promise<JobStatus> {
    const client = await this.ensureConnected();
    return client.cancelJob({ jobId, reason });
  }

  async pauseSessionJobs(sessionId: string): Promise<void> {
    const jobs = await this.listJobs(sessionId).catch(() => []);
    await Promise.all(
      jobs
        .filter(
          (j) =>
            j.state === "JOB_STATE_QUEUED" ||
            j.state === "JOB_STATE_RUNNING" ||
            j.state === "JOB_STATE_WAITING_FOR_MEDIA",
        )
        .map((j) => this.pauseJob(j.jobId, "Paused by user").catch(() => {})),
    );
  }

  async resumeSessionJobs(sessionId: string): Promise<void> {
    const jobs = await this.listJobs(sessionId).catch(() => []);
    await Promise.all(
      jobs
        .filter((j) => j.state === "JOB_STATE_PAUSED")
        .map((j) => this.resumeJob(j.jobId).catch(() => {})),
    );
  }

  async cancelSessionJobs(sessionId: string): Promise<void> {
    const jobs = await this.listJobs(sessionId).catch(() => []);
    await Promise.all(
      jobs
        .filter(
          (j) =>
            j.state !== "JOB_STATE_COMPLETED" &&
            j.state !== "JOB_STATE_FAILED" &&
            j.state !== "JOB_STATE_CANCELLED",
        )
        .map((j) => this.cancelJob(j.jobId, "Cancelled by user").catch(() => {})),
    );
  }

  /**
   * Notifies the Service Worker that an SD card was reinserted or re-authorized,
   * seamlessly resuming any `JOB_STATE_WAITING_FOR_MEDIA` jobs from their checkpoint.
   */
  async notifyMediaReinserted(
    sessionId?: string,
    dirHandle?: FileSystemDirectoryHandle,
    sourceHandleKey = "source_dir",
  ): Promise<NotifyMediaReinsertedResponse> {
    const client = await this.ensureConnected();
    return client.notifyMediaReinserted(
      { sessionId, sourceHandleKey },
      dirHandle,
    );
  }

  async probeMedia(
    sourceHandleKey = "source_dir",
    expectedSamplePath?: string,
  ): Promise<ProbeMediaResponse> {
    const client = await this.ensureConnected();
    return client.probeMedia({ sourceHandleKey, expectedSamplePath });
  }

  /**
   * Bridges a dedicated Web Worker directly to the Service Worker over a transferred
   * MessageChannel so the SW can dispatch gRPC calls to it with zero page relay overhead.
   */
  async bridgeDedicatedWorker(
    worker: { postMessage(message: unknown, transfer?: Transferable[]): void },
    workerId: string,
    kind: WorkerKind,
    maxConcurrency = 2,
  ): Promise<boolean> {
    if (typeof MessageChannel === "undefined") return false;
    const client = await this.ensureConnected();
    const channel = new MessageChannel();
    worker.postMessage(
      {
        type: "hockeypic:grpc:connect",
        role: "service_worker",
        clientId: workerId,
        port: channel.port2,
      },
      [channel.port2],
    );
    const res = await client.registerWorker(
      { workerId, kind, maxConcurrency },
      channel.port1,
    );
    return res.accepted;
  }

  async healthCheck(): Promise<HealthCheckResponse> {
    const client = await this.ensureConnected();
    return client.healthCheck();
  }

  dispose(): void {
    this.disposed = true;
    this.watchAbort?.abort();
    this.watchAbort = null;
    if (this.controllerChangeHandler && typeof navigator !== "undefined" && "serviceWorker" in navigator) {
      navigator.serviceWorker.removeEventListener("controllerchange", this.controllerChangeHandler);
      this.controllerChangeHandler = null;
    }
    if (this.swMessageHandler && typeof navigator !== "undefined" && "serviceWorker" in navigator) {
      navigator.serviceWorker.removeEventListener("message", this.swMessageHandler);
      this.swMessageHandler = null;
    }
    if (this.updateTimer !== null) {
      window.clearInterval(this.updateTimer);
      window.removeEventListener("online", this.checkForUpdate);
      document.removeEventListener("visibilitychange", this.checkForUpdate);
      this.updateTimer = null;
    }
    if (this.pageHideHandler && typeof window !== "undefined") {
      window.removeEventListener("pagehide", this.pageHideHandler);
      this.pageHideHandler = null;
    }
    this.client?.channel.close("Client disposed");
    this.client = null;
    this.localEngine?.dispose();
    this.localEngine = null;
    this.localServer?.closeAll();
    this.localServer = null;
    this.progressListeners.clear();
    this.pendingReloadListeners.clear();
    this.reloadBlocker = null;
  }
}

let sharedBackgroundClient: BackgroundServiceClient | null = null;

export function getSharedBackgroundClient(): BackgroundServiceClient {
  if (!sharedBackgroundClient) {
    sharedBackgroundClient = new BackgroundServiceClient();
  }
  return sharedBackgroundClient;
}

export function disposeSharedBackgroundClient(): void {
  if (sharedBackgroundClient) {
    sharedBackgroundClient.dispose();
    sharedBackgroundClient = null;
  }
}

/**
 * Non-blocking app-boot initializer for the background Service Worker.
 */
export function initBackgroundServiceWorker(): void {
  const client = getSharedBackgroundClient();
  void client.ensureConnected().catch(() => {});
}
