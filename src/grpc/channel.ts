import {
  decodeGrpcFrame,
  encodeGrpcFrame,
  formatGrpcTimeout,
  GRPC_PROTOCOL_VERSION,
  GRPC_WIRE_MAGIC,
  parseGrpcTimeout,
  type GrpcAttachments,
  type GrpcCallType,
  type GrpcMetadata,
  type GrpcWireFrame,
} from "./framing";
import {
  GrpcError,
  GrpcStatusCode,
  isRetryableGrpcStatus,
  toGrpcError,
  type GrpcStatusCodeValue,
} from "./status";
import type { GrpcTransport } from "./transport";

export interface GrpcRetryPolicy {
  maxAttempts: number;
  initialBackoffMs: number;
  maxBackoffMs: number;
  backoffMultiplier: number;
  jitterRatio?: number;
  retryableStatusCodes?: readonly GrpcStatusCodeValue[];
}

export const DEFAULT_GRPC_RETRY_POLICY: GrpcRetryPolicy = {
  maxAttempts: 3,
  initialBackoffMs: 120,
  maxBackoffMs: 4_000,
  backoffMultiplier: 2,
  jitterRatio: 0.2,
};

export interface CircuitBreakerOptions {
  failureThreshold: number;
  resetTimeoutMs: number;
}

export type CircuitBreakerState = "closed" | "open" | "half_open";

export class CircuitBreaker {
  private state: CircuitBreakerState = "closed";
  private consecutiveFailures = 0;
  private openedAtMs = 0;

  constructor(
    private readonly options: CircuitBreakerOptions = {
      failureThreshold: 5,
      resetTimeoutMs: 10_000,
    },
    private readonly now: () => number = () => Date.now(),
  ) {}

  get currentState(): CircuitBreakerState {
    if (
      this.state === "open" &&
      this.now() - this.openedAtMs >= this.options.resetTimeoutMs
    ) {
      this.state = "half_open";
    }
    return this.state;
  }

  canExecute(): boolean {
    return this.currentState !== "open";
  }

  recordSuccess(): void {
    this.consecutiveFailures = 0;
    this.state = "closed";
  }

  recordFailure(): void {
    this.consecutiveFailures += 1;
    if (
      this.state === "half_open" ||
      this.consecutiveFailures >= this.options.failureThreshold
    ) {
      this.state = "open";
      this.openedAtMs = this.now();
    }
  }

  reset(): void {
    this.consecutiveFailures = 0;
    this.state = "closed";
    this.openedAtMs = 0;
  }
}

export interface GrpcCallOptions {
  deadlineMs?: number;
  metadata?: GrpcMetadata;
  attachments?: GrpcAttachments;
  transfer?: Transferable[];
  signal?: AbortSignal;
  retry?: Partial<GrpcRetryPolicy> | false;
}

export interface GrpcMessageEnvelope<T> {
  payload: T;
  attachments?: GrpcAttachments;
}

export interface GrpcServerStream<Res> extends AsyncIterable<GrpcMessageEnvelope<Res>> {
  cancel(reason?: string): void;
  readonly trailers: Promise<GrpcMetadata>;
}

export interface GrpcBidiStream<Req, Res> extends AsyncIterable<GrpcMessageEnvelope<Res>> {
  send(payload: Req, attachments?: GrpcAttachments, transfer?: Transferable[]): void;
  halfClose(): void;
  cancel(reason?: string): void;
  readonly trailers: Promise<GrpcMetadata>;
}

export interface GrpcChannelOptions {
  defaultDeadlineMs?: number;
  retryPolicy?: Partial<GrpcRetryPolicy>;
  circuitBreaker?: CircuitBreakerOptions | false;
  senderRole?: string;
}

interface AsyncQueueItem<T> {
  kind: "value" | "end" | "error";
  value?: T;
  error?: Error;
}

class AsyncMessageQueue<T> implements AsyncIterable<T> {
  private readonly buffer: Array<AsyncQueueItem<T>> = [];
  private readonly waiters: Array<(item: AsyncQueueItem<T>) => void> = [];
  private closed = false;

  push(value: T): void {
    if (this.closed) return;
    const item: AsyncQueueItem<T> = { kind: "value", value };
    const waiter = this.waiters.shift();
    if (waiter) {
      waiter(item);
    } else {
      this.buffer.push(item);
    }
  }

  end(): void {
    if (this.closed) return;
    this.closed = true;
    const item: AsyncQueueItem<T> = { kind: "end" };
    while (this.waiters.length > 0) {
      this.waiters.shift()!(item);
    }
    this.buffer.push(item);
  }

  fail(error: Error): void {
    if (this.closed) return;
    this.closed = true;
    const item: AsyncQueueItem<T> = { kind: "error", error };
    while (this.waiters.length > 0) {
      this.waiters.shift()!(item);
    }
    this.buffer.push(item);
  }

  private nextItem(): Promise<AsyncQueueItem<T>> {
    const buffered = this.buffer.shift();
    if (buffered) return Promise.resolve(buffered);
    if (this.closed) return Promise.resolve({ kind: "end" });
    return new Promise<AsyncQueueItem<T>>((resolve) => {
      this.waiters.push(resolve);
    });
  }

  async *[Symbol.asyncIterator](): AsyncIterator<T> {
    while (true) {
      const item = await this.nextItem();
      if (item.kind === "value") {
        yield item.value as T;
      } else if (item.kind === "error") {
        throw item.error;
      } else {
        return;
      }
    }
  }
}

interface ActiveClientStream {
  onData: (frame: Uint8Array, attachments?: GrpcAttachments) => void;
  onTrailers: (
    status: GrpcStatusCodeValue,
    message: string,
    metadata: GrpcMetadata,
    details?: Record<string, unknown>,
  ) => void;
  onTransportClosed: (reason?: string) => void;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(new GrpcError(GrpcStatusCode.CANCELLED, "Call cancelled during backoff"));
      return;
    }
    const onAbort = () => {
      clearTimeout(timer);
      reject(new GrpcError(GrpcStatusCode.CANCELLED, "Call cancelled during backoff"));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function computeBackoffMs(policy: GrpcRetryPolicy, attempt: number): number {
  const base = Math.min(
    policy.maxBackoffMs,
    policy.initialBackoffMs * Math.pow(policy.backoffMultiplier, Math.max(0, attempt - 1)),
  );
  const jitter = policy.jitterRatio ?? 0.2;
  if (jitter <= 0) return Math.round(base);
  const spread = base * jitter;
  // Deterministic-friendly centered jitter
  return Math.max(1, Math.round(base + (Math.random() * 2 - 1) * spread));
}

/**
 * Resilient gRPC client channel supporting unary, server-streaming, client-streaming,
 * and bidirectional streaming RPCs with deadlines, cancellation, retries, circuit breaking,
 * and keepalive PING/PONG health checks.
 */
export class GrpcChannel {
  private nextStreamId = 1;
  private nextPingId = 1;
  private readonly activeStreams = new Map<number, ActiveClientStream>();
  private readonly pendingPings = new Map<
    number,
    { resolve: (rttMs: number) => void; reject: (err: Error) => void; timer: ReturnType<typeof setTimeout> }
  >();
  private readonly retryPolicy: GrpcRetryPolicy;
  private readonly circuitBreaker: CircuitBreaker | null;
  private readonly defaultDeadlineMs: number;
  private readonly senderRole: string;
  private readonly unsubscribeMessage: () => void;
  private readonly unsubscribeClose: () => void;

  constructor(
    private readonly transport: GrpcTransport,
    options: GrpcChannelOptions = {},
  ) {
    this.defaultDeadlineMs = options.defaultDeadlineMs ?? 30_000;
    this.retryPolicy = { ...DEFAULT_GRPC_RETRY_POLICY, ...options.retryPolicy };
    this.circuitBreaker =
      options.circuitBreaker === false
        ? null
        : new CircuitBreaker(options.circuitBreaker);
    this.senderRole = options.senderRole ?? "client";

    this.unsubscribeMessage = this.transport.onMessage((frame) => this.handleFrame(frame));
    this.unsubscribeClose = this.transport.onClose((reason) => this.handleTransportClose(reason));
  }

  get closed(): boolean {
    return this.transport.closed;
  }

  get circuitState(): CircuitBreakerState {
    return this.circuitBreaker?.currentState ?? "closed";
  }

  resetCircuitBreaker(): void {
    this.circuitBreaker?.reset();
  }

  private handleFrame(frame: GrpcWireFrame): void {
    if (frame.kind === "PONG") {
      const pending = this.pendingPings.get(frame.pingId);
      if (pending) {
        this.pendingPings.delete(frame.pingId);
        clearTimeout(pending.timer);
        pending.resolve(Math.max(0, Date.now() - frame.sentAtMs));
      }
      return;
    }
    if (frame.kind === "PING") {
      if (!this.transport.closed) {
        try {
          this.transport.send({
            magic: GRPC_WIRE_MAGIC,
            kind: "PONG",
            pingId: frame.pingId,
            sentAtMs: frame.sentAtMs,
            receivedAtMs: Date.now(),
          });
        } catch {
          // ignore
        }
      }
      return;
    }
    if (frame.kind === "DATA") {
      const stream = this.activeStreams.get(frame.streamId);
      stream?.onData(frame.frame, frame.attachments);
      return;
    }
    if (frame.kind === "TRAILERS") {
      const stream = this.activeStreams.get(frame.streamId);
      if (stream) {
        this.activeStreams.delete(frame.streamId);
        stream.onTrailers(frame.status, frame.message, frame.metadata, frame.details);
      }
    }
  }

  private handleTransportClose(reason?: string): void {
    const streams = [...this.activeStreams.values()];
    this.activeStreams.clear();
    for (const stream of streams) {
      stream.onTransportClosed(reason);
    }
    for (const [pingId, pending] of this.pendingPings.entries()) {
      this.pendingPings.delete(pingId);
      clearTimeout(pending.timer);
      pending.reject(
        new GrpcError(
          GrpcStatusCode.UNAVAILABLE,
          reason || "gRPC transport closed during ping",
        ),
      );
    }
  }

  async ping(timeoutMs = 5_000): Promise<number> {
    if (this.transport.closed) {
      throw new GrpcError(GrpcStatusCode.UNAVAILABLE, "gRPC transport is closed");
    }
    const pingId = this.nextPingId++;
    const sentAtMs = Date.now();
    return new Promise<number>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.pendingPings.delete(pingId);
        reject(new GrpcError(GrpcStatusCode.DEADLINE_EXCEEDED, "gRPC keepalive ping timed out"));
      }, timeoutMs);
      this.pendingPings.set(pingId, { resolve, reject, timer });
      try {
        this.transport.send({
          magic: GRPC_WIRE_MAGIC,
          kind: "PING",
          pingId,
          sentAtMs,
        });
      } catch (err) {
        this.pendingPings.delete(pingId);
        clearTimeout(timer);
        reject(toGrpcError(err, GrpcStatusCode.UNAVAILABLE));
      }
    });
  }

  async unary<Req, Res>(
    method: string,
    request: Req,
    options: GrpcCallOptions = {},
  ): Promise<GrpcMessageEnvelope<Res>> {
    const policy: GrpcRetryPolicy =
      options.retry === false
        ? { ...this.retryPolicy, maxAttempts: 1 }
        : { ...this.retryPolicy, ...options.retry };
    const maxAttempts = Math.max(1, policy.maxAttempts);

    let lastError: GrpcError | null = null;
    for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
      if (options.signal?.aborted) {
        throw new GrpcError(GrpcStatusCode.CANCELLED, "Call cancelled");
      }
      if (this.circuitBreaker && !this.circuitBreaker.canExecute()) {
        throw new GrpcError(
          GrpcStatusCode.UNAVAILABLE,
          `Circuit breaker open for ${method}`,
        );
      }
      try {
        const result = await this.unaryOnce<Req, Res>(method, request, options);
        this.circuitBreaker?.recordSuccess();
        return result;
      } catch (err) {
        const grpcErr = toGrpcError(err);
        lastError = grpcErr;
        if (
          grpcErr.code === GrpcStatusCode.UNAVAILABLE ||
          grpcErr.code === GrpcStatusCode.DEADLINE_EXCEEDED ||
          grpcErr.code === GrpcStatusCode.INTERNAL
        ) {
          this.circuitBreaker?.recordFailure();
        }
        const retryable = policy.retryableStatusCodes
          ? policy.retryableStatusCodes.includes(grpcErr.code)
          : isRetryableGrpcStatus(grpcErr.code);
        if (!retryable || attempt >= maxAttempts || this.transport.closed) {
          throw grpcErr;
        }
        await sleep(computeBackoffMs(policy, attempt), options.signal);
      }
    }
    throw lastError ?? new GrpcError(GrpcStatusCode.UNKNOWN, `Unary call ${method} failed`);
  }

  private unaryOnce<Req, Res>(
    method: string,
    request: Req,
    options: GrpcCallOptions,
  ): Promise<GrpcMessageEnvelope<Res>> {
    if (this.transport.closed) {
      return Promise.reject(
        new GrpcError(GrpcStatusCode.UNAVAILABLE, "gRPC transport is closed"),
      );
    }
    if (options.signal?.aborted) {
      return Promise.reject(new GrpcError(GrpcStatusCode.CANCELLED, "Call cancelled"));
    }

    const streamId = this.nextStreamId++;
    const deadlineMs = options.deadlineMs ?? this.defaultDeadlineMs;
    const metadata: GrpcMetadata = {
      "x-protocol-version": GRPC_PROTOCOL_VERSION,
      "x-sender-role": this.senderRole,
      ...(deadlineMs > 0 ? { "grpc-timeout": formatGrpcTimeout(deadlineMs) } : {}),
      ...options.metadata,
    };

    return new Promise<GrpcMessageEnvelope<Res>>((resolve, reject) => {
      let responseEnvelope: GrpcMessageEnvelope<Res> | null = null;
      let settled = false;

      const finish = (fn: () => void) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        options.signal?.removeEventListener("abort", onAbort);
        this.activeStreams.delete(streamId);
        fn();
      };

      const sendCancel = (reason: string) => {
        if (!this.transport.closed) {
          try {
            this.transport.send({
              magic: GRPC_WIRE_MAGIC,
              kind: "CANCEL",
              streamId,
              reason,
            });
          } catch {
            // ignore
          }
        }
      };

      const onAbort = () => {
        sendCancel("Client aborted");
        finish(() => reject(new GrpcError(GrpcStatusCode.CANCELLED, "Call cancelled")));
      };

      const timer =
        deadlineMs > 0
          ? setTimeout(() => {
              sendCancel("Deadline exceeded");
              finish(() =>
                reject(
                  new GrpcError(
                    GrpcStatusCode.DEADLINE_EXCEEDED,
                    `gRPC call ${method} exceeded deadline (${deadlineMs}ms)`,
                  ),
                ),
              );
            }, deadlineMs)
          : (0 as unknown as ReturnType<typeof setTimeout>);

      options.signal?.addEventListener("abort", onAbort, { once: true });

      this.activeStreams.set(streamId, {
        onData: (rawFrame, attachments) => {
          try {
            const payload = decodeGrpcFrame<Res>(rawFrame);
            responseEnvelope = { payload, attachments };
          } catch (err) {
            finish(() =>
              reject(
                new GrpcError(
                  GrpcStatusCode.INTERNAL,
                  err instanceof Error ? err.message : "Failed to decode gRPC response frame",
                ),
              ),
            );
          }
        },
        onTrailers: (status, message, trailerMetadata, details) => {
          if (status !== GrpcStatusCode.OK) {
            finish(() => reject(new GrpcError(status, message, details, trailerMetadata)));
            return;
          }
          if (!responseEnvelope) {
            finish(() =>
              reject(
                new GrpcError(
                  GrpcStatusCode.INTERNAL,
                  `Unary RPC ${method} completed with OK status but no response payload`,
                ),
              ),
            );
            return;
          }
          const resolved = responseEnvelope;
          finish(() => resolve(resolved));
        },
        onTransportClosed: (reason) => {
          finish(() =>
            reject(
              new GrpcError(
                GrpcStatusCode.UNAVAILABLE,
                reason || "gRPC transport closed before response completed",
              ),
            ),
          );
        },
      });

      try {
        this.transport.send({
          magic: GRPC_WIRE_MAGIC,
          kind: "HEADERS",
          streamId,
          method,
          callType: "unary",
          metadata,
        });
        this.transport.send(
          {
            magic: GRPC_WIRE_MAGIC,
            kind: "DATA",
            streamId,
            frame: encodeGrpcFrame(request),
            ...(options.attachments ? { attachments: options.attachments } : {}),
          },
          options.transfer,
        );
        this.transport.send({
          magic: GRPC_WIRE_MAGIC,
          kind: "HALF_CLOSE",
          streamId,
        });
      } catch (err) {
        finish(() => reject(toGrpcError(err, GrpcStatusCode.UNAVAILABLE)));
      }
    });
  }

  serverStream<Req, Res>(
    method: string,
    request: Req,
    options: GrpcCallOptions = {},
  ): GrpcServerStream<Res> {
    const bidi = this.openStream<Req, Res>(method, "server_stream", options);
    bidi.send(request, options.attachments, options.transfer);
    bidi.halfClose();
    return {
      [Symbol.asyncIterator]: () => bidi[Symbol.asyncIterator](),
      cancel: (reason?: string) => bidi.cancel(reason),
      trailers: bidi.trailers,
    };
  }

  bidiStream<Req, Res>(
    method: string,
    options: GrpcCallOptions = {},
  ): GrpcBidiStream<Req, Res> {
    return this.openStream<Req, Res>(method, "bidi_stream", options);
  }

  private openStream<Req, Res>(
    method: string,
    callType: GrpcCallType,
    options: GrpcCallOptions,
  ): GrpcBidiStream<Req, Res> {
    const queue = new AsyncMessageQueue<GrpcMessageEnvelope<Res>>();
    let resolveTrailers!: (meta: GrpcMetadata) => void;
    let rejectTrailers!: (err: Error) => void;
    const trailers = new Promise<GrpcMetadata>((resolve, reject) => {
      resolveTrailers = resolve;
      rejectTrailers = reject;
    });
    // Avoid unhandled rejection if caller only consumes the async iterator.
    void trailers.catch(() => {});

    if (this.transport.closed) {
      const err = new GrpcError(GrpcStatusCode.UNAVAILABLE, "gRPC transport is closed");
      queue.fail(err);
      rejectTrailers(err);
      return {
        [Symbol.asyncIterator]: () => queue[Symbol.asyncIterator](),
        send: () => {
          throw err;
        },
        halfClose: () => {},
        cancel: () => {},
        trailers,
      };
    }

    if (this.circuitBreaker && !this.circuitBreaker.canExecute()) {
      const err = new GrpcError(
        GrpcStatusCode.UNAVAILABLE,
        `Circuit breaker open for ${method}`,
      );
      queue.fail(err);
      rejectTrailers(err);
      return {
        [Symbol.asyncIterator]: () => queue[Symbol.asyncIterator](),
        send: () => {
          throw err;
        },
        halfClose: () => {},
        cancel: () => {},
        trailers,
      };
    }

    const streamId = this.nextStreamId++;
    const deadlineMs = options.deadlineMs ?? 0;
    const metadata: GrpcMetadata = {
      "x-protocol-version": GRPC_PROTOCOL_VERSION,
      "x-sender-role": this.senderRole,
      ...(deadlineMs > 0 ? { "grpc-timeout": formatGrpcTimeout(deadlineMs) } : {}),
      ...options.metadata,
    };

    let finished = false;
    let halfClosed = false;

    const cleanup = () => {
      if (timer) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
      this.activeStreams.delete(streamId);
    };

    const failStream = (err: GrpcError) => {
      if (finished) return;
      finished = true;
      cleanup();
      queue.fail(err);
      rejectTrailers(err);
    };

    const cancel = (reason = "Client cancelled stream") => {
      if (finished) return;
      if (!this.transport.closed) {
        try {
          this.transport.send({
            magic: GRPC_WIRE_MAGIC,
            kind: "CANCEL",
            streamId,
            reason,
          });
        } catch {
          // ignore
        }
      }
      failStream(new GrpcError(GrpcStatusCode.CANCELLED, reason));
    };

    const onAbort = () => cancel("Call aborted via signal");
    options.signal?.addEventListener("abort", onAbort, { once: true });

    const timer =
      deadlineMs > 0
        ? setTimeout(() => {
            if (finished) return;
            if (!this.transport.closed) {
              try {
                this.transport.send({
                  magic: GRPC_WIRE_MAGIC,
                  kind: "CANCEL",
                  streamId,
                  reason: "Deadline exceeded",
                });
              } catch {
                // ignore
              }
            }
            this.circuitBreaker?.recordFailure();
            failStream(
              new GrpcError(
                GrpcStatusCode.DEADLINE_EXCEEDED,
                `gRPC stream ${method} exceeded deadline (${deadlineMs}ms)`,
              ),
            );
          }, deadlineMs)
        : null;

    this.activeStreams.set(streamId, {
      onData: (rawFrame, attachments) => {
        if (finished) return;
        try {
          const payload = decodeGrpcFrame<Res>(rawFrame);
          queue.push({ payload, attachments });
        } catch (err) {
          failStream(
            new GrpcError(
              GrpcStatusCode.INTERNAL,
              err instanceof Error ? err.message : "Failed to decode gRPC stream frame",
            ),
          );
        }
      },
      onTrailers: (status, message, trailerMeta, details) => {
        if (finished) return;
        finished = true;
        cleanup();
        if (status === GrpcStatusCode.OK) {
          this.circuitBreaker?.recordSuccess();
          queue.end();
          resolveTrailers(trailerMeta);
        } else {
          if (status === GrpcStatusCode.UNAVAILABLE || status === GrpcStatusCode.INTERNAL) {
            this.circuitBreaker?.recordFailure();
          }
          const err = new GrpcError(status, message, details, trailerMeta);
          queue.fail(err);
          rejectTrailers(err);
        }
      },
      onTransportClosed: (reason) => {
        this.circuitBreaker?.recordFailure();
        failStream(
          new GrpcError(
            GrpcStatusCode.UNAVAILABLE,
            reason || "gRPC transport closed during stream",
          ),
        );
      },
    });

    try {
      this.transport.send({
        magic: GRPC_WIRE_MAGIC,
        kind: "HEADERS",
        streamId,
        method,
        callType,
        metadata,
      });
    } catch (err) {
      failStream(toGrpcError(err, GrpcStatusCode.UNAVAILABLE));
    }

    return {
      [Symbol.asyncIterator]: () => queue[Symbol.asyncIterator](),
      send: (payload: Req, attachments?: GrpcAttachments, transfer?: Transferable[]) => {
        if (finished || halfClosed) {
          throw new GrpcError(GrpcStatusCode.FAILED_PRECONDITION, "Stream is not writable");
        }
        this.transport.send(
          {
            magic: GRPC_WIRE_MAGIC,
            kind: "DATA",
            streamId,
            frame: encodeGrpcFrame(payload),
            ...(attachments ? { attachments } : {}),
          },
          transfer,
        );
      },
      halfClose: () => {
        if (finished || halfClosed) return;
        halfClosed = true;
        if (!this.transport.closed) {
          try {
            this.transport.send({
              magic: GRPC_WIRE_MAGIC,
              kind: "HALF_CLOSE",
              streamId,
            });
          } catch {
            // ignore
          }
        }
      },
      cancel,
      trailers,
    };
  }

  close(reason?: string): void {
    this.unsubscribeMessage();
    this.unsubscribeClose();
    this.handleTransportClose(reason ?? "Channel closed");
  }
}

export interface GrpcServerContext {
  readonly method: string;
  readonly metadata: GrpcMetadata;
  readonly signal: AbortSignal;
  readonly peerRole: string;
}

export interface GrpcServerWriter<Res> {
  send(payload: Res, attachments?: GrpcAttachments, transfer?: Transferable[]): void;
}

export type UnaryHandler<Req = unknown, Res = unknown> = (
  request: Req,
  context: GrpcServerContext,
  attachments?: GrpcAttachments,
) => Promise<Res | GrpcMessageEnvelope<Res>> | Res | GrpcMessageEnvelope<Res>;

export type ServerStreamHandler<Req = unknown, Res = unknown> = (
  request: Req,
  writer: GrpcServerWriter<Res>,
  context: GrpcServerContext,
  attachments?: GrpcAttachments,
) => Promise<void> | void;

export type BidiStreamHandler<Req = unknown, Res = unknown> = (
  input: AsyncIterable<GrpcMessageEnvelope<Req>>,
  writer: GrpcServerWriter<Res>,
  context: GrpcServerContext,
) => Promise<void> | void;

type RegisteredHandler =
  | { kind: "unary"; handler: UnaryHandler }
  | { kind: "server_stream"; handler: ServerStreamHandler }
  | { kind: "bidi_stream"; handler: BidiStreamHandler };

interface ActiveServerStream {
  streamId: number;
  method: string;
  controller: AbortController;
  timer: ReturnType<typeof setTimeout> | null;
  inputQueue: AsyncMessageQueue<GrpcMessageEnvelope<unknown>>;
  closed: boolean;
}

function isEnvelope<T>(value: T | GrpcMessageEnvelope<T>): value is GrpcMessageEnvelope<T> {
  return (
    Boolean(value) &&
    typeof value === "object" &&
    "payload" in (value as Record<string, unknown>) &&
    Object.keys(value as Record<string, unknown>).every(
      (k) => k === "payload" || k === "attachments",
    )
  );
}

/**
 * gRPC server dispatcher that can be attached to any number of GrpcTransports
 * (e.g. multiple page tabs and dedicated workers talking to one Service Worker).
 */
export class GrpcServer {
  private readonly handlers = new Map<string, RegisteredHandler>();
  private readonly attachedTransports = new Set<() => void>();

  registerUnary<Req, Res>(method: string, handler: UnaryHandler<Req, Res>): void {
    this.handlers.set(method, {
      kind: "unary",
      handler: handler as UnaryHandler,
    });
  }

  registerServerStream<Req, Res>(
    method: string,
    handler: ServerStreamHandler<Req, Res>,
  ): void {
    this.handlers.set(method, {
      kind: "server_stream",
      handler: handler as ServerStreamHandler,
    });
  }

  registerBidiStream<Req, Res>(
    method: string,
    handler: BidiStreamHandler<Req, Res>,
  ): void {
    this.handlers.set(method, {
      kind: "bidi_stream",
      handler: handler as BidiStreamHandler,
    });
  }

  attachTransport(transport: GrpcTransport): () => void {
    const activeStreams = new Map<number, ActiveServerStream>();

    const sendTrailers = (
      streamId: number,
      status: GrpcStatusCodeValue,
      message: string,
      details?: Record<string, unknown>,
      metadata: GrpcMetadata = {},
    ) => {
      if (transport.closed) return;
      try {
        transport.send({
          magic: GRPC_WIRE_MAGIC,
          kind: "TRAILERS",
          streamId,
          status,
          message,
          ...(details ? { details } : {}),
          metadata: {
            "grpc-status": String(status),
            ...(message ? { "grpc-message": message } : {}),
            ...metadata,
          },
        });
      } catch {
        // ignore send errors on closing transport
      }
    };

    const cleanupStream = (stream: ActiveServerStream) => {
      if (stream.closed) return;
      stream.closed = true;
      if (stream.timer) clearTimeout(stream.timer);
      activeStreams.delete(stream.streamId);
    };

    const unsubMessage = transport.onMessage((frame) => {
      if (frame.kind === "PING") {
        if (!transport.closed) {
          try {
            transport.send({
              magic: GRPC_WIRE_MAGIC,
              kind: "PONG",
              pingId: frame.pingId,
              sentAtMs: frame.sentAtMs,
              receivedAtMs: Date.now(),
            });
          } catch {
            // ignore
          }
        }
        return;
      }

      if (frame.kind === "HEADERS") {
        const reg = this.handlers.get(frame.method);
        if (!reg) {
          sendTrailers(
            frame.streamId,
            GrpcStatusCode.UNIMPLEMENTED,
            `Method ${frame.method} is not implemented`,
          );
          return;
        }

        const controller = new AbortController();
        const timeoutMs = parseGrpcTimeout(frame.metadata["grpc-timeout"]);
        const inputQueue = new AsyncMessageQueue<GrpcMessageEnvelope<unknown>>();
        const stream: ActiveServerStream = {
          streamId: frame.streamId,
          method: frame.method,
          controller,
          timer: null,
          inputQueue,
          closed: false,
        };

        if (timeoutMs !== null && timeoutMs > 0) {
          stream.timer = setTimeout(() => {
            if (stream.closed) return;
            controller.abort(new GrpcError(GrpcStatusCode.DEADLINE_EXCEEDED, "Server deadline exceeded"));
            inputQueue.end();
            cleanupStream(stream);
            sendTrailers(
              frame.streamId,
              GrpcStatusCode.DEADLINE_EXCEEDED,
              `Server deadline exceeded for ${frame.method}`,
            );
          }, timeoutMs);
        }

        activeStreams.set(frame.streamId, stream);

        const context: GrpcServerContext = {
          method: frame.method,
          metadata: frame.metadata,
          signal: controller.signal,
          peerRole: frame.metadata["x-sender-role"] ?? "unknown",
        };

        const writer: GrpcServerWriter<unknown> = {
          send(payload, attachments, transfer) {
            if (stream.closed || transport.closed || controller.signal.aborted) return;
            transport.send(
              {
                magic: GRPC_WIRE_MAGIC,
                kind: "DATA",
                streamId: frame.streamId,
                frame: encodeGrpcFrame(payload),
                ...(attachments ? { attachments } : {}),
              },
              transfer,
            );
          },
        };

        void (async () => {
          try {
            if (reg.kind === "unary") {
              const iterator = inputQueue[Symbol.asyncIterator]();
              const first = await iterator.next();
              if (first.done) {
                throw new GrpcError(
                  GrpcStatusCode.INVALID_ARGUMENT,
                  `Unary RPC ${frame.method} received no request payload`,
                );
              }
              const result = await reg.handler(
                first.value.payload,
                context,
                first.value.attachments,
              );
              if (stream.closed || controller.signal.aborted) return;
              if (isEnvelope(result)) {
                writer.send(result.payload, result.attachments);
              } else {
                writer.send(result);
              }
              cleanupStream(stream);
              sendTrailers(frame.streamId, GrpcStatusCode.OK, "");
            } else if (reg.kind === "server_stream") {
              const iterator = inputQueue[Symbol.asyncIterator]();
              const first = await iterator.next();
              if (first.done) {
                throw new GrpcError(
                  GrpcStatusCode.INVALID_ARGUMENT,
                  `Server-stream RPC ${frame.method} received no request payload`,
                );
              }
              await reg.handler(first.value.payload, writer, context, first.value.attachments);
              if (stream.closed || controller.signal.aborted) return;
              cleanupStream(stream);
              sendTrailers(frame.streamId, GrpcStatusCode.OK, "");
            } else {
              await reg.handler(inputQueue, writer, context);
              if (stream.closed || controller.signal.aborted) return;
              cleanupStream(stream);
              sendTrailers(frame.streamId, GrpcStatusCode.OK, "");
            }
          } catch (err) {
            if (stream.closed) return;
            const grpcErr = toGrpcError(err);
            cleanupStream(stream);
            sendTrailers(
              frame.streamId,
              grpcErr.code,
              grpcErr.message,
              grpcErr.details,
              grpcErr.metadata,
            );
          }
        })();
        return;
      }

      if (frame.kind === "DATA") {
        const stream = activeStreams.get(frame.streamId);
        if (!stream || stream.closed) return;
        try {
          const payload = decodeGrpcFrame(frame.frame);
          stream.inputQueue.push({ payload, attachments: frame.attachments });
        } catch (err) {
          const grpcErr = new GrpcError(
            GrpcStatusCode.INVALID_ARGUMENT,
            err instanceof Error ? err.message : "Malformed request frame",
          );
          stream.controller.abort(grpcErr);
          stream.inputQueue.fail(grpcErr);
          cleanupStream(stream);
          sendTrailers(frame.streamId, grpcErr.code, grpcErr.message);
        }
        return;
      }

      if (frame.kind === "HALF_CLOSE") {
        const stream = activeStreams.get(frame.streamId);
        stream?.inputQueue.end();
        return;
      }

      if (frame.kind === "CANCEL") {
        const stream = activeStreams.get(frame.streamId);
        if (!stream || stream.closed) return;
        const err = new GrpcError(
          GrpcStatusCode.CANCELLED,
          frame.reason || "Cancelled by client",
        );
        stream.controller.abort(err);
        stream.inputQueue.fail(err);
        cleanupStream(stream);
      }
    });

    const unsubClose = transport.onClose(() => {
      for (const stream of activeStreams.values()) {
        stream.controller.abort(
          new GrpcError(GrpcStatusCode.CANCELLED, "Client transport disconnected"),
        );
        stream.inputQueue.end();
        if (stream.timer) clearTimeout(stream.timer);
      }
      activeStreams.clear();
      detach();
    });

    const detach = () => {
      unsubMessage();
      unsubClose();
      this.attachedTransports.delete(detach);
    };
    this.attachedTransports.add(detach);
    return detach;
  }

  closeAll(): void {
    for (const detach of [...this.attachedTransports]) {
      detach();
    }
  }
}
