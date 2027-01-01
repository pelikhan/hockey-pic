import { describe, expect, it } from "vitest";
import {
  CircuitBreaker,
  createInMemoryGrpcPair,
  decodeGrpcFrame,
  encodeGrpcFrame,
  formatGrpcTimeout,
  GrpcChannel,
  GrpcError,
  GrpcServer,
  GrpcStatusCode,
  parseGrpcTimeout,
  registerWorkerExecutionService,
  WorkerExecutionClient,
} from "../src/grpc";
import { createComputeGrpcHandlers } from "../src/workers/computeWorker";

describe("gRPC wire framing and timeouts", () => {
  it("encodes and decodes 5-byte length-prefixed frames", () => {
    const payload = { hello: "world", count: 42 };
    const encoded = encodeGrpcFrame(payload);
    expect(encoded.byteLength).toBeGreaterThan(5);
    expect(encoded[0]).toBe(0); // uncompressed flag
    const decoded = decodeGrpcFrame<typeof payload>(encoded);
    expect(decoded).toEqual(payload);
  });

  it("rejects truncated or corrupted gRPC frames", () => {
    expect(() => decodeGrpcFrame(new Uint8Array([0, 0, 0]))).toThrow(/shorter than 5-byte/i);
    const valid = encodeGrpcFrame({ ok: true });
    // Corrupt the declared length to exceed buffer size
    const truncated = valid.slice(0, valid.byteLength - 2);
    expect(() => decodeGrpcFrame(truncated)).toThrow(/declared length/i);
  });

  it("parses and formats grpc-timeout headers", () => {
    expect(parseGrpcTimeout("500m")).toBe(500);
    expect(parseGrpcTimeout("30S")).toBe(30_000);
    expect(parseGrpcTimeout("2M")).toBe(120_000);
    expect(parseGrpcTimeout("1H")).toBe(3_600_000);
    expect(parseGrpcTimeout("invalid")).toBeNull();
    expect(formatGrpcTimeout(250)).toBe("250m");
    expect(formatGrpcTimeout(5_000)).toBe("5S");
  });
});

describe("GrpcChannel & GrpcServer RPC patterns and resilience", () => {
  const ECHO_PATH = "/test.EchoService/Echo";
  const COUNT_STREAM_PATH = "/test.EchoService/CountStream";
  const BIDI_DOUBLE_PATH = "/test.EchoService/BidiDouble";

  it("supports unary, server-streaming, and bidirectional-streaming RPCs", async () => {
    const [clientTransport, serverTransport] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    server.registerUnary<{ text: string }, { echoed: string }>(ECHO_PATH, async (req) => ({
      echoed: req.text.toUpperCase(),
    }));
    server.registerServerStream<{ count: number }, { index: number }>(
      COUNT_STREAM_PATH,
      async (req, writer) => {
        for (let i = 0; i < req.count; i++) {
          writer.send({ index: i });
        }
      },
    );
    server.registerBidiStream<{ value: number }, { doubled: number }>(
      BIDI_DOUBLE_PATH,
      async (requests, writer) => {
        for await (const item of requests) {
          writer.send({ doubled: item.payload.value * 2 });
        }
      },
    );
    server.attachTransport(serverTransport);

    const channel = new GrpcChannel(clientTransport, { senderRole: "page" });

    const unaryRes = await channel.unary<{ text: string }, { echoed: string }>(ECHO_PATH, {
      text: "hockey",
    });
    expect(unaryRes.payload.echoed).toBe("HOCKEY");

    const streamed: number[] = [];
    for await (const env of channel.serverStream<{ count: number }, { index: number }>(
      COUNT_STREAM_PATH,
      { count: 4 },
    )) {
      streamed.push(env.payload.index);
    }
    expect(streamed).toEqual([0, 1, 2, 3]);

    const bidi = channel.bidiStream<{ value: number }, { doubled: number }>(BIDI_DOUBLE_PATH);
    bidi.send({ value: 3 });
    bidi.send({ value: 7 });
    bidi.send({ value: 11 });
    bidi.halfClose();

    const doubled: number[] = [];
    for await (const env of bidi) {
      doubled.push(env.payload.doubled);
    }
    expect(doubled).toEqual([6, 14, 22]);

    expect(await channel.ping(2_000)).toBeGreaterThanOrEqual(0);
    channel.close();
    server.closeAll();
  });

  it("enforces deadlines, AbortSignal cancellation, and UNIMPLEMENTED status", async () => {
    const [clientTransport, serverTransport] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    server.registerUnary<{ text: string }, { echoed: string }>(ECHO_PATH, async (_req, ctx) => {
      await new Promise<void>((resolve, reject) => {
        const timer = setTimeout(resolve, 250);
        ctx.signal.addEventListener("abort", () => {
          clearTimeout(timer);
          reject(new GrpcError(GrpcStatusCode.CANCELLED, "aborted"));
        });
      });
      return { echoed: "late" };
    });
    server.attachTransport(serverTransport);

    const channel = new GrpcChannel(clientTransport, {
      senderRole: "page",
      retryPolicy: { maxAttempts: 1, initialBackoffMs: 1, maxBackoffMs: 1, backoffMultiplier: 1, jitterRatio: 0 },
    });

    await expect(
      channel.unary(ECHO_PATH, { text: "slow" }, { deadlineMs: 25 }),
    ).rejects.toMatchObject({ code: GrpcStatusCode.DEADLINE_EXCEEDED });

    const abort = new AbortController();
    const pending = channel.unary(ECHO_PATH, { text: "cancel-me" }, { signal: abort.signal, deadlineMs: 5_000 });
    setTimeout(() => abort.abort(), 15);
    await expect(pending).rejects.toMatchObject({ code: GrpcStatusCode.CANCELLED });

    await expect(channel.unary("/test.Missing/Nope", {})).rejects.toMatchObject({
      code: GrpcStatusCode.UNIMPLEMENTED,
    });

    channel.close();
    server.closeAll();
  });

  it("retries retryable UNAVAILABLE errors and stops immediately on non-retryable INVALID_ARGUMENT", async () => {
    const [clientTransport, serverTransport] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    let transientCalls = 0;
    let invalidCalls = 0;

    server.registerUnary<{ text: string }, { echoed: string }>(ECHO_PATH, async (req) => {
      if (req.text === "flaky") {
        transientCalls++;
        if (transientCalls < 3) {
          throw new GrpcError(GrpcStatusCode.UNAVAILABLE, "temporary outage");
        }
        return { echoed: "recovered" };
      }
      invalidCalls++;
      throw new GrpcError(GrpcStatusCode.INVALID_ARGUMENT, "bad input");
    });
    server.attachTransport(serverTransport);

    const channel = new GrpcChannel(clientTransport, {
      senderRole: "page",
      retryPolicy: {
        maxAttempts: 4,
        initialBackoffMs: 5,
        maxBackoffMs: 20,
        backoffMultiplier: 2,
        jitterRatio: 0,
      },
    });

    const recovered = await channel.unary<{ text: string }, { echoed: string }>(ECHO_PATH, {
      text: "flaky",
    });
    expect(recovered.payload.echoed).toBe("recovered");
    expect(transientCalls).toBe(3);

    await expect(channel.unary(ECHO_PATH, { text: "invalid" })).rejects.toMatchObject({
      code: GrpcStatusCode.INVALID_ARGUMENT,
    });
    expect(invalidCalls).toBe(1);

    channel.close();
    server.closeAll();
  });

  it("opens and recovers CircuitBreaker across failure/cooldown thresholds", async () => {
    let now = 1_000;
    const breaker = new CircuitBreaker(
      {
        failureThreshold: 2,
        resetTimeoutMs: 500,
      },
      () => now,
    );

    expect(breaker.canExecute()).toBe(true);
    breaker.recordFailure();
    expect(breaker.currentState).toBe("closed");
    breaker.recordFailure();
    expect(breaker.currentState).toBe("open");
    expect(breaker.canExecute()).toBe(false);

    now += 600;
    expect(breaker.canExecute()).toBe(true);
    expect(breaker.currentState).toBe("half_open");
    breaker.recordSuccess();
    expect(breaker.currentState).toBe("closed");
  });

  it("dispatches WorkerExecutionService RPCs to compute worker gRPC handlers", async () => {
    const [clientTransport, serverTransport] = createInMemoryGrpcPair();
    const server = new GrpcServer();
    registerWorkerExecutionService(server, createComputeGrpcHandlers());
    server.attachTransport(serverTransport);

    const channel = new GrpcChannel(clientTransport, { senderRole: "service_worker" });
    const workerClient = new WorkerExecutionClient(channel);

    const rtt = await channel.ping(2_000);
    expect(rtt).toBeGreaterThanOrEqual(0);

    const res = await workerClient.assignBursts({
      photos: [],
      burstGapMs: 500,
      burstHashSplitDistance: 10,
      maxSurvivorsPerSubBurst: 2,
    });
    expect(res.photos).toEqual([]);

    channel.close();
    server.closeAll();
  });
});
