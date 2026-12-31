import { afterEach, describe, expect, it, vi } from "vitest";
import { openDB } from "idb";
import { createModelCache } from "../src/lib/modelCache";

const files = vi.hoisted(() => new Map<string, unknown>());
const put = vi.hoisted(() => vi.fn(async (_store: string, file: unknown, url: string) => {
  files.set(url, structuredClone(file));
}));

vi.mock("idb", () => ({
  openDB: vi.fn(async () => ({
    get: (_store: string, url: string) => files.get(url),
    put,
  })),
}));

const url = "https://huggingface.co/example/pose/resolve/main/onnx/model.onnx";

describe("model cache", () => {
  afterEach(() => {
    files.clear();
    vi.restoreAllMocks();
  });

  it("replays independent responses across worker lifetimes without mixing revisions", async () => {
    const bytes = new Uint8Array([0, 1, 127, 255]);
    await createModelCache("test").put(url, new Response(bytes, {
      headers: { "content-type": "application/octet-stream" },
    }));
    const next = createModelCache("test");
    expect(await next.match(url.replace("/main/", "/v2/"))).toBeUndefined();
    for (let i = 0; i < 2; i++) {
      const hit = await next.match(url);
      expect(hit?.headers.get("content-type")).toBe("application/octet-stream");
      expect(hit?.headers.get("content-length")).toBe("4");
      expect(new Uint8Array(await hit!.arrayBuffer())).toEqual(bytes);
    }
  });

  it("does not replace weights with partial or failed downloads", async () => {
    const cache = createModelCache("test");
    await cache.put(url, new Response("part", { status: 206 }));
    await cache.put(url, new Response("not found", { status: 404 }));
    expect(await cache.match(url)).toBeUndefined();
  });

  it("treats quota failures as misses instead of failing inference", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    put.mockRejectedValueOnce(new DOMException("Storage full", "QuotaExceededError"));
    const cache = createModelCache("test");
    await cache.put(url, new Response("weights"));
    expect(warn).toHaveBeenCalledOnce();
    expect(await cache.match(url)).toBeUndefined();
  });

  it("allows a download and retries storage after an open failure", async () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
    vi.mocked(openDB).mockRejectedValueOnce(new DOMException("Storage denied", "SecurityError"));
    const cache = createModelCache("test");
    expect(await cache.match(url)).toBeUndefined();
    expect(warn).toHaveBeenCalledOnce();
    await cache.put(url, new Response("weights"));
    expect(await (await cache.match(url))?.text()).toBe("weights");
  });
});
