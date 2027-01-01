import { afterEach, describe, expect, it, vi } from "vitest";
import { decodeRawToSurface } from "../src/lib/rawDecoder";

const flashraw = vi.hoisted(() => ({ init: vi.fn(), open: vi.fn() }));
vi.mock("flashraw", () => ({ FlashRaw: flashraw }));

afterEach(() => {
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe("RAW sensor export", () => {
  function setup(overrides = {}) {
    const frame = {
      width: 6000, height: 4000, orientation: 1, source: "sensor", incomplete: false,
      toImageData: vi.fn(() => ({ data: new Uint8ClampedArray(4) })),
      free: vi.fn(),
      ...overrides,
    };
    const raw = { decode: vi.fn().mockResolvedValue(frame), close: vi.fn() };
    flashraw.open.mockResolvedValue(raw);
    const ctx = { putImageData: vi.fn() };
    vi.stubGlobal("OffscreenCanvas", class {
      constructor(public width: number, public height: number) {}
      getContext() { return ctx; }
    });
    return { frame, raw, ctx };
  }

  it("copies full-resolution sensor pixels and frees decoder allocations", async () => {
    const { frame, raw, ctx } = setup();
    const file = new File(["raw"], "camera.CR3");
    const { canvas } = await decodeRawToSurface(file);
    expect([canvas.width, canvas.height]).toEqual([6000, 4000]);
    expect(flashraw.init).toHaveBeenCalledWith({ threads: false });
    expect(flashraw.open).toHaveBeenCalledWith(file);
    expect(raw.decode).toHaveBeenCalledWith(expect.objectContaining({
      output: "rgba8", crop: true, corruptionPolicy: "strict", previewFallback: false,
    }));
    expect(ctx.putImageData).toHaveBeenCalledWith(frame.toImageData.mock.results[0].value, 0, 0);
    expect(frame.free).toHaveBeenCalledOnce();
    expect(raw.close).toHaveBeenCalledOnce();
  });

  it.each([{ source: "preview" }, { incomplete: true }, { orientation: 6 }])(
    "rejects a non-exportable frame %j without falling back",
    async (overrides) => {
      const { frame, raw } = setup(overrides);
      await expect(decodeRawToSurface(new File(["raw"], "camera.CR2")))
        .rejects.toThrow("complete, oriented sensor pixels");
      expect(frame.toImageData).not.toHaveBeenCalled();
      expect(frame.free).toHaveBeenCalledOnce();
      expect(raw.close).toHaveBeenCalledOnce();
    },
  );

  it("closes the RAW file when decoding fails", async () => {
    const { raw } = setup();
    raw.decode.mockRejectedValueOnce(new Error("Corrupt sensor data"));
    await expect(decodeRawToSurface(new File(["raw"], "camera.CR3")))
      .rejects.toThrow("Corrupt sensor data");
    expect(raw.close).toHaveBeenCalledOnce();
  });

  it("does not decode sensor data on the browser main thread", async () => {
    vi.stubGlobal("window", {});
    await expect(decodeRawToSurface(new File(["raw"], "camera.CR3")))
      .rejects.toThrow("requires a background worker");
    expect(flashraw.open).not.toHaveBeenCalled();
  });
});
