import { afterEach, describe, expect, it, vi } from "vitest";
import { renderFullResolutionImage } from "../src/lib/fullResolutionImage";
import { createCanvasSurface } from "../src/lib/imageMetrics";

const mocks = vi.hoisted(() => ({ raw: vi.fn(), inspect: vi.fn() }));
vi.mock("../src/lib/rawDecoder", () => ({ decodeRawToSurface: mocks.raw }));
vi.mock("../src/lib/canonContainer", () => ({ inspectPhotoContainer: mocks.inspect }));

afterEach(() => {
  vi.clearAllMocks();
  vi.unstubAllGlobals();
});

describe("transient full-resolution images", () => {
  function setup() {
    const surfaces: Array<{ width: number; height: number }> = [];
    const encoded: number[][] = [];
    const bitmap = { width: 6000, height: 4000, close: vi.fn() };
    vi.stubGlobal("OffscreenCanvas", class {
      constructor(public width: number, public height: number) { surfaces.push(this); }
      getContext() { return { drawImage() {}, setTransform() {} }; }
      convertToBlob() {
        encoded.push([this.width, this.height]);
        return Promise.resolve(new Blob(["jpeg"], { type: "image/jpeg" }));
      }
      transferToImageBitmap() { return bitmap; }
    });
    vi.stubGlobal("createImageBitmap", vi.fn().mockResolvedValue(bitmap));
    return { surfaces, encoded, bitmap };
  }

  it("uses sensor pixels at native resolution and bounds the enhancement copy", async () => {
    const { surfaces, encoded, bitmap } = setup();
    mocks.raw.mockResolvedValueOnce(createCanvasSurface(6000, 4000));
    const file = new File(["sensor"], "photo.CR3");
    const image = await renderFullResolutionImage(file, file.name);
    expect(mocks.raw).toHaveBeenCalledWith(file);
    expect(mocks.inspect).not.toHaveBeenCalled();
    expect(image).toMatchObject({ bitmap, width: 6000, height: 4000 });
    expect(encoded).toEqual([[2400, 1600]]);
    expect(surfaces.every((surface) => surface.width === 0)).toBe(true);
    expect(bitmap.close).not.toHaveBeenCalled();
  });

  it("decodes raster originals in the worker and releases the decode bitmap", async () => {
    const { bitmap, encoded } = setup();
    const file = new File(["jpeg"], "photo.JPG");
    mocks.inspect.mockResolvedValueOnce({
      previewBlob: file, previewHasOwnOrientation: true, exif: { orientation: 1 },
    });
    const image = await renderFullResolutionImage(file, file.name);
    expect(createImageBitmap).toHaveBeenCalledWith(file, { imageOrientation: "from-image" });
    expect(mocks.raw).not.toHaveBeenCalled();
    expect(image.width).toBe(6000);
    expect(bitmap.close).toHaveBeenCalledOnce();
    expect(encoded).toEqual([[2400, 1600]]);
  });

  it("does not decode full-resolution images on the UI thread", async () => {
    vi.stubGlobal("document", {});
    await expect(renderFullResolutionImage(new Blob(), "photo.JPG")).rejects.toThrow("background worker");
    expect(mocks.inspect).not.toHaveBeenCalled();
    expect(mocks.raw).not.toHaveBeenCalled();
  });
});
