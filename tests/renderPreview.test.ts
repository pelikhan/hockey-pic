import { afterEach, describe, expect, it, vi } from "vitest";
import { renderJpegPreview } from "../src/lib/renderPreview";

const mocks = vi.hoisted(() => ({ inspect: vi.fn(), load: vi.fn(), save: vi.fn() }));
vi.mock("../src/lib/canonContainer", () => ({ inspectPhotoContainer: mocks.inspect }));
vi.mock("../src/lib/storage", () => ({
  loadAnalysisPreview: mocks.load,
  saveAnalysisPreview: mocks.save,
}));

afterEach(() => {
  vi.resetAllMocks();
  vi.restoreAllMocks();
});

describe("rendered JPEG preview cache", () => {
  it("renders a usable preview when cache reads or writes fail", async () => {
    const jpeg = new Blob(["jpeg"], { type: "image/jpeg" });
    const warning = vi.spyOn(console, "warn").mockImplementation(() => {});
    mocks.load.mockRejectedValueOnce(new Error("Database unavailable"));
    mocks.save.mockRejectedValueOnce(new Error("Quota exceeded"));
    mocks.inspect.mockResolvedValueOnce({
      previewBlob: jpeg, previewHasOwnOrientation: true, exif: { orientation: 1 },
    });

    await expect(renderJpegPreview(jpeg, "photo.CR3", "key", "/repo/")).resolves.toBe(jpeg);
    expect(mocks.save).toHaveBeenCalledWith("key", jpeg, "/repo/");
    expect(warning).toHaveBeenCalledTimes(2);
  });

  it("does not mistake a RAW file without a JPEG for a renderable preview", async () => {
    const raw = new Blob(["sensor"], { type: "application/octet-stream" });
    mocks.inspect.mockResolvedValueOnce({
      previewBlob: raw, previewHasOwnOrientation: false, exif: { orientation: 1 },
    });
    await expect(renderJpegPreview(raw, "photo.NEF", "key", "/", undefined, false)).resolves.toBeNull();
    expect(mocks.save).not.toHaveBeenCalled();
  });
});
