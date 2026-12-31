import { beforeEach, describe, expect, it, vi } from "vitest";
import type { HistoricalObservation, PhotoFeatures } from "../src/learning/contracts";
import { photoIdentity } from "../src/learning/identity";
import { importAlbum } from "../src/learning/importAlbum";
import { decodeAndMeasureBlob } from "../src/lib/imageMetrics";

vi.mock("../src/lib/imageMetrics", () => ({ decodeAndMeasureBlob: vi.fn() }));

const analysisBlob = new Blob(["analysis"], { type: "image/jpeg" });
const thumbnailBlob = new Blob(["thumb"], { type: "image/jpeg" });
beforeEach(() => {
  vi.mocked(decodeAndMeasureBlob).mockClear().mockResolvedValue({
    analysisBlob, thumbnailBlob, layer1: {} as Awaited<ReturnType<typeof decodeAndMeasureBlob>>["layer1"],
  });
});

function photo(name: string, value = 1) {
  const file = new File([new Uint8Array([
    0xff, 0xd8, 0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, ...Array(30).fill(value), 0xff, 0xd9,
  ])], name);
  return { kind: "file", name, getFile: async () => file } as FileSystemFileHandle;
}

function folder(name: string, ...children: (FileSystemDirectoryHandle | FileSystemFileHandle)[]) {
  return {
    kind: "directory",
    name,
    async *entries() {
      for (const child of children) yield [child.name, child];
    },
  } as unknown as FileSystemDirectoryHandle;
}

function setup() {
  const controller = new AbortController();
  const options = {
    source: "retained_original" as HistoricalObservation["source"],
    signal: controller.signal,
    known: new Set<string>(),
    extract: vi.fn(async (): Promise<PhotoFeatures> => ({
      photoId: "",
      featureVersion: "features-v1",
      encoderId: "test",
      preprocessingVersion: "v1",
      numericalFeatures: new Float32Array(),
      missingFeatures: new Uint8Array(),
      provenance: {
        poseAvailable: false,
        semanticModelAvailable: false,
        playerCropAvailable: false,
        editedDerivative: false,
      },
    })),
    save: vi.fn<(observation: HistoricalObservation, features: PhotoFeatures, thumbnail: Blob) => Promise<void>>()
      .mockResolvedValue(undefined),
    progress: vi.fn(),
  };
  return { options, controller };
}

describe("historical album import", () => {
  it("groups nested games, skipping hidden files and duplicates before decoding, including on resume", async () => {
    const { options } = setup();
    const album = folder("season",
      folder("B", folder("final", photo("IMG_0001.JPG", 2))),
      folder("A", folder("final", photo("IMG_0001.JPG"), photo("copy.jpeg"))),
      photo("._IMG_0001.JPG"), photo("notes.txt"), folder(".hidden", photo("skip.jpg")),
    );
    await importAlbum(album, options);
    expect(options.save.mock.calls.map(([o]) => o.gameId)).toEqual(["season/A/final", "season/B/final"]);
    expect(options.progress).toHaveBeenLastCalledWith(3, 3, 1);
    await importAlbum(album, options);
    expect(options.progress).toHaveBeenLastCalledWith(3, 3, 3);
    expect(decodeAndMeasureBlob).toHaveBeenCalledTimes(2);
    expect(options.extract).toHaveBeenCalledTimes(2);
    expect(options.extract).toHaveBeenCalledWith(analysisBlob, false);
    for (const [observation, features, thumb] of options.save.mock.calls) {
      expect(observation).toMatchObject({
        photoId: features.photoId, source: "retained_original", label: "positive", featureVersion: features.featureVersion,
      });
      expect(observation.originalPhotoId).toBeUndefined();
      expect(thumb).toBe(thumbnailBlob);
    }
  });

  it("extracts a RAW preview, retaining the container identity", async () => {
    const { options } = setup();
    const preview = await photo("preview.jpg").getFile();
    const file = new File([new Uint8Array([0x49, 0x49, 42, 0, 0, 0, 0, 0]), preview], "shot.CR2");
    await importAlbum(folder("kept", { ...photo(file.name), getFile: async () => file }), options);
    const inspected = vi.mocked(decodeAndMeasureBlob).mock.calls[0][0];
    expect(inspected.type).toEqual("image/jpeg");
    expect(inspected.size).toEqual(preview.size);
    expect(options.save.mock.calls[0][0].photoId).toEqual(await photoIdentity(file, file.name));
  });

  it("keeps edited exports separate, preserves an explicit link and honors a game override", async () => {
    const { options } = setup();
    const originalPhotoId = await photoIdentity(await photo("shot.jpg", 2).getFile(), "shot.jpg");
    options.known.add(originalPhotoId);
    await importAlbum(folder("edits", photo("shot.jpg")), {
      ...options, source: "edited_export", originalPhotoId, gameId: "Game 7",
    });
    const [observation, features] = options.save.mock.calls[0];
    expect(observation).toMatchObject({ source: "edited_export", originalPhotoId, gameId: "Game 7" });
    expect(observation.photoId).not.toBe(originalPhotoId);
    expect(features.provenance.editedDerivative).toBe(true);
    expect(options.extract).toHaveBeenCalledWith(analysisBlob, true);
  });

  it("refuses ambiguous same-stem, self and malformed original links before saving", async () => {
    const { options } = setup();
    options.source = "published_export";
    const entry = photo("shot.jpg");
    const originalPhotoId = await photoIdentity(await entry.getFile(), entry.name);
    await expect(importAlbum(folder("edits", entry, photo("shot.png", 2)), {
      ...options, originalPhotoId,
    })).rejects.toThrow(/single/);
    await expect(importAlbum(folder("edits", entry), { ...options, originalPhotoId })).rejects.toThrow(/own original/);
    await expect(importAlbum(folder("edits", entry), {
      ...options, originalPhotoId: "shot.jpg",
    })).rejects.toThrow(/Invalid/);
    expect(options.save).not.toHaveBeenCalled();
  });

  it("does not checkpoint a failed save or commit the in-flight photo after cancellation", async () => {
    const { options, controller } = setup();
    const album = folder("keepers", photo("one.jpg"), photo("two.jpg", 2));
    options.save.mockRejectedValueOnce(new Error("quota"));
    await expect(importAlbum(album, options)).rejects.toThrow("quota");
    expect(options.known.size).toBe(0);
    const extract = options.extract.getMockImplementation()!;
    options.extract.mockImplementationOnce(extract).mockImplementationOnce(async () => {
      controller.abort();
      return extract();
    });
    await expect(importAlbum(album, options)).rejects.toMatchObject({ name: "AbortError" });
    expect(options.known.size).toBe(1);
    expect(options.save).toHaveBeenCalledTimes(2);
    await importAlbum(album, { ...options, signal: new AbortController().signal });
    expect(options.known.size).toBe(2);
    expect(options.progress).toHaveBeenLastCalledWith(2, 2, 1);
  });
});
