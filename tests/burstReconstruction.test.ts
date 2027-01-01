import { describe, expect, it } from "vitest";
import { describeBurstBoundary, estimateCaptureCadence, reconstructBursts, type BurstPhoto } from "../src/lib/burstReconstruction";

function frame(index: number, time: number, options: {
  precision?: number;
  source?: "exif_original" | "filesystem";
  camera?: string;
  hash?: string;
} = {}): BurstPhoto {
  const fileName = `IMG_${String(index).padStart(4, "0")}.JPG`;
  const source = options.source ?? "exif_original";
  return {
    id: fileName,
    fileName,
    relativePath: fileName,
    lastModified: time,
    exif: {
      captureTimeMs: time,
      cameraModel: options.camera ?? "Canon",
      captureTime: {
        timestampMs: time,
        source,
        precisionMs: options.precision ?? 10,
        confidence: source === "filesystem" ? "low" : "high",
      },
    },
    layer1: { dHashHex: options.hash ?? "0000000000000000" },
  };
}

describe("capture burst reconstruction", () => {
  it("uses precise timestamps through pans, missing frames, and long bursts", () => {
    const photos = Array.from({ length: 25 }, (_, i) =>
      frame(i + 1, 60_000 + i * 100 + (i >= 12 ? 100 : 0), {
        hash: i % 2 ? "ffffffffffffffff" : "0000000000000000",
      }));
    photos.push(frame(27, 65_000));
    const shuffled = [...photos].reverse();
    const before = shuffled.map((p) => p.id);
    const groups = reconstructBursts(shuffled);
    expect(groups.map((group) => group.length)).toEqual([25, 1]);
    expect(groups[0]!.map((p) => p.id)).toEqual(photos.slice(0, 25).map((p) => p.id));
    expect(shuffled.map((p) => p.id)).toEqual(before);
  });

  it("estimates cadence robustly without treating long pauses as intervals", () => {
    const photos = [0, 200, 400, 600, 800, 8_000, 8_200, 8_400].map((time, i) => frame(i, time));
    expect(estimateCaptureCadence(photos)).toBe(200);
    expect(reconstructBursts(photos, { mode: "adaptive" }).map((g) => g.length)).toEqual([5, 3]);
  });

  it("marks coarse seconds and identical filesystem timestamps as ambiguous", () => {
    const a = frame(1, 1_000, { precision: 1000 });
    const b = frame(2, 2_000, { precision: 1000 });
    expect(describeBurstBoundary(a, b)).toMatchObject({ sameBurst: true, uncertain: true });
    const copied = [frame(1, 3_000, { source: "filesystem" }), frame(2, 3_000, { source: "filesystem" })];
    expect(reconstructBursts(copied)).toHaveLength(2);
    expect(describeBurstBoundary(copied[0]!, copied[1]!)).toMatchObject({ uncertain: true });
  });

  it("uses visual changes only to resolve uncertain timestamps", () => {
    const a = frame(1, 1000, { source: "filesystem", hash: "0000000000000000" });
    const b = frame(2, 1100, { source: "filesystem", hash: "ffffffffffffffff" });
    expect(describeBurstBoundary(a, b)).toEqual({ sameBurst: false, reason: "visual_change", uncertain: true });
    expect(describeBurstBoundary(a, b, { useVisualAmbiguity: false })).toMatchObject({ sameBurst: true, uncertain: true });
  });

  it("does not merge known different camera sources", () => {
    expect(reconstructBursts([
      frame(1, 1000, { camera: "A" }),
      frame(2, 1100, { camera: "B" }),
    ])).toHaveLength(2);
  });

  it("orders coarse-timestamp filename rollover without mutating input", () => {
    const photos = [frame(0, 1000, { precision: 1000 }), frame(9999, 1000, { precision: 1000 })];
    expect(reconstructBursts(photos).map((group) => group.map((p) => p.id)))
      .toEqual([["IMG_9999.JPG", "IMG_0000.JPG"]]);
  });
});
