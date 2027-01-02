import { describe, expect, it } from "vitest";
import {
  decodeHockeyDetections,
  decodeYolo26Detections,
  hasHockeyDetections,
  letterboxRgba,
  withHockeyDetections,
} from "../src/lib/hockeyDetector";
import type { HockeyDetectorModel } from "../src/types";

function tensor(rows: number[][], batchSize = 1) {
  return {
    dims: [batchSize, rows.length / batchSize, rows[0]!.length],
    data: Float32Array.from(rows.flat()),
  };
}

// A 100 x 50 source letterboxed to 200 x 200: scale 2, 50 px bars above and below.
const transform = { sourceWidth: 100, sourceHeight: 50, scale: 2, padX: 0, padY: 50 };

describe("YOLO26 hockey detector decoding", () => {
  it("matches Ultralytics two-step TopK and reverses the letterbox", () => {
    const output = tensor([
      [10, 60, 210, 160, 0.91, 0.89],
      [20, 60, 180, 140, 0.8, 0.1],
      [30, 70, 190, 150, 0.99, 0.99],
      [40, 80, 160, 140, 0.7, 0.6],
    ]);
    const detections = decodeYolo26Detections(output, { ...transform, maxDet: 2 });
    expect(detections.map(({ anchorIndex, classIndex }) => [anchorIndex, classIndex])).toEqual([[2, 0], [2, 1]]);
    expect(detections[0]!.box).toEqual([15, 10, 95, 50]);
  });

  it("selects top anchors before classes, then applies the score threshold", () => {
    const output = tensor([
      [0, 60, 100, 160, 0.9, 0.1],
      [0, 60, 100, 160, 0.8, 0.79],
      [0, 60, 100, 160, 0.99, 0.99],
    ]);
    const detections = decodeYolo26Detections(output, { ...transform, maxDet: 2, scoreThreshold: 0.85 });
    expect(detections.map(({ anchorIndex, classIndex }) => [anchorIndex, classIndex])).toEqual([[2, 0], [2, 1]]);
  });

  it("decodes the requested batch and clips to the source image", () => {
    const output = tensor([[0, 0, 10, 10, 0.99], [0, 50, 220, 160, 0.95]], 2);
    const [detection] = decodeYolo26Detections(output, { ...transform, batchIndex: 1, maxDet: 1 });
    expect(detection!.box).toEqual([0, 0, 100, 50]);
  });

  it("names classes, normalizes boxes and rejects a graph with the wrong class count", () => {
    const output = tensor([[20, 60, 120, 110, 0.9]]);
    expect(decodeHockeyDetections("hockey-vision-puck", output, transform)).toEqual([
      { label: "puck", score: 0.9, box: { x1: 0.1, y1: 0.1, x2: 0.6, y2: 0.6 } },
    ]);
    expect(() => decodeHockeyDetections("hockey-vision-player", output, transform)).toThrow(/expected 10/);
  });

  it("rejects malformed tensors and letterbox metadata", () => {
    expect(() => decodeYolo26Detections({ dims: [1, 1], data: [1] }, transform)).toThrow(/dimensions/);
    expect(() => decodeYolo26Detections(tensor([[0, 0, 10, 10, 0.9]]), { ...transform, scale: 0 }))
      .toThrow(/Letterbox scale/);
  });
});

describe("hockey detector letterbox", () => {
  it("centers a wide image with gray bars and the offsets used to map boxes back", () => {
    const rgba = new Uint8ClampedArray(4 * 2 * 4).fill(255);
    const input = letterboxRgba(rgba, 4, 2, 8);
    expect(input).toMatchObject({ size: 8, scale: 2, padX: 0, padY: 2 });
    const plane = 64;
    expect(input.data[0]).toBeCloseTo(114 / 255);
    expect(input.data[2 * 8]).toBe(1);
    expect(input.data[plane + 5 * 8 + 7]).toBe(1);
    expect(input.data[2 * plane + 6 * 8]).toBeCloseTo(114 / 255);
  });
});

describe("hockey detection shadow cache", () => {
  const puck: HockeyDetectorModel = { id: "hockey-vision-puck", url: "/models/puck.onnx" };
  const player: HockeyDetectorModel = { id: "hockey-vision-player", url: "/models/player.onnx" };

  it("keeps other detectors and reruns only when the graph URL changes", () => {
    const shadow = withHockeyDetections(withHockeyDetections(undefined, puck, []), player, []);
    expect(hasHockeyDetections(shadow, puck)).toBe(true);
    expect(hasHockeyDetections(shadow, player)).toBe(true);
    expect(hasHockeyDetections(shadow, { ...puck, url: "/models/puck-v2.onnx" })).toBe(false);
    const replaced = withHockeyDetections(shadow, { ...puck, url: "/models/puck-v2.onnx" }, []);
    expect(replaced.models.map((entry) => entry.url).sort()).toEqual(["/models/player.onnx", "/models/puck-v2.onnx"]);
  });
});
