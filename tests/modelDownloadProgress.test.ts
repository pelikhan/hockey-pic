import { describe, expect, it, vi } from "vitest";
import { createProgressBridge } from "../src/lib/inferenceStack";
import { createCancelledProgress, createInitialProgress, updateModelDownloads } from "../src/pipeline/pipelineController";
import type { ModelDownload } from "../src/types";

describe("model download progress", () => {
  it("tracks interleaved file events independently and removes completed files", () => {
    let downloads: ModelDownload[] = [];
    const callback = vi.fn((modelId, _percent, _text, _load, file) => {
      if (file) downloads = updateModelDownloads(downloads, modelId, file);
    });
    const bridge = createProgressBridge("model", callback)!;
    bridge({ status: "initiate", name: "model", file: "optional.json" });
    expect(downloads).toEqual([]);
    bridge({ status: "download", name: "model", file: "a.onnx" });
    bridge({ status: "download", name: "model", file: "b.json" });
    bridge({ status: "progress", name: "model", file: "a.onnx", progress: 40, loaded: 40, total: 100 });
    bridge({ status: "progress", name: "model", file: "b.json", progress: 40, loaded: 40, total: 100 });
    expect(downloads).toEqual([
      { modelId: "model", file: "a.onnx", percent: 40 },
      { modelId: "model", file: "b.json", percent: 40 },
    ]);
    bridge({ status: "done", name: "model", file: "a.onnx" });
    expect(downloads).toEqual([{ modelId: "model", file: "b.json", percent: 40 }]);
    bridge({ status: "done", name: "model", file: "b.json" });
    expect(downloads).toEqual([]);
    bridge({ status: "progress", name: "model", file: "unknown.onnx", progress: 0, loaded: 0, total: 0 });
    expect(downloads).toEqual([{ modelId: "model", file: "unknown.onnx", percent: null }]);
    bridge({ status: "ready", task: "test", model: "model" });
    expect(downloads).toEqual([]);
  });

  it("keeps unknown sizes indeterminate and separates identical filenames from different models", () => {
    const a = updateModelDownloads([], "a", { file: "model.onnx", status: "start", percent: null });
    const b = updateModelDownloads(a, "b", { file: "model.onnx", status: "progress", percent: 20 });
    expect(updateModelDownloads(b, "a", { file: "model.onnx", status: "done", percent: 100 }))
      .toEqual([{ modelId: "b", file: "model.onnx", percent: 20 }]);
    expect(updateModelDownloads(b, "a", { status: "reset" }))
      .toEqual([{ modelId: "b", file: "model.onnx", percent: 20 }]);
    expect(createCancelledProgress({ ...createInitialProgress(), modelDownloads: b }).modelDownloads).toEqual([]);
  });
});
