import assert from "node:assert/strict";
import test from "node:test";
import { allNodesOnWebGpu, compareOutputs } from "./bench-hockey-onnx.mjs";

test("GPU dispatches do not prove all operators ran on hardware WebGPU", () => {
  const result = {
    provider: "webgpu", strict: true, adapter: { isFallbackAdapter: false },
    gpuDispatches: 20, gpuSubmissions: 1,
    placementLog: ["All nodes placed on [WebGpuExecutionProvider]. Number of nodes: 20"],
  };
  assert.equal(allNodesOnWebGpu(result, "enabled"), true);
  assert.equal(allNodesOnWebGpu({ ...result, strict: false }, "enabled"), false);
  assert.equal(allNodesOnWebGpu({ ...result, placementLog: ["Node placements"] }, "enabled"), false);
  assert.equal(allNodesOnWebGpu({ ...result, adapter: { isFallbackAdapter: true } }, "enabled"), false);
});

test("provider parity checks tensor shape, finite values and numerical tolerance", () => {
  const tensor = (data, shape = [1, 2]) => ({ output: { data, shape, type: "float32" } });
  const expected = tensor([0, 100]);
  assert.equal(compareOutputs(expected, tensor([0.0005, 100.01])).pass, true);
  assert.equal(compareOutputs(expected, tensor([0, 100], [2, 1])).pass, false);
  const mismatches = compareOutputs(expected, tensor([NaN, 100.1]));
  assert.equal(mismatches.pass, false);
  assert.equal(mismatches.outputs.output.mismatches, 2);
});
