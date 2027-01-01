#!/usr/bin/env python3
"""Export checksum-pinned local checkpoints and compare raw FP32 tensors."""

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_yolo(weights, target, inputs):
    import torch
    from ultralytics import YOLO

    yolo = YOLO(str(weights))
    native = yolo.model.float().eval().fuse(verbose=False)
    head = native.model[-1]
    pre_topk = bool(getattr(head, "end2end", False))
    if pre_topk:
        # Preserve the trained one-to-one head, but leave selection to the caller.
        # The TopK-containing export needed CPU placement and changed raw row order.
        head.postprocess = lambda boxes_and_scores: boxes_and_scores
        head.export = True
    with torch.inference_mode():
        expected = native(inputs)
        if isinstance(expected, (list, tuple)):
            expected = expected[0]
    if pre_topk:
        torch.onnx.export(native, inputs, str(target), opset_version=17, dynamo=False,
                          input_names=["images"], output_names=["boxes_and_scores"])
    else:
        with TemporaryDirectory(dir=target.parent) as scratch:
            staged = Path(scratch) / weights.name
            staged.write_bytes(weights.read_bytes())
            product = Path(YOLO(str(staged)).export(
                format="onnx", imgsz=inputs.shape[-1], batch=1, opset=17, simplify=False,
                dynamic=False, half=False, nms=False, device="cpu",
            ))
            product.rename(target)
    return expected, {
        "architecture": native.yaml.get("yaml_file") or weights.name,
        "task": yolo.task,
        "classes": yolo.names,
        "outputVariant": "one-to-one boxes and scores before TopK" if pre_topk else "Ultralytics output without NMS",
        "parametersAfterFusion": sum(p.numel() for p in native.parameters()),
    }


def export_orientation(weights, target, inputs):
    import torch
    from torchvision.models import squeezenet1_1

    model = squeezenet1_1(weights=None, num_classes=8)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        expected = model(inputs)
    torch.onnx.export(model, inputs, str(target), opset_version=17, dynamo=False,
                      input_names=["images"], output_names=["logits"])
    return expected, {
        "architecture": "SqueezeNet 1.1",
        "task": "classify",
        "parameters": sum(p.numel() for p in model.parameters()),
    }


def inspect_graph(target):
    import onnx

    model = onnx.load(target)
    onnx.checker.check_model(model)
    return {
        "onnxBytes": target.stat().st_size,
        "onnxSha256": sha256(target),
        "opsets": {entry.domain or "ai.onnx": entry.version for entry in model.opset_import},
        "operators": dict(sorted(Counter(node.op_type for node in model.graph.node).items())),
    }


def osnet_parity(directory, target):
    import torch
    from torch import nn

    definition = directory / "osnet_ain.py"
    weights = directory / "osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth"
    if sha256(definition) != "a43b495866a4b1645cd134a30c3011592e8c6826ba4781955a135588cf46cd25":
        raise ValueError("Torchreid source checksum mismatch.")
    if sha256(weights) != "8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f":
        raise ValueError("OSNet native checkpoint checksum mismatch.")
    spec = importlib.util.spec_from_file_location("osnet_ain", definition)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model: nn.Module = module.osnet_ain_x1_0(num_classes=4101, pretrained=False).eval()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    inputs = torch.rand((2, 3, 256, 128), generator=torch.Generator().manual_seed(20270101))
    with torch.inference_mode():
        expected = model(inputs)
    return compare_native(inputs, expected, target)


def compare_native(inputs, native, target):
    import numpy as np
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(target), sess_options=options, providers=["CPUExecutionProvider"])
    outputs = session.run(None, {session.get_inputs()[0].name: inputs.numpy()})
    if len(outputs) != 1 or outputs[0].shape != tuple(native.shape):
        raise ValueError("Unexpected raw ONNX output contract.")
    expected = native.detach().numpy()
    observed = outputs[0]
    atol, rtol = 1e-3, 1e-4
    return {
        "inputShape": list(inputs.shape),
        "outputShape": list(expected.shape),
        "nativeParity": {
            "pass": bool(np.allclose(observed, expected, atol=atol, rtol=rtol)),
            "atol": atol, "rtol": rtol, "maxAbs": float(np.max(np.abs(expected - observed))),
        },
    }


def evaluate(model, directory):
    import torch

    weights = directory / model["checkpoint"]
    if sha256(weights) != model["sha256"]:
        raise ValueError("Checkpoint SHA-256 mismatch.")
    if weights.suffix == ".onnx":
        details = inspect_graph(weights)
        if model["id"] == "osnet-general-onnx":
            details.update(osnet_parity(directory, weights))
        return details
    target = directory / f'{model["id"]}.onnx'
    if target.exists():
        raise FileExistsError("The output ONNX already exists; use a fresh directory.")
    orientation = model["id"] == "hockeyorient"
    size = 224 if orientation else 640
    export = export_orientation if orientation else export_yolo
    generator = torch.Generator().manual_seed(20270101)
    inputs = torch.rand((1, 3, size, size), generator=generator)
    native, details = export(weights, target, inputs)
    return {**details, **inspect_graph(target), **compare_native(inputs, native, target)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True, help="External directory with verified checkpoints.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("models", nargs="+", help="Candidate IDs in the evaluation manifest.")
    args = parser.parse_args()
    import torch
    import ultralytics
    import onnx
    import onnxruntime

    torch.set_num_threads(2)
    manifest = Path(__file__).resolve().parents[1] / "evaluation" / "hockey-models.json"
    models = {model["id"]: model for model in json.loads(manifest.read_text())["models"]}
    if any(not models.get(model, {}).get("checkpoint") for model in args.models):
        parser.error("Every requested model must have a pinned checkpoint in the manifest.")
    results = {
        "torch": torch.__version__, "ultralytics": ultralytics.__version__,
        "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__, "models": {},
    }
    with args.out.open("x", encoding="utf-8") as report:
        for model in args.models:
            try:
                results["models"][model] = evaluate(models[model], args.directory.resolve())
            except (OSError, RuntimeError, ValueError, onnx.checker.ValidationError) as error:
                results["models"][model] = {"error": f"{type(error).__name__}: {error}"}
        json.dump(results, report, indent=2)
        report.write("\n")
    return int(any("error" in result or result.get("nativeParity", {}).get("pass") is False
                   for result in results["models"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
