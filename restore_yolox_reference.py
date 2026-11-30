"""Initialize a twelve-class YOLOX checkpoint from the reference ONNX."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from torch import nn

from naruto_gestures.yolox_dataset import CATEGORIES
from train_yolox import ROOT, TOOLCHAIN, YOLOX_REVISION, load_experiment

REFERENCE = ROOT / "models" / "yolox-benchmark" / "yolox_nano.onnx"
LABELS = ROOT.parent / "naruto-coding" / "setting" / "labels.csv"
OUTPUT = TOOLCHAIN / "reference-twelve-class.pth"


@torch.no_grad()
def restore(onnx_path, labels_path, source, output):
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        original_characters = [row[1] for row in csv.reader(stream)][1:]
    indexes = [original_characters.index(category["character"]) for category in CATEGORIES]
    experiment = load_experiment(source)
    graph = onnx.load(str(onnx_path)).graph
    experiment.num_classes = graph.output[0].type.tensor_type.shape.dim[-1].dim_value - 5
    if max(indexes) >= experiment.num_classes:
        raise ValueError("A requested reference label is outside the ONNX class outputs")
    model = experiment.get_model().eval()
    model.head.decode_in_inference = False

    modules = dict(model.named_modules())
    order = []
    handles = [
        layer.register_forward_hook(lambda _layer, _args, _out, name=name: order.append(name))
        for name, layer in modules.items() if isinstance(layer, nn.Conv2d)
    ]
    input_shape = (1, 3, *experiment.test_size)
    try:
        model(torch.zeros(input_shape))
    finally:
        for handle in handles:
            handle.remove()
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    conv_nodes = [node for node in graph.node if node.op_type == "Conv"]
    for name, node in zip(order, conv_nodes, strict=True):
        weight_name, bias_name = node.input[1:]
        layer = modules[name]
        weight = numpy_helper.to_array(initializers[weight_name]).copy()
        bias = numpy_helper.to_array(initializers[bias_name]).copy()
        if weight.shape != tuple(layer.weight.shape) or (
            not weight_name.isdigit() and weight_name != f"{name}.weight"
        ):
            raise ValueError(f"Reference convolution does not match {name}")
        layer.weight.copy_(torch.from_numpy(weight))
        if layer.bias is not None:
            layer.bias.copy_(torch.from_numpy(bias))
        else:
            # The ONNX export folded the BatchNorm into this convolution.
            parent = name.rsplit(".", 1)[0]
            norm = modules[f"{parent}.bn"]
            norm.running_mean.zero_()
            norm.running_var.fill_(1)
            norm.weight.fill_((1 + norm.eps) ** 0.5)
            norm.bias.copy_(torch.from_numpy(bias))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    rng = np.random.default_rng(42)
    max_error = 0.0
    for image in (np.zeros(input_shape, dtype=np.float32),
                  rng.uniform(0, 255, input_shape).astype(np.float32)):
        (expected,) = session.run(None, {input_name: image})
        actual = model(torch.from_numpy(image)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
        max_error = max(max_error, float(np.max(np.abs(actual - expected))))

    state = model.state_dict()
    for level in range(len(model.head.cls_preds)):
        for suffix in ("weight", "bias"):
            key = f"head.cls_preds.{level}.{suffix}"
            state[key] = state[key][indexes].clone()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / output.name
        torch.save({"model": state}, temporary)
        temporary.replace(output)
    print(json.dumps({"checkpoint": str(output), "max_raw_output_difference": max_error,
                      "reference_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=REFERENCE)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--source", type=Path, default=TOOLCHAIN / f"YOLOX-{YOLOX_REVISION}")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(4)
    restore(args.onnx, args.labels, args.source, args.output)


if __name__ == "__main__":
    main()
