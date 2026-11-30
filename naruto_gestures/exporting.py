import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch

from .labels import IMAGE_SIZE, LABELS
from .model import load_model


def export_model(args):
    model = load_model(args.checkpoint)
    shape = [1, 3, IMAGE_SIZE, IMAGE_SIZE]
    sample = torch.rand(shape, generator=torch.Generator().manual_seed(42))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "labels": LABELS,
        "input": {"name": "images", "shape": shape, "dtype": "float32",
                  "layout": "NCHW", "color": "RGB", "range": [0, 1],
                  "resize": "bilinear, full frame, no crop, no mirror"},
        "output": {"name": "logits", "shape": [1, len(LABELS)]},
        "opset": 15,
    }
    with TemporaryDirectory(dir=args.output.parent) as scratch:
        temporary = Path(scratch) / args.output.name
        with torch.inference_mode():
            expected = model(sample).numpy()
        torch.onnx.export(model, (sample,), str(temporary), input_names=["images"],
                          output_names=["logits"], opset_version=15, dynamo=False)
        onnx.checker.check_model(str(temporary))
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        actual, = session.run(["logits"], {"images": sample.numpy()})
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        del session
        metadata_path = temporary.with_suffix(".json")
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output)
        metadata_path.replace(args.output.with_suffix(".json"))
    print(f"ONNX checker and PyTorch parity passed: {args.output}")
