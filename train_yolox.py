"""Prepare COCO data and fine-tune the official YOLOX-Nano detector."""

import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from naruto_gestures.yolox_dataset import CATEGORIES, prepare_dataset

ROOT = Path(__file__).resolve().parent
TOOLCHAIN = ROOT / "models" / "yolox-toolchain"
YOLOX_REVISION = "6ddff4824372906469a7fae2dc3206c7aa4bbaee"
DATASET = ROOT / "data" / "yolox-coco-v1"
LUCAS_MANIFEST = ROOT / "data" / "sources" / "lucas-webcam" / "manifest.csv"


def load_experiment(source):
    source = source.resolve()
    nano = source / "exps" / "default" / "yolox_nano.py"
    if not nano.is_file():
        raise FileNotFoundError(nano)
    sys.path.insert(0, str(source))
    from yolox.exp import get_exp

    exp = get_exp(str(nano))
    exp.num_classes = len(CATEGORIES)
    return exp


def export_detector(exp, checkpoint, output):
    import numpy as np
    import onnx
    import onnxruntime as rt
    import torch

    model = exp.get_model().cpu().eval()
    # YOLOX stores the COCO evaluator's NumPy float64 AP values with the tensors.
    with torch.serialization.safe_globals([np.core.multiarray.scalar, np.dtype, type(np.dtype("float64"))]):
        trained = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(trained["model"])
    model.head.decode_in_inference = True
    sample = torch.from_numpy(
        np.random.default_rng(42).integers(0, 256, (1, 3, *exp.test_size)).astype(np.float32)
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / output.name
        torch.onnx.export(model, sample, str(temporary), opset_version=15,
                          input_names=["images"], output_names=["detections"])
        onnx.checker.check_model(str(temporary))
        session = rt.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        (actual,) = session.run(None, {"images": sample.numpy()})
        with torch.inference_mode():
            expected = model(sample).numpy()
        np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=1e-3)
        temporary.replace(output)
    metadata = {
        "labels": [category["name"] for category in CATEGORIES],
        "characters": [category["character"] for category in CATEGORIES],
        "input_shape": list(sample.shape),
        "input_preprocessing": "BGR float32 0..255, resize with aspect ratio, pad right/bottom with 114",
        "output_shape": list(actual.shape),
        "output_fields": ["center_x", "center_y", "width", "height", "objectness", "class_scores..."],
        "output_coordinates": "decoded pixels on padded input; multiply objectness by class score and apply NMS",
        "checkpoint": checkpoint.name,
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")


def train(args):
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise ValueError("This YOLOX trainer requires CUDA-enabled PyTorch. Use the YOLOX training environment.")
    source, data, weights, output = (path.resolve() for path in
                                     (args.source, args.dataset, args.weights, args.output))
    for path in (weights, data / "annotations/instances_train2017.json",
                 data / "annotations/instances_val2017.json"):
        if not path.is_file():
            raise FileNotFoundError(path)
    if output.exists():
        raise FileExistsError(f"Training output already exists: {output}")
    exp = load_experiment(source)
    from pycocotools.cocoeval import COCOeval
    import yolox.layers
    from yolox.utils import configure_module

    # Use standard COCO evaluation without compiling the optional C++ extension.
    yolox.layers.COCOeval_opt = COCOeval
    configure_module()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(4)

    exp.data_dir = str(data)
    exp.output_dir = str(output.parent)
    exp.max_epoch = args.epochs
    exp.warmup_epochs = min(5, args.epochs // 4)
    exp.no_aug_epochs = min(15, args.epochs // 5)
    exp.eval_interval = 1
    exp.data_num_workers = 0
    exp.flip_prob = 0.0  # Some signs depend on which hand is in front.
    exp.save_history_ckpt = False
    exp.basic_lr_per_img *= args.lr_scale
    if args.class_head_only or args.confidence_heads_only:
        original_get_model = exp.get_model
        trainable_heads = ("head.cls_preds.", "head.obj_preds.") if args.confidence_heads_only else (
            "head.cls_preds.",
        )

        def get_model(*args, **kwargs):
            model = original_get_model(*args, **kwargs)
            for name, parameter in model.named_parameters():
                parameter.requires_grad_(name.startswith(trainable_heads))
            # Restored weights already contain the reference BatchNorm statistics.
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.eval()
            return model

        exp.get_model = get_model
    trainer_args = argparse.Namespace(experiment_name=output.name, ckpt=str(weights),
                                      batch_size=args.batch_size, fp16=args.fp16,
                                      resume=False, cache=None, occupy=False, logger="tensorboard")
    exp.get_trainer(trainer_args).train()
    checkpoint = output / "best_ckpt.pth"
    if not checkpoint.is_file():
        checkpoint = output / "last_epoch_ckpt.pth"
    export_detector(exp, checkpoint, output / "seals.onnx")
    print(f"Exported and checked {output / 'seals.onnx'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="convert image manifests to COCO")
    prepare.add_argument("--dataset", type=Path, default=DATASET)
    prepare.add_argument("--lucas-manifest", type=Path, default=LUCAS_MANIFEST)
    prepare.add_argument("--no-lucas", action="store_true")
    prepare.add_argument("--manifest", type=Path, help="additional hand-labeled photos and background images")

    fit = commands.add_parser("train", help="fine-tune YOLOX-Nano and export its best checkpoint")
    fit.add_argument("--dataset", type=Path, default=DATASET)
    fit.add_argument("--source", type=Path, default=TOOLCHAIN / f"YOLOX-{YOLOX_REVISION}")
    fit.add_argument("--weights", type=Path, default=TOOLCHAIN / "yolox_nano.pth")
    fit.add_argument("--output", type=Path, default=ROOT / "models" / "yolox-seals-v1")
    fit.add_argument("--epochs", type=int, default=30)
    fit.add_argument("--batch-size", type=int, default=8)
    fit.add_argument("--lr-scale", type=float, default=1.0)
    head_mode = fit.add_mutually_exclusive_group()
    head_mode.add_argument("--class-head-only", action="store_true",
                           help="fine-tune only the classification output layers")
    head_mode.add_argument("--confidence-heads-only", action="store_true",
                           help="fine-tune class and objectness outputs while freezing box regression")
    fit.add_argument("--fp16", action="store_true")

    export = commands.add_parser("export", help="export a saved YOLOX checkpoint without retraining")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("--source", type=Path, default=TOOLCHAIN / f"YOLOX-{YOLOX_REVISION}")
    export.add_argument("--output", type=Path)

    args = parser.parse_args()
    try:
        if args.command == "prepare":
            if args.no_lucas and args.manifest is None:
                parser.error("--no-lucas requires --manifest")
            counts = prepare_dataset(args.dataset,
                                     lucas_manifest=None if args.no_lucas else args.lucas_manifest,
                                     manifest=args.manifest)
            for split, (images, backgrounds) in counts.items():
                print(f"{split}: {images} images, {backgrounds} background images")
            print(f"COCO dataset: {args.dataset.resolve()}")
        elif args.command == "train":
            if args.epochs < 1 or args.batch_size < 2:
                parser.error("--epochs must be positive and --batch-size must be at least 2")
            if not 0 < args.lr_scale < float("inf"):
                parser.error("--lr-scale must be finite and positive")
            train(args)
        else:
            import torch

            torch.set_num_threads(4)
            output = args.output or args.checkpoint.with_name("seals.onnx")
            export_detector(load_experiment(args.source), args.checkpoint, output)
            print(f"Exported and checked {output.resolve()}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
