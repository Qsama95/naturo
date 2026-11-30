import argparse
import math
from pathlib import Path

from .labels import LABELS


def main():
    parser = argparse.ArgumentParser(description="Train and export a Naruto hand-sign image classifier.")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="Save labeled RGB webcam images")
    collect.add_argument("label", choices=LABELS)
    collect.add_argument("--samples", type=int, default=60)
    collect.add_argument("--interval", type=float, default=0.25)
    train = commands.add_parser("train", help="Fine-tune MobileNetV3-Small")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=16)
    train.add_argument("--learning-rate", type=float, default=0.0003)
    train.add_argument("--seed", type=int, default=42)
    predict = commands.add_parser("predict", help="Run live webcam predictions")
    predict.add_argument("--image", type=Path, help="Classify one saved image without opening a camera")
    predict.add_argument("--threshold", type=float, default=0.65)
    export = commands.add_parser("export", help="Export and check ONNX for Unity")
    export.add_argument("--output", type=Path, default=Path("models/gestures.onnx"))
    for command in (collect, train):
        command.add_argument("--data", type=Path, default=Path("data"))
    for command in (collect, predict):
        command.add_argument("--camera", type=int, default=0)
    for command in (train, predict, export):
        command.add_argument("--checkpoint", type=Path, default=Path("models/gestures.pt"))
    args = parser.parse_args()
    if args.command == "collect" and (
        args.samples < 1 or not math.isfinite(args.interval) or args.interval <= 0
    ):
        parser.error("--samples and --interval must be positive")
    if args.command == "train" and (
        args.epochs < 1 or args.batch_size < 1
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("--epochs, --batch-size and --learning-rate must be positive")
    if args.command == "predict" and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    if args.command == "export" and args.output.suffix.lower() != ".onnx":
        parser.error("--output must end in .onnx")
    try:
        if args.command == "train":
            from .training import train as train_model

            train_model(args)
        elif args.command == "export":
            from .exporting import export_model

            export_model(args)
        elif args.command == "predict" and args.image is not None:
            from .model import predict_image

            predict_image(args.image, args.checkpoint, args.threshold)
        else:
            from .camera import run_camera

            run_camera(args)
    except (ValueError, OSError, ImportError, RuntimeError, AssertionError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
