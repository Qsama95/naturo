"""Train a classifier on the same detector crops used for live prediction."""

from argparse import Namespace
from itertools import batched
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps

from naruto_gestures.dataset import load_public_split
from naruto_gestures.labels import IMAGE_SIZE
from naruto_gestures.seal_detector import SealCropper
from naruto_gestures.training import train

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "sources"
OUTPUT = ROOT / "models" / "whole-seal-v1"
DETECTOR = OUTPUT / "detector.pt"
CHECKPOINT = OUTPUT / "gestures.pt"
EPOCHS = 5
BATCH_SIZE = 16
SEED = 42


def prepare_crops(rows, source, cache, cropper):
    processed = []
    for batch in batched(rows, 32):
        images = []
        for path, _ in batch:
            with Image.open(path) as photo:
                images.append(ImageOps.exif_transpose(photo).convert("RGB"))
        for (path, label), crop in zip(batch, cropper.crop_batch(images), strict=True):
            target = (cache / path.relative_to(source)).with_name(path.name + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            crop.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR).save(target)
            processed.append((target, label))
    return processed


def main():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    cropper = SealCropper(DETECTOR)
    train_rows, valid_rows = load_public_split(SOURCE, include_front_grid=True)
    with TemporaryDirectory(dir=OUTPUT, prefix="crops-") as scratch:
        cache = Path(scratch)
        print(f"Preparing detector crops for {len(train_rows)} training and {len(valid_rows)} validation images")
        split = (prepare_crops(train_rows, SOURCE, cache, cropper),
                 prepare_crops(valid_rows, SOURCE, cache, cropper))
        args = Namespace(data=cache, checkpoint=CHECKPOINT, epochs=EPOCHS, batch_size=BATCH_SIZE,
                         learning_rate=0.0003, seed=SEED)
        train(args, split=split)


if __name__ == "__main__":
    main()
