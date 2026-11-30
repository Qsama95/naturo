"""Train the experimental whole-seal bounding-box model on Lucas photos."""

import csv
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image, ImageOps
from torch.nn.functional import smooth_l1_loss
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from naruto_gestures.labels import IMAGE_SIZE
from naruto_gestures.model import image_transform
from naruto_gestures.seal_detector import SealDetector, annotation_box, box_iou

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "sources" / "lucas-webcam"
CHECKPOINT = ROOT / "models" / "whole-seal-v1" / "detector.pt"
EPOCHS = 8
BATCH_SIZE = 32
SEED = 42


class SealBoxes(Dataset):
    def __init__(self, rows, *, augment=False):
        self.samples = []
        self.augment = augment
        self.transform = image_transform()
        self.jitter = transforms.ColorJitter(brightness=0.25, contrast=0.20)
        for row in rows:
            with Image.open(SOURCE / row["relative_path"]) as photo:
                image = ImageOps.exif_transpose(photo).convert("RGB")
                image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
            self.samples.append((image, annotation_box(row["upstream_annotation"])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image, box = self.samples[index]
        if self.augment:
            scale = random.uniform(0.68, 1.03)
            dx, dy = random.uniform(-0.14, 0.17), random.uniform(-0.14, 0.17)
            edge = IMAGE_SIZE
            image = image.transform(image.size, Image.Transform.AFFINE,
                                    (1 / scale, 0, -dx * edge / scale,
                                     0, 1 / scale, -dy * edge / scale),
                                    resample=Image.Resampling.BILINEAR, fillcolor=(110, 110, 110))
            box = tuple(max(0.0, min(1.0, value * scale + shift))
                        for value, shift in zip(box, (dx, dy, dx, dy), strict=True))
            if random.random() < 0.5:
                image = ImageOps.mirror(image)
                left, top, right, bottom = box
                box = 1 - right, top, 1 - left, bottom
            image = self.jitter(image)
        return self.transform(image), torch.tensor(box, dtype=torch.float32)


@torch.inference_mode()
def measure(model, samples):
    model.eval()
    overlaps = torch.cat([box_iou(model(images), target) for images, target in samples])
    return {"mean_iou": overlaps.mean().item(), "iou_at_least_0_5": (overlaps >= 0.5).float().mean().item()}


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with (SOURCE / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    training = DataLoader(SealBoxes([r for r in rows if r["upstream_split"] == "train"], augment=True),
                          batch_size=BATCH_SIZE, shuffle=True)
    validation = DataLoader(SealBoxes([r for r in rows if r["upstream_split"] == "val"]), batch_size=BATCH_SIZE)
    test = DataLoader(SealBoxes([r for r in rows if r["upstream_split"] == "test"]), batch_size=BATCH_SIZE)
    model = SealDetector(pretrained=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    best = {"mean_iou": -1}
    history = []
    print(f"Detector | training {len(training.dataset)} | validation {len(validation.dataset)} | test {len(test.dataset)}")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, target in training:
            optimizer.zero_grad()
            predicted = model(images)
            loss = smooth_l1_loss(predicted, target, beta=0.1) + (1 - box_iou(predicted, target)).mean()
            loss.backward()
            optimizer.step()
        metrics = {"epoch": epoch, **measure(model, validation)}
        history.append(metrics)
        print(f"Detector epoch {epoch}: mean IoU {metrics['mean_iou']:.1%}, IoU >= .50 {metrics['iou_at_least_0_5']:.1%}")
        if metrics["mean_iou"] > best["mean_iou"]:
            best = metrics
            with TemporaryDirectory(dir=CHECKPOINT.parent) as scratch:
                temporary = Path(scratch) / CHECKPOINT.name
                torch.save(model.state_dict(), temporary)
                temporary.replace(CHECKPOINT)
    model.load_state_dict(torch.load(CHECKPOINT, weights_only=True))
    report = {"epochs": history, "best": best, "test": measure(model, test),
              "train_images": len(training.dataset), "validation_images": len(validation.dataset),
              "test_images": len(test.dataset)}
    CHECKPOINT.with_suffix(".metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {CHECKPOINT} | test {report['test']}")


if __name__ == "__main__":
    main()
