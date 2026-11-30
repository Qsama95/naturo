"""Localize one complete two-hand seal in a frame."""

import math

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .model import image_transform


def annotation_box(annotation):
    boxes = []
    for line in annotation.splitlines():
        if line.strip():
            _, x, y, width, height = map(float, line.split())
            if width <= 0 or height <= 0 or not all(map(math.isfinite, (x, y, width, height))):
                raise ValueError(f"Invalid detection annotation: {line}")
            boxes.append((x - width / 2, y - height / 2, x + width / 2, y + height / 2))
    if not boxes:
        raise ValueError("Missing hand-seal bounding box")
    box = (max(0.0, min(b[0] for b in boxes)), max(0.0, min(b[1] for b in boxes)),
           min(1.0, max(b[2] for b in boxes)), min(1.0, max(b[3] for b in boxes)))
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError("Hand-seal box is outside the image")
    return box


def crop_seal(image, box):
    """Expand and center the crop around the whole seal, within the frame."""
    width, height = image.size
    left, top, right, bottom = (coordinate * extent for coordinate, extent
                                in zip(box, (width, height, width, height), strict=True))
    side = max(right - left, bottom - top) * 1.25
    crop_width, crop_height = min(width, math.ceil(side)), min(height, math.ceil(side))
    x = max(0, min(width - crop_width, round((left + right - crop_width) / 2)))
    y = max(0, min(height - crop_height, round((top + bottom - crop_height) / 2)))
    return image.crop((x, y, x + crop_width, y + crop_height))


def box_iou(prediction, target):
    lower = torch.maximum(prediction[..., :2], target[..., :2])
    upper = torch.minimum(prediction[..., 2:], target[..., 2:])
    intersection = (upper - lower).clamp_min(0).prod(dim=-1)
    predicted_area = (prediction[..., 2:] - prediction[..., :2]).prod(dim=-1)
    target_area = (target[..., 2:] - target[..., :2]).prod(dim=-1)
    return intersection / (predicted_area + target_area - intersection).clamp_min(1e-6)


class SealDetector(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.features = mobilenet_v3_small(weights=weights).features
        self.box_head = nn.Sequential(nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                      nn.Linear(576 * 9, 128), nn.Hardswish(), nn.Linear(128, 4))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def forward(self, images):
        features = self.features((images - self.mean) / self.std)
        first, second = self.box_head(features).sigmoid().chunk(2, dim=-1)
        return torch.cat((torch.minimum(first, second), torch.maximum(first, second)), dim=-1)


def load_detector(path):
    detector = SealDetector()
    detector.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return detector.eval()


class SealCropper:
    def __init__(self, checkpoint):
        self.detector = load_detector(checkpoint)
        self.transform = image_transform()

    @torch.inference_mode()
    def crop_batch(self, images):
        batch = torch.stack([self.transform(image) for image in images])
        boxes = self.detector(batch).tolist()
        return [crop_seal(image, box) for image, box in zip(images, boxes, strict=True)]

    def __call__(self, image):
        return self.crop_batch([image])[0]
