"""Draw the zodiac artwork around a detected hand seal."""

from functools import lru_cache
from math import hypot
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .labels import LABELS

SEAL_LABELS = frozenset(LABELS[:-1])
ARTWORK = Path(__file__).resolve().parents[1] / "assets" / "seal-rings"


@lru_cache(maxsize=len(SEAL_LABELS))
def _sprite(label):
    with Image.open(ARTWORK / f"{label}.png") as image:
        return image.convert("RGBA")


def draw_seal_rings(frame, detections, labels, score_font):
    if not detections:
        return frame
    canvas = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
    draw = ImageDraw.Draw(canvas)
    for (left, top, right, bottom), class_id, score in detections:
        # Size the transparent opening to accommodate both hands, including diagonal poses.
        size = min(max(112, round(1.4 * hypot(right - left, bottom - top))), *canvas.size)
        x = round((left + right) / 2 - size / 2)
        # The ring center is at y=268 on the 512 px artwork because of the top badge.
        y = round((top + bottom) / 2 - size * 268 / 512)
        x = max(0, min(x, canvas.width - size))
        y = max(0, min(y, canvas.height - size))
        sprite = _sprite(labels[class_id]).resize((size, size), Image.Resampling.LANCZOS)
        canvas.alpha_composite(sprite, (x, y))

        position = (x + round(size * 0.81), y + round(size * 0.12))
        caption = f"{score:.0%}"
        x1, y1, x2, y2 = draw.textbbox(position, caption, font=score_font, anchor="mm")
        draw.rounded_rectangle((x1 - 5, y1 - 3, x2 + 5, y2 + 3), radius=5,
                               fill="#151d29", outline="#927754")
        draw.text(position, caption, font=score_font, anchor="mm", fill="#f7ead2")
    return cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)
