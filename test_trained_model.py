"""Run this file in PyCharm to try the trained hand-sign model."""

from argparse import Namespace
from pathlib import Path

from naruto_gestures.camera import run_camera
from naruto_gestures.model import predict_image

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT = PROJECT_ROOT / "models" / "kaggle-lucas-front-grid-v1" / "gestures.pt"
CAMERA = 0
THRESHOLD = 0.65
# Set to Path(r"C:\path\to\photo.jpg") to test a photo.
IMAGE = None


def main():
    if IMAGE is None:
        run_camera(Namespace(command="predict", checkpoint=CHECKPOINT,
                             camera=CAMERA, threshold=THRESHOLD))
    else:
        predict_image(IMAGE, CHECKPOINT, THRESHOLD)


if __name__ == "__main__":
    main()
