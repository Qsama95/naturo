"""Run in PyCharm to test the two-stage seal detector and classifier."""

from argparse import Namespace
from pathlib import Path

from naruto_gestures.camera import run_camera
from naruto_gestures.model import predict_image
from naruto_gestures.seal_detector import SealCropper

OUTPUT = Path(__file__).resolve().parent / "models" / "whole-seal-v1"
CAMERA = 0
THRESHOLD = 0.65
# Set to Path(r"C:\path\to\photo.jpg") to use a photo instead of the camera.
IMAGE = None


def main():
    detector = SealCropper(OUTPUT / "detector.pt")
    checkpoint = OUTPUT / "gestures.pt"
    if IMAGE is None:
        run_camera(Namespace(command="predict", checkpoint=checkpoint, camera=CAMERA,
                             threshold=THRESHOLD), cropper=detector)
    else:
        predict_image(IMAGE, checkpoint, THRESHOLD, cropper=detector)


if __name__ == "__main__":
    main()
