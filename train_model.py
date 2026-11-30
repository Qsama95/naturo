"""Run in PyCharm to train on public photos and reviewed synthetic views."""

from argparse import Namespace
from pathlib import Path

from naruto_gestures.dataset import load_public_split
from naruto_gestures.training import train

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / "data" / "sources"
CHECKPOINT = PROJECT_ROOT / "models" / "kaggle-lucas-front-grid-v1" / "gestures.pt"

EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 0.0003
SEED = 42
USE_OFFLINE_AUGMENTATION = True
USE_FRONT_GRID = True


def main():
    split = load_public_split(
        DATA_ROOT,
        include_augmented=USE_OFFLINE_AUGMENTATION,
        include_front_grid=USE_FRONT_GRID,
    )
    config = Namespace(
        data=DATA_ROOT,
        checkpoint=CHECKPOINT,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        seed=SEED,
    )
    train(config, split=split)


if __name__ == "__main__":
    main()
