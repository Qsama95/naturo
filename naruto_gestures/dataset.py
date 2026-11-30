import csv
import random

from .labels import LABELS

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def split_dataset(root, seed):
    """Assign entire recording sessions to one split, stratified by class."""
    rng = random.Random(seed)
    train, validation = [], []
    missing = []
    for index, label in enumerate(LABELS):
        folder = root / label
        sessions = []
        if folder.is_dir():
            for session in sorted(folder.iterdir()):
                if session.is_dir():
                    images = sorted(p for p in session.iterdir()
                                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                    if images:
                        sessions.append(images)
        if len(sessions) < 2:
            missing.append(label)
            continue
        rng.shuffle(sessions)
        held_out = max(1, len(sessions) // 5)
        for output, subset in ((validation, sessions[:held_out]), (train, sessions[held_out:])):
            output.extend((image, index) for session in subset for image in session)
    if missing:
        raise ValueError("Need at least two nonempty sessions for: " + ", ".join(missing))
    return train, validation


def _manifest_rows(folder):
    with (folder / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def load_public_split(root, *, include_augmented=True, include_front_grid=False):
    """Keep the original Kaggle holdout fixed while expanding the training set."""
    kaggle = root / "kaggle-pure"
    lucas = root / "lucas-webcam"
    train, validation = [], []
    kaggle_splits = {"train": train, "test": validation}
    for row in _manifest_rows(kaggle):
        label = "none" if row["label"] == "zero" else row["label"]
        kaggle_splits[row["upstream_split"]].append(
            (kaggle / row["relative_path"], LABELS.index(label))
        )
    for row in _manifest_rows(lucas):
        train.append((lucas / row["relative_path"], LABELS.index(row["label"])))

    if include_augmented:
        augmented = root / "augmented-v1"
        original_labels = dict(train)
        for row in _manifest_rows(augmented):
            source = root / row["source"] / row["source_image"]
            if row["usage"] == "train-only" and source in original_labels:
                label = LABELS.index(row["label"])
                if label != original_labels[source]:
                    raise ValueError(f"Augmentation label differs from its original: {source}")
                train.append((augmented / row["relative_path"], label))

    if include_front_grid:
        front_grid = root / "synthetic-front-grid-v1"
        approved = [
            (front_grid / row["relative_path"], LABELS.index(row["label"]))
            for row in _manifest_rows(front_grid)
            if row["status"] == "approved"
        ]
        if not approved:
            raise ValueError(f"No approved training images in {front_grid / 'manifest.csv'}")
        train.extend(approved)

    for path, _ in (*train, *validation):
        if not path.is_file():
            raise FileNotFoundError(f"Image listed in a manifest is missing: {path}")
    return train, validation


class GestureImages:
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image, ImageOps

        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                return self.transform(ImageOps.exif_transpose(image).convert("RGB")), label
        except OSError as error:
            raise ValueError(f"Could not decode {path}: {error}") from error
