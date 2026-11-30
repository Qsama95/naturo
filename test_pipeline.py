import csv
import tempfile
import unittest
from pathlib import Path

from naruto_gestures.dataset import load_public_split, split_dataset
from naruto_gestures.labels import LABELS


class DatasetTests(unittest.TestCase):
    def test_public_split_keeps_kaggle_holdout_and_its_variants_out_of_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifests = {
                "kaggle-pure": [
                    {"label": "rat", "upstream_split": "train", "relative_path": "train.jpg"},
                    {"label": "rat", "upstream_split": "test", "relative_path": "holdout.jpg"},
                    {"label": "zero", "upstream_split": "train", "relative_path": "zero.jpg"},
                ],
                "lucas-webcam": [
                    {"label": "rat", "upstream_split": "test", "relative_path": "camera.jpg"},
                ],
                "augmented-v1": [
                    {"label": "rat", "source": "kaggle-pure", "source_image": image,
                     "relative_path": f"aug-{image}", "usage": "train-only"}
                    for image in ("train.jpg", "holdout.jpg")
                ],
                "synthetic-front-grid-v1": [
                    {"label": "rat", "relative_path": f"{status}.png", "status": status}
                    for status in ("approved", "pending-review", "reject")
                ],
            }
            for source, rows in manifests.items():
                folder = root / source
                folder.mkdir()
                with (folder / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                for row in rows:
                    (folder / row["relative_path"]).touch()

            train, validation = load_public_split(root)
            self.assertEqual(validation, [(root / "kaggle-pure/holdout.jpg", 0)])
            self.assertEqual({(path.name, label) for path, label in train}, {
                ("train.jpg", 0), ("zero.jpg", 12), ("camera.jpg", 0), ("aug-train.jpg", 0),
            })
            without_augmented, _ = load_public_split(root, include_augmented=False)
            self.assertEqual({path.name for path, _ in without_augmented},
                             {"train.jpg", "zero.jpg", "camera.jpg"})
            with_front_grid, front_grid_validation = load_public_split(root, include_front_grid=True)
            self.assertEqual(with_front_grid, [*train, (root / "synthetic-front-grid-v1/approved.png", 0)])
            self.assertEqual(front_grid_validation, validation)

    def test_rejects_missing_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "rat.*none"):
                split_dataset(Path(directory), 42)

    def test_split_keeps_sessions_intact_and_has_every_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label in LABELS:
                for session in ("first", "second", "empty"):
                    folder = root / label / session
                    folder.mkdir(parents=True)
                    if session != "empty":
                        for name in ("01.jpg", "02.png"):
                            (folder / name).touch()
            train, validation = split_dataset(root, 42)
            self.assertEqual((train, validation), split_dataset(root, 42))
            self.assertEqual(len(train), 26)
            self.assertEqual(len(validation), 26)
            self.assertEqual({label for _, label in validation}, set(range(13)))
            self.assertTrue({p.parent for p, _ in train}.isdisjoint(p.parent for p, _ in validation))
