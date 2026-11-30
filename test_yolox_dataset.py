import csv
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from naruto_gestures.yolox_dataset import prepare_dataset


class YoloDatasetTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        for name in ("positive", "background", "validation", "test"):
            Image.new("RGB", (100, 80)).save(self.root / f"{name}.png")
        self.manifest = self.root / "manifest.csv"

    def write_manifest(self, validation_player):
        with self.manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("image", "split", "participant", "label", "box"))
            writer.writerows((
                ("positive.png", "train", "player-a", "rat", "0.5 0.5 0.5 0.5"),
                ("background.png", "train", "player-a", "none", ""),
                ("validation.png", "val", validation_player, "ox", "0.5 0.5 0.5 0.5"),
                ("test.png", "test", "player-c", "tiger", "0.5 0.5 0.5 0.5"),
            ))

    def test_exports_class_box_and_unannotated_background(self):
        self.write_manifest("player-b")
        result = self.root / "coco"
        prepare_dataset(result, manifest=self.manifest)
        train = json.loads((result / "annotations/instances_train2017.json").read_text())
        self.assertEqual(len(train["images"]), 2)
        self.assertEqual(len(train["categories"]), 12)
        self.assertEqual(train["categories"][0]["name"], "rat")
        self.assertEqual(train["categories"][0]["character"], "\u5b50")
        self.assertEqual(len(train["annotations"]), 1)
        self.assertEqual(train["annotations"][0]["bbox"], [25, 20, 50, 40])
        self.assertEqual(train["annotations"][0]["category_id"], 1)

    def test_rejects_participant_leakage_before_export(self):
        self.write_manifest("player-a")
        result = self.root / "coco"
        with self.assertRaisesRegex(ValueError, "player-a"):
            prepare_dataset(result, manifest=self.manifest)
        self.assertFalse(result.exists())
