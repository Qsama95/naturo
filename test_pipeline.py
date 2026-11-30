import tempfile
import unittest
from pathlib import Path

from naruto_gestures.dataset import split_dataset
from naruto_gestures.labels import LABELS


class DatasetTests(unittest.TestCase):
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
