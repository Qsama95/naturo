import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from collect_yolox_samples import CaptureGate, SessionWriter, adaptive_budget, pilot_score


class SealCollectionTests(unittest.TestCase):
    def test_adaptive_budget_keeps_more_samples_for_weaker_signs(self):
        for score, count in ((0.85, 16), (0.849, 30), (0.75, 30), (0.749, 55),
                             (0.65, 55), (0.649, 90), (0.0, 90)):
            with self.subTest(score=score):
                self.assertEqual(adaptive_budget(score, "goat"), count)
        self.assertEqual(adaptive_budget(0.88, "rat"), 75)
        self.assertEqual(adaptive_budget(0.60, "rat"), 90)

    def test_pilot_counts_wrong_and_below_threshold_as_zero(self):
        self.assertEqual(pilot_score(None, 0.65), 0.0)
        self.assertEqual(pilot_score(0.62, 0.65), 0.0)
        self.assertEqual(pilot_score(0.65, 0.65), 0.65)

    def test_waits_for_expected_seal_and_new_stable_view(self):
        first = np.zeros((8, 8), dtype=np.uint8)
        turned = np.full((8, 8), 60, dtype=np.uint8)
        gate = CaptureGate(interval=0.1)
        self.assertEqual(gate.update(first, 0.0, False, None), "waiting")
        self.assertEqual(gate.update(first, 0.1, True, 0.8), "hold")
        self.assertEqual(gate.update(first, 0.21, True, 0.8), "capture")
        gate.saved(0.21)
        self.assertEqual(gate.update(first, 0.35, True, 0.8), "change")
        self.assertEqual(gate.update(turned, 0.36, False, 0.35), "hold")
        self.assertEqual(gate.update(turned, 0.48, False, 0.35), "capture")

    def test_can_save_a_stable_missed_pose_with_manual_confirmation(self):
        first = np.zeros((8, 8), dtype=np.uint8)
        turned = np.full((8, 8), 60, dtype=np.uint8)
        gate = CaptureGate(interval=0.1)
        gate.update(first, 0.0, False, None)
        self.assertEqual(gate.update(first, 0.12, False, None, manual=True), "capture")
        gate.saved(0.12)
        self.assertEqual(gate.update(turned, 0.15, False, None, manual=True), "change")
        self.assertEqual(gate.update(turned, 0.25, False, None), "confirm")
        self.assertEqual(gate.update(turned, 0.27, False, None, manual=True), "capture")

    def test_stores_clean_frame_and_distinguishes_target_from_prediction(self):
        frame = np.full((32, 48, 3), (30, 60, 90), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with SessionWriter(root, ["snake", "pig"], 0.65) as session:
                session.save(frame, "snake", 1, "pig", 0.82, [3, 5, 15, 22], True)
                session.save(frame, "snake", 2, None, None, None, True)
            with (root / "manifest.csv").open(newline="", encoding="utf-8-sig") as file:
                first, second = list(csv.DictReader(file))
            self.assertEqual((first["target_label"], first["predicted_label"]), ("snake", "pig"))
            self.assertEqual(first["model_result"], "wrong")
            self.assertEqual(first["status"], "pending_review")
            self.assertEqual(second["model_result"], "miss")
            image = cv2.imread(str(root / first["image"]))
            np.testing.assert_allclose(image, frame, atol=2)
