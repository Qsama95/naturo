import unittest

import numpy as np
from PIL import ImageFont

from naruto_gestures.seal_overlay import draw_seal_rings


class SealOverlayTests(unittest.TestCase):
    def test_selects_artwork_by_model_label_and_leaves_hand_center_visible(self):
        frame = np.full((300, 400, 3), (92, 82, 72), dtype=np.uint8)
        box = (157, 90, 243, 210)
        font = ImageFont.load_default()

        rat = draw_seal_rings(frame, [(box, 1, 0.81)], ["goat", "rat"], font)
        goat = draw_seal_rings(frame, [(box, 0, 0.81)], ["goat", "rat"], font)
        expected_rat = draw_seal_rings(frame, [(box, 0, 0.81)], ["rat"], font)

        np.testing.assert_array_equal(rat, expected_rat)
        self.assertFalse(np.array_equal(rat, goat))
        self.assertFalse(np.array_equal(rat, frame))
        np.testing.assert_array_equal(rat[140:160, 190:210], frame[140:160, 190:210])
        self.assertTrue(np.all(frame == (92, 82, 72)))

    def test_render_handles_a_detection_at_the_edge(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        actual = draw_seal_rings(frame, [((0, 0, 47, 81), 0, 0.78)], ["pig"], ImageFont.load_default())
        self.assertEqual(actual.shape, frame.shape)
        self.assertTrue(actual.any())
