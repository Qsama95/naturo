import unittest

from PIL import Image
from naruto_gestures.seal_detector import annotation_box, crop_seal


class SealGeometryTests(unittest.TestCase):
    def test_detector_uses_one_box_for_all_annotations(self):
        box = annotation_box("2 0.25 0.50 0.30 0.40\n2 0.75 0.50 0.30 0.40")
        for actual, expected in zip(box, (0.10, 0.30, 0.90, 0.70), strict=True):
            self.assertAlmostEqual(actual, expected)
        crop = crop_seal(Image.new("RGB", (200, 100)), box)
        self.assertEqual(crop.size, (200, 100))

    def test_square_crop_keeps_edge_of_seal_and_rejects_empty_boxes(self):
        photo = Image.new("RGB", (200, 100))
        photo.putpixel((2, 50), (255, 0, 0))
        cropped = crop_seal(photo, (0.0, 0.4, 0.1, 0.6))
        self.assertEqual(cropped.width, cropped.height)
        self.assertGreater(cropped.getchannel("R").getextrema()[1], 0)
        with self.assertRaises(ValueError):
            annotation_box("")
