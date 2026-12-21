import unittest
from PIL import Image

from app import config, image_pipeline


class TestImagePipeline(unittest.TestCase):
    def setUp(self):
        self.test_img = Image.new("RGB", (1000, 800), color=(200, 100, 50))

    def test_crop_with_padding_normal(self):
        box = image_pipeline.crop_with_padding(
            self.test_img,
            ymin=200, xmin=200, ymax=400, xmax=400,
            motion=False,
        )
        self.assertIsNotNone(box)
        xmin, ymin, xmax, ymax = box
        self.assertLess(xmin, 200)
        self.assertGreater(xmax, 400)
        self.assertGreaterEqual(xmin, 0)
        self.assertLessEqual(xmax, 1000)

    def test_crop_with_padding_degenerate(self):
        box = image_pipeline.crop_with_padding(self.test_img, 300, 300, 300, 300)
        self.assertIsNone(box)

    def test_advanced_image_compress_formats(self):
        webp_bytes, fmt = image_pipeline.advanced_image_compress(self.test_img, quality_level=30, image_format="WEBP")
        self.assertIn(fmt, ["WEBP", "JPEG"])
        self.assertGreater(len(webp_bytes), 0)

        jpeg_bytes, fmt_jpeg = image_pipeline.advanced_image_compress(self.test_img, quality_level=30, image_format="JPEG")
        self.assertEqual(fmt_jpeg, "JPEG")
        self.assertGreater(len(jpeg_bytes), 0)

    def test_make_transmission_preview(self):
        box = (100, 100, 500, 400)
        preview = image_pipeline.make_transmission_preview(self.test_img, box)
        self.assertIsNotNone(preview.compressed_bytes)
        self.assertGreater(len(preview.compressed_bytes), 0)
        self.assertIsNotNone(preview.display_image)
        self.assertGreaterEqual(preview.savings_pct, 0.0)
        self.assertIn(preview.format_used, ["WEBP", "JPEG"])


if __name__ == "__main__":
    unittest.main()
