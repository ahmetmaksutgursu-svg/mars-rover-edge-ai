import unittest
from PIL import Image, ImageDraw

from app.local_vision import (
    CLASS_LABELS, HAS_PROVISION, LocalAnomalyDetector, NEW_FORMATION_LABEL,
)


class TestLocalVision(unittest.TestCase):
    def setUp(self):
        self.detector = LocalAnomalyDetector(min_contour_area=100)

    def test_availability(self):
        self.assertEqual(self.detector.is_available, HAS_PROVISION)
        self.assertIn("PROVISION AI", self.detector.status_text)

    def test_model_is_loaded_and_calibrated(self):
        if not self.detector.is_available:
            self.skipTest("provision_ai paketi bulunamadı.")
        self.assertIsNotNone(self.detector.model, self.detector.model_error)
        self.assertTrue(self.detector.model_active)
        self.assertGreater(self.detector.model.sicaklik, 1.0)
        self.assertIn("test_dogrulugu", self.detector.model_info)

    def test_single_anomaly_detection_with_synthetic_target(self):
        if not self.detector.is_available:
            self.skipTest("OpenCV/NumPy bulunamadı, test atlandı.")

        img = Image.new("RGB", (500, 500), color=(140, 50, 30))
        draw = ImageDraw.Draw(img)

        draw.rectangle([180, 180, 280, 280], fill=(255, 255, 255))

        detections = self.detector.detect_single_anomalies(img)
        self.assertGreater(len(detections), 0)

        det = detections[0]
        self.assertIn(det.label, CLASS_LABELS.values())
        self.assertGreater(det.confidence, 0)
        self.assertLessEqual(det.confidence, 100)
        self.assertGreater(len(det.justification), 20)
        self.assertGreaterEqual(det.xmin, 0)
        self.assertLessEqual(det.xmax, 1000)
        self.assertGreaterEqual(det.ymin, 0)
        self.assertLessEqual(det.ymax, 1000)
        self.assertLess(det.xmin, det.xmax)
        self.assertLess(det.ymin, det.ymax)

    def test_confidence_is_damped_on_out_of_distribution_input(self):
        if not self.detector.is_available or self.detector.model is None:
            self.skipTest("Model yüklü değil.")

        img = Image.new("RGB", (500, 500), color=(140, 50, 30))
        ImageDraw.Draw(img).rectangle([180, 180, 280, 280], fill=(255, 255, 255))

        detections = self.detector.detect_single_anomalies(img)
        self.assertGreater(len(detections), 0)
        self.assertLess(max(d.confidence for d in detections), 100)

    def test_dual_motion_detection_with_synthetic_change(self):
        if not self.detector.is_available:
            self.skipTest("OpenCV/NumPy bulunamadı, test atlandı.")

        img1 = Image.new("RGB", (400, 400), color=(120, 45, 25))

        img2 = img1.copy()
        draw = ImageDraw.Draw(img2)
        draw.rectangle([120, 120, 200, 200], fill=(240, 240, 240))

        detections = self.detector.detect_dual_changes(img1, img2)
        self.assertGreater(len(detections), 0)

        det = detections[0]
        self.assertIn(det.label, list(CLASS_LABELS.values()) + [NEW_FORMATION_LABEL])
        self.assertNotIn(det.label, ["GÖKYÜZÜ", "BOŞ ZEMİN"])
        self.assertGreaterEqual(det.confidence, 70)
        self.assertGreater(len(det.justification), 20)

    def test_dual_motion_no_change_returns_empty(self):
        if not self.detector.is_available:
            self.skipTest("OpenCV/NumPy bulunamadı, test atlandı.")

        img1 = Image.new("RGB", (300, 300), color=(100, 40, 20))
        img2 = img1.copy()

        detections = self.detector.detect_dual_changes(img1, img2)
        self.assertEqual(len(detections), 0)

    def test_broad_box_containing_reported_target_is_suppressed(self):
        dar = [{"kutu": (136, 120, 359, 195)}]
        genis = (80, 42, 479, 169)
        self.assertTrue(LocalAnomalyDetector._overlaps_any(genis, dar))

    def test_disjoint_boxes_are_not_suppressed(self):
        dar = [{"kutu": (10, 10, 60, 60)}]
        self.assertFalse(LocalAnomalyDetector._overlaps_any((300, 300, 400, 400), dar))

    def test_empty_or_none_inputs_safe(self):
        self.assertEqual(self.detector.detect_single_anomalies(None), [])
        self.assertEqual(self.detector.detect_dual_changes(None, None), [])


if __name__ == "__main__":
    unittest.main()
