import tempfile
import unittest
from pathlib import Path

from app.telemetry_db import TelemetryDatabase


class TestTelemetryDatabase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_telemetry.db"
        self.db = TelemetryDatabase(self.db_path)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_log_and_query_sensor_reading(self):
        row_id = self.db.log_sensor_reading(
            sensor_name="Dış Sıcaklık",
            raw_value=25.4,
            unit="°C",
            delta_value=3.2,
            transmitted=True,
            compressed_bytes=142,
            summary_message="Sıcaklık 3C üstü farkla gönderildi",
        )
        self.assertGreater(row_id, 0)

        logs = self.db.get_recent_sensor_logs(limit=10)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["sensor_name"], "Dış Sıcaklık")
        self.assertEqual(logs[0]["raw_value"], 25.4)
        self.assertEqual(logs[0]["transmitted"], 1)

    def test_log_and_query_vision_analysis(self):
        row_id = self.db.log_vision_analysis(
            analysis_mode="TEKLİ_ANOMALİ",
            detection_count=2,
            transmitted=True,
            crop_bytes=4800,
            labels_summary="YENİ, BİYOLOJİK",
            top_confidence=92,
        )
        self.assertGreater(row_id, 0)

        stats = self.db.get_telemetry_stats()
        self.assertEqual(stats["total_vision_analyses"], 1)
        self.assertEqual(stats["vision_transmitted"], 1)

    def test_telemetry_stats_calculation(self):
        self.db.log_sensor_reading("Dış Sıcaklık", 20.0, "°C", None, True, 100)
        self.db.log_sensor_reading("Dış Sıcaklık", 21.0, "°C", 1.0, False, 0)
        self.db.log_sensor_reading("Atmosferik Metan", 0.6, "ppb", 0.1, False, 0)

        stats = self.db.get_telemetry_stats()
        self.assertEqual(stats["total_sensor_readings"], 3)
        self.assertEqual(stats["sensor_transmitted"], 1)
        self.assertEqual(stats["sensor_skipped"], 2)
        self.assertAlmostEqual(stats["sensor_savings_pct"], 66.7, places=1)

    def test_export_to_csv(self):
        self.db.log_sensor_reading("Organik Madde", 1.2, "%", None, True, 80, "Yaşam izi!")
        csv_path = Path(self.temp_dir.name) / "export_test.csv"

        count = self.db.export_sensor_logs_to_csv(csv_path)
        self.assertEqual(count, 1)
        self.assertTrue(csv_path.exists())
        content = csv_path.read_text(encoding="utf-8-sig")
        self.assertIn("Organik Madde", content)
        self.assertIn("EVET", content)


if __name__ == "__main__":
    unittest.main()
