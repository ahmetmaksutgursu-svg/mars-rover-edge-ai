import unittest

from app import config, sensor_logic


class TestSensorLogic(unittest.TestCase):
    def setUp(self):
        sensor_logic.reset_state()

    def test_ext_temp_first_measurement(self):
        decision = sensor_logic.evaluate_ext_temp(15.0, None)
        self.assertTrue(decision.should_send)
        self.assertIsNotNone(decision.compressed)
        self.assertIn("ilk ölçüm", "".join(decision.messages).lower())
        self.assertEqual(decision.rule, "ilk_olcum")

    def test_ext_temp_below_threshold_skipped(self):
        decision = sensor_logic.evaluate_ext_temp(17.9, 15.0)
        self.assertFalse(decision.should_send)
        self.assertIsNone(decision.compressed)
        self.assertTrue(any("[ATLANDI]" in m for m in decision.messages))

    def test_ext_temp_at_or_above_threshold_sent(self):
        decision_exact = sensor_logic.evaluate_ext_temp(18.0, 15.0)
        self.assertTrue(decision_exact.should_send)
        self.assertIsNotNone(decision_exact.compressed)

        decision_over = sensor_logic.evaluate_ext_temp(18.5, 15.0)
        self.assertTrue(decision_over.should_send)
        self.assertIsNotNone(decision_over.compressed)

    def test_methane_first_measurement(self):
        decision = sensor_logic.evaluate_methane(0.5, None)
        self.assertTrue(decision.should_send)
        self.assertIsNotNone(decision.compressed)

    def test_methane_below_threshold_skipped(self):
        decision = sensor_logic.evaluate_methane(5.4, 0.5)
        self.assertFalse(decision.should_send)
        self.assertIsNone(decision.compressed)

    def test_methane_at_or_above_threshold_sent(self):
        decision = sensor_logic.evaluate_methane(5.5, 0.5)
        self.assertTrue(decision.should_send)
        self.assertIsNotNone(decision.compressed)

    def test_organic_zero_skipped(self):
        decision = sensor_logic.evaluate_organic(0.0)
        self.assertFalse(decision.should_send)
        self.assertIsNone(decision.compressed)

    def test_organic_positive_critical_sent(self):
        decision = sensor_logic.evaluate_organic(0.01)
        self.assertTrue(decision.should_send)
        self.assertIsNotNone(decision.compressed)
        self.assertEqual(decision.priority, "Kritik")
        self.assertEqual(decision.action, "GÖNDER")

    def test_organic_does_not_claim_life_detection(self):
        decision = sensor_logic.evaluate_organic(0.01)
        text = " ".join(decision.messages).lower()
        self.assertNotIn("yaşam izi tespit edildi", text)
        self.assertIn("kesin bir yaşam kanıtı değildir", decision.rationale.lower())

    def test_priorities_follow_specification(self):
        self.assertEqual(sensor_logic.evaluate_int_temp(14.0).priority, "Kritik")
        self.assertEqual(sensor_logic.evaluate_organic(0.02).priority, "Kritik")
        self.assertEqual(sensor_logic.evaluate_methane(6.2, 0.9).priority, "Yüksek")
        self.assertEqual(sensor_logic.evaluate_ext_temp(-57.0, -63.0).priority, "Normal")
        self.assertEqual(sensor_logic.evaluate_ext_temp(-61.0, -63.0).priority, "Düşük")

    def test_delta_reference_ignores_suppressed_readings(self):
        first = sensor_logic.evaluate_ext_temp(-60.0, None)
        self.assertTrue(first.should_send)

        suppressed = sensor_logic.evaluate_ext_temp(-58.0, -60.0)
        self.assertFalse(suppressed.should_send)

        decision = sensor_logic.evaluate_ext_temp(-57.0, -60.0)
        self.assertTrue(decision.should_send)
        self.assertEqual(decision.rule, "esik_asildi")

    def test_int_temp_in_safe_range_skipped(self):
        for t in [-10.0, -5.0, 0.0, 7.5, 10.0]:
            decision = sensor_logic.evaluate_int_temp(t)
            self.assertFalse(decision.should_send, f"Sıcaklık {t} güvenli aralıkta ama gönderildi!")

    def test_int_temp_outside_safe_range_sent(self):
        decision_low = sensor_logic.evaluate_int_temp(-10.1)
        self.assertTrue(decision_low.should_send)
        self.assertIsNotNone(decision_low.compressed)

        decision_high = sensor_logic.evaluate_int_temp(10.1)
        self.assertTrue(decision_high.should_send)
        self.assertIsNotNone(decision_high.compressed)


if __name__ == "__main__":
    unittest.main()
