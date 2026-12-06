"""Small behavioral checks for routing decisions and invalid model outputs."""
import math
import unittest

from metrics import INVALID, LABELS, classification_metrics, per_class_metrics, routing_curve, routing_metrics, select_threshold


class MetricsTests(unittest.TestCase):
    def test_invalid_output_is_wrong_and_keeps_all_five_classes(self):
        actual = LABELS.copy()
        predicted = LABELS.copy()
        predicted[-1] = INVALID
        result = classification_metrics(actual, predicted)
        self.assertEqual(result["accuracy"], 0.8)
        self.assertEqual(result["macro_f1"], 0.8)
        self.assertEqual(result["valid_rate"], 0.8)
        self.assertEqual(result["invalid_count"], 1)
        rows = {row["label"]: row for row in per_class_metrics(actual, predicted)}
        self.assertEqual(rows["student_loan"]["recall"], 0)
        self.assertEqual(rows["student_loan"]["support"], 1)

    def test_threshold_zero_never_accepts_invalid_output(self):
        result = routing_metrics([LABELS[0], LABELS[1]], [INVALID, LABELS[1]], [1.0, 0.0], 0.0)
        self.assertEqual(result["accepted"], 1)
        self.assertEqual(result["reviewed"], 1)
        self.assertEqual(result["errors"], 0)

    def test_selects_validation_coverage_and_uses_label_values(self):
        actual = [LABELS[0], LABELS[1], LABELS[2], LABELS[3]]
        predicted = [LABELS[0], LABELS[1], LABELS[0], INVALID]
        # Keeping the third example violates the zero-error requirement. The
        # first grid point above its score retains both correct examples.
        result = select_threshold(actual, predicted, [0.9, 0.8, 0.2, 1.0], target_error=0.0, min_accepted=2)
        self.assertTrue(result["eligible"])
        self.assertEqual(result["threshold"], 0.21)
        self.assertEqual(result["accepted"], 2)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(result["error_rate"], 0.0)

    def test_minimum_support_can_force_all_review(self):
        result = select_threshold([LABELS[0]], [LABELS[0]], [0.99], min_accepted=2)
        self.assertFalse(result["eligible"])
        self.assertIsNone(result["threshold"])
        self.assertEqual(result["accepted"], 0)
        self.assertEqual(result["reviewed"], 1)
        self.assertIsNone(result["error_rate"])
        self.assertIsNone(result["wilson95_low"])
        self.assertIsNone(result["wilson95_high"])

    def test_none_means_review_everything(self):
        result = routing_metrics(LABELS, LABELS, [1.0] * 5, None)
        self.assertEqual(result["accepted"], 0)
        self.assertIsNone(result["error_rate"])

    def test_wilson_zero_errors_is_not_zero_uncertainty(self):
        result = routing_metrics([LABELS[0]] * 100, [LABELS[0]] * 100, [0.9] * 100, 0.9)
        self.assertAlmostEqual(result["wilson95_low"], 0.0, places=12)
        self.assertAlmostEqual(result["wilson95_high"], 0.03699349820698568, places=12)

    def test_curve_has_frozen_grid_and_nonincreasing_coverage(self):
        curve = routing_curve(LABELS, LABELS, [0, 0.25, 0.5, 0.75, 1])
        self.assertEqual(len(curve), 101)
        self.assertEqual(curve[0]["threshold"], 0)
        self.assertEqual(curve[-1]["threshold"], 1)
        self.assertTrue(all(left["coverage"] >= right["coverage"] for left, right in zip(curve, curve[1:])))

    def test_bad_inputs_fail_instead_of_silently_changing_metrics(self):
        with self.assertRaises(ValueError):
            classification_metrics([LABELS[0]], ["unexpected response"])
        with self.assertRaises(ValueError):
            routing_metrics([LABELS[0]], [LABELS[0]], [math.nan], 0.5)
        with self.assertRaises(ValueError):
            routing_metrics([LABELS[0]], [LABELS[0]], [0.5], 1.01)
        with self.assertRaises(ValueError):
            classification_metrics([], [])


if __name__ == "__main__":
    unittest.main()
