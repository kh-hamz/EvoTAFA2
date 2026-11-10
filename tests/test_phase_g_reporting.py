import unittest

from edgefl.experiments.reporting import assert_matched, paired, statistics_summary


class ReportingTests(unittest.TestCase):
    def test_hand_calculated_paired_interval_and_missing_seeds(self):
        a = dict(zip((11, 22, 33, 44, 55), (1.0, 2.0, 3.0, 4.0, 5.0)))
        b = dict.fromkeys(a, 0.0)
        result = paired(a, b)
        self.assertEqual(result["mean"], 3.0)
        self.assertAlmostEqual(result["sample_std"], 1.5811388300841898)
        self.assertAlmostEqual(result["ci95"][0], 1.0367568385, places=7)
        self.assertTrue(result["complete_five_seeds"])
        small = paired({11: 0.2}, {11: 0.1, 22: 0.3})
        self.assertIsNone(small["ci95"])
        self.assertEqual(small["missing_seeds"], [22, 33, 44, 55])
        with self.assertRaises(ValueError):
            statistics_summary([float("nan")])

    def test_matching_exceptions_are_explicit(self):
        a = {
            "matching": dict.fromkeys(
                ("data", "membership", "initialization", "panel", "schedule", "attack"), "a"
            )
        }
        b = {"matching": {**a["matching"], "data": "different", "initialization": "different"}}
        with self.assertRaises(ValueError):
            assert_matched(a, b)
        assert_matched(a, b, feature_study=True)
        b["matching"]["membership"] = "other"
        with self.assertRaises(ValueError):
            assert_matched(a, b, feature_study=True)
