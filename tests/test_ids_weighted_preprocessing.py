"""Repeated-group fitting preserves the expanded training population."""

import tempfile
import unittest
from pathlib import Path

from edgefl.client_data.preprocessing import PreprocessorTrainer, RunningStat


class WeightedPreprocessing(unittest.TestCase):
    def test_running_stats_match_expanded_observations(self):
        weighted, expanded = RunningStat(), RunningStat()
        for value, weight in ((1.0, 25), (4.5, 13), (None, 7), (8.0, 9)):
            weighted.observe(value, weight)
            for _ in range(weight):
                expanded.observe(value)
        self.assertEqual(weighted.count, expanded.count)
        self.assertEqual(weighted.missing, expanded.missing)
        self.assertEqual(weighted.minimum, expanded.minimum)
        self.assertEqual(weighted.maximum, expanded.maximum)
        self.assertAlmostEqual(weighted.mean, expanded.mean, places=12)
        self.assertAlmostEqual(weighted.variance, expanded.variance, places=12)

    def test_weighted_transformer_matches_expanded_population(self):
        names = ("signal", "protocol")
        kinds = {"signal": "numeric", "protocol": "categorical"}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weighted = PreprocessorTrainer(names, set(), set(), 2, root / "weighted.sqlite", kinds)
            expanded = PreprocessorTrainer(names, set(), set(), 2, root / "expanded.sqlite", kinds)
            try:
                for values, label, count in (
                    (("1", "tcp"), "Normal", 11),
                    (("4.5", "udp"), "Attack", 19),
                    (("", "tcp"), "Normal", 5),
                    (("8", "icmp"), "Attack", 3),
                ):
                    weighted.observe(values, label, count)
                    for _ in range(count):
                        expanded.observe(values, label)
                weighted_spec, expanded_spec = weighted.finish(), expanded.finish()
            finally:
                weighted.close()
                expanded.close()
        self.assertEqual(
            weighted_spec["fitting_observations"], expanded_spec["fitting_observations"]
        )
        self.assertEqual(weighted_spec["label_support"], expanded_spec["label_support"])
        for variant in ("base", "strict"):
            weighted_variant = weighted_spec["variants"][variant]
            expanded_variant = expanded_spec["variants"][variant]
            self.assertEqual(weighted_variant["categorical"], expanded_variant["categorical"])
            self.assertEqual(
                weighted_variant["output_features"], expanded_variant["output_features"]
            )
            for field in ("mean", "impute", "scale"):
                self.assertAlmostEqual(
                    weighted_variant["numeric"]["signal"][field],
                    expanded_variant["numeric"]["signal"][field],
                    places=12,
                )
            for field in ("observed", "missing", "minimum", "maximum"):
                self.assertEqual(
                    weighted_variant["numeric"]["signal"][field],
                    expanded_variant["numeric"]["signal"][field],
                )

    def test_invalid_weights_are_rejected_before_observation(self):
        with tempfile.TemporaryDirectory() as temporary:
            trainer = PreprocessorTrainer(
                ("signal",),
                set(),
                set(),
                2,
                Path(temporary) / "stats.sqlite",
                {"signal": "numeric"},
            )
            try:
                for weight in (0, -1, 0.5, True):
                    with self.subTest(weight=weight):
                        with self.assertRaisesRegex(ValueError, "positive integer"):
                            trainer.observe(("1",), "Normal", weight)
                        with self.assertRaisesRegex(ValueError, "positive integer"):
                            RunningStat().observe(1.0, weight)
                self.assertEqual(trainer.observations, 0)
                self.assertEqual(
                    trainer.db.execute("SELECT count(*) FROM categories").fetchone()[0], 0
                )
            finally:
                trainer.close()
