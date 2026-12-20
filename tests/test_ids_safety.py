"""Finite model boundaries reject invalid results before classification."""

import unittest

import numpy as np
import torch

from edgefl.ids.safety import checked_float32, checked_probabilities, checked_scores


class NumericalBoundaries(unittest.TestCase):
    def test_float32_conversion_checks_after_cast(self):
        self.assertEqual(checked_float32([0, 1.5], "prediction").dtype, np.float32)
        for value in (1e100, float("nan"), float("inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "Nonfinite float32 features: prediction"):
                    checked_float32([value], "prediction")

    def test_nonfinite_model_output_and_probabilities_are_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                tensor = torch.tensor([[0, value]])
                with self.assertRaisesRegex(ValueError, "Nonfinite model scores during prediction"):
                    checked_scores(tensor, "prediction")
                with self.assertRaisesRegex(
                    ValueError, "Nonfinite probabilities during prediction"
                ):
                    checked_probabilities(tensor, "prediction")

    def test_valid_outputs_preserve_values(self):
        scores = torch.tensor([[0.2, 0.8]])
        self.assertIs(checked_scores(scores, "prediction"), scores)
        self.assertIs(checked_probabilities(scores, "prediction"), scores)


if __name__ == "__main__":
    unittest.main()
