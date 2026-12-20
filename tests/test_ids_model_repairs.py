"""Regression checks for weighting, named support and guarded predictions."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import TensorDataset

from edgefl.ids.contracts import DatasetProfile, read
from edgefl.ids.learning import ModelBundle, label_metrics, role_support, training_config
from edgefl.learning.training import train_epochs


class ModelRepairs(unittest.TestCase):
    def test_weighted_objective_and_legacy_default(self):
        model = torch.nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[1.0], [-1.0]]))
        data = TensorDataset(torch.tensor([[1.0], [2.0]]), torch.tensor([0, 1]))
        values = {"device": "cpu", "batch_size": 2}
        optimizer = torch.optim.SGD(model.parameters(), lr=0)
        expected = torch.nn.functional.cross_entropy(
            model(data.tensors[0]), data.tensors[1], weight=torch.tensor([1.0, 2.0])
        )
        weighted = train_epochs(
            model, data, optimizer, values, 11, "fixture", 1, 1, class_weights=[1.0, 2.0]
        )
        ordinary = train_epochs(model, data, optimizer, values, 11, "fixture", 1, 1)
        self.assertAlmostEqual(
            weighted["training_cross_entropy"], float(expected.detach()), places=6
        )
        self.assertGreater(weighted["training_cross_entropy"], ordinary["training_cross_entropy"])

    def test_config_rejects_invalid_weights(self):
        value = read(Path("configs/ids_training.json"))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            for weights in (
                {"MITM": 0},
                {"MITM": -1},
                {"MITM": True},
                {"MITM": 1e100},
                {"MITM": 1e-100},
                [],
            ):
                value["class_weights"] = weights
                path.write_text(json.dumps(value))
                with (
                    self.subTest(weights=weights),
                    self.assertRaisesRegex(ValueError, "Class weights"),
                ):
                    training_config(path)

    def test_posttransform_support_and_absent_class(self):
        profile = DatasetProfile(
            {
                "fields": {"x": "numeric"},
                "excluded_fields": [],
                "labels": ["Normal", "Attack", "Absent"],
            }
        )
        transformer = SimpleNamespace(transform=lambda fields, row: [float(row[0]) > 1])
        with sqlite3.connect(":memory:") as db:
            db.execute("CREATE TABLE observations(gid TEXT,label TEXT,features TEXT,role TEXT)")
            db.executemany(
                "INSERT INTO observations VALUES(?,?,?,?)",
                [
                    ("one", "Normal", '["0"]', "test"),
                    ("two", "Normal", '["1"]', "test"),
                    ("three", "Attack", '["2"]', "test"),
                ],
            )
            support = role_support(db, "test", profile, transformer)
        self.assertEqual(
            support["Normal"], {"rows": 2, "cleaned_groups": 2, "model_input_groups": 1}
        )
        report = label_metrics(
            {"confusion": [[2, 0, 0], [1, 0, 0], [0, 0, 0]]}, profile.values["labels"], support
        )
        self.assertIsNone(report["per_class"]["Absent"]["recall"])
        self.assertEqual(report["per_class"]["Attack"]["recall"], 0)
        self.assertEqual(report["per_class"]["Attack"]["precision"], 0)

    def prediction_bundle(self, vector, scores=None):
        bundle = ModelBundle.__new__(ModelBundle)
        bundle.profile = DatasetProfile({"fields": {"x": "numeric"}, "excluded_fields": []})
        bundle.value = {"labels": ["Normal", "Attack"]}
        bundle.transformer = SimpleNamespace(transform=lambda fields, row: [vector])
        bundle.model = lambda inputs: torch.tensor([[1.0, 2.0]]) if scores is None else scores
        return bundle

    def test_direct_prediction_success_and_overflow(self):
        result = self.prediction_bundle(0).predict(["0"])
        self.assertEqual(result["label"], "Attack")
        self.assertAlmostEqual(sum(result["probabilities"]), 1, places=6)
        with self.assertRaisesRegex(ValueError, "Nonfinite float32 features.*prediction"):
            self.prediction_bundle(1e100).predict(["1e100"])
        with self.assertRaisesRegex(ValueError, "Nonfinite model scores during prediction"):
            self.prediction_bundle(1, torch.tensor([[float("inf"), 0.0]])).predict(["1"])

    def test_direct_prediction_rejects_nonfinite_probability(self):
        with patch.object(
            torch.Tensor, "softmax", return_value=torch.tensor([[float("nan"), 1.0]])
        ):
            with self.assertRaisesRegex(ValueError, "Nonfinite probabilities during prediction"):
                self.prediction_bundle(0).predict(["0"])


if __name__ == "__main__":
    unittest.main()
