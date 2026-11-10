"""Configuration numbers reach libraries as the validated runtime types."""

import importlib
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

from edgefl.config import normalize_configuration_numbers
from edgefl.contracts.phase_g import ExperimentCase

ROOT = Path(__file__).resolve().parents[1]
LOADERS = {
    "a": ("config", "load_config"),
    "b": ("data.config", "load"),
    "c": ("client_data.config", "load"),
    "d": ("learning.config", "load"),
    "e": ("trust.config", "load"),
    "f": ("optimization.config", "load"),
    "g": ("experiments.config", "load"),
}


def integer_paths(value, prefix=()):
    if type(value) is int:
        yield prefix
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from integer_paths(item, (*prefix, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from integer_paths(item, (*prefix, index))


def floats(value):
    if type(value) is int:
        return float(value)
    if isinstance(value, dict):
        return {key: floats(item) for key, item in value.items()}
    if isinstance(value, list):
        return [floats(item) for item in value]
    return value


class ConfigurationNumberTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def test_all_phase_loaders_canonicalize_integral_values_including_nested_counts(self):
        for phase, (module, function) in LOADERS.items():
            with self.subTest(phase=phase):
                loader = getattr(importlib.import_module("edgefl." + module), function)
                source = ROOT / f"configs/phase_{phase}.json"
                raw = json.loads(source.read_text(encoding="utf-8"))
                expected = loader(source, ROOT)
                path = self.directory / f"phase_{phase}.json"
                path.write_text(json.dumps(floats(raw)), encoding="utf-8")
                actual = loader(path, ROOT)
                self.assertEqual(actual.sha256, expected.sha256)
                for keys in integer_paths(raw):
                    value = actual.values
                    for key in keys:
                        value = value[key]
                    self.assertIs(type(value), int, (phase, keys))

    def test_bool_fractional_and_nonfinite_counts_fail_at_each_configuration_boundary(self):
        fields = {
            "a": ("randomness", "matched_seeds", 0),
            "b": ("temporal_block_seconds",),
            "c": ("minimum_groups_per_client",),
            "d": ("threads",),
            "e": ("minimum_valid_clients",),
            "f": ("population_size",),
            "g": ("workers",),
        }
        for phase, (module, function) in LOADERS.items():
            loader = getattr(importlib.import_module("edgefl." + module), function)
            for invalid in (True, 1.5, float("nan"), float("inf"), -float("inf")):
                raw = json.loads((ROOT / f"configs/phase_{phase}.json").read_text(encoding="utf-8"))
                target = raw
                for key in fields[phase][:-1]:
                    target = target[key]
                target[fields[phase][-1]] = invalid
                path = self.directory / f"invalid_{phase}.json"
                path.write_text(json.dumps(raw, allow_nan=True), encoding="utf-8")
                with self.subTest(phase=phase, value=invalid), self.assertRaises(ValueError):
                    loader(path, ROOT)

    def test_integral_thread_count_reaches_actual_torch_configuration(self):
        from edgefl.learning.config import load
        from edgefl.learning.models import configure

        raw = json.loads((ROOT / "configs/phase_d.json").read_text(encoding="utf-8"))
        raw.update(threads=1.0, device="cpu")
        path = self.directory / "threads.json"
        path.write_text(json.dumps(raw), encoding="utf-8")
        configuration = load(path, ROOT)
        self.assertIs(type(configuration.values["threads"]), int)
        self.assertEqual(configure(configuration.values)["threads"], 1)

    def test_booleans_remain_booleans_and_numeric_values_are_preserved(self):
        value = normalize_configuration_numbers(
            {"enabled": True, "disabled": False, "count": 3.0, "rate": 0.25}
        )
        self.assertIs(value["enabled"], True)
        self.assertIs(value["disabled"], False)
        self.assertIs(type(value["count"]), int)
        self.assertEqual(value["rate"], 0.25)
        for invalid in (float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                normalize_configuration_numbers({"nested": [invalid]})

    def test_direct_experiment_records_reject_noninteger_counts_and_boolean_rates(self):
        base = ExperimentCase("binary", 11, "fedavg")
        for field in ("clients", "local_epochs", "activation_round", "population", "generations"):
            for value in (True, float(getattr(base, field))):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaisesRegex(ValueError, "integers"),
                ):
                    replace(base, **{field: value})
        for field in (
            "participation",
            "compromised_fraction",
            "label_fraction",
            "update_scale",
            "retention",
            "panel_fraction",
        ):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "booleans"):
                replace(base, **{field: True})

    def test_fixture_case_identity_survives_configuration_numeric_canonicalization(self):
        from edgefl.experiments.config import load
        from edgefl.experiments.matrix import compile_matrix, normalized

        base = normalized(ExperimentCase("binary", 11, "nsga2", fold="fold", clients=5))
        settings = json.loads((ROOT / "configs/phase_g.json").read_text(encoding="utf-8"))
        settings.update(evidence_kind="fixture", fixture_cases=[asdict(base)])
        path = self.directory / "fixture-cases.json"
        path.write_text(json.dumps(settings), encoding="utf-8")
        loaded = load(path, ROOT)
        matrix = compile_matrix(loaded.values)
        self.assertIn(base.case_id, matrix["cases"])
        self.assertEqual(matrix["cases"][base.case_id], asdict(base))
        integral_rates = {"participation": 1, "panel_fraction": 1, "update_scale": 5}
        equivalent = replace(base, **integral_rates)
        self.assertEqual(equivalent.case_id, base.case_id)


if __name__ == "__main__":
    unittest.main()
