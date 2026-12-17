"""Stage 4 publication, recovery and independent reload regressions."""

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from edgefl.ids.contracts import read
from edgefl.ids.learning import ModelBundle, checkpoint_score, train, training_config
from edgefl.ids.preparation import write
from tests.test_ids import StandaloneIDS as Fixture


class Stage4(unittest.TestCase):
    def test_streamed_test_matches_materialized_report(self):
        self.build()
        from edgefl.ids.learning import evaluate
        from scripts.check_ids_test_report import verify

        expected = read(self.root / "evaluation/test-report.json")
        actual = evaluate(
            self.root,
            self.root / "model/bundle.json",
            self.root / "split/split.json",
            self.root / "streamed",
            streaming=True,
        )
        for key in ("confusion", "macro_f1", "accuracy", "normal_sources", "per_class"):
            self.assertEqual(actual[key], expected[key], key)
        self.assertEqual(
            verify(self.root, self.root / "streamed/test-report.json")["status"], "PASS"
        )
        self.assertFalse(list((self.root / "streamed").glob("*.npy")))

    def test_independent_heldout_report_reconciliation(self):
        self.build()
        from scripts.check_ids_test_report import verify

        path = self.root / "evaluation/test-report.json"
        self.assertEqual(verify(self.root, path)["status"], "PASS")
        report = read(path)
        original_macro = report["macro_f1"]
        report["macro_f1"] += 0.01
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "aggregate metric"):
            verify(self.root, path)
        report["macro_f1"] = original_macro
        report["per_class"][report["labels"][0]]["recall"] += 0.01
        path.write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "class metric"):
            verify(self.root, path)

    def test_completed_array_cache_reuses_exact_values_and_rejects_tampering(self):
        self.build()
        from edgefl.ids.array_cache import publish

        cache = publish(self.root, self.root / "model", self.root / "split/split.json")
        output = self.root / "cached-model"
        result = train(
            self.root,
            self.root / "split/split.json",
            self.root / "config.json",
            output,
            array_cache=cache,
        )
        self.assertIsNotNone(result["array_cache"])
        self.assertEqual(read(output / "history.json"), read(self.root / "model/history.json"))
        with (self.root / "model/train.y.npy").open("r+b") as stream:
            stream.seek(-8, 2)
            stream.write(b"BADVALUE")
        with self.assertRaises(ValueError):
            train(
                self.root,
                self.root / "split/split.json",
                self.root / "config.json",
                self.root / "bad-cache",
                array_cache=cache,
            )

    def test_atomic_overwrite_retries_transient_windows_denial(self):
        destination = self.root / "atomic.json"
        write(destination, {"value": 1})
        import os

        real_replace = os.replace
        failures = []

        def transient(source, target):
            if not failures:
                failures.append(True)
                raise PermissionError("temporary sharing violation")
            return real_replace(source, target)

        with patch("edgefl.ids.preparation.os.replace", side_effect=transient):
            write(destination, {"value": 2}, overwrite=True)
        self.assertEqual(read(destination), {"value": 2})

    def test_locked_progress_does_not_discard_training(self):
        self.build()
        from edgefl.ids import learning

        real_write = learning.write
        denied = []

        def sometimes_locked(path, value, **kwargs):
            if path.name == "progress.json" and not denied:
                denied.append(True)
                raise PermissionError("reader has progress open")
            return real_write(path, value, **kwargs)

        output = self.root / "locked-progress"
        with patch.object(learning, "write", side_effect=sometimes_locked):
            train(self.root, self.root / "split/split.json", self.root / "config.json", output)
        self.assertEqual(read(output / "progress.json")["status"], "COMPLETE")
        self.assertIn("progress_write_warning", read(output / "progress.json"))

    def setUp(self):
        fixture = Fixture()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.root = fixture.root

    def build(self):
        self.fixture.test_split_training_and_reload()
        return self.root / "model/bundle.json"

    def test_fresh_process_verifies_selected_checkpoint(self):
        bundle = self.build()
        script = Path(__file__).resolve().parents[1] / "scripts/check_ids_bundle.py"
        result = subprocess.run(
            [sys.executable, str(script), "--workspace", str(self.root), "--bundle", str(bundle)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(read(bundle.parent / "bundle-verification.json")["reload_fixture_checked"])

    def test_tampered_history_and_wrong_selected_epoch_fail(self):
        path = self.build()
        value = read(path)
        value["selected_epoch"] = 2
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "selected epoch"):
            ModelBundle(self.root, path)
        value["selected_epoch"] = 1
        path.write_text(json.dumps(value))
        (path.parent / "history.json").write_text("[]")
        with self.assertRaises(ValueError):
            ModelBundle(self.root, path)

    def test_existing_attempt_is_immutable(self):
        self.build()
        progress = self.root / "model/progress.json"
        before = progress.read_bytes()
        with self.assertRaises(FileExistsError):
            train(
                self.root,
                self.root / "split/split.json",
                self.root / "config.json",
                self.root / "model",
            )
        self.assertEqual(progress.read_bytes(), before)

    def test_conversion_failure_records_phase_and_releases_maps(self):
        self.build()
        output = self.root / "interrupted"
        with patch(
            "edgefl.ids.learning.checked_float32", side_effect=ValueError("conversion failed")
        ):
            with self.assertRaisesRegex(ValueError, "conversion failed"):
                train(self.root, self.root / "split/split.json", self.root / "config.json", output)
        state = read(output / "progress.json")
        self.assertEqual(state["status"], "FAILED")
        self.assertEqual(state["phase"], "preparing_arrays")
        self.assertEqual(state["completed_rows"], 0)
        self.assertFalse((output / "bundle.json").exists())
        # Windows refuses removal while a memory map is still open.
        for path in output.glob("*.npy"):
            path.unlink()

    def test_failed_array_preparation_can_be_rebuilt_but_completed_model_cannot(self):
        self.build()
        output = self.root / "retry"
        with patch(
            "edgefl.ids.learning.checked_float32", side_effect=ValueError("conversion failed")
        ):
            with self.assertRaises(ValueError):
                train(self.root, self.root / "split/split.json", self.root / "config.json", output)
        with patch("psutil.pid_exists", return_value=False):
            result = train(
                self.root,
                self.root / "split/split.json",
                self.root / "config.json",
                output,
                retry_incomplete=True,
            )
        self.assertEqual(result["selected_epoch"], 1)
        self.assertEqual(read(output / "progress.json")["status"], "COMPLETE")
        self.assertTrue(list(output.glob("failure-*.json")))
        with self.assertRaisesRegex(ValueError, "Retry requires"):
            train(
                self.root,
                self.root / "split/split.json",
                self.root / "config.json",
                output,
                retry_incomplete=True,
            )

    def test_selection_prioritizes_macro_f1_then_fpr_then_earlier_epoch(self):
        candidates = [
            ({"macro_f1": 0.8, "benign_fpr": 0.1}, 1),
            ({"macro_f1": 0.9, "benign_fpr": 0.2}, 2),
            ({"macro_f1": 0.9, "benign_fpr": 0.1}, 3),
            ({"macro_f1": 0.9, "benign_fpr": 0.1}, 4),
        ]
        self.assertEqual(max(candidates, key=lambda item: checkpoint_score(*item))[1], 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA fixture requires a device")
    def test_cuda_training_reload(self):
        self.build()
        config = training_config(self.root / "config.json")
        config["device"] = "cuda"
        (self.root / "cuda.json").write_text(json.dumps(config))
        value = train(
            self.root,
            self.root / "split/split.json",
            self.root / "cuda.json",
            self.root / "cuda-model",
        )
        self.assertEqual(value["config"]["device"], "cuda")
        self.assertTrue(
            ModelBundle(self.root, self.root / "cuda-model/bundle.json").predict(["1", "tcp"])[
                "probabilities"
            ]
        )


if __name__ == "__main__":
    unittest.main()
