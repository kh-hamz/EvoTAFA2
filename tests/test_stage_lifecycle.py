"""Writer lifecycle checks, these records never authorize data or training."""

import importlib
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from edgefl.data.storage import read_json, write_json


class LifecycleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.gate = self.root / "gate.json"
        write_json(self.gate, {"kind": "writer_lifecycle_fixture_not_training_evidence"})

    def factory(self, phase):
        domains = {
            "b": "pipelines.phaseB.phase_b_common",
            "c": "client_data.storage",
            "d": "learning.storage",
            "e": "trust.storage",
            "f": "optimization.storage",
            "g": "experiments.storage",
        }
        module = importlib.import_module("edgefl." + domains[phase])
        config = SimpleNamespace(
            workspace=self.root,
            sha256="a" * 64,
            values={"output": "out_" + phase, "evidence_kind": "fixture"},
        )
        identity = {
            "dataset": "primary",
            "task": "binary",
            "fold": "fixture",
            "scenario": "near_iid",
            "variant": "strict",
        }
        if phase in ("b", "c"):
            arguments = (config, "fixture", "primary", {})
        elif phase == "g":
            arguments = (config, "fixture", {})
        else:
            arguments = (config, "fixture", identity, self.gate)
        return module, arguments

    @staticmethod
    def finish(stage, phase):
        if phase in ("b", "c"):
            return stage.finish({"kind": "writer_fixture"}, {})
        return stage.finish({"kind": "writer_fixture", "correctness": "FAIL"})

    @staticmethod
    def snapshot(directory):
        return {
            path.relative_to(directory).as_posix(): path.read_bytes()
            for path in directory.rglob("*")
            if path.is_file()
        }

    def test_second_finish_preserves_all_completed_bytes_and_no_self_reference(self):
        for phase in "bcdefg":
            with self.subTest(phase=phase):
                module, arguments = self.factory(phase)
                stage = module.Stage(*arguments)
                completion = self.finish(stage, phase)
                before = self.snapshot(stage.directory)
                for ref in read_json(completion)["artifacts"].values():
                    self.assertNotEqual((self.root / ref["path"]).resolve(), completion.resolve())
                with self.assertRaisesRegex(ValueError, "already finalized"):
                    self.finish(stage, phase)
                self.assertEqual(self.snapshot(stage.directory), before)

    def test_error_after_completion_does_not_rewrite_events_or_add_failure(self):
        for phase in "bcdefg":
            with self.subTest(phase=phase):
                module, arguments = self.factory(phase)
                with self.assertRaisesRegex(RuntimeError, "after publication"):
                    with module.stage(*arguments) as stage:
                        self.finish(stage, phase)
                        before = self.snapshot(stage.directory)
                        raise RuntimeError("after publication")
                self.assertEqual(self.snapshot(stage.directory), before)
                self.assertFalse((stage.directory / "failure.json").exists())

    def test_failed_marker_publication_stays_incomplete_and_cannot_retry_same_object(self):
        for phase in "bcdefg":
            with self.subTest(phase=phase):
                module, arguments = self.factory(phase)
                stage = module.Stage(*arguments)
                actual = module.write_json

                def failed(path, value):
                    if path.name == "completion.json":
                        raise OSError("injected publication interruption")
                    return actual(path, value)

                with (
                    patch.object(module, "write_json", side_effect=failed),
                    self.assertRaises(OSError),
                ):
                    self.finish(stage, phase)
                self.assertFalse((stage.directory / "completion.json").exists())
                with self.assertRaisesRegex(ValueError, "already finalized"):
                    self.finish(stage, phase)

    def test_concurrent_finalization_has_one_successful_publisher(self):
        for phase in "bcdefg":
            with self.subTest(phase=phase):
                module, arguments = self.factory(phase)
                stage = module.Stage(*arguments)
                barrier, outcomes, errors = threading.Barrier(2), [], []

                def publish():
                    barrier.wait()
                    try:
                        self.finish(stage, phase)
                    except ValueError:
                        outcomes.append("rejected")
                    except BaseException as exc:
                        errors.append(repr(exc))
                    else:
                        outcomes.append("complete")

                threads = [threading.Thread(target=publish) for _ in range(2)]
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join(timeout=10)
                    self.assertFalse(thread.is_alive())
                self.assertCountEqual(outcomes, ["complete", "rejected"])
                self.assertFalse(errors, errors)


if __name__ == "__main__":
    unittest.main()
