"""Dependency mutation and operation-scope checks without editing project files."""

import importlib
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from edgefl.learning import storage as learning
from edgefl.runs import source_snapshot

ROOT = Path(__file__).resolve().parents[1]


class FingerprintTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copytree(
            ROOT / "src",
            self.root / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"),
        )
        for path in ROOT.glob("requirements*.lock"):
            shutil.copyfile(path, self.root / path.name)
        (self.root / "requirements-dev.lock").write_text("diagnostic-tool==1\n", encoding="utf-8")
        for relative in ("pyproject.toml", "docs/research_protocol.md", "scripts/edgefl.py"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, path)
        self.modules = {}
        for domain in ("data", "client_data", "learning", "trust", "optimization", "experiments"):
            module = importlib.import_module("edgefl." + domain + ".storage")
            self.modules[domain] = module
            mock = patch.object(
                module, "__file__", str(self.root / "src/edgefl" / domain / "storage.py")
            )
            mock.start()
            self.addCleanup(mock.stop)

    def test_foundation_records_all_dependency_locks(self):
        before = source_snapshot(self.root)
        paths = {item["path"] for item in before["files"]}
        self.assertLessEqual(
            {
                "requirements.lock",
                "requirements-phase-d.lock",
                "requirements-phase-f.lock",
                "requirements-dev.lock",
            },
            paths,
        )
        for name in ("requirements-phase-d.lock", "requirements-phase-f.lock"):
            path = self.root / name
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n# changed pin\n")
                self.assertNotEqual(source_snapshot(self.root)["sha256"], before["sha256"])
            finally:
                path.write_bytes(original)

    def test_learning_and_experiment_fingerprints_cover_shared_dependencies(self):
        d, g = (
            self.modules["learning"].implementation_hash,
            self.modules["experiments"].implementation_hash,
        )
        baseline = (d(), g())
        dependencies = (
            "src/edgefl/contracts/interfaces.py",
            "src/edgefl/contracts/records.py",
            "src/edgefl/config.py",
            "src/edgefl/reproducibility.py",
            "src/edgefl/stage_lifecycle.py",
            "src/edgefl/data/storage.py",
            "src/edgefl/client_data/storage.py",
            "src/edgefl/schemas/phase_d.schema.json",
            "src/edgefl/pipelines/phaseD/phase_d_cli.py",
            "requirements.lock",
            "requirements-phase-d.lock",
            "requirements-phase-f.lock",
            "requirements-dev.lock",
            "pyproject.toml",
            "docs/research_protocol.md",
            "scripts/edgefl.py",
        )
        for relative in dependencies:
            with self.subTest(dependency=relative):
                path = self.root / relative
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\n# dependency mutation\n")
                    self.assertNotEqual(d(), baseline[0])
                    self.assertNotEqual(g(), baseline[1])
                finally:
                    path.write_bytes(original)

    def test_data_fingerprints_bind_common_config_base_lock_and_protocol(self):
        def b():
            return self.modules["data"].implementation_hash("audit")

        def c():
            return self.modules["client_data"].implementation_hash("fit-preprocessing")

        baseline = (b(), c())
        for relative in ("src/edgefl/config.py", "requirements.lock", "docs/research_protocol.md"):
            path = self.root / relative
            original = path.read_bytes()
            try:
                path.write_bytes(original + b"\n# changed dependency\n")
                self.assertNotEqual(b(), baseline[0])
                self.assertNotEqual(c(), baseline[1])
            finally:
                path.write_bytes(original)

    def test_trust_and_search_inherit_learning_dependency_changes(self):
        e, f = (
            self.modules["trust"].implementation_hash,
            self.modules["optimization"].implementation_hash,
        )
        baseline = (e(), f())
        path = self.root / "src/edgefl/contracts/records.py"
        path.write_bytes(path.read_bytes() + b"\n# changed shared contract\n")
        self.assertNotEqual(e(), baseline[0])
        self.assertNotEqual(f(), baseline[1])

    def test_generated_outputs_are_not_implementation_dependencies(self):
        functions = (
            self.modules["learning"].implementation_hash,
            self.modules["experiments"].implementation_hash,
        )
        baseline = tuple(function() for function in functions)
        foundation = source_snapshot(self.root)["sha256"]
        for relative in ("data/rows.csv", "runs/checkpoint.pt", "reports/generated/result.json"):
            path = self.root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"generated output")
        self.assertEqual(tuple(function() for function in functions), baseline)
        self.assertEqual(source_snapshot(self.root)["sha256"], foundation)


class VerificationScopeTests(unittest.TestCase):
    def test_registry_context_is_shared_only_within_the_operation_and_workspace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            memo = {}
            context = learning.verification_context(memo, root)
            self.assertIs(learning.verification_context(memo, root), context)
            self.assertIsNot(learning.verification_context({}, root), context)
            self.assertIsNot(learning.verification_context(memo, root / "other"), context)

    def test_training_gate_key_binds_configuration_identity_and_reference_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = SimpleNamespace(workspace=root, sha256="d" * 64, c_hash="c" * 64)
            ref, identity = {"path": "gate.json", "sha256": "a" * 64}, {"task": "binary"}
            with patch.object(
                learning, "phase_c", side_effect=lambda cfg: SimpleNamespace(sha256=cfg.c_hash)
            ):
                key = learning.gate_cache_key(config, ref, identity, {})
                other = SimpleNamespace(workspace=root, sha256="e" * 64, c_hash="b" * 64)
                self.assertNotEqual(learning.gate_cache_key(other, ref, identity, {}), key)
                self.assertNotEqual(
                    learning.gate_cache_key(config, {**ref, "sha256": "f" * 64}, identity, {}), key
                )
                self.assertNotEqual(
                    learning.gate_cache_key(config, ref, {"task": "multiclass"}, {}), key
                )

    def test_cached_model_records_cannot_cross_phase_or_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root, path = Path(temporary), Path(temporary) / "completion.json"
            config = SimpleNamespace(workspace=root, sha256="a" * 64)
            for domain, phase in (("learning", "d"), ("trust", "e"), ("optimization", "f")):
                module = importlib.import_module("edgefl." + domain + ".storage")
                for version, digest in ((f"phase-{phase}.v1", "b" * 64), ("wrong-phase", "a" * 64)):
                    value = {
                        "schema_version": version,
                        "configuration_sha256": digest,
                        "stage": "fixture",
                    }
                    with (
                        self.subTest(domain=domain, version=version, digest=digest),
                        self.assertRaisesRegex(ValueError, "cached scope"),
                    ):
                        module.load_stage(config, path, memo={path.resolve(): value})


if __name__ == "__main__":
    unittest.main()
