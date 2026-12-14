"""Unmocked report-parser tests with a small, explicitly mocked scope contract.

The positive parser fixture executes two miniature tests in a subprocess. It is
never used for learning acceptance. The full supervisor and post-suite smoke
establish validity against the actual, unmocked project test catalog.
"""

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from edgefl import software_evidence as evidence
from edgefl.data.storage import write_json


class AuthorityContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.required = ["__main__.Miniature.test_one", "__main__.Miniature.test_two"]
        self.runtime = {"cuda_available": False, "executable": sys.executable}
        for name, replacement in (
            ("ROOT", self.root),
            ("source_hash", lambda: "c" * 64),
            ("environment", lambda: self.runtime),
            ("modules", lambda phase: ["miniature"]),
            ("inventory", lambda phase, profile: {"required": self.required, "excluded": []}),
        ):
            mock = patch.object(evidence, name, replacement)
            mock.start()
            self.addCleanup(mock.stop)
        code = """import json, unittest, os
class Miniature(unittest.TestCase):
    def test_one(self): self.assertEqual(2 + 3, 5)
    def test_two(self): self.assertEqual(sorted([3, 1, 2]), [1, 2, 3])
class Result(unittest.TextTestResult):
    def __init__(self, *a, **k): super().__init__(*a, **k); self.ids=[]
    def addSuccess(self, test): self.ids.append(test.id()); super().addSuccess(test)
r=unittest.TextTestRunner(resultclass=Result).run(unittest.defaultTestLoader.loadTestsFromTestCase(Miniature))
print(json.dumps({'passed':r.ids,'tests':r.testsRun,'successful':r.wasSuccessful(),'pid':os.getpid()}))
raise SystemExit(not r.wasSuccessful())
"""
        worker = subprocess.Popen(
            [sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        stdout, stderr = worker.communicate()
        self.assertEqual(worker.returncode, 0, stderr)
        actual = json.loads(stdout)
        self.assertEqual(sorted(actual["passed"]), self.required)
        manifest = {
            "group": "d",
            "profile": "cpu",
            "required_test_ids": self.required,
            "source_sha256": "c" * 64,
            "environment": self.runtime,
        }
        self.manifest_path, self.result_path = (
            self.root / "manifest.json",
            self.root / "result.json",
        )
        write_json(self.manifest_path, manifest)
        self.result = {
            "manifest": evidence.reference(self.manifest_path),
            "pid": actual["pid"],
            "completed": True,
            "successful": actual["successful"],
            "source_sha256_before": "c" * 64,
            "source_sha256_after": "c" * 64,
            "environment_before": self.runtime,
            "environment_after": self.runtime,
            "executed_test_ids": actual["passed"],
            "passed_test_ids": actual["passed"],
            "failures": 0,
            "errors": 0,
            "skipped": 0,
        }
        write_json(self.result_path, self.result)
        self.report = {
            "schema_version": "phase-d.tests.v2",
            "evidence_kind": "completed_subprocess_regression",
            "successful": True,
            "suite_completed": True,
            "profile": "cpu",
            "modules": ["miniature"],
            "implementation_sha256": "a" * 64,
            "regression_sha256": "b" * 64,
            "source_sha256": "c" * 64,
            "environment": self.runtime,
            "required_test_ids": self.required,
            "excluded_test_ids": [],
            "executed_test_ids": actual["passed"],
            "passed_test_ids": actual["passed"],
            "tests": actual["tests"],
            "failures": 0,
            "errors": 0,
            "skipped": 0,
            "processes": [
                {
                    "group": "d",
                    "pid": actual["pid"],
                    "launcher_pid": worker.pid,
                    "command": [sys.executable, "-c", code],
                    "exit_code": worker.returncode,
                    "manifest": evidence.reference(self.manifest_path),
                    "result": evidence.reference(self.result_path),
                }
            ],
        }
        self.path = self.root / "report.json"

    def validate(self, report=None, **kwargs):
        write_json(self.path, self.report if report is None else report)
        return evidence.validate(
            self.path, "d", implementation_sha256="a" * 64, regression_sha256="b" * 64, **kwargs
        )

    def test_complete_miniature_execution_matches_its_parser_contract(self):
        self.assertEqual(self.validate()["tests"], 2)

    def test_missing_required_fields_and_one_test_claim_rejected(self):
        for key in (
            "suite_completed",
            "profile",
            "modules",
            "required_test_ids",
            "executed_test_ids",
            "passed_test_ids",
            "processes",
            "regression_sha256",
            "source_sha256",
            "environment",
        ):
            with self.subTest(key=key):
                value = copy.deepcopy(self.report)
                del value[key]
                with self.assertRaises(ValueError):
                    self.validate(value)
        value = copy.deepcopy(self.report)
        value.update(
            tests=1, executed_test_ids=self.required[:1], passed_test_ids=self.required[:1]
        )
        with self.assertRaises(ValueError):
            self.validate(value)

    def test_skips_failures_errors_and_incomplete_suite_rejected(self):
        for key, replacement in (
            ("skipped", 1),
            ("failures", 1),
            ("errors", 1),
            ("suite_completed", False),
            ("successful", False),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate({**self.report, key: replacement})

    def test_duplicate_or_substituted_identities_rejected(self):
        for key in ("required_test_ids", "executed_test_ids", "passed_test_ids"):
            for replacement in (
                [self.required[0]] * 2,
                [self.required[0], "unrelated.Test.test_other"],
            ):
                with self.subTest(key=key, replacement=replacement), self.assertRaises(ValueError):
                    self.validate({**self.report, key: replacement})

    def test_stale_source_tests_implementation_and_environment_rejected(self):
        for key in ("implementation_sha256", "regression_sha256", "source_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate({**self.report, key: "0" * 64})
        with self.assertRaisesRegex(ValueError, "environment"):
            self.validate({**self.report, "environment": {"changed": True}})

    def test_nonzero_exit_missing_result_and_wrong_pid_rejected(self):
        for key, replacement in (("exit_code", -1073741819), ("pid", 54321), ("result", None)):
            value = copy.deepcopy(self.report)
            value["processes"][0][key] = replacement
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(value)

    def test_rehashed_child_result_still_requires_complete_execution(self):
        for key, replacement in (
            ("completed", False),
            ("successful", False),
            ("skipped", 1),
            ("passed_test_ids", self.required[:1]),
            ("source_sha256_after", "d" * 64),
            ("environment_after", {"changed": True}),
        ):
            result = {**self.result, key: replacement}
            write_json(self.result_path, result)
            value = copy.deepcopy(self.report)
            value["processes"][0]["result"] = evidence.reference(self.result_path)
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.validate(value)

    def test_cpu_evidence_cannot_authorize_cuda(self):
        with self.assertRaisesRegex(ValueError, "CPU evidence"):
            self.validate(required_device="cuda")


class ProjectEvidenceTests(unittest.TestCase):
    def test_required_profiles_are_identity_based_and_exclude_cuda_explicitly(self):
        cpu = evidence.inventory("g", "cpu")
        full = evidence.inventory("g", "cpu+cuda")
        self.assertEqual(set(cpu["excluded"]), evidence.CUDA_TESTS)
        self.assertFalse(set(cpu["required"]) & set(cpu["excluded"]))
        self.assertEqual(set(cpu["required"]) | set(cpu["excluded"]), set(full["required"]))
        self.assertIn("test_phase_g_lineage", evidence.modules("g"))
        self.assertIn("test_software_evidence", evidence.modules("d"))

    def test_original_one_test_report_is_rejected_by_unmocked_learning_gate(self):
        from edgefl.learning.review import validate_scope
        from edgefl.learning.storage import implementation_hash

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "legacy.json"
            value = {
                "schema_version": "phase-d.tests.v1",
                "tests": 1,
                "skipped": 1,
                "successful": True,
                "failures": 0,
                "errors": 0,
                "implementation_sha256": implementation_hash(),
            }
            for skipped in (1, 0):
                value["skipped"] = skipped
                write_json(path, value)
                with (
                    self.subTest(skipped=skipped),
                    self.assertRaisesRegex(ValueError, "software evidence"),
                ):
                    validate_scope(SimpleNamespace(values={"device": "cpu"}), [], path)

    def test_production_rejects_synthetic_fixture_declarations(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.json"
            write_json(
                path,
                {
                    "schema_version": "phase-d.tests.v1",
                    "evidence_kind": "synthetic_validator_fixture",
                    "tests": 1,
                    "successful": True,
                    "failures": 0,
                    "errors": 0,
                    "skipped": 0,
                },
            )
            with self.assertRaises(ValueError):
                evidence.validate(path, "d")


if __name__ == "__main__":
    unittest.main()
