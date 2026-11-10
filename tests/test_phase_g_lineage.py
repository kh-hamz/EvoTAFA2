"""G authority-boundary regressions, separate from synthetic training fixtures."""

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from edgefl.contracts.phase_g import VERSION, ExperimentCase
from edgefl.data.storage import read_json, write_json
from edgefl.experiments.config import load
from edgefl.experiments.lineage import CONTRACTS, shape
from edgefl.experiments.review import accepted_subject, review_subject
from edgefl.experiments.storage import implementation_hash, load_stage, reference
from edgefl.pipelines.phaseG.phase_g_compile import execute as compile_experiments
from edgefl.pipelines.phaseG.phase_g_preflight import execute as preflight_experiments

ROOT = Path(__file__).resolve().parents[1]


class LineageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(dir=ROOT / "runs")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.case = asdict(ExperimentCase("binary", 11, "fedavg"))
        value = read_json(ROOT / "configs/phase_g.json")
        value.update(
            output=self.root.relative_to(ROOT).as_posix() + "/g",
            evidence_kind="fixture",
            fixture_cases=[self.case],
        )
        self.path = self.root / "g.json"
        write_json(self.path, value)
        self.config = load(self.path, ROOT)

    def skeleton(self, stage):
        """Structural input only, never published as passing software evidence."""
        contract = CONTRACTS[stage]
        return {
            "stage": stage,
            "inputs": dict.fromkeys(contract.required, {}),
            "options": {},
            "artifacts": dict.fromkeys(contract.artifacts, {}),
            "summary": dict.fromkeys(contract.summary),
            "identity": {
                "dataset": "primary",
                "task": "binary",
                "fold": "protocol_a",
                "scenario": "dirichlet_moderate",
                "variant": "strict",
            }
            if contract.scoped
            else None,
            "gate": {"path": "gate.json", "sha256": "0" * 64} if contract.scoped else None,
        }

    def test_each_stage_rejects_missing_required_roles_and_payloads(self):
        for stage, contract in CONTRACTS.items():
            value = self.skeleton(stage)
            shape(value)
            for group, keys in (
                ("inputs", contract.required),
                ("artifacts", contract.artifacts),
                ("summary", contract.summary),
            ):
                for key in keys:
                    with self.subTest(stage=stage, group=group, key=key):
                        changed = {
                            **value,
                            group: {k: v for k, v in value[group].items() if k != key},
                        }
                        with self.assertRaises(ValueError):
                            shape(changed)
            with self.subTest(stage=stage, extra="unknown_dependency"):
                with self.assertRaises(ValueError):
                    shape({**value, "inputs": {**value["inputs"], "unknown_dependency": {}}})

    def test_unknown_stages_and_invalid_mapping_types_rejected(self):
        with self.assertRaises(ValueError):
            shape({"stage": "invented-stage"})
        value = self.skeleton("run-experiment")
        for group in ("inputs", "options", "artifacts", "summary"):
            with self.subTest(group=group), self.assertRaises(ValueError):
                shape({**value, group: []})
        for key in ("identity", "gate"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                shape({**value, key: None})

    def test_reported_empty_run_cannot_be_loaded_or_reviewed(self):
        value = {
            "schema_version": VERSION,
            "status": "complete",
            "stage": "run-experiment",
            "configuration_sha256": self.config.sha256,
            "implementation_sha256": implementation_hash(),
            "evidence_kind": "fixture",
            "identity": None,
            "gate": None,
            "inputs": {},
            "options": {},
            "artifacts": {},
            "summary": {"correctness": "PASS"},
        }
        forged = self.root / "renamed-run.json"
        write_json(forged, value)
        with self.assertRaisesRegex(ValueError, "dependencies"):
            load_stage(self.config, forged)
        with self.assertRaises(ValueError):
            review_subject(
                self.config, forged, "acceptable", "This forged record must be rejected."
            )
        review = self.root / "forged-review.json"
        value.update(
            stage="review-experiment",
            inputs={"subject": reference(ROOT, forged)},
            summary={
                "subject_stage": "run-experiment",
                "decision": {
                    "disposition": "acceptable",
                    "rationale": "Forged review",
                    "limitations": "",
                },
            },
        )
        write_json(review, value)
        with self.assertRaises(ValueError):
            accepted_subject(self.config, review)

    def test_global_compile_and_shared_parent_dag_need_no_training_gate(self):
        matrix = compile_experiments(self.config)
        record = load_stage(self.config, matrix)
        self.assertIsNone(record["identity"])
        self.assertIsNone(record["gate"])
        renamed = matrix.parent / "renamed-matrix.json"
        write_json(renamed, record)
        bindings = self.root / "bindings.json"
        write_json(bindings, {})
        first = preflight_experiments(self.config, renamed, bindings)
        second = preflight_experiments(self.config, renamed, bindings)
        memo = {}
        for path in (first, second):
            result = load_stage(self.config, path, "preflight-experiments", memo=memo)
            self.assertEqual(result["summary"]["status"], "BLOCKED")

    def test_renamed_wrong_stage_parent_is_rejected_by_role(self):
        matrix = compile_experiments(self.config)
        renamed = matrix.parent / "not-called-completion.json"
        write_json(renamed, read_json(matrix))
        value = self.skeleton("run-experiment")
        value.update(
            schema_version=VERSION,
            status="complete",
            evidence_kind="fixture",
            configuration_sha256=self.config.sha256,
            implementation_sha256=implementation_hash(),
        )
        directory = self.root / "forged"
        directory.mkdir()
        for name in value["artifacts"]:
            path = directory / name
            write_json(
                path,
                {"schema_version": "phase-g.round-index.v1", "rounds": {}}
                if name == "round_index.json"
                else {},
            )
            value["artifacts"][name] = reference(ROOT, path)
        value["inputs"] = {"prepared": reference(ROOT, renamed)}
        value["gate"] = reference(ROOT, renamed)
        value["summary"].update(
            completed_steps=0, final_checkpoint=value["artifacts"]["runtime.json"]
        )
        path = directory / "run.json"
        write_json(path, value)
        with self.assertRaisesRegex(ValueError, "stage mismatch"):
            load_stage(self.config, path)

    def test_rehashed_compiler_summary_tampering_rejected(self):
        matrix = compile_experiments(self.config)
        value = read_json(matrix)
        value["summary"]["unique_cases"] += 1
        write_json(matrix, value)
        with self.assertRaisesRegex(ValueError, "summary mismatch"):
            load_stage(self.config, matrix)

    def test_shared_memo_cannot_hide_configuration_or_kind_mismatch(self):
        matrix = compile_experiments(self.config)
        memo = {}
        load_stage(self.config, matrix, memo=memo)
        value = self.config.values
        value["output"] += "-other"
        write_json(self.path, value)
        other = load(self.path, ROOT)
        with self.assertRaisesRegex(ValueError, "Stale experiment"):
            load_stage(other, matrix, memo=memo)
        value["evidence_kind"] = "research"
        value["fixture_cases"] = []
        write_json(self.path, value)
        research = load(self.path, ROOT)
        with self.assertRaisesRegex(ValueError, "Stale experiment"):
            load_stage(research, matrix, memo=memo)


if __name__ == "__main__":
    unittest.main()
