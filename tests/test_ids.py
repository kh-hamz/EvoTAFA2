"""Standalone handoff, grouped roles, train-only fitting and bundle integration."""

import copy
import csv
import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from edgefl.ids.contracts import DatasetProfile, read, reference, validate_manifest
from edgefl.ids.preparation import split, validate_preparation, write


class StandaloneIDS(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        profile = {
            "schema_version": "ids.profile.v1",
            "dataset_version": "fixture-v1",
            "fields": {"signal": "numeric", "protocol": "categorical", "target": "categorical"},
            "labels": ["Normal", "Attack"],
            "benign_label": "Normal",
            "label_field": "target",
            "binary_label_field": None,
            "aliases": {},
            "excluded_fields": ["target"],
            "numeric_rules": {},
            "extraction": "fixture.signal.v1",
            "preparation": "manual",
        }
        write(self.root / "profile.json", profile)
        self.profile = DatasetProfile.load(self.root / "profile.json")
        sources = []
        for i, label in enumerate(profile["labels"]):
            path = self.root / f"source{i}.csv"
            path.write_text(f"signal,target\n{i},{label}\n")
            sources.append(
                {**reference(self.root, path), "capture_id": f"capture{i}", "expected_label": label}
            )
        manifest = {
            "schema_version": "1.0",
            "dataset_version": "fixture-v1",
            "label_aliases": {},
            "sources": sources,
            "exclusions": [],
            "eligibility_audit": "audit.md",
            "preparation": {
                "stage": "standalone_csv_preparation",
                "execution": "manual",
                "status": "planned",
            },
        }
        write(self.root / "manifest.json", manifest)
        shard = self.root / "prepared.csv"
        with shard.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["source_sha256", "record", "capture_id", "label", "signal", "protocol"])
            for i, source in enumerate(sources):
                for n in range(1, 101):
                    out.writerow(
                        [
                            source["sha256"],
                            n,
                            source["capture_id"],
                            source["expected_label"],
                            str(i * 1000 + n),
                            "tcp" if n % 2 else "udp",
                        ]
                    )
        preparation = {
            "schema_version": "ids.preparation.v1",
            "execution": "manual",
            "status": "complete",
            "manifest": reference(self.root, self.root / "manifest.json"),
            "profile": reference(self.root, self.root / "profile.json"),
            "cleaning_policy": {
                "version": "fixture-v1",
                "numeric": "Use finite numbers within profile domains.",
                "categorical": "Preserve trimmed values.",
                "missing": "Use empty cells.",
                "zeros": "Preserve valid zeros.",
                "excluded_fields": ["target"],
                "row_exclusion": "Exclude rows with no usable predictor.",
                "duplicates": "Retain for grouped splitting.",
                "review": "Compare source samples.",
                "failure_descriptions": {
                    "unavailable": "Empty measurement; mark missing.",
                    "nonfinite": "Nonfinite number; mark missing.",
                    "malformed_numeric": "Invalid numeric text; mark missing.",
                    "invalid_integer": "Fractional integer field; mark missing.",
                    "outside_domain": "Outside allowed range; mark missing.",
                    "no_usable_retained_predictor": "All predictors missing; exclude row.",
                },
            },
            "shards": [reference(self.root, shard)],
            "counts": {
                s["capture_id"]: {
                    "input": 100,
                    "retained": 100,
                    "excluded": {},
                    "invalid_cells": {},
                }
                for s in sources
            },
        }
        write(self.root / "prepared.json", preparation)
        self.prepared = self.root / "prepared.json"

    def test_manifest_and_handoff(self):
        self.assertEqual(
            len(validate_manifest(self.root, self.root / "manifest.json", self.profile)["sources"]),
            2,
        )
        self.assertEqual(validate_preparation(self.root, self.prepared)["rows"], 200)
        value = read(self.root / "manifest.json")
        value["sources"][1]["capture_id"] = value["sources"][0]["capture_id"]
        (self.root / "manifest.json").write_text(json.dumps(value))
        with self.assertRaises(ValueError) as raised:
            validate_manifest(self.root, self.root / "manifest.json", self.profile)
        for text in (
            "Duplicate source identity: capture_id",
            "capture0",
            "source0.csv",
            "source1.csv",
            "sources[0]",
            "sources[1]",
        ):
            self.assertIn(text, str(raised.exception))

    def test_policy_requires_concise_rules_and_failure_descriptions(self):
        from edgefl.ids.contracts import load_preparation

        original = read(self.prepared)
        changes = [
            ("version", None, "cleaning_policy.version"),
            ("numeric", "   ", "cleaning_policy.numeric"),
            ("missing", "x" * 241, "cleaning_policy.missing"),
            ("zeros", 1, "cleaning_policy.zeros"),
            ("failure_descriptions", {}, "cleaning_policy.failure_descriptions.unavailable"),
        ]
        for field, value, location in changes:
            with self.subTest(field=field):
                record = copy.deepcopy(original)
                if value is None:
                    record["cleaning_policy"].pop(field)
                else:
                    record["cleaning_policy"][field] = value
                self.prepared.write_text(json.dumps(record))
                with self.assertRaisesRegex(ValueError, location):
                    load_preparation(self.root, self.prepared)
        for description in ("", "   ", "x" * 161):
            record = copy.deepcopy(original)
            record["cleaning_policy"]["failure_descriptions"]["unavailable"] = description
            self.prepared.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, "failure_descriptions.unavailable"):
                load_preparation(self.root, self.prepared)
        record = copy.deepcopy(original)
        record["cleaning_policy"]["excluded_fields"] = []
        self.prepared.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "excluded_fields differ"):
            load_preparation(self.root, self.prepared)

    def test_validation_reports_save_success_and_described_failure(self):
        from edgefl.cli import main

        success = self.root / "pass.json"
        failure = self.root / "fail.json"
        command = [
            "--workspace",
            str(self.root),
            "validate-ids-preparation",
            "--prepared",
            "prepared.json",
            "--report",
        ]
        with patch("sys.stdout", new=io.StringIO()):
            self.assertEqual(main([*command, "pass.json"]), 0)
        self.assertEqual(read(success)["status"], "PASS")
        original = read(self.prepared)
        original["cleaning_policy"].pop("numeric")
        self.prepared.write_text(json.dumps(original))
        with patch("sys.stderr", new=io.StringIO()) as stderr:
            self.assertEqual(main([*command, "fail.json"]), 2)
        saved = read(failure)
        self.assertEqual(saved["status"], "FAIL")
        self.assertEqual(saved["error_type"], "ValueError")
        self.assertIn("cleaning_policy.numeric", saved["description"])
        self.assertEqual(json.loads(stderr.getvalue())["error"], saved["description"])
        with patch("sys.stderr", new=io.StringIO()):
            self.assertEqual(main([*command, "fail.json"]), 2)
        self.assertEqual(read(failure), saved)

    def test_invalid_counts_have_actionable_descriptions(self):
        original = read(self.prepared)
        original["counts"]["capture0"]["retained"] = 99
        self.prepared.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "capture0; retained declared 99, observed 100"):
            validate_preparation(self.root, self.prepared)

    def test_interrupted_index_closes_database_before_temporary_cleanup(self):
        from edgefl.ids import preparation

        original_observations = preparation.observations
        original_temporary_directory = tempfile.TemporaryDirectory
        directories = []

        def temporary_directory():
            directory = original_temporary_directory(dir=self.root)
            directories.append(Path(directory.name))
            return directory

        for interruption in (KeyboardInterrupt, SystemExit):
            with self.subTest(interruption=interruption.__name__):

                def interrupted(*args):
                    yield next(original_observations(*args))
                    raise interruption("interrupted during indexing")

                with (
                    patch.object(preparation, "observations", interrupted),
                    patch.object(tempfile, "TemporaryDirectory", temporary_directory),
                ):
                    with self.assertRaisesRegex(interruption, "interrupted during indexing"):
                        validate_preparation(self.root, self.prepared)
                self.assertFalse(directories[-1].exists())

    def test_split_training_and_reload(self):
        from edgefl.ids.learning import ModelBundle, evaluate, train

        first = split(self.root, self.prepared, self.root / "split", 11)
        second = split(self.root, self.prepared, self.root / "repeat", 11)
        self.assertEqual(first["counts"], second["counts"])
        self.assertAlmostEqual(first["ratios"]["train"], 0.56)
        changed = split(
            self.root,
            self.prepared,
            self.root / "changed",
            11,
            {
                "client_pool": 0.6,
                "trusted": 0.1,
                "selection_validation": 0.1,
                "test": 0.2,
                "local_validation_fraction": 0.2,
            },
        )
        self.assertAlmostEqual(changed["ratios"]["train"], 0.48)
        self.assertNotEqual(first["counts"], changed["counts"])
        for role in first["counts"]:
            self.assertEqual(set(first["counts"][role]), {"Normal", "Attack"})
        with closing(sqlite3.connect(self.root / "split/membership.sqlite")) as db:
            self.assertEqual(
                db.execute(
                    "SELECT count(*) FROM (SELECT gid FROM observations GROUP BY gid HAVING count(DISTINCT role)>1)"
                ).fetchone()[0],
                0,
            )
            expected_fit = db.execute(
                "SELECT count(*) FROM observations WHERE role='train'"
            ).fetchone()[0]
        config = {
            "schema_version": "ids.training.v1",
            "device": "cpu",
            "threads": 1,
            "seed": 11,
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 1,
        }
        write(self.root / "config.json", config)
        from edgefl.ids.preprocessing import fit

        fit(self.root, self.root / "split/split.json", self.root / "split/preprocessing")
        bundle = train(
            self.root,
            self.root / "split/split.json",
            self.root / "config.json",
            self.root / "model",
        )
        self.assertEqual(
            read(self.root / "model/transformer.json")["fitting_observations"], expected_fit
        )
        self.assertEqual(bundle["labels"], ["Normal", "Attack"])
        loaded = ModelBundle(self.root, self.root / "model/bundle.json")
        self.assertEqual(
            loaded.predict(["1", "tcp"]),
            ModelBundle(self.root, self.root / "model/bundle.json").predict(["1", "tcp"]),
        )
        self.assertFalse((self.root / "model/test.x.npy").exists())
        report = evaluate(
            self.root,
            self.root / "model/bundle.json",
            self.root / "split/split.json",
            self.root / "evaluation",
        )
        self.assertEqual(report["observations"], sum(first["counts"]["test"].values()))
        self.assertIn("capture0", report["normal_sources"])
        self.assertEqual(report["per_class"]["Attack"]["rows"], first["counts"]["test"]["Attack"])
        self.assertGreater(report["per_class"]["Attack"]["model_input_groups"], 0)
        config["class_weights"] = {"Attack": 2.0}
        write(self.root / "weighted.json", config)
        train(
            self.root,
            self.root / "split/split.json",
            self.root / "weighted.json",
            self.root / "weighted-model",
        )
        from edgefl.ids.comparison import compare

        paired = compare(
            self.root,
            self.root / "model/bundle.json",
            self.root / "weighted-model/bundle.json",
            self.root / "paired.json",
        )
        self.assertEqual(len(paired["epochs"]), 1)
        recall = paired["epochs"][0]["per_class"]["Attack"]["recall"]
        self.assertAlmostEqual(recall["percentage_points"], 100 * recall["difference"])
        with self.assertRaisesRegex(ValueError, "change at least one class weight"):
            compare(
                self.root,
                self.root / "model/bundle.json",
                self.root / "model/bundle.json",
                self.root / "invalid-comparison.json",
            )
        incompatible = read(self.root / "weighted-model/bundle.json")
        incompatible["split"] = {"path": "different.json", "sha256": "0" * 64}
        write(self.root / "incompatible-bundle.json", incompatible)
        with self.assertRaisesRegex(ValueError, "Paired runs differ in split"):
            compare(
                self.root,
                self.root / "model/bundle.json",
                self.root / "incompatible-bundle.json",
                self.root / "invalid-lineage.json",
            )
        config["class_weights"] = {"Unknown": 2.0}
        write(self.root / "unknown.json", config)
        with self.assertRaisesRegex(ValueError, "unknown labels"):
            train(
                self.root,
                self.root / "split/split.json",
                self.root / "unknown.json",
                self.root / "invalid-model",
            )
        self.assertFalse((self.root / "invalid-model").exists())
        import torch

        loaded.model.forward = lambda inputs: torch.full((len(inputs), 2), float("inf"))
        with patch("edgefl.ids.learning.ModelBundle", return_value=loaded):
            with self.assertRaisesRegex(ValueError, "Nonfinite evaluation logits"):
                evaluate(
                    self.root,
                    self.root / "model/bundle.json",
                    self.root / "split/split.json",
                    self.root / "invalid-evaluation",
                )
        self.assertFalse((self.root / "invalid-evaluation/test-report.json").exists())

    def test_cross_source_feature_group_and_missing_value(self):
        path = self.root / "prepared.csv"
        with path.open(newline="") as stream:
            rows = list(csv.reader(stream))
        # Two sources retain their original identities while sharing predictors.
        rows[101][-2:] = ["1.0", "tcp"]
        rows[102][-2:] = ["", "udp"]
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
        value = read(self.prepared)
        value["shards"] = [reference(self.root, path)]
        self.prepared.write_text(json.dumps(value))
        split(self.root, self.prepared, self.root / "grouped", 11)
        with closing(sqlite3.connect(self.root / "grouped/membership.sqlite")) as db:
            identities = db.execute(
                "SELECT oid,gid,role FROM observations WHERE oid LIKE '%:1' ORDER BY oid"
            ).fetchall()
            self.assertEqual(len(identities), 2)
            self.assertNotEqual(identities[0][0], identities[1][0])
            self.assertEqual(identities[0][1:], identities[1][1:])

    def test_domain_violation_and_pending_manual_preparation(self):
        profile_path = self.root / "profile.json"
        profile = read(profile_path)
        profile["numeric_rules"] = {"signal": {"maximum": 0}}
        profile_path.write_text(json.dumps(profile))
        value = read(self.prepared)
        value["profile"] = reference(self.root, profile_path)
        self.prepared.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "domain"):
            validate_preparation(self.root, self.prepared)
        value["status"] = "planned"
        self.prepared.write_text(json.dumps(value))
        with self.assertRaises(ValueError):
            validate_preparation(self.root, self.prepared)


if __name__ == "__main__":
    unittest.main()
