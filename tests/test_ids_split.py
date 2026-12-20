"""Group coverage, disk-backed assignment and split diagnostics."""

import csv
import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from edgefl.ids.cli import execute
from edgefl.ids.contracts import read, reference
from edgefl.ids.preparation import ROLES, split, write
from tests import test_ids as ids_fixture


class GroupedSplits(unittest.TestCase):
    def setUp(self):
        fixture = ids_fixture.StandaloneIDS()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.root, self.prepared = fixture.root, fixture.prepared

    def rewrite_features(self, groups, mixed=False):
        path = self.root / "prepared.csv"
        with path.open(newline="") as stream:
            rows = list(csv.reader(stream))
        for row in rows[1:]:
            offset = 0 if mixed or row[3] == "Normal" else 1000
            count = groups[row[3]] if isinstance(groups, dict) else groups
            row[-2:] = [str(offset + (int(row[1]) - 1) % count), "tcp"]
        with path.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
        value = read(self.prepared)
        value["shards"] = [reference(self.root, path)]
        self.prepared.write_text(json.dumps(value))

    def test_five_groups_per_class_populate_all_roles(self):
        self.rewrite_features(5)
        result = split(self.root, self.prepared, self.root / "split", 11)
        self.assertEqual(result["independent_groups"], {"Attack": 5, "Normal": 5})
        for role in ROLES:
            self.assertEqual(result["group_counts"][role], {"Attack": 1, "Normal": 1})
            self.assertEqual(result["counts"][role], {"Attack": 20, "Normal": 20})
        self.assertEqual(result["integrity"], {"unassigned_rows": 0, "crossing_groups": 0})
        self.assertEqual(read(self.root / "split/progress.json")["phase"], "complete")
        self.assertEqual(result["allocation_search"]["repairs"], 0)

    def test_insufficient_group_diagnostic_does_not_publish_split(self):
        self.rewrite_features(4)
        with self.assertRaises(ValueError) as raised:
            split(self.root, self.prepared, self.root / "split", 11)
        for text in (
            "required_groups_per_class=",
            "'Attack': 4",
            "'Normal': 4",
            "rows_per_class",
            "selection_validation",
        ):
            self.assertIn(text, str(raised.exception))
        self.assertFalse((self.root / "split/split.json").exists())
        failed = read(self.root / "split/progress.json")
        self.assertEqual(failed["phase"], "failed")
        self.assertEqual(failed["failed_phase"], "summarizing_groups")
        self.assertIn("Insufficient independent predictor groups", failed["description"])
        # A failed allocation releases its connection for subsequent inspection.
        with closing(sqlite3.connect(self.root / "split/membership.sqlite")) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM observations").fetchone()[0], 200)

    def test_mixed_label_groups_and_deterministic_membership(self):
        self.rewrite_features(20, mixed=True)
        first = split(self.root, self.prepared, self.root / "first", 11)
        second = split(self.root, self.prepared, self.root / "second", 11)
        self.assertEqual(first["mixed_label_groups"], 20)
        self.assertEqual(first["largest_group_rows"], 10)
        self.assertAlmostEqual(first["largest_group_fraction_by_class"]["Normal"], 0.05)
        assignments = []
        for folder in ("first", "second"):
            with closing(sqlite3.connect(self.root / folder / "membership.sqlite")) as db:
                assignments.append(
                    db.execute("SELECT oid,role FROM observations ORDER BY oid").fetchall()
                )
                self.assertEqual(
                    db.execute(
                        "SELECT count(*) FROM (SELECT gid FROM observations GROUP BY gid HAVING count(DISTINCT role)>1)"
                    ).fetchone()[0],
                    0,
                )
        self.assertEqual(assignments[0], assignments[1])
        self.assertEqual(first["counts"], second["counts"])
        self.assertTrue(all(entry["groups"] > 0 for entry in first["source_counts"]))

    def test_invalid_configuration_fails_before_output_creation(self):
        with self.assertRaisesRegex(ValueError, "must sum to one"):
            split(
                self.root,
                self.prepared,
                self.root / "bad",
                11,
                {
                    "client_pool": 0.7,
                    "trusted": 0.1,
                    "selection_validation": 0.1,
                    "test": 0.2,
                    "local_validation_fraction": 0.2,
                },
            )
        self.assertFalse((self.root / "bad").exists())

    def icmp_fixture(self, icmp_groups=3, normal_groups=5, mixed=False):
        profile_path = self.root / "profile.json"
        profile = read(profile_path)
        profile["labels"] = ["Normal", "DDoS_ICMP"]
        profile_path.write_text(json.dumps(profile))
        manifest_path = self.root / "manifest.json"
        manifest = read(manifest_path)
        manifest["sources"][1]["expected_label"] = "DDoS_ICMP"
        manifest_path.write_text(json.dumps(manifest))
        shard = self.root / "prepared.csv"
        with shard.open(newline="") as stream:
            rows = list(csv.reader(stream))
        for row in rows[1:]:
            if row[3] == "Attack":
                row[3] = "DDoS_ICMP"
        with shard.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
        prepared = read(self.prepared)
        prepared["profile"] = reference(self.root, profile_path)
        prepared["manifest"] = reference(self.root, manifest_path)
        self.prepared.write_text(json.dumps(prepared))
        self.rewrite_features({"Normal": normal_groups, "DDoS_ICMP": icmp_groups}, mixed)
        # Exercise the checked-in policy used by the normal CLI entry point.
        allocation = read(Path(__file__).resolve().parents[1] / "configs/ids_split.json")
        self.assertEqual(
            allocation["coverage_exceptions"],
            {"DDoS_ICMP": ["train", "selection_validation", "test"]},
        )
        (self.root / "split-config.json").write_text(json.dumps(allocation))
        return allocation

    def test_icmp_exception_through_cli_is_deterministic_and_keeps_other_coverage(self):
        self.icmp_fixture()
        assignments = []
        for folder in ("first", "second"):
            result = execute(
                SimpleNamespace(
                    command="split-ids-data",
                    workspace=self.root,
                    prepared="prepared.json",
                    output=folder,
                    seed=11,
                    config="split-config.json",
                )
            )
            for role in ROLES:
                self.assertEqual(result["group_counts"][role]["Normal"], 1)
                expected = 0 if role in ("local_validation", "trusted") else 1
                self.assertEqual(result["group_counts"][role].get("DDoS_ICMP", 0), expected)
            coverage = result["coverage_policy"]
            self.assertEqual(coverage["required_roles_by_class"]["Normal"], list(ROLES))
            for role in ("local_validation", "trusted"):
                self.assertEqual(coverage["unsupported_classes_by_role"][role], ["DDoS_ICMP"])
            self.assertEqual(result["integrity"], {"unassigned_rows": 0, "crossing_groups": 0})
            with closing(sqlite3.connect(self.root / folder / "membership.sqlite")) as db:
                assignments.append(
                    db.execute("SELECT oid,role FROM observations ORDER BY oid").fetchall()
                )
        self.assertEqual(assignments[0], assignments[1])

    def test_exception_does_not_relax_normal(self):
        allocation = self.icmp_fixture(normal_groups=4)
        with self.assertRaisesRegex(ValueError, "actual_groups=\\{'Normal': 4\\}"):
            split(self.root, self.prepared, self.root / "split", 11, allocation)
        self.assertFalse((self.root / "split/split.json").exists())

    def test_icmp_still_requires_three_groups(self):
        allocation = self.icmp_fixture(icmp_groups=2)
        with self.assertRaisesRegex(ValueError, "actual_groups=\\{'DDoS_ICMP': 2\\}"):
            split(self.root, self.prepared, self.root / "split", 11, allocation)
        self.assertFalse((self.root / "split/split.json").exists())

    def test_no_exception_retains_five_role_rule(self):
        self.icmp_fixture()
        with self.assertRaisesRegex(ValueError, "actual_groups=\\{'DDoS_ICMP': 3\\}"):
            split(self.root, self.prepared, self.root / "split", 11)

    def test_mixed_groups_keep_stricter_class_coverage(self):
        allocation = self.icmp_fixture(icmp_groups=5, mixed=True)
        result = split(self.root, self.prepared, self.root / "split", 11, allocation)
        for role in ROLES:
            self.assertEqual(result["group_counts"][role], {"DDoS_ICMP": 1, "Normal": 1})
        self.assertEqual(result["integrity"]["crossing_groups"], 0)

    def test_invalid_exception_roles_fail_before_output_creation(self):
        allocation = self.icmp_fixture()
        for i, roles in enumerate(
            (
                ["train"],
                ["train", "selection_validation", "test", "test"],
                ["train", "selection_validation", "test", "unknown"],
            )
        ):
            allocation["coverage_exceptions"]["DDoS_ICMP"] = roles
            with self.assertRaisesRegex(ValueError, "Invalid coverage exceptions"):
                split(self.root, self.prepared, self.root / f"bad{i}", 11, allocation)
            self.assertFalse((self.root / f"bad{i}").exists())

    def test_unknown_exception_class_is_rejected(self):
        allocation = self.icmp_fixture()
        allocation["coverage_exceptions"]["Typo"] = ["train", "selection_validation", "test"]
        with patch("edgefl.ids.preparation.index") as indexing:
            with self.assertRaisesRegex(ValueError, "unknown classes.*Typo"):
                split(self.root, self.prepared, self.root / "split", 11, allocation)
        indexing.assert_not_called()
        self.assertFalse((self.root / "split").exists())

    def nine_group_fixture(self):
        labels = ["Normal", "B", "C"]
        profile_path = self.root / "profile.json"
        profile = read(profile_path)
        profile["labels"] = labels
        profile_path.write_text(json.dumps(profile))
        manifest_path = self.root / "manifest.json"
        manifest = read(manifest_path)
        sources = []
        for i, label in enumerate(labels):
            path = self.root / f"source{i}.csv"
            path.write_text(f"signal,target\n{i},{label}\n")
            sources.append(
                {**reference(self.root, path), "capture_id": f"capture{i}", "expected_label": label}
            )
        manifest["sources"] = sources
        manifest_path.write_text(json.dumps(manifest))
        groups = [
            (5, 7, 3),
            (6, 7, 0),
            (0, 4, 8),
            (4, 8, 0),
            (7, 0, 4),
            (7, 4, 0),
            (0, 1, 7),
            (0, 0, 4),
            (3, 0, 0),
        ]
        counts = dict.fromkeys(labels, 0)
        shard = self.root / "prepared.csv"
        with shard.open("w", newline="") as stream:
            out = csv.writer(stream)
            out.writerow(["source_sha256", "record", "capture_id", "label", "signal", "protocol"])
            for identity, group in enumerate(groups, 1):
                for source, label, size in zip(sources, labels, group):
                    for _ in range(size):
                        counts[label] += 1
                        out.writerow(
                            [
                                source["sha256"],
                                counts[label],
                                source["capture_id"],
                                label,
                                identity,
                                "tcp",
                            ]
                        )
        preparation = read(self.prepared)
        preparation["profile"] = reference(self.root, profile_path)
        preparation["manifest"] = reference(self.root, manifest_path)
        preparation["shards"] = [reference(self.root, shard)]
        preparation["counts"] = {
            source["capture_id"]: {
                "input": counts[label],
                "retained": counts[label],
                "excluded": {},
                "invalid_cells": {},
            }
            for source, label in zip(sources, labels)
        }
        self.prepared.write_text(json.dumps(preparation))

    def test_nine_group_feasible_split_repairs_deterministically(self):
        self.nine_group_fixture()
        assignments = []
        for name in ("first", "second"):
            result = split(self.root, self.prepared, self.root / name, 0)
            self.assertGreater(result["allocation_search"]["repairs"], 0)
            for role in ROLES:
                self.assertEqual(set(result["counts"][role]), {"Normal", "B", "C"})
            self.assertEqual(result["integrity"], {"unassigned_rows": 0, "crossing_groups": 0})
            with closing(sqlite3.connect(self.root / name / "membership.sqlite")) as db:
                assignments.append(
                    db.execute("SELECT oid,role FROM observations ORDER BY oid").fetchall()
                )
        self.assertEqual(assignments[0], assignments[1])

    def test_repair_budget_exhaustion_retains_diagnostic_without_split(self):
        self.nine_group_fixture()
        with patch("edgefl.ids.preparation.REPAIR_STATE_BUDGET", 1):
            with self.assertRaisesRegex(ValueError, "search budget exhausted.*state_budget=1"):
                split(self.root, self.prepared, self.root / "split", 0)
        self.assertFalse((self.root / "split/split.json").exists())
        self.assertEqual(read(self.root / "split/progress.json")["phase"], "failed")

    def test_existing_output_is_preserved_when_split_refuses_overwrite(self):
        destination = self.root / "existing"
        destination.mkdir()
        previous = {"phase": "complete", "rows": 123}
        (destination / "progress.json").write_text(json.dumps(previous))
        with self.assertRaises(FileExistsError):
            split(self.root, self.prepared, destination, 11)
        self.assertEqual(read(destination / "progress.json"), previous)

    def test_failure_progress_write_error_preserves_original_diagnostic(self):
        self.rewrite_features(4)

        def failing_progress(path, value, **kwargs):
            if value.get("phase") == "failed":
                raise OSError("disk full")
            write(path, value, **kwargs)

        with patch("edgefl.ids.preparation.write", side_effect=failing_progress):
            with self.assertRaisesRegex(
                ValueError, "Insufficient independent predictor groups"
            ) as raised:
                split(self.root, self.prepared, self.root / "split", 11)
        self.assertIn("disk full", raised.exception.__notes__[0])

    def test_malformed_profile_reference_is_a_described_validation_error(self):
        preparation = read(self.prepared)
        preparation.pop("profile")
        self.prepared.write_text(json.dumps(preparation))
        with self.assertRaisesRegex(ValueError, "Preparation schema error at profile"):
            split(self.root, self.prepared, self.root / "split", 11)
        self.assertFalse((self.root / "split").exists())


if __name__ == "__main__":
    unittest.main()
