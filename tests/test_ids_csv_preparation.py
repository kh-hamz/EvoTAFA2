"""Real source-row identity and cleaning checks for the manual preparation tool."""

import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

from edgefl.ids.contracts import read, reference

spec = importlib.util.spec_from_file_location(
    "prepare_ids_csv", Path(__file__).resolve().parents[1] / "scripts/prepare_ids_csv.py"
)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


class ManualPreparation(unittest.TestCase):
    def test_source_identity_cleaning_counts_and_multiline_samples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "prepared"
            output.mkdir()
            fields = {
                "Attack_label": "numeric",
                "Attack_type": "categorical",
                "tcp.dstport": "numeric",
                "tcp.flags": "numeric",
                "http.request.method": "categorical",
            }
            profile = {
                "fields": fields,
                "excluded_fields": ["Attack_label", "Attack_type"],
                "label_field": "Attack_type",
                "binary_label_field": "Attack_label",
                "benign_label": "Normal",
                "aliases": {"OS_Fingerprinting": "Fingerprinting"},
                "numeric_rules": {
                    "tcp.dstport": {"minimum": 0, "maximum": 65535, "integer": True},
                    "tcp.flags": {"minimum": 0, "integer": True},
                },
            }
            path = root / "raw.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                writer.writerows(
                    [
                        [1, "OS_Fingerprinting", "0", "0x02", "GET\nHEAD"],
                        [1, "Fingerprinting", "65536", "bad", ""],
                        [1, "Fingerprinting", "80.5", "1", "0.0"],
                        [1, "Fingerprinting", "443", "0", "GET"],
                    ]
                )
            source = {
                **reference(root, path),
                "capture_id": "fixture",
                "expected_label": "Fingerprinting",
            }
            capture, shard, counts = tool.prepare_source(str(root), source, profile, str(output))
            self.assertEqual(capture, "fixture")
            self.assertEqual(
                counts,
                {
                    "input": 4,
                    "retained": 3,
                    "excluded": {"no_usable_retained_predictor": 1},
                    "invalid_cells": {"http.request.method": 1, "tcp.dstport": 2, "tcp.flags": 1},
                },
            )
            with (root / shard["path"]).open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([r["record"] for r in rows], ["1", "3", "4"])
            self.assertEqual(rows[0]["tcp.flags"], "2")
            self.assertEqual(rows[0]["http.request.method"], "GET\nHEAD")
            self.assertEqual(rows[1]["tcp.dstport"], "")
            self.assertEqual(rows[1]["http.request.method"], "0")
            self.assertTrue(all(r["source_sha256"] == source["sha256"] for r in rows))
            review = read(output / "fixture-review.json")
            self.assertEqual(review["comparison_status"], "PASS")
            self.assertEqual([r["record"] for r in review["samples"]], [1, 2, 3, 4])

    def test_numeric_domains_and_nonfinite_are_missing(self):
        profile = {
            "fields": {"tcp.dstport": "numeric"},
            "numeric_rules": {"tcp.dstport": {"minimum": 0, "maximum": 65535, "integer": True}},
        }
        for raw in ("NaN", "Infinity", "-1", "65536", "1.5", "bad"):
            self.assertEqual(tool.clean_cell("tcp.dstport", raw, profile)[0], "")
        self.assertEqual(tool.clean_cell("tcp.dstport", "0", profile), ("0", None))


if __name__ == "__main__":
    unittest.main()
