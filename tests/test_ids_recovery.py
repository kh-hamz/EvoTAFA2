"""Recovery boundaries and immutable lineage regressions."""

import tempfile
import unittest
from pathlib import Path

from edgefl.ids.contracts import DatasetProfile, read, validate_manifest
from edgefl.ids.recovery import escaped, utc_time


class RecoveryTests(unittest.TestCase):
    def test_audit_rejects_wrong_capture_before_extraction(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from edgefl.ids.contracts import reference
        from edgefl.ids.recovery import recover

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, capture, audit = root / "source.csv", root / "capture", root / "audit.json"
            source.write_text("fixture")
            capture.write_bytes(b"different capture")
            audit.write_text('{"source_sha256":"wrong","capture_sha256":"wrong"}')
            entry = {**reference(root, source), "capture_id": "fixture"}
            with (
                patch("edgefl.ids.recovery.DatasetProfile.load", return_value=SimpleNamespace()),
                patch("edgefl.ids.recovery.validate_manifest", return_value={"sources": [entry]}),
            ):
                with self.assertRaisesRegex(ValueError, "hashes disagree"):
                    recover(
                        root,
                        source,
                        source,
                        "fixture",
                        capture,
                        Path("tshark"),
                        root / "output",
                        audit,
                    )
            self.assertFalse((root / "output").exists())

    def test_epoch_preserves_nanoseconds_and_date(self):
        self.assertEqual(utc_time("1638035454.178322001"), "Nov 27, 2021 17:50:54.178322001 UTC")
        with self.assertRaises(ValueError):
            utc_time("NaN")

    def test_escaping_is_literal(self):
        self.assertEqual(escaped("a\t\n\\x"), "a\\t\\n\\\\x")

    def test_recovered_real_source_and_repeated_values(self):
        root = Path(__file__).resolve().parents[1]
        directory = root / "data/ids/recovery/mitm-v1"
        if not directory.exists():
            self.skipTest("Production recovery artifacts unavailable")
        evidence = read(directory / "packet-evidence.json")
        self.assertEqual(len(evidence), 1229)
        self.assertEqual(
            evidence[0]["fields"]["dns.qry.name"], ["_ipps._tcp.local", "_ipp._tcp.local"]
        )
        self.assertEqual(evidence[1]["fields"]["arp.hw.size"], ["6"])
        self.assertEqual(evidence[1]["states"]["tcp.srcport"], "not_emitted")

    def test_manifest_schema_retains_old_versions(self):
        from jsonschema import Draft202012Validator

        root = Path(__file__).resolve().parents[1]
        schema = read(root / "src/edgefl/schemas/raw_csv_manifest.schema.json")
        original = read(root / "reports/EDGEIIOT_RAW_CSV_MANIFEST_V1.json")
        Draft202012Validator(schema).validate(original)

    def test_tampered_receipt_is_rejected(self):
        import json

        root = Path(__file__).resolve().parents[1]
        directory = root / "data/ids/recovery/mitm-v1"
        if not directory.exists():
            self.skipTest("Production recovery artifacts unavailable")
        manifest = read(directory / "manifest.json")
        for source in manifest["sources"]:
            if "derivation" in source:
                source["derivation"]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
                validate_manifest(root, path, DatasetProfile.load(directory / "profile.json"))

    def test_reuse_verifies_values_and_source_identity(self):
        import csv

        from edgefl.ids.contracts import reference
        from tests.test_ids_csv_preparation import tool

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.csv"
            source.write_text("x,Attack_type,Attack_label\n0,Attack,1\n")
            profile = {
                "fields": {"x": "numeric", "Attack_type": "categorical", "Attack_label": "numeric"},
                "excluded_fields": ["Attack_type", "Attack_label"],
                "aliases": {},
                "label_field": "Attack_type",
                "binary_label_field": "Attack_label",
                "benign_label": "Normal",
                "numeric_rules": {},
            }
            entry = {**reference(root, source), "capture_id": "fixture", "expected_label": "Attack"}
            output = root / "prepared"
            output.mkdir()
            _, shard, counts = tool.prepare_source(str(root), entry, profile, str(output))
            result = tool.verify_reuse(str(root), entry, profile, str(output), shard, counts)
            self.assertEqual(result[2]["retained"], 1)
            path = root / shard["path"]
            with path.open(newline="") as stream:
                rows = list(csv.reader(stream))
            rows[1][-1] = "9"
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows)
            with self.assertRaisesRegex(ValueError, "Reuse mismatch.*fixture.*record=1.*x"):
                tool.verify_reuse(
                    str(root), entry, profile, str(output), reference(root, path), counts
                )

    def test_repair_preflight_rejects_mixed_labels_and_unsupported_fields(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from edgefl.ids.contracts import reference
        from edgefl.ids.recovery import recover

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, capture = root / "raw.csv", root / "packets.pcap"
            original.write_text("frame.time,Attack_label,Attack_type\n0,1,Attack\n")
            capture.write_bytes(b"fixture")
            profile = SimpleNamespace(
                values={
                    "fields": {
                        "frame.time": "categorical",
                        "Attack_label": "numeric",
                        "Attack_type": "categorical",
                    },
                    "label_field": "Attack_type",
                    "binary_label_field": "Attack_label",
                    "benign_label": "Normal",
                }
            )
            for mixed in (False, True):
                if mixed:
                    original.write_text("frame.time,Attack_label,Attack_type\n0,0,Normal\n")
                entry = {
                    **reference(root, original),
                    "capture_id": "fixture",
                    "expected_label": "Attack",
                }
                with (
                    patch("edgefl.ids.recovery.DatasetProfile.load", return_value=profile),
                    patch(
                        "edgefl.ids.recovery.validate_manifest", return_value={"sources": [entry]}
                    ),
                    patch(
                        "edgefl.ids.recovery.subprocess.run",
                        return_value=SimpleNamespace(stdout=""),
                    ),
                ):
                    with self.assertRaisesRegex(
                        ValueError, "homogeneous labels" if mixed else "Unsupported recovery fields"
                    ):
                        recover(
                            root,
                            original,
                            original,
                            "fixture",
                            capture,
                            Path("tshark"),
                            root / "output",
                        )
                self.assertFalse((root / "output").exists())

    def test_interrupted_decode_cannot_publish_completion(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from edgefl.ids.contracts import reference
        from edgefl.ids.recovery import recover

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, capture = root / "raw.csv", root / "packets.pcap"
            original.write_text("frame.time,Attack_label,Attack_type\n0,1,Attack\n")
            capture.write_bytes(b"fixture")
            profile = SimpleNamespace(
                values={
                    "fields": {
                        "frame.time": "categorical",
                        "Attack_label": "numeric",
                        "Attack_type": "categorical",
                    },
                    "label_field": "Attack_type",
                    "binary_label_field": "Attack_label",
                    "benign_label": "Normal",
                }
            )
            source = {
                **reference(root, original),
                "capture_id": "fixture",
                "expected_label": "Attack",
            }
            fields = "\n".join(
                f"F\tname\t{field}" for field in ("frame.time", "frame.number", "frame.time_epoch")
            )
            with (
                patch("edgefl.ids.recovery.DatasetProfile.load", return_value=profile),
                patch("edgefl.ids.recovery.validate_manifest", return_value={"sources": [source]}),
                patch(
                    "edgefl.ids.recovery.subprocess.run",
                    return_value=SimpleNamespace(stdout=fields),
                ),
                patch("edgefl.ids.recovery.decode", side_effect=KeyboardInterrupt),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    recover(
                        root,
                        original,
                        original,
                        "fixture",
                        capture,
                        Path("tshark"),
                        root / "output",
                    )
            self.assertEqual(read(root / "output/progress.json")["status"], "FAILED")
            self.assertEqual(read(root / "output/progress.json")["phase"], "decoding")
            self.assertFalse((root / "output/recovery.json").exists())
