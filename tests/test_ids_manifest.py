"""Generic manifest failures and the real Edge v1 recording scope."""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from edgefl.cli import main
from edgefl.ids.contracts import DatasetProfile, read, validate_manifest

ROOT = Path(__file__).resolve().parents[1]


class ManifestDiagnostics(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.profile = DatasetProfile.load(ROOT / "configs/ids_edge.json")
        self.manifest = read(ROOT / "reports/EDGEIIOT_RAW_CSV_MANIFEST_V1.json")
        self.path = self.root / "manifest.json"

    def save(self, manifest):
        self.path.write_text(json.dumps(manifest))

    def rejected(self, manifest, *messages, profile=None):
        self.save(manifest)
        # Semantic failures must occur before attempting to hash the real archive.
        with patch("edgefl.ids.contracts.checked") as check:
            with self.assertRaises(ValueError) as raised:
                validate_manifest(self.root, self.path, profile or self.profile)
            check.assert_not_called()
        for message in messages:
            self.assertIn(message, str(raised.exception))

    def test_actual_edge_scope_accepts_reviewed_inventory(self):
        self.save(self.manifest)
        # The separate real CLI validation hashes the files. Here isolate the scope contract.
        with patch("edgefl.ids.contracts.checked") as check:
            value = validate_manifest(self.root, self.path, self.profile)
        self.assertEqual(check.call_count, 23)
        self.assertEqual(sum(s["expected_label"] == "Normal" for s in value["sources"]), 10)
        self.assertEqual(len(value["sources"]), 23)
        self.assertEqual(value["exclusions"][0]["capture_id"], "Vulnerability_scanner_attack")

    def test_nine_normal_sources(self):
        value = copy.deepcopy(self.manifest)
        source = next(s for s in value["sources"] if s["expected_label"] == "Normal")
        value["sources"].remove(source)
        self.rejected(
            value,
            "Normal",
            "expected count=10",
            "actual count=9",
            "expected count=23",
            "actual count=22",
            "sources missing",
            source["capture_id"],
            source["path"],
        )

    def test_eleven_normal_sources(self):
        value = copy.deepcopy(self.manifest)
        source = {
            "capture_id": "Extra_Normal",
            "path": "extra.csv",
            "expected_label": "Normal",
            "sha256": "0" * 64,
        }
        value["sources"].append(source)
        self.rejected(
            value,
            "expected count=10",
            "actual count=11",
            "sources[23]",
            "Extra_Normal",
            "extra.csv",
        )

    def test_equal_count_substitution(self):
        value = copy.deepcopy(self.manifest)
        source = next(s for s in value["sources"] if s["expected_label"] == "Normal")
        old = source["capture_id"]
        source["capture_id"] = "Substitute_Normal"
        self.rejected(
            value, "missing capture", old, "unexpected capture", "Substitute_Normal", source["path"]
        )

    def test_capture_path_and_attack_label_substitution(self):
        value = copy.deepcopy(self.manifest)
        value["sources"][0]["path"] = "replacement.csv"
        self.rejected(
            value,
            "sources[0]",
            "field=path",
            "replacement.csv",
            self.manifest["sources"][0]["path"],
        )
        value = copy.deepcopy(self.manifest)
        value["sources"][0]["expected_label"], value["sources"][1]["expected_label"] = (
            value["sources"][1]["expected_label"],
            value["sources"][0]["expected_label"],
        )
        self.rejected(
            value, "field=expected_label", "sources[0]", "Backdoor_attack", "expected=", "actual="
        )

    def test_additional_attack_recording(self):
        value = copy.deepcopy(self.manifest)
        value["sources"].append(
            {
                "path": "extra_attack.csv",
                "capture_id": "Extra_Backdoor",
                "expected_label": "Backdoor",
                "sha256": "0" * 64,
            }
        )
        self.rejected(
            value,
            "Backdoor",
            "expected count=1",
            "actual count=2",
            "Extra_Backdoor",
            "extra_attack.csv",
            "attack recordings expected count=13, actual count=14",
        )

    def test_missing_or_altered_scanner_exclusion(self):
        value = copy.deepcopy(self.manifest)
        value["exclusions"] = []
        self.rejected(
            value,
            "exclusions expected count=1",
            "actual count=0",
            "Vulnerability_scanner_attack",
            "expected entry=",
        )
        for field in ("reason", "evidence"):
            with self.subTest(field=field):
                value = copy.deepcopy(self.manifest)
                value["exclusions"][0][field] = "replacement"
                self.rejected(
                    value,
                    "exclusions[0]",
                    "Vulnerability_scanner_attack",
                    f"field={field}",
                    "replacement",
                )

    def test_missing_and_unexpected_labels(self):
        value = copy.deepcopy(self.manifest)
        removed = value["sources"].pop(0)
        self.rejected(
            value,
            f"missing=['{removed['expected_label']}']",
            "unexpected=[]",
            removed["capture_id"],
            removed["path"],
        )
        value = copy.deepcopy(self.manifest)
        scanner = value["exclusions"].pop()
        value["sources"].append(
            {k: scanner[k] for k in ("path", "sha256", "capture_id", "expected_label")}
        )
        self.rejected(
            value,
            "unexpected=['Vulnerability_scanner']",
            "sources[23]",
            scanner["path"],
            scanner["capture_id"],
        )

    def test_duplicates_across_inclusions_and_exclusions(self):
        for key in ("capture_id", "path", "sha256"):
            with self.subTest(key=key):
                value = copy.deepcopy(self.manifest)
                value["exclusions"][0][key] = value["sources"][0][key]
                self.rejected(
                    value,
                    f"Duplicate source identity: {key}",
                    value["sources"][0][key],
                    "sources[0]",
                    "exclusions[0]",
                    "Backdoor_attack",
                    "Vulnerability_scanner_attack",
                )

    def test_version_alias_and_schema_diagnostics(self):
        value = copy.deepcopy(self.manifest)
        value["schema_version"] = "invalid"
        self.rejected(value, "schema_version", "1.0", "invalid")
        value = copy.deepcopy(self.manifest)
        value["dataset_version"] = "future"
        self.rejected(value, "expected='edgeiiot-raw-csv-v1'", "actual='future'")
        value = copy.deepcopy(self.manifest)
        value["label_aliases"] = {}
        self.rejected(value, "expected=", "actual={}", "OS_Fingerprinting", "Fingerprinting")

    def test_scope_policy_is_version_bound(self):
        values = copy.deepcopy(self.profile.values)
        values["source_scope"]["dataset_version"] = "other-version"
        path = self.root / "bad_profile.json"
        path.write_text(json.dumps(values))
        with self.assertRaises(ValueError) as raised:
            DatasetProfile.load(path)
        for message in ("source_scope", "expected='edgeiiot-raw-csv-v1'", "actual='other-version'"):
            self.assertIn(message, str(raised.exception))

    def test_manifest_entry_schema_diagnostic(self):
        value = copy.deepcopy(self.manifest)
        value["sources"][0]["sha256"] = "invalid"
        self.rejected(value, "sources", "0", "sha256", "invalid", "Backdoor_attack")

    def test_scalable_future_profile_inventory(self):
        value = copy.deepcopy(self.manifest)
        values = copy.deepcopy(self.profile.values)
        value["dataset_version"] = values["dataset_version"] = "edgeiiot-expanded-v2"
        source = {
            "path": "new.csv",
            "capture_id": "New_Normal",
            "expected_label": "Normal",
            "sha256": "0" * 64,
        }
        value["sources"].append(source)
        scope = values["source_scope"]
        scope["dataset_version"] = value["dataset_version"]
        scope["sources"].append({k: v for k, v in source.items() if k != "sha256"})
        scope["sources_per_label"]["Normal"] = 11
        profile_path = self.root / "future_profile.json"
        profile_path.write_text(json.dumps(values))
        self.save(value)
        with patch("edgefl.ids.contracts.checked"):
            accepted = validate_manifest(self.root, self.path, DatasetProfile.load(profile_path))
        self.assertEqual(len(accepted["sources"]), 24)

    def test_cli_reports_scope_failure(self):
        value = copy.deepcopy(self.manifest)
        value["sources"].pop(
            next(i for i, s in enumerate(value["sources"]) if s["expected_label"] == "Normal")
        )
        self.save(value)
        (self.root / "profile.json").write_text(json.dumps(self.profile.values))
        stream = io.StringIO()
        with redirect_stderr(stream):
            code = main(
                [
                    "--workspace",
                    str(self.root),
                    "validate-ids-manifest",
                    "--manifest",
                    "manifest.json",
                    "--profile",
                    "profile.json",
                ]
            )
        self.assertEqual(code, 2)
        error = json.loads(stream.getvalue())["error"]
        for message in ("Normal", "expected count=10", "actual count=9", "missing capture"):
            self.assertIn(message, error)


class GenericFileDiagnostics(unittest.TestCase):
    def test_generic_profile_can_use_more_recordings(self):
        from tests.test_ids import StandaloneIDS

        fixture = StandaloneIDS()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        path = fixture.root / "manifest.json"
        value = read(path)
        extra = fixture.root / "another_normal.csv"
        extra.write_text("signal,target\n99,Normal\n")
        from edgefl.ids.contracts import reference

        value["sources"].append(
            {**reference(fixture.root, extra), "capture_id": "capture2", "expected_label": "Normal"}
        )
        path.write_text(json.dumps(value))
        self.assertEqual(len(validate_manifest(fixture.root, path, fixture.profile)["sources"]), 3)

    def test_actual_file_hash_and_missing_path_diagnostics(self):
        from tests.test_ids import StandaloneIDS

        fixture = StandaloneIDS()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        path = fixture.root / "manifest.json"
        manifest = read(path)
        source = manifest["sources"][0]
        original = source["sha256"]
        source["sha256"] = "0" * 64
        path.write_text(json.dumps(manifest))
        with self.assertRaises(ValueError) as raised:
            validate_manifest(fixture.root, path, fixture.profile)
        for text in (
            "source0.csv",
            "capture0",
            "expected=" + "0" * 64,
            "actual=" + original,
            "entry=",
        ):
            self.assertIn(text, str(raised.exception))
        source["sha256"] = original
        path.write_text(json.dumps(manifest))
        (fixture.root / source["path"]).unlink()
        with self.assertRaises(ValueError) as raised:
            validate_manifest(fixture.root, path, fixture.profile)
        for text in ("Missing artifact", "source0.csv", "capture0", "entry="):
            self.assertIn(text, str(raised.exception))
