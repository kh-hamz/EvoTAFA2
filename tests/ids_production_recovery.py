"""Explicit integration checks for the locally recovered MITM capture."""

import tempfile
import unittest
from pathlib import Path

from edgefl.ids.contracts import DatasetProfile, read, validate_manifest


class ProductionRecoveryTests(unittest.TestCase):
    def test_recovered_real_source_and_repeated_values(self):
        root = Path(__file__).resolve().parents[1]
        directory = root / "data/ids/recovery/mitm-v1"
        evidence = read(directory / "packet-evidence.json")
        self.assertEqual(len(evidence), 1229)
        self.assertEqual(
            evidence[0]["fields"]["dns.qry.name"], ["_ipps._tcp.local", "_ipp._tcp.local"]
        )
        self.assertEqual(evidence[1]["fields"]["arp.hw.size"], ["6"])
        self.assertEqual(evidence[1]["states"]["tcp.srcport"], "not_emitted")

    def test_tampered_receipt_is_rejected(self):
        import json

        root = Path(__file__).resolve().parents[1]
        directory = root / "data/ids/recovery/mitm-v1"
        manifest = read(directory / "manifest.json")
        for source in manifest["sources"]:
            if "derivation" in source:
                source["derivation"]["sha256"] = "0" * 64
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.json"
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
                validate_manifest(root, path, DatasetProfile.load(directory / "profile.json"))
