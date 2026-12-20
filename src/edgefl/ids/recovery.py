"""Explicit recovery of a homogeneous published capture into canonical CSV."""

import csv
import hashlib
import json
import os
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

from edgefl.ids.contracts import DatasetProfile, checked, reference, validate_manifest
from edgefl.ids.preparation import write


def decode(executable, capture, fields, configuration, json_output=True):
    command = [str(executable), "-n", "-r", str(capture)]
    if json_output:
        command += ["-T", "json", "--no-duplicate-keys"]
    else:
        command += [
            "-T",
            "fields",
            "-E",
            "header=y",
            "-E",
            "separator=/t",
            "-E",
            "quote=d",
            "-E",
            "escape=y",
            "-E",
            "occurrence=f",
        ]
    for field in fields:
        command += ["-e", field]
    environment = dict(os.environ, WIRESHARK_CONFIG_DIR=str(configuration))
    result = subprocess.run(
        command, capture_output=True, check=True, encoding="utf-8", env=environment, timeout=180
    )
    if json_output:
        return [packet["_source"]["layers"] for packet in json.loads(result.stdout)], command
    return list(csv.DictReader(result.stdout.splitlines(), delimiter="\t")), command


def utc_time(epoch):
    number = Decimal(epoch)
    if not number.is_finite():
        raise ValueError("Nonfinite packet epoch")
    whole = int(number // 1)
    fraction = int((number - whole) * 1000000000)
    date = datetime.fromtimestamp(whole, timezone.utc)
    month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[date.month - 1]
    return f"{month} {date.day:02}, {date.year} {date:%H:%M:%S}.{fraction:09} UTC"


def escaped(value):
    replacements = {
        "\\": "\\\\",
        "\t": "\\t",
        "\n": "\\n",
        "\r": "\\r",
        "\b": "\\b",
        "\f": "\\f",
        "\v": "\\v",
    }
    return "".join(replacements.get(char, char) for char in value)


def recover(
    root, manifest_path, profile_path, capture_id, capture, executable, output, audit_path=None
):
    profile = DatasetProfile.load(profile_path)
    manifest = validate_manifest(root, manifest_path, profile)
    source = next((s for s in manifest["sources"] if s["capture_id"] == capture_id), None)
    if source is None:
        raise ValueError(f"Capture not present in source manifest: {capture_id}")
    original = checked(root, source)
    inputs = {
        "csv": reference(root, original),
        "pcap": reference(root, capture),
        "manifest": reference(root, manifest_path),
        "profile": reference(root, profile_path),
    }
    if audit_path is not None:
        audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
        if (
            audit.get("source_sha256") != inputs["csv"]["sha256"]
            or audit.get("capture_sha256") != inputs["pcap"]["sha256"]
        ):
            raise ValueError("CSV/PCAP hashes disagree with the established recovery audit")
    with original.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header, originals = next(reader), list(reader)
    if len(set(header)) != len(header) or set(header) != set(profile.values["fields"]):
        raise ValueError("Recovery source header differs from profile")
    label_index = header.index(profile.values["label_field"])
    binary_index = header.index(profile.values["binary_label_field"])
    binary = "0" if source["expected_label"] == profile.values["benign_label"] else "1"
    if not originals or any(
        len(row) != len(header)
        or row[label_index] != source["expected_label"]
        or row[binary_index] != binary
        for row in originals
    ):
        raise ValueError("Recovery requires consistent source width and homogeneous labels")
    available = subprocess.run(
        [str(executable), "-G", "fields"],
        capture_output=True,
        check=True,
        encoding="utf-8",
        timeout=60,
    ).stdout
    supported = {
        line.split("\t")[2]
        for line in available.splitlines()
        if line.startswith("F\t") and len(line.split("\t")) > 2
    }
    fields = ["frame.number", "frame.time_epoch", *header[:-2]]
    unavailable = set(fields) - supported
    if unavailable:
        raise ValueError(f"Unsupported recovery fields: {sorted(unavailable)}")
    output.mkdir(parents=True, exist_ok=False)
    stage = "configuration"
    try:
        configuration = output / "wireshark-config"
        configuration.mkdir()
        if audit_path is not None:
            audit_snapshot = output / "source-audit.json"
            audit_snapshot.write_bytes(audit_path.read_bytes())
            inputs["audit"] = reference(root, audit_snapshot)
        preferences = subprocess.run(
            [str(executable), "-G", "currentprefs"],
            capture_output=True,
            check=True,
            encoding="utf-8",
            timeout=60,
            env=dict(os.environ, WIRESHARK_CONFIG_DIR=str(configuration)),
        ).stdout
        (output / "preferences.txt").write_text(preferences, encoding="utf-8")
        stage = "decoding"
        packets, command = decode(executable, capture, fields, configuration)
        stage = "verification"
        independent, verification_command = decode(
            executable, capture, fields, configuration, False
        )
        if len(packets) != len(originals) or len(independent) != len(packets):
            raise ValueError(
                f"Recovery count mismatch: csv={len(originals)}, packets={len(packets)}, independent={len(independent)}"
            )
        import importlib.util

        from edgefl.data.schema import canonical

        tool = root / "scripts/prepare_ids_csv.py"
        specification = importlib.util.spec_from_file_location("recovery_cleaner", tool)
        cleaner = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(cleaner)
        filled, repeated, invalid = Counter(), Counter(), Counter()
        evidence, rows = [], []
        for number, (packet, verifier) in enumerate(zip(packets, independent), 1):
            if packet.get("frame.number") != [str(number)] or verifier["frame.number"] != str(
                number
            ):
                raise ValueError(f"Noncontiguous recovered frame {number}")
            for field in fields:
                actual = packet.get(field, [""])[0]
                if escaped(actual) != verifier[field]:
                    raise ValueError(
                        f"Independent extraction mismatch: frame={number}, field={field}"
                    )
            values, states = {}, {}
            for field in header[:-2]:
                occurrences = packet.get(field, [])
                if not occurrences:
                    values[field], states[field] = "0", "not_emitted"
                    filled[field] += 1
                else:
                    values[field], states[field] = canonical(field, occurrences[0]), "observed"
                    if len(occurrences) > 1:
                        repeated[field] += 1
                    if profile.values["fields"][field] == "numeric":
                        value, reason = cleaner.clean_cell(field, occurrences[0], profile.values)
                        values[field] = value
                        if reason:
                            states[field] = reason
                            invalid[field] += 1
            values["frame.time"] = utc_time(packet["frame.time_epoch"][0])
            values[profile.values["label_field"]] = source["expected_label"]
            values[profile.values["binary_label_field"]] = binary
            rows.append([values[field] for field in header])
            evidence.append(
                {
                    "frame": number,
                    "original_record_reference": number,
                    "epoch": packet["frame.time_epoch"][0],
                    "fields": packet,
                    "states": states,
                }
            )
        stage = "writing"
        destination = output / f"{capture_id}.repaired.csv"
        with destination.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
        with destination.open(encoding="utf-8", newline="") as stream:
            reread = list(csv.reader(stream, strict=True))
        if reread != [header, *rows]:
            raise ValueError("Repaired CSV round trip failed")
        write(output / "packet-evidence.json", evidence)
        write(
            output / "verification.json",
            {
                "status": "PASS",
                "rows": len(rows),
                "filled": filled,
                "repeated": repeated,
                "invalid": invalid,
            },
        )
        snapshots = output / "code"
        snapshots.mkdir()
        for name in (
            "src/edgefl/ids/recovery.py",
            "src/edgefl/data/schema.py",
            "scripts/prepare_ids_csv.py",
        ):
            shutil.copyfile(root / name, snapshots / Path(name).name)
        for entry in inputs.values():
            checked(root, entry)
        stage = "publishing"
        receipt = {
            "schema_version": "ids.csv-recovery.v1",
            "status": "complete",
            "capture_id": capture_id,
            "expected_label": source["expected_label"],
            "inputs": inputs,
            "output": reference(root, destination),
            "evidence": reference(root, output / "packet-evidence.json"),
            "verification": reference(root, output / "verification.json"),
            "preferences": reference(root, output / "preferences.txt"),
            "rows": len(rows),
            "selection": "first occurrence; all occurrences retained in evidence",
            "label_policy": "homogeneous published capture labels; ordinal references do not establish unique packet attack labels",
            "command": command,
            "verification_command": verification_command,
            "tshark_version": subprocess.run(
                [str(executable), "-v"], capture_output=True, check=True, encoding="utf-8"
            ).stdout,
            "executable_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
            "code": [reference(root, p) for p in snapshots.iterdir()],
        }
        write(output / "recovery.json", receipt)
        version = "edgeiiot-raw-csv-v2-mitm-repaired"
        updated = json.loads(json.dumps(profile.values))
        updated["dataset_version"] = updated["source_scope"]["dataset_version"] = version
        updated["extraction"] = "edgeiiot.mixed-csv.63.mitm-repaired.v1"
        for entry in updated["source_scope"]["sources"]:
            if entry["capture_id"] == capture_id:
                entry["path"] = reference(root, destination)["path"]
        manifest["schema_version"], manifest["dataset_version"] = "1.1", version
        for entry in manifest["sources"]:
            if entry["capture_id"] == capture_id:
                entry.update(reference(root, destination))
                entry["derivation"] = reference(root, output / "recovery.json")
        write(output / "profile.json", updated)
        write(output / "manifest.json", manifest)
        validate_manifest(
            root, output / "manifest.json", DatasetProfile.load(output / "profile.json")
        )
        write(output / "progress.json", {"status": "COMPLETE", "rows": len(rows)})
        return receipt
    except BaseException as exc:
        try:
            receipt_path = output / "recovery.json"
            if receipt_path.exists():
                failed = json.loads(receipt_path.read_text())
                failed["status"] = "failed"
                write(receipt_path, failed, overwrite=True)
            write(
                output / "progress.json",
                {
                    "status": "FAILED",
                    "phase": stage,
                    "error_type": type(exc).__name__,
                    "error": str(exc) or "Recovery interrupted before completion",
                },
                overwrite=True,
            )
        except OSError:
            pass
        raise
