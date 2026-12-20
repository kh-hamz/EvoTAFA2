"""Read-only, full-file MITM CSV semantic alignment audit against its PCAP."""

import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def normalized(value):
    value = value.strip()
    if not value or value in ("False", "True"):
        return "1" if value == "True" else "0"
    try:
        number = Decimal(int(value, 16)) if value.startswith("0x") else Decimal(value)
        return str(number.normalize())
    except (InvalidOperation, ValueError):
        return value


def run():
    from edgefl.data.schema import projected_time

    folder = ROOT / "archive/Edge-IIoTset dataset/Attack traffic"
    source = folder / "MITM_attack.csv"
    capture = folder / "MITM (ARP spoofing + DNS) Attack.pcap"
    profile = json.loads((ROOT / "configs/ids_edge.json").read_text())
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header, records = next(reader), list(reader)
    fields_output = subprocess.run(
        ["C:/Program Files/Wireshark/tshark.exe", "-G", "fields"],
        capture_output=True,
        check=True,
        text=True,
        encoding="utf-8",
    ).stdout
    available = {
        line.split("\t")[2]
        for line in fields_output.splitlines()
        if line.startswith("F\t") and len(line.split("\t")) > 2
    }
    fields = [field for field in header[:-2] if field in available]
    command = [
        "C:/Program Files/Wireshark/tshark.exe",
        "-n",
        "-r",
        str(capture),
        "-T",
        "fields",
        "-E",
        "header=y",
        "-E",
        "separator=/t",
        "-E",
        "occurrence=a",
        "-E",
        "aggregator=,",
        "-E",
        "quote=n",
        "-e",
        "frame.number",
        "-e",
        "frame.time_epoch",
    ]
    for field in fields:
        command.extend(("-e", field))
    decoded = subprocess.run(
        command, capture_output=True, check=True, text=True, encoding="utf-8"
    ).stdout
    packets = list(csv.DictReader(decoded.splitlines(), delimiter="\t"))
    output = {
        "schema_version": "ids.mitm-layout-audit.v1",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "capture_sha256": hashlib.sha256(capture.read_bytes()).hexdigest(),
        "header": header,
        "rows": len(records),
        "frames": len(packets),
        "width_counts": dict(Counter(map(len, records))),
        "unsupported_tshark_fields": [field for field in header[:-2] if field not in available],
    }
    with (folder / "OS_Fingerprinting_attack.csv").open(newline="", encoding="utf-8-sig") as stream:
        output["header_matches_fingerprinting"] = header == next(csv.reader(stream))
    output["label_counts"] = dict(Counter(row[-1] for row in records))
    output["binary_label_counts"] = dict(Counter(row[-2] for row in records))
    output["csv_parse_errors"] = 0
    output["pcap_timestamp_count"] = sum(
        Decimal(packet["frame.time_epoch"]).is_finite() for packet in packets
    )
    output["pcap_decoded_port_values"] = {
        field: {
            "present_rows": sum(bool(packet.get(field)) for packet in packets),
            "invalid_rows": sum(
                any(
                    not Decimal(value).is_finite()
                    or Decimal(value) != Decimal(value).to_integral_value()
                    or not 0 <= Decimal(value) <= 65535
                    for value in packet.get(field, "").split(",")
                    if value
                )
                for packet in packets
            ),
        }
        for field in ("tcp.srcport", "tcp.dstport", "udp.port")
    }
    invalid, affected, affected_without_time, numeric_examples = Counter(), set(), set(), {}
    row_errors = {}
    for record, values in enumerate(records, 1):
        errors = []
        for field, value in zip(header, values):
            bad = False
            if field == "frame.time":
                bad = projected_time(value.strip()) is None
            elif field in profile["numeric_rules"]:
                rules = profile["numeric_rules"][field]
                try:
                    number = Decimal(value)
                    bad = (
                        not number.is_finite()
                        or rules.get("integer", False)
                        and number != number.to_integral_value()
                        or number < rules.get("minimum", -float("inf"))
                        or number > rules.get("maximum", float("inf"))
                    )
                except InvalidOperation:
                    bad = True
            if bad:
                errors.append(field)
                invalid[field] += 1
                example = (
                    {
                        "record": record,
                        "value_length": len(value),
                        "kind": "hex packet payload under port header",
                    }
                    if field == "tcp.dstport"
                    else {"record": record, "value": value}
                )
                numeric_examples.setdefault(field, example)
                affected.add(record)
                if field != "frame.time":
                    affected_without_time.add(record)
        if errors:
            row_errors[str(record)] = errors
    output.update(
        invalid_by_declared_field=dict(invalid),
        affected_rows=len(affected),
        affected_without_timestamp=len(affected_without_time),
        first_invalid_examples=numeric_examples,
        per_row_errors=row_errors,
    )
    # Test the observed extraction mechanism, retaining separate subfield tokens.
    matched, prefix_matches, prefix_lengths, mismatch_examples = 0, 0, Counter(), []
    flattened_lengths = Counter()
    mappings = Counter()
    nonzero_checks, nonzero_agreements = 0, 0
    per_field_evidence = Counter()
    for number, (values, packet) in enumerate(zip(records, packets), 1):
        expected, origins = [], []
        for field in header[5:-2]:
            parts = packet.get(field, "").split(",")
            for part in parts:
                expected.append(normalized(part))
                origins.append(field)
        actual = list(map(normalized, values[:-2]))
        flattened_lengths[len(expected)] += 1
        prefix = 0
        for actual_value, expected_value, field in zip(actual, expected, origins):
            if actual_value != expected_value:
                break
            prefix += 1
            if expected_value != "0":
                per_field_evidence[field] += 1
        prefix_lengths[prefix] += 1
        prefix_matches += prefix >= min(len(expected), len(actual))
        padded = expected[:61] + ["0"] * max(0, 61 - len(expected))
        is_match = actual == padded
        matched += is_match
        for index, (value, exp, field) in enumerate(zip(actual, padded, origins)):
            if exp != "0":
                nonzero_checks += 1
                nonzero_agreements += value == exp
            if value == exp and exp != "0":
                mappings[(header[index], field)] += 1
        if not is_match and len(mismatch_examples) < 12:
            differences = [
                {"column": index, "declared": header[index], "csv": a, "expected_flattened": b}
                for index, (a, b) in enumerate(zip(actual, padded))
                if a != b
            ]
            mismatch_examples.append(
                {"record": number, "frame": packet["frame.number"], "differences": differences[:8]}
            )
    output["candidate_flattening_model"] = {
        "rule": "Omit first five fields; expand repeated values on comma; truncate/pad to 61 predictor cells",
        "exact_rows": matched,
        "prefix_rows": prefix_matches,
        "nonzero_cells_compared": nonzero_checks,
        "nonzero_cells_agree": nonzero_agreements,
        "prefix_lengths": dict(prefix_lengths),
        "flattened_lengths_before_padding": dict(flattened_lengths),
        "nonzero_prefix_evidence_by_packet_field": dict(per_field_evidence),
        "observed_nonzero_mappings": [
            {"declared": a, "packet_field": b, "cells": n} for (a, b), n in mappings.most_common()
        ],
        "mismatch_examples": mismatch_examples,
    }
    examples = []
    for number in (1, 2, 3, 30):
        packet = packets[number - 1]
        examples.append(
            {
                "record": number,
                "frame": packet["frame.number"],
                "csv_first_cell": records[number - 1][0],
                "packet_arp_hw_size": packet.get("arp.hw.size"),
                "arp_source_matches_second_csv_cell": normalized(
                    packet.get("arp.src.proto_ipv4", "")
                )
                == normalized(records[number - 1][1]),
                "packet_dns_names": packet.get("dns.qry.name"),
                "csv_tcp_srcport": records[number - 1][header.index("tcp.srcport")],
            }
        )
    output["packet_examples"] = examples
    result = ROOT / "reports/generated/mitm_csv_layout_audit_2026-12-11.json"
    result.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: output[key]
                for key in (
                    "rows",
                    "frames",
                    "width_counts",
                    "invalid_by_declared_field",
                    "affected_rows",
                    "affected_without_timestamp",
                )
            }
        )
    )
    print(json.dumps(output["candidate_flattening_model"]))


if __name__ == "__main__":
    run()
