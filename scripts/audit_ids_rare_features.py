"""Manually audit CSV semantics and export unlabeled causal packet candidates."""

import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, deque
from decimal import Decimal, InvalidOperation
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from edgefl.data.schema import projected_time
from edgefl.data.storage import sha256

SOURCES = (
    ("Fingerprinting", "OS_Fingerprinting_attack.csv", "OS Fingerprinting attack.pcap"),
    ("MITM", "MITM_attack.csv", "MITM (ARP spoofing + DNS) Attack.pcap"),
    ("DDoS_ICMP", "DDoS_ICMP_Flood_attack.csv", "DDoS ICMP Flood Attacks.pcap"),
)
FIELDS = (
    "frame.number",
    "frame.time_epoch",
    "frame.len",
    "ip.proto",
    "ip.ttl",
    "tcp.flags",
    "arp.opcode",
    "icmp.type",
)
CANDIDATES = (
    "is_icmp",
    "is_tcp",
    "is_udp",
    "is_arp",
    "frame_length",
    "ip_ttl",
    "tcp_flags",
    "arp_opcode",
    "icmp_type",
    "preceding_packets_1s",
)


def csv_audit(path, limit):
    counts, examples = Counter(), {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for record, row in enumerate(reader, 1):
            if limit and record > limit:
                break
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV record {path}:{record}")
            counts["rows"] += 1
            if projected_time(row["frame.time"].strip()) is None:
                counts["unusable_timestamps"] += 1
                examples.setdefault("unusable_timestamp_record", record)
            for field in ("tcp.srcport", "tcp.dstport", "udp.port"):
                try:
                    value = Decimal(row[field])
                    valid = (
                        value.is_finite()
                        and value == value.to_integral_value()
                        and 0 <= value <= 65535
                    )
                except InvalidOperation:
                    valid = False
                if not valid:
                    counts[f"invalid_{field}"] += 1
                    examples.setdefault(f"invalid_{field}_record", record)
            if row["icmp.checksum"].strip().lower().startswith("0x"):
                counts["explicit_hex_icmp_checksum"] += 1
    return {
        "path": str(path),
        "sha256": sha256(path),
        "counts": dict(counts),
        "examples": examples,
        "coverage": "bounded_prefix" if limit else "complete",
        "limit": limit or None,
    }


def integer(value):
    if not value:
        return 0
    return int(value, 16) if value.lower().startswith("0x") else int(value)


def packet_vectors(rows):
    history, previous, uncertain_until = deque(), None, None
    for row in rows:
        stamp = Decimal(row["frame.time_epoch"])
        if not stamp.is_finite():
            raise ValueError(f"Invalid packet timestamp at {row['frame.number']}")
        if previous is not None and stamp < previous:
            uncertain_until = max(previous + 1, uncertain_until or previous + 1)
            history.clear()
        while history and history[0] < stamp - 1:
            history.popleft()
        prior_count = (
            None if uncertain_until is not None and stamp < uncertain_until else len(history)
        )
        protocol = integer(row["ip.proto"])
        vector = (
            int(protocol == 1),
            int(protocol == 6),
            int(protocol == 17),
            int(bool(row["arp.opcode"])),
            integer(row["frame.len"]),
            integer(row["ip.ttl"]),
            integer(row["tcp.flags"]),
            integer(row["arp.opcode"]),
            integer(row["icmp.type"]),
            prior_count,
        )
        yield row["frame.number"], str(stamp), vector
        history.append(stamp)
        previous = stamp


def pcap_audit(path, executable, output, limit):
    extracted = output / (path.stem + ".tsv")
    command = [
        str(executable),
        "-n",
        "-r",
        str(path),
        "-T",
        "fields",
        "-E",
        "header=y",
        "-E",
        "occurrence=f",
    ]
    if limit:
        command.extend(("-c", str(limit)))
    for field in FIELDS:
        command.extend(("-e", field))
    with extracted.open("x", encoding="utf-8", newline="") as stream:
        result = subprocess.run(
            command, stdout=stream, stderr=subprocess.PIPE, timeout=180, check=False
        )
    if result.returncode:
        raise ValueError(
            f"Packet decode failed for {path}: {result.stderr.decode(errors='replace')[:500]}"
        )
    patterns, protocols, count, missing_rates = set(), Counter(), 0, 0
    candidate_path = output / (path.stem + ".candidates.csv")
    with (
        extracted.open(encoding="utf-8", newline="") as stream,
        candidate_path.open("x", encoding="utf-8", newline="") as destination,
    ):
        writer = csv.writer(destination)
        writer.writerow(("frame_number", "time_epoch", *CANDIDATES))
        for frame, stamp, vector in packet_vectors(csv.DictReader(stream, delimiter="\t")):
            count += 1
            missing_rates += vector[-1] is None
            patterns.add(vector)
            protocols.update(name for name, present in zip(CANDIDATES[:4], vector[:4]) if present)
            writer.writerow((frame, stamp, *vector))
    return {
        "path": str(path),
        "sha256": sha256(path),
        "frames": count,
        "coverage": "bounded_prefix" if limit else "complete",
        "limit": limit or None,
        "protocol_counts": dict(protocols),
        "distinct_candidate_vectors": len(patterns),
        "candidate_csv": str(candidate_path),
        "candidate_sha256": sha256(candidate_path),
        "unavailable_preceding_window_rows": missing_rates,
        "label_status": "unlabeled packets; capture name does not establish packet attack labels",
        "window": "earlier frames with time >= current time minus one second; missing after timestamp regression until previous time plus one second",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--icmp-limit", type=int, default=100000)
    parser.add_argument(
        "--tshark", type=Path, default=Path("C:/Program Files/Wireshark/tshark.exe")
    )
    args = parser.parse_args()
    if args.icmp_limit < 1:
        parser.error("--icmp-limit must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.root / "archive/Edge-IIoTset dataset/Attack traffic"
    audit = {"schema_version": "ids.rare-feature-audit.v1", "sources": []}
    for label, csv_name, packet_name in SOURCES:
        limit = args.icmp_limit if label == "DDoS_ICMP" else 0
        try:
            packets = pcap_audit(folder / packet_name, args.tshark, args.output, limit)
            packets["status"] = "complete"
        except ValueError as exc:
            packets = {
                "status": "failed",
                "path": str(folder / packet_name),
                "error": str(exc),
                "limit": limit or None,
                "partial_outputs_usable_for_training": False,
            }
        audit["sources"].append(
            {
                "label_under_investigation": label,
                "csv": csv_audit(folder / csv_name, limit),
                "pcap": packets,
            }
        )
    with (args.output / "audit.json").open("x", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output / "audit.json")


if __name__ == "__main__":
    main()
