"""Manually invoked, streaming Edge CSV preparation with recorded cleaning evidence."""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jsonschema import Draft202012Validator

from edgefl.data.schema import canonical
from edgefl.ids.contracts import (
    DatasetProfile,
    checked,
    load_preparation,
    read,
    reference,
    validate_manifest,
)
from edgefl.ids.preparation import write


def clean_cell(name, raw, profile):
    value = raw.strip()
    if not value:
        return "", "unavailable"
    value = canonical(name, value)
    if profile["fields"][name] == "categorical":
        return value, None
    try:
        number = Decimal(value)
        if not number.is_finite() or not math.isfinite(float(number)):
            return "", "nonfinite"
    except (InvalidOperation, ValueError, OverflowError):
        return "", "malformed_numeric"
    rule = profile["numeric_rules"].get(name, {})
    if rule.get("integer") and number != number.to_integral_value():
        return "", "invalid_integer"
    if ("minimum" in rule and number < Decimal(str(rule["minimum"]))) or (
        "maximum" in rule and number > Decimal(str(rule["maximum"]))
    ):
        return "", "outside_domain"
    return "0" if number == 0 else format(number, "f"), None


def prepare_source(root_string, source, profile, output_string):
    root, output = Path(root_string), Path(output_string)
    predictors = DatasetProfile(profile).predictors
    shard = output / (source["capture_id"] + ".csv")
    columns = ["source_sha256", "record", "capture_id", "label", *predictors]
    invalid, reasons, excluded = Counter(), Counter(), Counter()
    samples, sampled_decisions = {}, set()
    retained = total = 0
    last = None
    converters = [
        lru_cache(maxsize=4096)(lambda raw, name=name: clean_cell(name, raw, profile))
        for name in predictors
    ]
    source_path = root / source["path"]
    with (
        source_path.open(encoding="utf-8-sig", newline="") as src,
        shard.open("x", encoding="utf-8", newline="") as dst,
    ):
        reader, writer = csv.reader(src, strict=True), csv.writer(dst, lineterminator="\n")
        names = next(reader)
        if len(names) != len(set(names)) or set(names) != set(profile["fields"]):
            raise ValueError(f"Unexpected source header: {source_path}")
        indices = [names.index(name) for name in predictors]
        label_index = names.index(profile["label_field"])
        binary_index = names.index(profile["binary_label_field"])
        writer.writerow(columns)
        for total, row in enumerate(reader, 1):
            if len(row) != len(names):
                raise ValueError(f"Wrong source width: {source_path}:{total}")
            label = row[label_index].strip()
            label = profile["aliases"].get(label, label)
            if label != source["expected_label"]:
                raise ValueError(f"Unexpected label: {source_path}:{total}")
            expected_binary = 0 if label == profile["benign_label"] else 1
            if Decimal(row[binary_index]) != expected_binary:
                raise ValueError(f"Unexpected binary label: {source_path}:{total}")
            values, decisions = [], []
            for name, index, convert in zip(predictors, indices, converters):
                value, reason = convert(row[index])
                values.append(value)
                if reason:
                    invalid[name] += 1
                    reasons[f"{name}:{reason}"] += 1
                    decisions.append(f"{name}:{reason}")
                elif value != row[index]:
                    decisions.append(f"{name}:canonicalized")
            if not any(values):
                excluded["no_usable_retained_predictor"] += 1
                decisions.append("row:no_usable_retained_predictor")
                prepared_row = None
            else:
                retained += 1
                prepared_row = [source["sha256"], str(total), source["capture_id"], label, *values]
                writer.writerow(prepared_row)
            if "0" in values:
                decisions.append("valid_zero_preserved")
            novel = set(decisions) - sampled_decisions
            sample = {
                "record": total,
                "source_values": row,
                "prepared_row": prepared_row,
                "decisions": decisions,
            }
            if novel or retained == 1 or total == 1000:
                samples[total] = sample
                sampled_decisions.update(decisions)
            if prepared_row is not None:
                last = sample
            if total % 1000000 == 0:
                print(f"{source['capture_id']}: {total:,} source rows", flush=True)
    if last:
        samples[last["record"]] = last
    # Reopen the actual source and shard using logical CSV records, independently
    # recomputing sampled values without the production conversion caches.
    checked_source, checked_shard = set(), set()
    with source_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        next(reader)
        for record, row in enumerate(reader, 1):
            if record not in samples:
                continue
            sample = samples[record]
            if row != sample["source_values"]:
                raise ValueError("Source sample changed during preparation")
            expected = [
                clean_cell(name, row[index], profile)[0] for name, index in zip(predictors, indices)
            ]
            if sample["prepared_row"] is not None and expected != sample["prepared_row"][4:]:
                raise ValueError("Source sample cleaning mismatch")
            checked_source.add(record)
    actual_retained = 0
    with shard.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        if next(reader) != columns:
            raise ValueError("Prepared header mismatch")
        for row in reader:
            actual_retained += 1
            record = int(row[1])
            if record in samples:
                if row != samples[record]["prepared_row"]:
                    raise ValueError("Prepared sample mismatch")
                checked_shard.add(record)
    expected_samples = {r for r, s in samples.items() if s["prepared_row"] is not None}
    if (
        checked_source != set(samples)
        or checked_shard != expected_samples
        or actual_retained != retained
        or total != retained + sum(excluded.values())
    ):
        raise ValueError("Source review or count reconciliation failed")
    if reference(root, source_path)["sha256"] != source["sha256"]:
        raise ValueError("Original source changed during preparation")
    evidence = {
        "capture_id": source["capture_id"],
        "source_sha256": source["sha256"],
        "comparison_status": "PASS",
        "source_header": names,
        "reason_counts": dict(sorted(reasons.items())),
        "samples": [samples[r] for r in sorted(samples)],
    }
    write(output / (source["capture_id"] + "-review.json"), evidence)
    counts = {
        "input": total,
        "retained": retained,
        "excluded": dict(excluded),
        "invalid_cells": dict(sorted(invalid.items())),
    }
    print(f"Completed {source['capture_id']}: {retained:,}/{total:,} retained", flush=True)
    return source["capture_id"], reference(root, shard), counts


def verify_reuse(root_string, source, profile, output_string, shard, expected_counts):
    root = Path(root_string)
    predictors = DatasetProfile(profile).predictors
    converters = [
        lru_cache(maxsize=4096)(lambda raw, name=name: clean_cell(name, raw, profile))
        for name in predictors
    ]
    counts = {"input": 0, "retained": 0, "excluded": {}, "invalid_cells": {}}
    invalid, excluded = Counter(), Counter()
    checked(root, source)
    with (
        (root / source["path"]).open(encoding="utf-8-sig", newline="") as original,
        checked(root, shard).open(encoding="utf-8", newline="") as prepared,
    ):
        reader, existing = csv.reader(original, strict=True), csv.reader(prepared, strict=True)
        names = next(reader)
        if len(set(names)) != len(names) or set(names) != set(profile["fields"]):
            raise ValueError(f"Reuse source header mismatch: {source['capture_id']}")
        if next(existing) != ["source_sha256", "record", "capture_id", "label", *predictors]:
            raise ValueError(f"Reuse shard header mismatch: {source['capture_id']}")
        indices = [names.index(name) for name in predictors]
        for number, row in enumerate(reader, 1):
            if len(row) != len(names):
                raise ValueError(f"Reuse source width mismatch: {source['capture_id']}:{number}")
            label = profile["aliases"].get(
                row[names.index(profile["label_field"])].strip(),
                row[names.index(profile["label_field"])].strip(),
            )
            binary = Decimal(row[names.index(profile["binary_label_field"])])
            if label != source["expected_label"] or binary != (label != profile["benign_label"]):
                raise ValueError(f"Reuse label mismatch: {source['capture_id']}:{number}")
            values = []
            for name, index, convert in zip(predictors, indices, converters):
                value, reason = convert(row[index])
                values.append(value)
                if reason:
                    invalid[name] += 1
            if any(values):
                expected = [source["sha256"], str(number), source["capture_id"], label, *values]
                actual = next(existing, None)
                if actual != expected:
                    differences = [
                        name
                        for name, a, b in zip(
                            ["source_sha256", "record", "capture_id", "label", *predictors],
                            actual or [],
                            expected,
                        )
                        if a != b
                    ]
                    raise ValueError(
                        f"Reuse mismatch capture={source['capture_id']}, record={number}, fields={differences}, missing_row={actual is None}"
                    )
                counts["retained"] += 1
            else:
                excluded["no_usable_retained_predictor"] += 1
            counts["input"] += 1
        if next(existing, None) is not None:
            raise ValueError(f"Unexpected trailing reuse row: {source['capture_id']}")
    counts.update(excluded=dict(excluded), invalid_cells=dict(sorted(invalid.items())))
    if counts != expected_counts:
        raise ValueError(
            f"Reuse counts mismatch: {source['capture_id']}; expected={expected_counts}; actual={counts}"
        )
    checked(root, source)
    checked(root, shard)
    print(f"Verified reused {source['capture_id']}: {counts['retained']} rows", flush=True)
    return source["capture_id"], shard, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="data/ids/recovery/mitm-v1/manifest.json")
    parser.add_argument("--profile", default="data/ids/recovery/mitm-v1/profile.json")
    parser.add_argument("--output", default="data/ids/manual-mitm-repaired-v2")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reuse-preparation")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]

    def workspace_path(value):
        path = (root / value).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Preparation paths must stay in workspace")
        return path

    manifest_path, profile_path = workspace_path(args.manifest), workspace_path(args.profile)
    profile = DatasetProfile.load(profile_path)
    manifest = validate_manifest(root, manifest_path, profile)
    manifest_ref, profile_ref = reference(root, manifest_path), reference(root, profile_path)
    output = workspace_path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use an empty output directory; existing outputs are never overwritten")
    code_directory = output / "invocation-code"
    code_directory.mkdir()
    tool_snapshot = code_directory / "prepare_ids_csv.py"
    tool_snapshot.write_bytes(Path(__file__).read_bytes())
    (code_directory / "schema.py").write_bytes((root / "src/edgefl/data/schema.py").read_bytes())
    write(
        output / "invocation.json",
        {
            "argv": sys.argv,
            "tool": reference(root, tool_snapshot),
            "manifest": manifest_ref,
            "profile": profile_ref,
        },
    )
    results = {}
    reusable = {}
    reuse_path = workspace_path(args.reuse_preparation) if args.reuse_preparation else None
    if reuse_path:
        previous, previous_profile, previous_manifest = load_preparation(root, reuse_path)
        for key in (
            "fields",
            "labels",
            "benign_label",
            "label_field",
            "binary_label_field",
            "aliases",
            "excluded_fields",
            "numeric_rules",
        ):
            if previous_profile.values[key] != profile.values[key]:
                raise ValueError(f"Reuse cleaning semantics differ: {key}")
        old_sources = {entry["capture_id"]: entry for entry in previous_manifest["sources"]}
        for shard in previous["shards"]:
            with checked(root, shard).open(encoding="utf-8", newline="") as stream:
                reader = csv.DictReader(stream)
                first = next(reader, None)
            if first is not None:
                capture = first["capture_id"]
                reusable[capture] = (old_sources[capture], shard, previous["counts"][capture])
    reused = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for source in manifest["sources"]:
            candidate = reusable.get(source["capture_id"])
            if candidate and candidate[0] == source:
                reused.append(source["capture_id"])
                futures.append(
                    pool.submit(
                        verify_reuse,
                        str(root),
                        source,
                        profile.values,
                        str(output),
                        candidate[1],
                        candidate[2],
                    )
                )
            else:
                futures.append(
                    pool.submit(prepare_source, str(root), source, profile.values, str(output))
                )
        for future in as_completed(futures):
            capture, shard, counts = future.result()
            results[capture] = (shard, counts)
    if (
        reference(root, manifest_path) != manifest_ref
        or reference(root, profile_path) != profile_ref
    ):
        raise ValueError("Manifest or profile changed during preparation")
    value = {
        "schema_version": "ids.preparation.v1",
        "execution": "manual",
        "status": "complete",
        "manifest": manifest_ref,
        "profile": profile_ref,
        "cleaning_policy": {
            "version": "edgeiiot.manual-cleaning.v1",
            "tool": reference(root, tool_snapshot),
            "invocation": "Explicit manual invocation; exact arguments recorded in invocation.json",
            "numeric": "Edge declared boolean/hex equivalences; finite decimal output; profile integer/minimum/maximum domains; invalid values become empty",
            "categorical": "Trim whitespace and apply declared Edge zero equivalences; preserve other nonempty text",
            "missing": "Empty cells; invalid_cells counts invalid or unavailable retained measurements across all input rows",
            "zeros": "Preserve legitimate zero values",
            "excluded_fields": profile.values["excluded_fields"],
            "row_exclusion": "Only no_usable_retained_predictor; malformed CSV structure or labels abort preparation",
            "duplicates": "Retain duplicates for later global group-preserving splitting",
            "failure_descriptions": {
                "unavailable": "Measurement is empty; store it as missing.",
                "nonfinite": "Numeric measurement is NaN, infinite, or outside finite float range; store it as missing.",
                "malformed_numeric": "Measurement cannot be parsed under the declared numeric rules; store it as missing.",
                "invalid_integer": "Measurement has a fractional value where an integer is required; store it as missing.",
                "outside_domain": "Measurement exceeds the profile's allowed range; store it as missing.",
                "no_usable_retained_predictor": "All retained predictors are missing; exclude the row.",
            },
            "review": "Per-source review JSON records first/last retained, record 1000 when present, first observed cleaning decisions and preserved zero; reread original and prepared files to compare samples",
        },
        "shards": [results[s["capture_id"]][0] for s in manifest["sources"]],
        "counts": {s["capture_id"]: results[s["capture_id"]][1] for s in manifest["sources"]},
    }
    if reuse_path:
        reused.sort()
        write(
            output / "reuse-verification.json",
            {
                "status": "PASS",
                "captures": reused,
                "preparation": reference(root, reuse_path),
                "method": "full source-to-shard streaming comparison",
            },
        )
        value["schema_version"] = "ids.preparation.v1.1"
        value["reuse"] = {
            "preparation": reference(root, reuse_path),
            "captures": reused,
            "verification": reference(root, output / "reuse-verification.json"),
        }
    Draft202012Validator(read(root / "src/edgefl/schemas/ids_preparation.schema.json")).validate(
        value
    )
    write(output / "preparation.json", value)
    print(
        json.dumps(
            {
                "status": "complete",
                "sources": len(results),
                "input": sum(c[1]["input"] for c in results.values()),
                "retained": sum(c[1]["retained"] for c in results.values()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
