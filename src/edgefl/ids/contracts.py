"""Checked source identities and manually prepared CSV observations."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator

from edgefl.config import canonical_json, workspace_path
from edgefl.data.storage import sha256


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


@lru_cache(maxsize=65536)
def feature_encoding(values):
    """Reuse canonical representations for repeated cleaned predictor vectors."""
    encoded = canonical_json(values)
    return encoded, hashlib.sha256(encoded.encode()).hexdigest()


def checked(root, reference):
    path = workspace_path(root, reference["path"])
    try:
        actual = sha256(path)
    except FileNotFoundError as exc:
        raise ValueError(
            f"Missing artifact path={reference['path']!r}; entry={reference!r}"
        ) from exc
    if actual != reference["sha256"]:
        raise ValueError(
            f"Artifact hash mismatch path={reference['path']!r}; expected={reference['sha256']}; actual={actual}; entry={reference!r}"
        )
    return path


def reference(root, path):
    return {"path": path.resolve().relative_to(root.resolve()).as_posix(), "sha256": sha256(path)}


@dataclass(frozen=True)
class DatasetProfile:
    values: dict

    @classmethod
    def load(cls, path):
        value = read(path)
        required = {
            "schema_version",
            "dataset_version",
            "fields",
            "labels",
            "benign_label",
            "label_field",
            "binary_label_field",
            "aliases",
            "excluded_fields",
            "extraction",
            "preparation",
            "numeric_rules",
        }
        if set(value) - {"source_scope"} != required or value["schema_version"] != "ids.profile.v1":
            raise ValueError("Invalid dataset profile")
        if not value["fields"] or set(value["fields"].values()) - {"numeric", "categorical"}:
            raise ValueError("Invalid profile field definitions")
        if not set(value["numeric_rules"]) <= {
            k for k, kind in value["fields"].items() if kind == "numeric"
        }:
            raise ValueError("Numeric domain rule references a nonnumeric field")
        labels = value["labels"]
        if (
            len(labels) < 2
            or len(set(labels)) != len(labels)
            or value["benign_label"] not in labels
        ):
            raise ValueError("Invalid profile labels")
        excluded = set(value["excluded_fields"])
        label_fields = {value["label_field"], value["binary_label_field"]} - {None}
        if not label_fields <= excluded or not excluded <= set(value["fields"]):
            raise ValueError("Label fields must be excluded from profile predictors")
        if not set(value["aliases"].values()) <= set(labels) or value["preparation"] != "manual":
            raise ValueError("Invalid profile alias or preparation policy")
        if "source_scope" in value:
            scope = value["source_scope"]
            schema = json.loads(
                files("edgefl").joinpath("schemas/ids_source_scope.schema.json").read_text()
            )
            errors = list(Draft202012Validator(schema).iter_errors(scope))
            if errors:
                raise ValueError(
                    f"Profile source_scope schema error at {list(errors[0].absolute_path)}: {errors[0].message}"
                )
            if scope["dataset_version"] != value["dataset_version"]:
                raise ValueError(
                    f"Profile source_scope version expected={value['dataset_version']!r}; actual={scope['dataset_version']!r}"
                )
            declared = Counter(s["expected_label"] for s in scope["sources"])
            if dict(declared) != scope["sources_per_label"] or set(declared) != set(labels):
                raise ValueError(
                    f"Profile source_scope counts or vocabulary inconsistent; expected={scope['sources_per_label']}; actual={dict(declared)}"
                )
            for key in ("capture_id", "path"):
                items = scope["sources"] + scope["exclusions"]
                if len({s[key] for s in items}) != len(items):
                    raise ValueError(f"Profile source_scope duplicates {key}")
        return cls(value)

    @property
    def predictors(self):
        return tuple(k for k in self.values["fields"] if k not in self.values["excluded_fields"])


def validate_manifest(root, path, profile):
    value = read(path)
    schema = json.loads(
        files("edgefl").joinpath("schemas/raw_csv_manifest.schema.json").read_text()
    )
    errors = list(Draft202012Validator(schema).iter_errors(value))
    if errors:
        error = errors[0]
        location = list(error.absolute_path)
        entry = value
        if len(location) >= 2 and location[0] in ("sources", "exclusions"):
            entry = value[location[0]][location[1]]
        raise ValueError(
            f"Manifest schema error at {location}: {error.message}; actual={error.instance!r}; entry={entry!r}"
        )
    if value["dataset_version"] != profile.values["dataset_version"]:
        raise ValueError(
            f"Dataset version differs from profile; expected={profile.values['dataset_version']!r}; actual={value['dataset_version']!r}"
        )
    if value["label_aliases"] != profile.values["aliases"]:
        raise ValueError(
            f"Label aliases differ from profile; expected={profile.values['aliases']!r}; actual={value['label_aliases']!r}"
        )
    entries = value["sources"] + value["exclusions"]
    for key in ("path", "capture_id", "sha256"):
        indexed = defaultdict(list)
        for section in ("sources", "exclusions"):
            for index, entry in enumerate(value[section]):
                indexed[entry[key]].append({"location": f"{section}[{index}]", "entry": entry})
        conflicts = {identity: items for identity, items in indexed.items() if len(items) > 1}
        if conflicts:
            raise ValueError(f"Duplicate source identity: {key}; conflicts={conflicts!r}")
    labels = {s["expected_label"] for s in value["sources"]}
    expected_labels = set(profile.values["labels"])
    if labels != expected_labels:
        unexpected = [
            {"location": f"sources[{i}]", "entry": s}
            for i, s in enumerate(value["sources"])
            if s["expected_label"] not in expected_labels
        ]
        missing_entries = [
            s
            for s in profile.values.get("source_scope", {}).get("sources", [])
            if s["expected_label"] in expected_labels - labels
        ]
        raise ValueError(
            f"Manifest source labels differ from profile; missing={sorted(expected_labels - labels)!r}; unexpected={sorted(labels - expected_labels)!r}; entries={unexpected!r}; missing expected entries={missing_entries!r}"
        )
    if "source_scope" in profile.values:
        validate_source_scope(value, profile.values["source_scope"], profile.values["benign_label"])
    for source in entries:
        try:
            workspace_path(root, source["path"])
        except ValueError as exc:
            raise ValueError(f"Invalid source path; entry={source!r}; {exc}") from exc
    for source in value["sources"]:
        checked(root, source)
        if "derivation" in source:
            receipt = read(checked(root, source["derivation"]))
            recovery_schema = json.loads(
                files("edgefl").joinpath("schemas/ids_csv_recovery.schema.json").read_text()
            )
            errors = list(Draft202012Validator(recovery_schema).iter_errors(receipt))
            if errors:
                raise ValueError(
                    f"Recovery receipt schema error: {errors[0].message}; entry={source!r}"
                )
            if (
                receipt.get("schema_version") != "ids.csv-recovery.v1"
                or receipt.get("status") != "complete"
                or receipt.get("output") != {k: source[k] for k in ("path", "sha256")}
                or receipt.get("capture_id") != source["capture_id"]
                or receipt.get("expected_label") != source["expected_label"]
            ):
                raise ValueError(f"Invalid recovery lineage: entry={source!r}")
            for dependency in [
                *receipt["inputs"].values(),
                receipt["evidence"],
                receipt["verification"],
                *receipt["code"],
            ]:
                checked(root, dependency)
            if "preferences" in receipt:
                checked(root, receipt["preferences"])
            verification = read(checked(root, receipt["verification"]))
            if verification.get("status") != "PASS" or verification.get("rows") != receipt["rows"]:
                raise ValueError(f"Recovery verification incomplete: entry={source!r}")
    return value


def validate_source_scope(manifest, scope, benign_label):
    """Apply a version's configured recording inventory independently of class coverage."""
    problems = []
    actual_counts = Counter(s["expected_label"] for s in manifest["sources"])
    expected_attacks = sum(
        n for label, n in scope["sources_per_label"].items() if label != benign_label
    )
    actual_attacks = sum(n for label, n in actual_counts.items() if label != benign_label)
    if expected_attacks != actual_attacks:
        problems.append(
            f"attack recordings expected count={expected_attacks}, actual count={actual_attacks}"
        )
    for label, expected in scope["sources_per_label"].items():
        actual = actual_counts[label]
        if actual != expected:
            problems.append(f"label={label!r} expected count={expected}, actual count={actual}")
    for section in ("sources", "exclusions"):
        expected = {s["capture_id"]: s for s in scope[section]}
        actual = {s["capture_id"]: (i, s) for i, s in enumerate(manifest[section])}
        if len(expected) != len(actual):
            problems.append(f"{section} expected count={len(expected)}, actual count={len(actual)}")
        for capture in sorted(expected.keys() - actual.keys()):
            problems.append(
                f"{section} missing capture={capture!r}; expected entry={expected[capture]!r}"
            )
        for capture in sorted(actual.keys() - expected.keys()):
            index, entry = actual[capture]
            problems.append(
                f"{section}[{index}] unexpected capture={capture!r}; actual entry={entry!r}"
            )
        for capture in sorted(expected.keys() & actual.keys()):
            index, entry = actual[capture]
            for field, wanted in expected[capture].items():
                if entry.get(field) != wanted:
                    problems.append(
                        f"{section}[{index}] capture={capture!r} field={field}; expected={wanted!r}; actual={entry.get(field)!r}; entry={entry!r}"
                    )
    if problems:
        raise ValueError(
            f"Source scope mismatch dataset_version={scope['dataset_version']!r}; "
            + "; ".join(problems)
        )


def observations(root, preparation, profile):
    """Stream manual outputs. Empty retained cells represent missing measurements."""
    predictors = profile.predictors
    columns = ["source_sha256", "record", "capture_id", "label", *predictors]

    @lru_cache(maxsize=65536)
    def numeric(name, raw):
        if not math.isfinite(float(raw)):
            raise ValueError("Nonfinite prepared numeric predictor")
        number = Decimal(raw)
        rule = profile.values["numeric_rules"].get(name, {})
        if (
            ("minimum" in rule and number < Decimal(str(rule["minimum"])))
            or ("maximum" in rule and number > Decimal(str(rule["maximum"])))
            or (rule.get("integer", False) and number != number.to_integral_value())
        ):
            raise ValueError(f"Prepared predictor violates profile domain: {name}")
        return "0" if number == 0 else format(number.normalize(), "f")

    for shard in preparation["shards"]:
        with checked(root, shard).open(encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != columns:
                raise ValueError("Prepared shard column order differs from profile contract")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError("Prepared row width mismatch")
                record = int(row["record"])
                if record < 1:
                    raise ValueError("Invalid original logical record")
                normalized = []
                for name in predictors:
                    raw = row[name].strip()
                    if raw and profile.values["fields"][name] == "numeric":
                        raw = numeric(name, raw)
                    normalized.append(raw)
                values = tuple(normalized)
                if not any(values):
                    raise ValueError("Prepared row has no usable predictors")
                identity = f"{row['source_sha256']}:{record}"
                group = feature_encoding(values)[1]
                yield identity, row, values, group


def load_preparation(root, path):
    value = read(path)
    schema = json.loads(files("edgefl").joinpath("schemas/ids_preparation.schema.json").read_text())
    errors = list(Draft202012Validator(schema).iter_errors(value))
    if errors:
        error = errors[0]
        location = ".".join(map(str, error.absolute_path)) or "root"
        if error.validator == "required":
            missing = next(key for key in error.validator_value if key not in error.instance)
            location = f"{location}.{missing}" if location != "root" else missing
            detail = "required field is missing"
        else:
            detail = {
                "type": "wrong value type",
                "pattern": "value must match the declared format and contain text",
                "minLength": "description must contain text",
                "maxLength": f"text exceeds {error.validator_value} characters",
                "additionalProperties": "contains an unsupported field",
                "const": "value does not match the required contract",
            }.get(error.validator, f"violates {error.validator} rule")
        raise ValueError(f"Preparation schema error at {location}: {detail}")
    required = {
        "schema_version",
        "execution",
        "status",
        "manifest",
        "profile",
        "cleaning_policy",
        "shards",
        "counts",
    }
    if set(value) - {"reuse"} != required or value["schema_version"] not in (
        "ids.preparation.v1",
        "ids.preparation.v1.1",
    ):
        raise ValueError("Invalid manual preparation completion")
    if value["execution"] != "manual" or value["status"] != "complete":
        raise ValueError("Manual CSV preparation is pending")
    if (
        not value["shards"]
        or not isinstance(value["cleaning_policy"], dict)
        or not value["cleaning_policy"]
    ):
        raise ValueError("Preparation requires shards and an explicit cleaning policy")
    if "reuse" in value:
        checked(root, value["reuse"]["preparation"])
        verification = read(checked(root, value["reuse"]["verification"]))
        if (
            verification.get("status") != "PASS"
            or verification.get("captures") != value["reuse"]["captures"]
        ):
            raise ValueError("Reuse verification differs from completion record")
    profile = DatasetProfile.load(checked(root, value["profile"]))
    if set(value["cleaning_policy"]["excluded_fields"]) != set(profile.values["excluded_fields"]):
        raise ValueError("Cleaning policy excluded_fields differ from the referenced profile")
    manifest = validate_manifest(root, checked(root, value["manifest"]), profile)
    return value, profile, manifest
