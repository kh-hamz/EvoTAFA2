"""Freeze training-only transformations as a checked Step 3 artifact."""

import json
import sqlite3
import time

from edgefl.client_data.preprocessing import FrozenPreprocessor, PreprocessorTrainer
from edgefl.data.storage import write_json
from edgefl.ids.contracts import DatasetProfile, checked, digest, read, reference
from edgefl.ids.preparation import write


def open_membership(root, split_path):
    split = read(split_path)
    if split["schema_version"] != "ids.split.v1":
        raise ValueError("Unsupported standalone split")
    prepared = read(checked(root, split["preparation"]))
    if prepared["manifest"] != split["manifest"] or prepared["profile"] != split["profile"]:
        raise ValueError("Split lineage mismatch")
    checked(root, split["manifest"])
    profile = DatasetProfile.load(checked(root, split["profile"]))
    path = checked(root, split["membership"])
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    return split, profile, db


def fit(root, split_path, output):
    """Fit solely from frozen train membership and publish its provenance last."""
    split, profile, db = open_membership(root, split_path)
    started = time.monotonic()
    expected_counts = split["counts"]["train"]
    progress = {
        "status": "RUNNING",
        "fitting_role": "train",
        "observations": 0,
        "expected_observations": sum(expected_counts.values()),
        "group_label_pairs": 0,
    }
    try:
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "progress.json", progress)
        trainer = PreprocessorTrainer(
            profile.predictors,
            set(),
            set(),
            128,
            output / "categories.sqlite",
            profile.values["fields"],
        )
        try:
            for features, label, multiplicity in db.execute(
                "SELECT (SELECT features FROM observations sample WHERE sample.gid=support.gid LIMIT 1), "
                "support.label,support.n FROM ("
                "SELECT gid,label,count(*) n FROM observations WHERE role='train' GROUP BY gid,label"
                ") support ORDER BY support.gid,support.label"
            ):
                previous_observations = trainer.observations
                trainer.observe(tuple(json.loads(features)), label, multiplicity)
                progress["group_label_pairs"] += 1
                if previous_observations // 100000 != trainer.observations // 100000:
                    progress.update(
                        observations=trainer.observations,
                        elapsed_seconds=time.monotonic() - started,
                    )
                    write_json(output / "progress.json", progress)
            specification = trainer.finish()
        except BaseException as exc:
            progress.update(
                status="FAILED",
                observations=trainer.observations,
                error=f"{type(exc).__name__}: {exc}",
            )
            write_json(output / "progress.json", progress)
            raise
        finally:
            trainer.close()
    finally:
        db.close()
    if specification["label_support"] != expected_counts:
        progress.update(
            status="FAILED",
            observations=specification["fitting_observations"],
            error="Training membership counts differ from split",
        )
        write_json(output / "progress.json", progress)
        raise ValueError(
            f"Preprocessing train membership differs from frozen split; "
            f"expected={expected_counts!r}; actual={specification['label_support']!r}"
        )
    transformer = FrozenPreprocessor(specification)
    features = transformer.specification["variants"]["base"]["output_features"]
    feature_order = [feature["name"] for feature in features]
    labels = profile.values["labels"]
    write(output / "transformer.json", specification)
    artifact = {
        "schema_version": "ids.preprocessing.v1",
        "split": reference(root, split_path),
        "profile": split["profile"],
        "manifest": split["manifest"],
        "preparation": split["preparation"],
        "transformer": reference(root, output / "transformer.json"),
        "feature_order": feature_order,
        "feature_order_sha256": digest(feature_order),
        "labels": labels,
        "label_order_sha256": digest(labels),
        "fitting_role": "train",
        "fitting_observations": specification["fitting_observations"],
        "label_support": specification["label_support"],
        "max_categories": 128,
        "fitting_method": "weighted_feature_group_labels.v1",
        "fitting_group_label_pairs": progress["group_label_pairs"],
    }
    write(output / "preprocessing.json", artifact)
    progress.update(
        status="COMPLETE",
        observations=specification["fitting_observations"],
        elapsed_seconds=time.monotonic() - started,
    )
    write_json(output / "progress.json", progress)
    return artifact


def load_frozen(root, path, split_path, split, profile):
    """Reject stale split, profile, vocabulary or transformer references before training."""
    artifact = read(path)
    if artifact.get("schema_version") != "ids.preprocessing.v1":
        raise ValueError("Unsupported frozen IDS preprocessing artifact")
    if artifact.get("split") != reference(root, split_path):
        raise ValueError("Frozen preprocessing split identity differs from training split")
    for key in ("profile", "manifest", "preparation"):
        if artifact.get(key) != split[key]:
            raise ValueError(f"Frozen preprocessing {key} identity differs from training split")
    specification = read(checked(root, artifact["transformer"]))
    transformer = FrozenPreprocessor(specification)
    feature_order = [
        feature["name"] for feature in specification["variants"]["base"]["output_features"]
    ]
    labels = profile.values["labels"]
    expected_support = split["counts"]["train"]
    if (
        artifact.get("feature_order") != feature_order
        or artifact.get("feature_order_sha256") != digest(feature_order)
        or artifact.get("labels") != labels
        or artifact.get("label_order_sha256") != digest(labels)
        or artifact.get("fitting_role") != "train"
        or artifact.get("label_support") != expected_support
        or artifact.get("fitting_observations") != sum(expected_support.values())
        or specification["input_fields"] != list(profile.predictors)
        or specification.get("field_definitions") != profile.values["fields"]
        or specification["label_support"] != expected_support
        or specification["fitting_observations"] != sum(expected_support.values())
    ):
        raise ValueError(
            "Frozen preprocessing feature, label or training-membership contract mismatch"
        )
    return artifact, transformer
