"""Shared centralized learning and portable model bundles for dataset profiles."""

import hashlib
import json
import math
import os
import shutil
import time
from collections import Counter, deque
from contextlib import ExitStack
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

from edgefl.client_data.preprocessing import FrozenPreprocessor
from edgefl.ids.contracts import DatasetProfile, checked, digest, read, reference
from edgefl.ids.preparation import write
from edgefl.ids.preprocessing import load_frozen, open_membership
from edgefl.ids.safety import checked_float32, checked_probabilities, checked_scores
from edgefl.learning import checkpoints, metrics, models, training


class ArrayRows(Dataset):
    def __init__(self, x, y):
        self.x, self.y = x, y

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return torch.tensor(self.x[index], dtype=torch.float32), torch.tensor(int(self.y[index]))

    def __getitems__(self, indices):
        return torch.from_numpy(self.x[indices]), torch.from_numpy(self.y[indices])

    @staticmethod
    def collate_batch(batch):
        return batch

    def close(self):
        self.x._mmap.close()
        self.y._mmap.close()


class StreamingTestRows(IterableDataset):
    """Score the complete ordered test membership with bounded transformation caching."""

    def __init__(self, db, profile, transformer, progress):
        self.db, self.profile, self.transformer, self.progress = db, profile, transformer, progress
        self.pending = deque()
        self.cursor = None
        self.counts = Counter()
        self.groups = {label: set() for label in profile.values["labels"]}
        self.inputs = {label: set() for label in profile.values["labels"]}

    def __iter__(self):
        labels = {label: index for index, label in enumerate(self.profile.values["labels"])}

        @lru_cache(maxsize=1250000)
        def transform(encoded):
            vector = checked_float32(
                self.transformer.transform(self.profile.predictors, tuple(json.loads(encoded))),
                "streamed test",
            )
            canonical = vector.copy()
            canonical[canonical == 0] = 0
            return vector, hashlib.sha256(canonical.tobytes()).hexdigest()

        self.cursor = self.db.execute(
            "SELECT oid,capture,label,gid,features FROM observations "
            "INDEXED BY sqlite_autoindex_observations_1 WHERE role='test' ORDER BY oid"
        )
        completed = 0
        try:
            for identity, capture, label, group, encoded in self.cursor:
                vector, fingerprint = transform(encoded)
                self.pending.append((capture, label))
                self.counts[label] += 1
                self.groups[label].add(group)
                self.inputs[label].add(fingerprint)
                completed += 1
                if completed % 10000 == 0:
                    self.progress({"phase": "streaming_test", "completed_rows": completed})
                yield torch.from_numpy(vector), torch.tensor(labels[label], dtype=torch.int64)
        finally:
            self.close()

    def support(self):
        return {
            label: {
                "rows": self.counts[label],
                "cleaned_groups": len(self.groups[label]),
                "model_input_groups": len(self.inputs[label]),
            }
            for label in self.profile.values["labels"]
        }

    def close(self):
        if self.cursor is not None:
            self.cursor.close()
            self.cursor = None


def arrays(db, role, profile, transformer, output, progress=None):
    count = db.execute("SELECT count(*) FROM observations WHERE role=?", (role,)).fetchone()[0]
    if not count:
        raise ValueError(f"Empty data role: {role}")
    width = len(transformer.specification["variants"]["base"]["output_features"])
    needed = count * (width * 4 + 8) + 1024 * 1024
    reusable = sum(
        (output / f"{role}.{suffix}.npy").stat().st_size
        for suffix in ("x", "y")
        if (output / f"{role}.{suffix}.npy").exists()
    )
    if shutil.disk_usage(output).free + reusable < needed:
        raise ValueError(f"Insufficient disk for {role}; required_bytes={needed}")
    x = y = None
    started = time.monotonic()
    counts = Counter()
    completed = 0

    @lru_cache(maxsize=1250000)
    def transform(encoded):
        return checked_float32(
            transformer.transform(profile.predictors, tuple(json.loads(encoded))),
            f"role={role}",
        )

    def update():
        if progress is not None:
            progress(
                {
                    "phase": "preparing_arrays",
                    "role": role,
                    "expected_rows": count,
                    "completed_rows": completed,
                    "elapsed_seconds": time.monotonic() - started,
                    "transform_cache_hits": transform.cache_info().hits,
                    "transform_cache_misses": transform.cache_info().misses,
                }
            )

    try:
        update()
        x = np.lib.format.open_memmap(
            output / f"{role}.x.npy", mode="w+", dtype="float32", shape=(count, width)
        )
        y = np.lib.format.open_memmap(
            output / f"{role}.y.npy", mode="w+", dtype="int64", shape=(count,)
        )
        labels = profile.values["labels"]
        for identity, features, label in db.execute(
            "SELECT oid,features,label FROM observations INDEXED BY sqlite_autoindex_observations_1 "
            "WHERE role=? ORDER BY oid",
            (role,),
        ):
            try:
                vector = transform(features)
            except ValueError as exc:
                raise ValueError(f"role={role}, observation={identity}: {exc}") from exc
            x[completed] = vector
            y[completed] = labels.index(label)
            completed += 1
            counts[label] += 1
            if completed % 10000 == 0:
                update()
        if completed != count:
            raise ValueError(f"Array row count changed for {role}")
        expected = dict(
            db.execute(
                "SELECT label,count(*) FROM observations WHERE role=? GROUP BY label", (role,)
            )
        )
        if dict(counts) != expected:
            raise ValueError(f"Array class support mismatch for {role}")
        x.flush()
        y.flush()
        update()
        return ArrayRows(x, y)
    except BaseException:
        for array in (x, y):
            if array is not None:
                array._mmap.close()
        raise


def training_config(path):
    value = read(path)
    keys = {"schema_version", "device", "threads", "seed", "learning_rate", "batch_size", "epochs"}
    if (
        set(value) - {"class_weights", "adam_backend"} != keys
        or value["schema_version"] != "ids.training.v1"
    ):
        raise ValueError("Invalid standalone training configuration")
    for name in ("threads", "batch_size", "epochs"):
        if type(value[name]) is not int or value[name] < 1:
            raise ValueError(f"Invalid training setting: {name}")
    if (
        type(value["seed"]) is not int
        or value["device"] not in ("cpu", "cuda")
        or not 0 < value["learning_rate"] < 1
    ):
        raise ValueError("Invalid device, seed or learning rate")
    weights = value.get("class_weights", {})
    backend = value.get("adam_backend", "standard")
    if backend not in ("standard", "fused_cuda") or (
        backend == "fused_cuda" and value["device"] != "cuda"
    ):
        raise ValueError("Invalid Adam backend or device")
    if not isinstance(weights, dict) or any(
        not isinstance(label, str)
        or type(weight) not in (int, float)
        or not math.isfinite(weight)
        or not 0 < weight <= float(np.finfo(np.float32).max)
        for label, weight in weights.items()
    ):
        raise ValueError("Class weights must map labels to positive finite float32 values")
    converted = np.asarray(list(weights.values()), dtype=np.float32)
    if not np.isfinite(converted).all() or (converted <= 0).any():
        raise ValueError(
            "Class weights must remain positive finite values after float32 conversion"
        )
    return value


def role_support(db, role, profile, transformer):
    """Count unique cleaned groups and Float32 model inputs once per evaluation role."""
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA temp.cache_size=-16384")
    db.execute(
        "CREATE TEMP TABLE IF NOT EXISTS transformed_support(label TEXT, fingerprint TEXT, PRIMARY KEY(label,fingerprint))"
    )
    db.execute("DELETE FROM transformed_support")
    counts = {label: {"rows": 0, "cleaned_groups": 0} for label in profile.values["labels"]}
    query = (
        "SELECT gid,label,count(*),(SELECT features FROM observations sample "
        "WHERE sample.gid=members.gid AND sample.role=members.role LIMIT 1) FROM observations members "
        "WHERE role=? GROUP BY gid,label"
    )
    for group, label, rows, encoded in db.execute(query, (role,)):
        vector = checked_float32(
            transformer.transform(profile.predictors, tuple(json.loads(encoded))),
            f"role={role}, group={group}",
        )
        # Positive and negative zero represent the same numerical input.
        vector[vector == 0] = 0
        fingerprint = hashlib.sha256(vector.tobytes()).hexdigest()
        db.execute("INSERT OR IGNORE INTO transformed_support VALUES(?,?)", (label, fingerprint))
        counts[label]["rows"] += rows
        counts[label]["cleaned_groups"] += 1
    transformed = dict(db.execute("SELECT label,count(*) FROM transformed_support GROUP BY label"))
    for label, support in counts.items():
        support["model_input_groups"] = transformed.get(label, 0)
    db.execute("DROP TABLE transformed_support")
    return counts


def label_metrics(report, labels, support):
    """Add named class metrics with explicit absent-support semantics."""
    confusion = np.asarray(report["confusion"])
    per_class = {}
    for index, label in enumerate(labels):
        actual = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        true_positive = int(confusion[index, index])
        per_class[label] = {
            **support[label],
            "predicted_rows": predicted,
            "true_positives": true_positive,
            "precision": true_positive / predicted if predicted else (0.0 if actual else None),
            "precision_reason": None if predicted else "no_predicted_support",
            "recall": true_positive / actual if actual else None,
            "recall_reason": None if actual else "no_class_support",
        }
        if actual != support[label]["rows"]:
            raise ValueError(f"Evaluation support mismatch for {label}")
    report["labels"] = labels
    report["per_class"] = per_class
    return report


def checkpoint_score(report, epoch):
    return report["macro_f1"], -(report["benign_fpr"] or 0), -epoch


def train(
    root,
    split_path,
    config_path,
    output,
    preprocessing_path=None,
    retry_incomplete=False,
    array_cache=None,
):
    if retry_incomplete:
        from filelock import FileLock

        with FileLock(str(output) + ".retry.lock", timeout=0):
            return _train_attempt(
                root, split_path, config_path, output, preprocessing_path, True, array_cache
            )
    return _train_attempt(
        root, split_path, config_path, output, preprocessing_path, False, array_cache
    )


def _train_attempt(
    root, split_path, config_path, output, preprocessing_path, retry_incomplete, array_cache
):
    if output.exists() and not retry_incomplete:
        raise FileExistsError(f"Training output already exists: {output}")
    if retry_incomplete:
        import psutil

        previous = read(output / "progress.json")
        if (
            previous.get("status") != "FAILED"
            or previous.get("phase") != "preparing_arrays"
            or any(
                (output / name).exists() for name in ("bundle.json", "history.json", "weights.pt")
            )
            or psutil.pid_exists(previous["pid"])
        ):
            raise ValueError(
                "Retry requires a stopped failed array preparation without model history"
            )
        archive = output / f"failure-{digest(previous)}.json"
        if not archive.exists():
            write(archive, previous)
    owned = retry_incomplete
    state = {"status": "RUNNING", "phase": "validating_inputs", "pid": os.getpid()}

    def progress(event):
        nonlocal owned
        if not owned:
            output.mkdir(parents=True, exist_ok=False)
            owned = True
        state.update(event, updated_unix=time.time())
        try:
            write(output / "progress.json", state, overwrite=True)
        except PermissionError as exc:
            # Keep computing while a Windows reader temporarily locks telemetry.
            state["progress_write_warning"] = str(exc)[:320]

    try:
        with ExitStack() as resources:
            result = _train(
                root,
                split_path,
                config_path,
                output,
                preprocessing_path,
                resources,
                progress,
                retry_incomplete,
                array_cache,
            )
    except BaseException as exc:
        try:
            if owned:
                progress(
                    {
                        "status": "FAILED",
                        "error_type": type(exc).__name__,
                        "description": str(exc)[:320],
                    }
                )
        except OSError:
            pass
        raise
    progress(
        {"status": "COMPLETE", "phase": "complete", "selected_epoch": result["selected_epoch"]}
    )
    return result


def _train(
    root,
    split_path,
    config_path,
    output,
    preprocessing_path,
    resources,
    progress,
    retry_incomplete=False,
    array_cache=None,
):
    values = training_config(config_path)
    environment = models.configure(values)
    split, profile, db = open_membership(root, split_path)
    if preprocessing_path is None:
        preprocessing_path = split_path.parent / "preprocessing/preprocessing.json"
    try:
        if not preprocessing_path.is_file():
            raise ValueError(
                "Frozen preprocessing is required. Run fit-ids-preprocessing for this split first."
            )
        _, transformer = load_frozen(root, preprocessing_path, split_path, split, profile)
        labels = profile.values["labels"]
        unknown = set(values.get("class_weights", {})) - set(labels)
        if unknown:
            raise ValueError(f"Class weights name unknown labels: {sorted(unknown)}")
        specification = transformer.specification
        if retry_incomplete and (
            read(output / "profile.json") != profile.values
            or read(output / "transformer.json") != specification
        ):
            raise ValueError("Retry profile or transformer differs from incomplete preparation")
        dimension = len(specification["variants"]["base"]["output_features"])
        needed = sum(
            sum(split["counts"][role].values()) for role in ("train", "selection_validation")
        )
        needed = needed * (dimension * 4 + 8)
        needed += min(256 * 1024 * 1024, max(1024 * 1024, needed // 10))
        output.parent.mkdir(parents=True, exist_ok=True)
        reusable = sum(
            (output / name).stat().st_size
            for name in (
                "train.x.npy",
                "train.y.npy",
                "selection_validation.x.npy",
                "selection_validation.y.npy",
            )
            if retry_incomplete and (output / name).exists()
        )
        if array_cache is None and shutil.disk_usage(output.parent).free + reusable < needed:
            raise ValueError(f"Insufficient training disk; required_bytes={needed}")
        progress({"phase": "preparing_arrays"})
        if not retry_incomplete:
            write(output / "transformer.json", specification)
            write(output / "profile.json", profile.values)
        if array_cache is None:
            train_rows = arrays(db, "train", profile, transformer, output, progress)
            resources.callback(train_rows.close)
            validation = arrays(db, "selection_validation", profile, transformer, output, progress)
            resources.callback(validation.close)
        else:
            from edgefl.ids.array_cache import load as load_cache

            cached = load_cache(root, array_cache, split_path, split, profile, specification)
            views = {}
            for role, (x, y, paths) in cached.items():
                views[role] = ArrayRows(x, y)
                resources.callback(views[role].close)
            for role, (_, _, paths) in cached.items():
                for suffix, source in paths.items():
                    os.link(source, output / f"{role}.{suffix}.npy")
            train_rows, validation = views["train"], views["selection_validation"]
        progress({"phase": "validation_support"})
        validation_support = role_support(db, "selection_validation", profile, transformer)
        sample_features = [
            json.loads(row[0])
            for row in db.execute(
                "SELECT features FROM observations WHERE role='selection_validation' ORDER BY oid LIMIT 16"
            )
        ]
    finally:
        db.close()
    labels = profile.values["labels"]
    dimension = len(specification["variants"]["base"]["output_features"])
    model = models.initialized(dimension, len(labels), values["seed"]).to(values["device"])
    optimizer = training.adam(model, values)
    history, best, best_state, best_epoch = [], None, None, None
    for epoch in range(1, values["epochs"] + 1):
        progress({"phase": "training", "epoch": epoch, "epochs": values["epochs"]})
        report = training.train_epochs(
            model,
            train_rows,
            optimizer,
            values,
            values["seed"],
            "centralized",
            epoch,
            1,
            class_weights=[values.get("class_weights", {}).get(label, 1.0) for label in labels],
        )
        validation_report = metrics.evaluate(
            model,
            validation,
            len(labels),
            labels.index(profile.values["benign_label"]),
            values["batch_size"],
            values["device"],
            "selection_validation",
        )
        label_metrics(validation_report, labels, validation_support)
        score = checkpoint_score(validation_report, epoch)
        history.append({"epoch": epoch, "training": report, "validation": validation_report})
        write(output / "history.json", history, overwrite=True)
        if best is None or score > best:
            best, best_epoch, best_state = score, epoch, checkpoints.cpu_state(model)
    checkpoints.save(output / "weights.pt", {"model": best_state})
    model.load_state_dict(best_state)
    model.eval()
    sample_x = checked_float32(
        [transformer.transform(profile.predictors, tuple(row)) for row in sample_features],
        "reload fixture",
    )
    with torch.inference_mode():
        sample_p = model(torch.from_numpy(sample_x).to(values["device"])).softmax(1).cpu().numpy()
    write(
        output / "reload-fixture.json",
        {
            "features": sample_features,
            "probabilities": sample_p.tolist(),
            "rtol": 1e-5,
            "atol": 1e-6,
        },
    )
    bundle = {
        "schema_version": "ids.model.v1",
        "split": reference(root, split_path),
        "preprocessing": reference(root, preprocessing_path),
        "manifest": split["manifest"],
        "preparation": split["preparation"],
        "profile": reference(root, output / "profile.json"),
        "transformer": reference(root, output / "transformer.json"),
        "weights": reference(root, output / "weights.pt"),
        "history": reference(root, output / "history.json"),
        "reload_fixture": reference(root, output / "reload-fixture.json"),
        "config": values,
        "array_cache": reference(root, array_cache) if array_cache is not None else None,
        "environment": environment,
        "selected_epoch": best_epoch,
        "architecture": [dimension, 128, 64, len(labels)],
        "labels": labels,
        "extraction": profile.values["extraction"],
        "compatibility": digest(
            [profile.values, specification, labels, [dimension, 128, 64, len(labels)]]
        ),
    }
    write(output / "bundle.json", bundle)
    return bundle


class ModelBundle:
    """One frozen transformer and model for inference and evaluation callers."""

    def __init__(self, root, path):
        self.value = read(path)
        if self.value["schema_version"] != "ids.model.v1":
            raise ValueError("Unsupported model bundle")
        torch.set_num_threads(self.value["config"]["threads"])
        self.profile = DatasetProfile.load(checked(root, self.value["profile"]))
        history = read(checked(root, self.value["history"]))
        if len(history) != self.value["config"]["epochs"] or [
            row["epoch"] for row in history
        ] != list(range(1, len(history) + 1)):
            raise ValueError("Incomplete bundle epoch history")
        selected = max(history, key=lambda row: checkpoint_score(row["validation"], row["epoch"]))
        if selected["epoch"] != self.value["selected_epoch"]:
            raise ValueError("Bundle selected epoch disagrees with history")
        split_path = checked(root, self.value["split"])
        split = read(split_path)
        for key in ("manifest", "preparation"):
            if self.value[key] != split[key]:
                raise ValueError(f"Bundle {key} lineage mismatch")
        frozen_profile = DatasetProfile.load(checked(root, split["profile"]))
        if frozen_profile.values != self.profile.values:
            raise ValueError("Bundle copied profile differs from frozen profile")
        _, frozen_transformer = load_frozen(
            root, checked(root, self.value["preprocessing"]), split_path, split, frozen_profile
        )
        specification = read(checked(root, self.value["transformer"]))
        if specification != frozen_transformer.specification:
            raise ValueError("Bundle transformer differs from frozen preprocessing")
        labels = self.profile.values["labels"]
        width = len(specification["variants"]["base"]["output_features"])
        architecture = [width, 128, 64, len(labels)]
        if (
            self.value["labels"] != labels
            or self.value["architecture"] != architecture
            or self.value["compatibility"]
            != digest([self.profile.values, specification, labels, architecture])
        ):
            raise ValueError("Incompatible bundle fields, labels or transformer")
        self.transformer = FrozenPreprocessor(specification)
        self.model = models.build(width, len(labels))
        state = checkpoints.load(checked(root, self.value["weights"]))["model"]
        checkpoints.validate_state(state, self.model.state_dict())
        self.model.load_state_dict(state)
        self.model.eval()
        if "reload_fixture" in self.value:
            fixture = read(checked(root, self.value["reload_fixture"]))
            actual = [self.predict(row)["probabilities"] for row in fixture["features"]]
            if not np.allclose(actual, fixture["probabilities"], rtol=1e-5, atol=1e-6):
                raise ValueError("Selected model reload predictions differ")

    def predict(self, features):
        vector = checked_float32(
            self.transformer.transform(self.profile.predictors, tuple(features)), "prediction"
        )
        with torch.inference_mode():
            scores = checked_scores(self.model(torch.from_numpy(vector).unsqueeze(0)), "prediction")
            probabilities = checked_probabilities(scores.softmax(1)[0], "prediction")
        return {
            "label": self.value["labels"][int(probabilities.argmax())],
            "probabilities": probabilities.tolist(),
        }


def evaluate(root, bundle_path, split_path, output, retry_incomplete=False, streaming=False):
    from filelock import FileLock

    if output.exists() and not retry_incomplete:
        raise FileExistsError(f"Evaluation output already exists: {output}")
    if (output / "test-report.json").exists():
        raise ValueError("Completed test report is immutable")
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".evaluation.lock", timeout=0):
        return _evaluate(root, bundle_path, split_path, output, retry_incomplete, streaming)


def _evaluate(root, bundle_path, split_path, output, retry_incomplete=False, streaming=False):
    bundle = ModelBundle(root, bundle_path)
    if bundle.value["split"] != reference(root, split_path):
        raise ValueError("Evaluation split differs from training split")
    split, profile, db = open_membership(root, split_path)
    data = None
    source_rows = None
    state = {
        "status": "RUNNING",
        "phase": "preparing_arrays",
        "pid": os.getpid(),
        "bundle": reference(root, bundle_path),
        "split": reference(root, split_path),
    }

    def progress(event):
        state.update(event, updated_unix=time.time())
        try:
            write(output / "progress.json", state, overwrite=True)
        except PermissionError:
            pass

    try:
        output.mkdir(parents=True, exist_ok=retry_incomplete)
        progress({})
        if streaming:
            data = StreamingTestRows(db, profile, bundle.transformer, progress)
        else:
            data = arrays(db, "test", profile, bundle.transformer, output, progress)
        labels = profile.values["labels"]
        source_counts = {}
        if not streaming:
            source_rows = iter(
                db.execute(
                    "SELECT capture,label FROM observations INDEXED BY sqlite_autoindex_observations_1 "
                    "WHERE role='test' ORDER BY oid"
                )
            )
        benign_index = labels.index(profile.values["benign_label"])

        def collect_source_predictions(predictions, targets):
            for prediction, target in zip(predictions.tolist(), targets.tolist()):
                capture, label = data.pending.popleft() if streaming else next(source_rows)
                if label != labels[target]:
                    raise ValueError("Test array and source label order disagree")
                if target == benign_index:
                    counts = source_counts.setdefault(capture, {"rows": 0, "false_positives": 0})
                    counts["rows"] += 1
                    counts["false_positives"] += prediction != benign_index

        progress({"phase": "scoring"})
        report = metrics.evaluate(
            bundle.model,
            data,
            len(labels),
            labels.index(profile.values["benign_label"]),
            bundle.value["config"]["batch_size"],
            "cpu",
            "test",
            on_batch=collect_source_predictions,
        )
        if not streaming and next(source_rows, None) is not None:
            raise ValueError("Test arrays omitted source observations")
        if streaming and data.pending:
            raise ValueError("Streamed predictions omitted source observations")
        confusion = np.asarray(report["confusion"])
        report["accuracy"] = float(confusion.trace() / confusion.sum())
        progress({"phase": "group_support"})
        support = (
            data.support() if streaming else role_support(db, "test", profile, bundle.transformer)
        )
        label_metrics(report, labels, support)
        report["evaluation_mode"] = "streamed" if streaming else "arrays"
        report["recall"] = [report["per_class"][label]["recall"] for label in labels]
        report["split"] = reference(root, split_path)
        for counts in source_counts.values():
            counts["benign_fpr"] = counts["false_positives"] / counts["rows"]
        report["normal_sources"] = source_counts
        expected_sources = {
            entry["capture_id"]: entry["rows"]
            for entry in split["source_counts"]
            if entry["role"] == "test" and entry["label"] == profile.values["benign_label"]
        }
        if {key: counts["rows"] for key, counts in source_counts.items()} != expected_sources:
            raise ValueError("Normal recording test support differs from frozen split")
        for label in labels:
            if report["per_class"][label]["rows"] != split["counts"]["test"].get(label, 0):
                raise ValueError(f"Test support differs from frozen split for {label}")
        benign_rows = sum(counts["rows"] for counts in source_counts.values())
        false_positives = sum(counts["false_positives"] for counts in source_counts.values())
        if benign_rows and not math.isclose(
            report["benign_fpr"], false_positives / benign_rows, abs_tol=1e-6
        ):
            raise ValueError("Overall and per-recording false positives disagree")
        report["bundle"] = reference(root, bundle_path)
        write(output / "test-report.json", report)
        progress({"status": "COMPLETE", "phase": "complete"})
        return report
    except BaseException as exc:
        if output.is_dir():
            try:
                progress(
                    {
                        "status": "FAILED",
                        "error_type": type(exc).__name__,
                        "description": str(exc)[:320],
                    }
                )
            except OSError:
                pass
        raise
    finally:
        if source_rows is not None:
            source_rows.close()
        db.close()
        if data is not None:
            data.close()
