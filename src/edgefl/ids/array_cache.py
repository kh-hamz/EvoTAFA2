"""Checked handoff for completely materialized standalone training arrays."""

import numpy as np

from edgefl.ids.contracts import checked, read, reference
from edgefl.ids.preparation import write

ROLES = ("train", "selection_validation")


def publish(root, directory, split_path):
    split = read(split_path)
    if read(directory / "profile.json") != read(checked(root, split["profile"])):
        raise ValueError("Array cache profile differs from split")
    progress = read(directory / "progress.json")
    if progress.get("phase") not in ("training", "complete"):
        raise ValueError("Array cache requires completed preparation")
    artifact = {
        "schema_version": "ids.arrays.v1",
        "split": reference(root, split_path),
        "profile": reference(root, directory / "profile.json"),
        "transformer": reference(root, directory / "transformer.json"),
        "roles": {},
    }
    for role in ROLES:
        artifact["roles"][role] = {
            suffix: reference(root, directory / f"{role}.{suffix}.npy") for suffix in ("x", "y")
        }
    write(directory / "array-cache.json", artifact)
    return directory / "array-cache.json"


def load(root, path, split_path, split, profile, specification):
    artifact = read(path)
    if artifact.get("schema_version") != "ids.arrays.v1" or artifact["split"] != reference(
        root, split_path
    ):
        raise ValueError("Array cache split identity mismatch")
    if (
        read(checked(root, artifact["profile"])) != profile.values
        or read(checked(root, artifact["transformer"])) != specification
    ):
        raise ValueError("Array cache preprocessing mismatch")
    result = {}
    try:
        for role in ROLES:
            paths = {name: checked(root, ref) for name, ref in artifact["roles"][role].items()}
            x = np.load(paths["x"], mmap_mode="r")
            result[role] = (x, None, paths)
            y = np.load(paths["y"], mmap_mode="r")
            result[role] = (x, y, paths)
            count = sum(split["counts"][role].values())
            width = len(specification["variants"]["base"]["output_features"])
            if (
                x.shape != (count, width)
                or x.dtype != np.float32
                or y.shape != (count,)
                or y.dtype != np.int64
            ):
                raise ValueError(f"Invalid cached array shape or dtype for {role}")
            counts = np.zeros(len(profile.values["labels"]), dtype=np.int64)
            for start in range(0, count, 100000):
                targets = y[start : start + 100000]
                if (
                    not np.isfinite(x[start : start + 100000]).all()
                    or (targets < 0).any()
                    or (targets >= len(counts)).any()
                ):
                    raise ValueError(f"Invalid cached values for {role}")
                counts += np.bincount(targets, minlength=len(counts))
            if counts.tolist() != [
                split["counts"][role].get(label, 0) for label in profile.values["labels"]
            ]:
                raise ValueError(f"Cached label counts differ for {role}")
        return result
    except BaseException:
        for x, y, _ in result.values():
            x._mmap.close()
            if y is not None:
                y._mmap.close()
        raise
