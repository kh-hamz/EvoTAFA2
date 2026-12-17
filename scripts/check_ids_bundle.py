"""Verify a selected model in a fresh process using selection validation only."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from edgefl.ids.contracts import reference  # noqa: E402
from edgefl.ids.learning import ArrayRows, ModelBundle  # noqa: E402
from edgefl.ids.preparation import write  # noqa: E402
from edgefl.learning import metrics  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.workspace.resolve()
    path = (root / args.bundle).resolve()
    bundle = ModelBundle(root, path)
    from edgefl.ids.contracts import checked, read

    history = read(checked(root, bundle.value["history"]))
    expected = history[bundle.value["selected_epoch"] - 1]["validation"]
    data = ArrayRows(
        np.load(path.parent / "selection_validation.x.npy", mmap_mode="r"),
        np.load(path.parent / "selection_validation.y.npy", mmap_mode="r"),
    )
    try:
        actual = metrics.evaluate(
            bundle.model,
            data,
            len(bundle.value["labels"]),
            bundle.value["labels"].index(bundle.profile.values["benign_label"]),
            bundle.value["config"]["batch_size"],
            "cpu",
            "selection_validation",
        )
    finally:
        data.close()
    if not np.allclose(
        [actual["macro_f1"], actual["benign_fpr"]],
        [expected["macro_f1"], expected["benign_fpr"]],
        rtol=1e-5,
        atol=1e-6,
    ):
        raise ValueError("Selected weights do not reproduce validation metrics")
    write(
        path.parent / "bundle-verification.json",
        {
            "status": "PASS",
            "bundle": reference(root, path),
            "selected_epoch": bundle.value["selected_epoch"],
            "validation": actual,
            "reload_fixture_checked": "reload_fixture" in bundle.value,
        },
    )


if __name__ == "__main__":
    main()
