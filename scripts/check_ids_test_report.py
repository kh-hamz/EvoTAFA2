"""Reconcile held-out counts, metrics and lineage independently from inference."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from edgefl.ids.contracts import checked, read, reference  # noqa: E402
from edgefl.ids.learning import ModelBundle  # noqa: E402
from edgefl.ids.preparation import write  # noqa: E402


def verify(root, path):
    report = read(path)
    bundle_path = checked(root, report["bundle"])
    bundle = ModelBundle(root, bundle_path)
    if bundle.value["split"] != report["split"]:
        raise ValueError("Test report and bundle split differ")
    split = read(checked(root, report["split"]))
    labels = bundle.value["labels"]
    matrix = np.asarray(report["confusion"])
    if (
        matrix.shape != (len(labels), len(labels))
        or matrix.dtype.kind not in "iu"
        or (matrix < 0).any()
        or report["labels"] != labels
        or report["role"] != "test"
    ):
        raise ValueError("Invalid confusion matrix or label order")
    support = matrix.sum(1)
    predicted = matrix.sum(0)
    if support.tolist() != [split["counts"]["test"].get(label, 0) for label in labels]:
        raise ValueError("Test class support differs from split")
    if int(matrix.sum()) != report["observations"]:
        raise ValueError("Test observation count differs")
    denominator = support + predicted
    f1 = np.divide(
        2 * matrix.diagonal(),
        denominator,
        out=np.zeros(len(labels), dtype=float),
        where=denominator > 0,
    )
    for actual, expected in (
        (report["macro_f1"], float(f1.mean())),
        (report["accuracy"], float(matrix.trace() / matrix.sum())),
    ):
        if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
            raise ValueError("Reported aggregate metric differs from confusion matrix")
    if not np.allclose(report["class_f1"], f1, rtol=0, atol=1e-12):
        raise ValueError("Reported class F1 differs")
    for index, label in enumerate(labels):
        item = report["per_class"][label]
        rows, predictions, tp = (
            int(support[index]),
            int(predicted[index]),
            int(matrix[index, index]),
        )
        if (item["rows"], item["predicted_rows"], item["true_positives"]) != (
            rows,
            predictions,
            tp,
        ):
            raise ValueError(f"Reported class counts differ for {label}")
        recall = tp / rows if rows else None
        precision = tp / predictions if predictions else (0.0 if rows else None)
        for actual, expected in (
            (item["recall"], recall),
            (report["recall"][index], recall),
            (item["precision"], precision),
        ):
            if actual is None or expected is None:
                if actual is not expected:
                    raise ValueError(f"Reported class metric differs for {label}")
            elif not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Reported class metric differs for {label}")
        if item["cleaned_groups"] != split["group_counts"]["test"].get(label, 0):
            raise ValueError(f"Reported cleaned group support differs for {label}")
        if not 0 <= item["model_input_groups"] <= item["cleaned_groups"]:
            raise ValueError(f"Invalid model input support for {label}")
    benign = labels.index(bundle.profile.values["benign_label"])
    expected_sources = {
        row["capture_id"]: row["rows"]
        for row in split["source_counts"]
        if row["role"] == "test" and row["label"] == bundle.profile.values["benign_label"]
    }
    if {
        name: value["rows"] for name, value in report["normal_sources"].items()
    } != expected_sources:
        raise ValueError("Normal recording support differs")
    false_positives = int(support[benign] - matrix[benign, benign])
    if sum(v["false_positives"] for v in report["normal_sources"].values()) != false_positives:
        raise ValueError("Per-recording false positives differ from confusion matrix")
    for value in report["normal_sources"].values():
        if not math.isclose(
            value["benign_fpr"], value["false_positives"] / value["rows"], rel_tol=0, abs_tol=1e-12
        ):
            raise ValueError("Per-recording false-positive rate differs")
    if not math.isclose(
        report["benign_fpr"], false_positives / int(support[benign]), rel_tol=0, abs_tol=1e-7
    ):
        raise ValueError("Overall false-positive rate differs")
    return {
        "status": "PASS",
        "report": reference(root, path),
        "bundle": report["bundle"],
        "split": report["split"],
        "observations": report["observations"],
        "normal_sources": len(expected_sources),
        "false_positives": false_positives,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.workspace.resolve()
    path = (root / args.report).resolve()
    result = verify(root, path)
    write(path.parent / "test-report-verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
