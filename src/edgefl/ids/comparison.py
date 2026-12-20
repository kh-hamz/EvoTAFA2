"""Compare paired centralized runs using validation history only."""

from edgefl.ids.contracts import checked, read, reference
from edgefl.ids.preparation import write


def difference(reference_value, weighted_value):
    if reference_value is None or weighted_value is None:
        return {
            "reference": reference_value,
            "weighted": weighted_value,
            "difference": None,
            "percentage_points": None,
        }
    delta = weighted_value - reference_value
    return {
        "reference": reference_value,
        "weighted": weighted_value,
        "difference": delta,
        "percentage_points": 100 * delta,
    }


def compare(root, reference_path, weighted_path, output):
    baseline, weighted = read(reference_path), read(weighted_path)
    for key in (
        "schema_version",
        "split",
        "preprocessing",
        "manifest",
        "preparation",
        "compatibility",
        "architecture",
        "labels",
        "environment",
    ):
        if baseline.get(key) != weighted.get(key):
            raise ValueError(f"Paired runs differ in {key}")
    configs = [
        {k: v for k, v in run["config"].items() if k != "class_weights"}
        for run in (baseline, weighted)
    ]
    if configs[0] != configs[1]:
        raise ValueError("Paired runs must share seed, optimizer settings and training budget")
    if any(value != 1 for value in baseline["config"].get("class_weights", {}).values()):
        raise ValueError("Reference run must be unweighted")
    if not any(value != 1 for value in weighted["config"].get("class_weights", {}).values()):
        raise ValueError("Weighted run must change at least one class weight")
    histories = [read(checked(root, run["history"])) for run in (baseline, weighted)]
    expected_epochs = list(range(1, configs[0]["epochs"] + 1))
    if any([epoch["epoch"] for epoch in history] != expected_epochs for history in histories):
        raise ValueError("Paired histories must contain every configured epoch in order")
    epochs = []
    for first, second in zip(*histories):
        a, b = first["validation"], second["validation"]
        if a["role"] != "selection_validation" or b["role"] != "selection_validation":
            raise ValueError("Paired comparison requires selection validation history")
        per_class = {}
        for label in baseline["labels"]:
            left, right = a["per_class"][label], b["per_class"][label]
            support = {key: left[key] for key in ("rows", "cleaned_groups", "model_input_groups")}
            if any(right[key] != count for key, count in support.items()):
                raise ValueError(f"Paired class support differs for {label}")
            per_class[label] = {
                **support,
                "precision": difference(left["precision"], right["precision"]),
                "recall": difference(left["recall"], right["recall"]),
            }
        epochs.append(
            {
                "epoch": first["epoch"],
                "per_class": per_class,
                "benign_fpr": difference(a["benign_fpr"], b["benign_fpr"]),
                "macro_f1": difference(a["macro_f1"], b["macro_f1"]),
            }
        )
    report = {
        "schema_version": "ids.paired-validation.v1",
        "reference_bundle": reference(root, reference_path),
        "weighted_bundle": reference(root, weighted_path),
        "split": baseline["split"],
        "role": "selection_validation",
        "reference_class_weights": baseline["config"].get("class_weights", {}),
        "weighted_class_weights": weighted["config"].get("class_weights", {}),
        "difference_direction": "weighted minus reference",
        "epochs": epochs,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output, report)
    return report
