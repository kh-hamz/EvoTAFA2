"""Verified post-checkpoint diagnostics, without rewriting checkpoint bytes."""

import math

from edgefl.config import canonical_json
from edgefl.data.storage import read_json


def _reports(root, references, phase, identity, steps):
    from edgefl.learning.storage import checked

    if (
        type(steps) is not int
        or steps < 0
        or type(references) is not dict
        or set(references) != {str(step) for step in range(1, steps + 1)}
    ):
        raise ValueError("Incomplete completed-step diagnostic references")
    result = []
    for step in range(1, steps + 1):
        report = read_json(checked(root, references[str(step)]))
        if (
            report.get("schema_version") != phase + ".diagnostics.v1"
            or report.get("step") != step
            or report.get("identity") != identity
            or type(report.get("timing")) is not dict
        ):
            raise ValueError("Diagnostic sidecar phase, step or identity mismatch")
        for field in (
            "checkpoint",
            "round_elapsed",
            *(
                name
                for name in ("scoring", "round_excluding_passive_scoring")
                if name in report["timing"]
            ),
        ):
            value = report["timing"].get(field)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("Completed diagnostic timing coverage is missing or invalid")
        result.append(report)
    return result


def validate_marker(root, marker, phase):
    from edgefl.learning.storage import checked

    if marker.get("schema_version") != phase + ".resume.v2":
        raise ValueError("Unsupported resume marker; verified diagnostic references are required")
    checked(root, marker["checkpoint"])
    references = marker.get("history_diagnostics")
    if type(references) is not dict:
        raise ValueError("Resume marker lacks completed diagnostic references")
    return _reports(root, references, phase, marker["identity"], len(references))


def restore_history(root, payload, marker, phase):
    """Only completed diagnostic additions may supplement saved history rows."""
    reports = validate_marker(root, marker, phase)
    history, step = payload.get("history"), payload.get("step")
    if (
        type(step) is not int
        or step < 0
        or type(history) is not list
        or len(reports) != step
        or any(type(row) is not dict for row in history)
        or [row.get("step") for row in history] != list(range(step + 1))
    ):
        raise ValueError("Checkpoint history is incomplete")
    for saved, completed in zip(history[1:], reports):
        left = {key: value for key, value in saved.items() if key != "timing"}
        right = {key: value for key, value in completed.items() if key != "timing"}
        if canonical_json(left) != canonical_json(right):
            raise ValueError("Completed diagnostics differ from checkpoint history")
        if any(
            canonical_json(value) != canonical_json(completed["timing"].get(key))
            for key, value in saved["timing"].items()
        ):
            raise ValueError("Completed diagnostics overwrite recorded checkpoint timings")
        extras = set(completed["timing"]) - set(saved["timing"])
        if extras - {"checkpoint", "round_elapsed", "scoring", "round_excluding_passive_scoring"}:
            raise ValueError("Unexpected post-checkpoint timing additions")
    return [history[0], *reports]


def validate_completed(config, value, phase):
    """Completion consumers check the full diagnostic index, including old rows."""
    from edgefl.learning.storage import checked

    artifacts, summary = value["artifacts"], value["summary"]
    if "history_diagnostics.json" not in artifacts:
        raise ValueError("Missing completed-history diagnostic index")
    index = read_json(checked(config.workspace, artifacts["history_diagnostics.json"]))
    if (
        set(index) != {"schema_version", "rounds"}
        or index["schema_version"] != phase + ".history-diagnostics.v1"
    ):
        raise ValueError("Invalid completed-history diagnostic index")
    reports = _reports(
        config.workspace, index["rounds"], phase, value["identity"], summary["completed_steps"]
    )
    history = read_json(checked(config.workspace, artifacts["history.json"]))
    if (
        type(history) is not list
        or [row.get("step") for row in history] != list(range(summary["completed_steps"] + 1))
        or canonical_json(history[1:]) != canonical_json(reports)
        or any(
            row["method"] != summary["method"] or row["seed"] != summary["seed"] for row in reports
        )
    ):
        raise ValueError("Published history differs from completed diagnostic sidecars")
    if value["options"].get("resume"):
        marker = read_json(checked(config.workspace, value["options"]["resume"]))
        validate_marker(config.workspace, marker, phase)
        if any(
            marker[key] != value[key]
            for key in ("identity", "gate", "configuration_sha256", "implementation_sha256")
        ):
            raise ValueError("Resume diagnostics use a different execution scope")
