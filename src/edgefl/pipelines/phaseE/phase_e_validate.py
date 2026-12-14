"""Scoped evidence validation, separate from software-only completion."""

from edgefl.trust.review import validate_scope
from edgefl.trust.storage import checked, stage


def execute(
    config, metadata_path, calibration_path, calibration_review_path, reviews, test_report, seed
):
    metadata, summary = validate_scope(
        config, metadata_path, calibration_path, calibration_review_path, reviews, test_report, seed
    )
    inputs = {
        "metadata": metadata_path,
        "calibration": calibration_path,
        "calibration_review": calibration_review_path,
        **{f"review_{i}": p for i, p in enumerate(reviews)},
    }
    with stage(
        config,
        "validate-phase-e",
        metadata["identity"],
        checked(config.workspace, metadata["gate"]),
        inputs,
        {"seed": seed},
    ) as attempt:
        return attempt.finish(summary)
