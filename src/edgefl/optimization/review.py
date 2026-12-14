"""Phase F review and current implementation-bound software evidence."""

from dataclasses import asdict

from edgefl.contracts.phase_d import LearningReview
from edgefl.optimization.storage import (
    checked,
    implementation_hash,
    load_stage,
    regression_hash,
    stage,
)


def accepted_review(config, path, stage_name=None, memo=None):
    review = load_stage(config, path, "review-phase-f", memo=memo)
    decision = LearningReview(**review["summary"]["decision"])
    subject = load_stage(
        config, checked(config.workspace, review["inputs"]["subject"]), stage_name, memo=memo
    )
    if (
        decision.disposition == "unresolved"
        or subject["summary"].get("correctness") != "PASS"
        or subject["summary"].get("attack_coverage", "PASS") != "PASS"
    ):
        raise ValueError("Unresolved/failed Phase F review")
    return subject


def software_evidence(path, required_device="cpu", memo=None):
    from edgefl import software_evidence as current

    evidence = current.validate(
        path,
        "f",
        implementation_sha256=implementation_hash(),
        regression_sha256=regression_hash(),
        required_device=required_device,
        memo=memo,
    )
    from edgefl.optimization.diagnostics import environment

    if evidence.get("search_environment") != environment():
        raise ValueError("Software evidence search environment mismatch")
    return evidence


def review_subject(config, subject_path, disposition, rationale, limitations=""):
    subject = load_stage(config, subject_path)
    if subject["stage"] not in ("run-evolution-federated", "profile-search"):
        raise ValueError("Review requires a run or profile")
    decision = LearningReview(disposition, rationale, limitations)
    if disposition != "unresolved" and (
        subject["summary"].get("correctness") != "PASS"
        or subject["summary"].get("attack_coverage", "PASS") != "PASS"
    ):
        raise ValueError("Review cannot override failed execution")
    with stage(
        config,
        "review-phase-f",
        subject["identity"],
        checked(config.workspace, subject["gate"]),
        {"subject": subject_path},
    ) as attempt:
        return attempt.finish(
            {
                "decision": asdict(decision),
                "status": "UNRESOLVED" if disposition == "unresolved" else "PASS",
            }
        )
