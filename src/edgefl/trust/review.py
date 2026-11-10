"""Reviewed evidence cannot override failed numerical, source, or coverage gates."""

from dataclasses import asdict

from edgefl.contracts.phase_d import LearningReview
from edgefl.contracts.phase_e import CONDITIONS
from edgefl.trust.storage import (
    checked,
    implementation_hash,
    load_stage,
    reference,
    regression_hash,
    stage,
)


def accepted_review(config, path, subject_path=None, memo=None):
    review = load_stage(config, path, "review-phase-e", memo=memo)
    decision = LearningReview(**review["summary"]["decision"])
    subject = checked(config.workspace, review["inputs"]["subject"])
    if subject_path is not None and subject != subject_path.resolve():
        raise ValueError("Review references a different Phase E subject")
    evidence = load_stage(config, subject, memo=memo)
    if (
        decision.disposition == "unresolved"
        or evidence["summary"].get("correctness") != "PASS"
        or evidence["summary"].get("attack_coverage", "PASS") != "PASS"
    ):
        raise ValueError("Unresolved/failed Phase E evidence blocks advancement")
    return evidence


def check_acceptance(config, path, memo=None):
    """Recompute the existing E gate from its reviewed evidence and current tests."""
    memo = {} if memo is None else memo
    acceptance = load_stage(config, path, "validate-phase-e", memo=memo)
    key = ("current_e_acceptance", path.resolve())
    if key not in memo:
        inputs = acceptance["inputs"]
        _, result = validate_scope(
            config,
            checked(config.workspace, inputs["metadata"]),
            checked(config.workspace, inputs["calibration"]),
            checked(config.workspace, inputs["calibration_review"]),
            [
                checked(config.workspace, ref)
                for name, ref in inputs.items()
                if name.startswith("review_")
            ],
            checked(config.workspace, acceptance["summary"]["software_evidence"]),
            acceptance["options"]["seed"],
            memo,
        )
        if result["status"] != "PASS" or acceptance["summary"]["status"] != "PASS":
            raise ValueError("Current complete Phase E acceptance required")
        memo[key] = True
    return acceptance


def review_subject(config, subject_path, disposition, rationale, limitations=""):
    subject = load_stage(config, subject_path)
    if subject["stage"] not in ("calibrate-risk", "run-trust-federated"):
        raise ValueError("Review requires calibration or comparison run")
    decision = LearningReview(disposition, rationale, limitations)
    if disposition != "unresolved" and (
        subject["summary"].get("correctness") != "PASS"
        or subject["summary"].get("attack_coverage", "PASS") != "PASS"
    ):
        raise ValueError("Review cannot override failed Phase E execution/coverage")
    with stage(
        config,
        "review-phase-e",
        subject["identity"],
        checked(config.workspace, subject["gate"]),
        {"subject": subject_path},
    ) as attempt:
        return attempt.finish(
            {
                "decision": asdict(decision),
                "subject_stage": subject["stage"],
                "status": "PASS" if disposition != "unresolved" else "UNRESOLVED",
            }
        )


def validate_scope(
    config,
    metadata_path,
    calibration_path,
    calibration_review_path,
    reviews,
    test_report,
    seed,
    memo=None,
):
    from edgefl import software_evidence

    memo = {} if memo is None else memo
    software_evidence.validate(
        test_report,
        "e",
        implementation_sha256=implementation_hash(),
        regression_sha256=regression_hash(),
        required_device=config.learning.values["device"],
        memo=memo,
    )
    metadata = load_stage(config, metadata_path, "prepare-phase-e", memo=memo)
    calibration = load_stage(config, calibration_path, "calibrate-risk", memo=memo)
    accepted_review(config, calibration_review_path, calibration_path, memo)
    if calibration["inputs"]["metadata"] != reference(config.workspace, metadata_path):
        raise ValueError("Acceptance calibration metadata mismatch")
    seen, initial = set(), None
    for path in reviews:
        run = accepted_review(config, path, memo=memo)
        if run["stage"] != "run-trust-federated" or run["summary"]["seed"] != seed:
            raise ValueError("Acceptance requires matched comparison runs")
        for name, expected in (("metadata", metadata_path), ("calibration", calibration_path)):
            if run["inputs"][name] != reference(config.workspace, expected):
                raise ValueError("Acceptance mixes data/calibration scopes")
        if initial is not None and initial != run["inputs"]["initialization"]:
            raise ValueError("Acceptance mixes initializations")
        initial = run["inputs"]["initialization"]
        key = (run["summary"]["condition"], run["summary"]["method"])
        if key in seen:
            raise ValueError("Duplicate condition/method review")
        seen.add(key)
    required = {
        (condition, method)
        for condition in CONDITIONS
        for method in ("fedavg", "adaptive", "frozen")
    }
    missing = sorted(required - seen)
    return metadata, {
        "status": "FAIL" if missing else "PASS",
        "scope": metadata["identity"],
        "seed": seed,
        "missing_conditions": missing,
        "software_evidence": reference(config.workspace, test_report),
        "source_verified_gate": "PASS",
        "calibration_review": "complete",
        "research_claim": "scoped_execution_only",
        "other_tasks_and_seeds": "not_established_by_this_acceptance",
    }
