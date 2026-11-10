"""Authoritative stage-specific G dependency and payload contracts.

Hashes bind bytes. These rules additionally bind the meaning, phase and scope of
those bytes. Shared matrix stages intentionally have no single training gate.
"""

import math
import re
from dataclasses import dataclass

from edgefl.contracts.phase_g import ExperimentCase
from edgefl.data.storage import read_json


@dataclass(frozen=True)
class Contract:
    required: tuple[str, ...]
    artifacts: tuple[str, ...]
    summary: tuple[str, ...]
    optional: tuple[str, ...] = ()
    scoped: bool = False


CONTRACTS = {
    "compile-experiments": Contract(
        (),
        ("specification.json", "cases.json", "dependencies.json", "configuration_bindings.json"),
        ("matrix_id", "counts", "unique_cases", "status", "capture_folds_unregistered", "deferred"),
    ),
    "preflight-experiments": Contract(
        ("matrix", "bindings"), ("readiness.json",), ("matrix_id", "status", "ready", "required")
    ),
    "prepare-experiment": Contract(
        ("matrix", "binding", "phase_f_config", "phase_f_acceptance"),
        (
            "case.json",
            "panel.json",
            "attack_plan.json",
            "schedule.json",
            "policies.json",
            "calibration_scope.json",
        ),
        (
            "status",
            "missing",
            "case_id",
            "case",
            "matrix_id",
            "upstream_configuration",
            "matching",
            "source_verified_gate",
            "policy_pilots_permitted",
        ),
        ("clipping_review", "calibration_review", "clean_review"),
        True,
    ),
    "run-experiment": Contract(
        ("prepared",),
        (
            "runtime.json",
            "search_runtime.json",
            "execution_policy.json",
            "calibration_scope.json",
            "round_index.json",
            "history.json",
            "history_diagnostics.json",
            "result.json",
        ),
        (
            "correctness",
            "completed_steps",
            "expected_steps",
            "final_checkpoint",
            "best",
            "failure",
            "method",
            "seed",
            "case",
            "case_id",
            "matrix_id",
            "condition",
            "attack_coverage",
            "pilot_seed",
            "scope",
            "final_test_evaluated",
        ),
        scoped=True,
    ),
    "run-experiment-pilot": Contract(
        ("prepared",),
        (
            "runtime.json",
            "search_runtime.json",
            "execution_policy.json",
            "calibration_scope.json",
            "round_index.json",
            "history.json",
            "history_diagnostics.json",
            "result.json",
        ),
        (
            "correctness",
            "completed_steps",
            "expected_steps",
            "final_checkpoint",
            "best",
            "failure",
            "method",
            "seed",
            "case",
            "case_id",
            "matrix_id",
            "condition",
            "attack_coverage",
            "pilot_seed",
            "scope",
            "final_test_evaluated",
        ),
        scoped=True,
    ),
    "fit-experiment-clipping": Contract(
        ("prepared", "fit_101", "fit_102", "audit_103"),
        ("threshold.json",),
        (
            "correctness",
            "threshold",
            "fit_seeds",
            "audit_seed",
            "upstream_configuration",
            "refitted_on_audit",
        ),
        scoped=True,
    ),
    "calibrate-experiment": Contract(
        ("prepared", "101", "102", "103"),
        ("calibration.json", "audit.json"),
        ("correctness", "scope", "audit", "fit_observations", "review_required"),
        scoped=True,
    ),
    "measure-experiment": Contract(
        ("run",),
        ("measurement.json",),
        (
            "correctness",
            "case_id",
            "matrix_id",
            "signature",
            "workload",
            "training_observations",
            "round_seconds",
            "rounds",
        ),
        scoped=True,
    ),
    "profile-experiments": Contract(
        ("matrix", "bindings", "measurement_manifest"),
        ("profile.json",),
        (
            "correctness",
            "matrix_id",
            "covered_cases",
            "prepared_cases",
            "uncovered_cases",
            "projections",
            "projected_experiment_seconds",
        ),
    ),
    "review-experiment": Contract(("subject",), (), ("decision", "subject_stage")),
    "review-experiments": Contract(("manifest",), ("decisions.json",), ("subjects", "status")),
    "summarize-experiments": Contract(
        ("matrix", "registry"),
        ("development.json", "coverage.json"),
        ("matrix_id", "status", "completed", "required", "final_test_evaluated"),
    ),
    "validate-phase-g": Contract(
        ("matrix", "summary", "reviews", "test_report"),
        (),
        (
            "status",
            "software",
            "matrix_id",
            "accepted_runs",
            "missing_reviews",
            "capture_folds_unregistered",
            "deferred",
            "research_completion",
            "whole_phase_g_complete",
            "software_evidence",
            "final_test_evaluated",
        ),
    ),
    "export-phase-h-handoff": Contract(
        ("acceptance",),
        ("eligible_checkpoints.json",),
        ("eligible", "phase_h_freeze_performed", "final_test_evaluated", "deferred"),
    ),
}

REVIEWABLE = (
    "run-experiment",
    "calibrate-experiment",
    "fit-experiment-clipping",
    "profile-experiments",
)


def shape(value):
    """Fail before I/O on missing contracts, forged empty records or extra inputs."""
    name = value["stage"]
    if type(name) is not str or name not in CONTRACTS:
        raise ValueError("Unknown experiment stage")
    contract = CONTRACTS[name]
    if any(type(value[key]) is not dict for key in ("inputs", "options", "artifacts", "summary")):
        raise ValueError("Experiment mappings required")
    inputs = set(value["inputs"])
    extra = inputs - set(contract.required) - set(contract.optional)
    if name == "profile-experiments":
        extra = {key for key in extra if not re.fullmatch(r"measurement_[0-9]+", key)}
    elif name == "review-experiments":
        extra = {
            key for key in extra if not re.fullmatch(r"(subject|review|configuration)_[0-9]+", key)
        }
    elif name == "summarize-experiments":
        extra = {key for key in extra if not re.fullmatch(r"[0-9a-f]{64}", key)}
    elif name == "validate-phase-g":
        extra = {key for key in extra if not re.fullmatch(r"review_[0-9]+", key)}
    if not set(contract.required) <= inputs or extra:
        raise ValueError("Invalid experiment dependencies for " + name)
    if not set(contract.artifacts) <= set(value["artifacts"]) or not set(contract.summary) <= set(
        value["summary"]
    ):
        raise ValueError("Missing experiment artifacts or summary fields for " + name)
    if contract.scoped:
        identity = value["identity"]
        if (
            type(identity) is not dict
            or set(identity) != {"dataset", "task", "fold", "scenario", "variant"}
            or any(type(item) is not str or not item for item in identity.values())
            or not value["gate"]
        ):
            raise ValueError("Scoped experiment requires a training identity and gate")
    elif name != "review-experiment" and (
        value["identity"] is not None or value["gate"] is not None
    ):
        raise ValueError("Global experiment stage cannot declare a single training scope")


def validate(config, value, load_parent, checked, artifact, memo):
    """Load every completion input by its declared role, independent of filename."""
    from edgefl.config import workspace_path
    from edgefl.contracts.phase_d import LearningReview

    name, inputs, summary = value["stage"], value["inputs"], value["summary"]
    parents = {}
    targets = {
        "matrix": "compile-experiments",
        "prepared": "prepare-experiment",
        "run": "run-experiment",
        "clipping_review": "review-experiment",
        "calibration_review": "review-experiment",
        "clean_review": "review-experiment",
        "101": "run-experiment-pilot",
        "102": "run-experiment-pilot",
        "103": "run-experiment-pilot",
        "summary": "summarize-experiments",
        "acceptance": "validate-phase-g",
    }
    if name == "review-experiment":
        targets["subject"] = REVIEWABLE
    for key, ref in inputs.items():
        target = targets.get(key)
        if re.fullmatch(r"measurement_[0-9]+", key):
            target = "measure-experiment"
        if name == "summarize-experiments" and re.fullmatch(r"[0-9a-f]{64}", key):
            target = "run-experiment"
        if name == "validate-phase-g" and re.fullmatch(r"review_[0-9]+", key):
            target = "review-experiment"
        if target:
            path = checked(config.workspace, ref)
            parent = load_parent(path, None if isinstance(target, tuple) else target)
            if isinstance(target, tuple) and parent["stage"] not in target:
                raise ValueError("Invalid experiment review subject stage")
            parents[key] = parent

    scoped = CONTRACTS[name].scoped
    for key, parent in parents.items():
        if key in ("matrix", "clipping_review", "calibration_review", "clean_review"):
            continue
        if scoped or name == "review-experiment":
            if parent["identity"] != value["identity"] or parent["gate"] != value["gate"]:
                raise ValueError("Experiment dependency training scope mismatch")
        if (
            "matrix_id" in summary
            and "matrix_id" in parent["summary"]
            and summary["matrix_id"] != parent["summary"]["matrix_id"]
        ):
            raise ValueError("Experiment dependency matrix mismatch")

    if "case" in summary:
        case = ExperimentCase(**summary["case"])
        if case.case_id != summary["case_id"]:
            raise ValueError("Experiment case identity mismatch")
        if any(
            value["identity"][key] != getattr(case, key) for key in ("task", "scenario", "variant")
        ):
            raise ValueError("Experiment case training scope mismatch")
        if value["identity"]["dataset"] != config.values["dataset"]:
            raise ValueError("Experiment case dataset mismatch")
        if value["identity"]["fold"] != ("protocol_a" if case.fold == "A" else case.fold):
            raise ValueError("Experiment case fold mismatch")
    if name == "compile-experiments" and summary["status"] != "COMPILED":
        raise ValueError("Invalid compiled experiment status")
    if name == "preflight-experiments":
        from edgefl.experiments.runner import preflight

        matrix, readiness = preflight(
            config,
            checked(config.workspace, inputs["matrix"]),
            checked(config.workspace, inputs["bindings"]),
            memo,
        )
        if (
            read_json(artifact(config, value, "readiness.json")) != readiness
            or summary["ready"] != sum(row["status"] == "ready" for row in readiness.values())
            or summary["required"] != len(readiness)
            or summary["matrix_id"] != matrix["matrix_id"]
            or summary["status"]
            != (
                "READY"
                if all(row["status"] == "ready" for row in readiness.values())
                else "BLOCKED"
            )
        ):
            raise ValueError("Preflight readiness differs from current dependencies")
    if "prepared" in parents:
        prepared = parents["prepared"]
        if name.startswith("run-experiment"):
            from edgefl.experiments.preparation import verify_binding

            base = verify_binding(config, prepared, memo)
            if any(
                summary[key] != prepared["summary"][key] for key in ("case", "case_id", "matrix_id")
            ):
                raise ValueError("Run differs from its prepared case")
            pilot = name == "run-experiment-pilot"
            seed = summary["pilot_seed"]
            if pilot and (
                type(seed) is not int
                or seed not in (101, 102, 103)
                or not prepared["summary"]["policy_pilots_permitted"]
            ):
                raise ValueError("Invalid policy pilot seed or permission")
            if not pilot and (seed is not None or prepared["summary"]["status"] != "READY"):
                raise ValueError("Run requires ready preparation and no pilot seed")
            expected_seed, method = (seed, "fedavg") if pilot else (case.seed, case.method)
            if (
                summary["seed"] != expected_seed
                or summary["method"] != method
                or summary["condition"] != ("clean" if pilot else case.condition)
            ):
                raise ValueError("Run seed, method or condition mismatch")
            if summary["scope"] != read_json(artifact(config, prepared, "calibration_scope.json")):
                raise ValueError("Run calibration scope mismatch")
            from dataclasses import asdict

            from edgefl.experiments.policies import resolve

            policies = read_json(artifact(config, prepared, "policies.json"))
            search, trust = resolve(case, policies["trust"]["clipping_threshold"])
            expected_policy = {
                "prepared": inputs["prepared"],
                "pilot_seed": seed,
                "search_policy": asdict(search),
                "trust_policy": asdict(trust),
            }
            from edgefl.config import canonical_json

            if canonical_json(
                read_json(artifact(config, value, "execution_policy.json"))
            ) != canonical_json(expected_policy):
                raise ValueError("Run execution policy differs from prepared policy")
            steps, total = summary["completed_steps"], summary["expected_steps"]
            if (
                type(steps) is not int
                or type(total) is not int
                or not 0 <= steps <= total
                or total <= 0
                or total != base["f"].learning.values["rounds"]
                or summary["correctness"] not in ("PASS", "FAIL")
                or (
                    summary["correctness"] == "PASS"
                    and (steps != total or summary["failure"] is not None)
                )
                or summary["attack_coverage"] not in ("PASS", "UNSUCCESSFUL")
            ):
                raise ValueError("Invalid run completion status or round count")
            result = read_json(artifact(config, value, "result.json"))
            if any(summary.get(key) != item for key, item in result.items()):
                raise ValueError("Run summary differs from engine result")
            checked(config.workspace, summary["final_checkpoint"])
            if summary["final_checkpoint"] not in value["artifacts"].values():
                raise ValueError("Final checkpoint is not a published run artifact")
            history = read_json(artifact(config, value, "history.json"))
            if [row.get("step") for row in history] != list(range(steps + 1)):
                raise ValueError("Incomplete experiment history")
            if summary["best"] is not None:
                best = summary["best"]
                if type(best) is not dict:
                    raise ValueError("Invalid selected experiment checkpoint")
                allowed = list(value["artifacts"].values())
                if value["options"].get("resume"):
                    from edgefl.learning import checkpoints

                    marker = read_json(checked(config.workspace, value["options"]["resume"]))
                    if (
                        marker.get("schema_version") != "phase-g.resume.v2"
                        or marker.get("configuration_sha256") != config.sha256
                        or marker.get("identity") != value["identity"]
                        or marker.get("gate") != value["gate"]
                        or marker.get("inputs") != inputs
                    ):
                        raise ValueError("Run resume lineage mismatch")
                    payload = checkpoints.load(checked(config.workspace, marker["checkpoint"]))
                    if payload.get("best"):
                        allowed.append(
                            _reference(
                                config, workspace_path(config.workspace, payload["best"]["path"])
                            )
                        )
                if (
                    type(best.get("step")) is not int
                    or not 1 <= best["step"] <= steps
                    or best.get("reference") not in allowed
                ):
                    raise ValueError("Invalid selected experiment checkpoint")
            if summary["final_test_evaluated"] is not False:
                raise ValueError("G cannot claim final-test evaluation")
        elif name == "calibrate-experiment":
            scope = read_json(artifact(config, prepared, "calibration_scope.json"))
            if summary["scope"] != scope:
                raise ValueError("Calibration preparation scope mismatch")
            for seed in (101, 102, 103):
                pilot = parents[str(seed)]
                if (
                    pilot["summary"]["pilot_seed"] != seed
                    or pilot["summary"]["scope"] != scope
                    or pilot["inputs"]["prepared"] != inputs["prepared"]
                    or pilot["summary"]["correctness"] != "PASS"
                ):
                    raise ValueError(
                        "Calibration requires separate, matching clean fit and audit pilots"
                    )
            fitted = read_json(artifact(config, value, "calibration.json"))
            if fitted.get("scope") != scope or fitted.get("fit_seeds") != [101, 102]:
                raise ValueError("Calibration payload scope or fit seeds mismatch")
            if read_json(artifact(config, value, "audit.json")) != summary["audit"]:
                raise ValueError("Calibration audit summary mismatch")
        elif name == "fit-experiment-clipping":
            from edgefl.experiments.preparation import verify_binding
            from edgefl.trust.storage import load_stage as load_e

            base = verify_binding(config, prepared, memo)
            upstream = memo[("upstream_configuration", base["f"].sha256)]
            calibration = load_e(
                base["f"].trust,
                base["context"]["paths"]["calibration"],
                "calibrate-risk",
                memo=upstream,
            )
            for key, seed in (("fit_101", 101), ("fit_102", 102), ("audit_103", 103)):
                pilot = load_e(
                    base["f"].trust,
                    checked(config.workspace, inputs[key]),
                    "run-clean-pilot",
                    memo=upstream,
                )
                if (
                    inputs[key] != calibration["inputs"][key]
                    or pilot["options"]["seed"] != seed
                    or pilot["identity"] != value["identity"]
                    or pilot["gate"] != value["gate"]
                    or pilot["summary"]["correctness"] != "PASS"
                    or pilot["summary"]["condition"] != "clean"
                    or pilot["summary"]["completed_steps"] != base["f"].learning.values["rounds"]
                ):
                    raise ValueError("Clipping clean pilot lineage mismatch")
            if (
                summary["fit_seeds"] != [101, 102]
                or summary["audit_seed"] != 103
                or summary["refitted_on_audit"] is not False
                or type(summary["threshold"]) not in (int, float)
                or not math.isfinite(summary["threshold"])
                or summary["threshold"] <= 0
                or summary["upstream_configuration"] != base["f"].sha256
            ):
                raise ValueError("Invalid clipping fit/audit policy")

    if name == "review-experiment":
        LearningReview(**summary["decision"])
        subject = parents["subject"]
        if summary["subject_stage"] != subject["stage"]:
            raise ValueError("Review subject type mismatch")
        if (
            subject["summary"].get("correctness") != "PASS"
            or subject["summary"].get("attack_coverage", "PASS") != "PASS"
        ):
            raise ValueError("Review cannot override unsuccessful experiment evidence")
    if name == "measure-experiment":
        source = parents["run"]
        if (
            any(summary[k] != source["summary"][k] for k in ("case_id", "matrix_id"))
            or source["summary"]["correctness"] != "PASS"
            or source["summary"]["attack_coverage"] != "PASS"
            or type(value["options"]["round"]) is not int
            or not 1 <= value["options"]["round"] <= source["summary"]["completed_steps"]
            or summary["recorded_training_round"] != value["options"]["round"]
            or summary["rounds"] != source["summary"]["completed_steps"]
        ):
            raise ValueError("Measurement case scope mismatch")
    if name in ("measure-experiment", "profile-experiments", "fit-experiment-clipping"):
        payload = {
            "measure-experiment": "measurement.json",
            "profile-experiments": "profile.json",
            "fit-experiment-clipping": "threshold.json",
        }[name]
        if read_json(artifact(config, value, payload)) != summary:
            raise ValueError("Experiment summary differs from published payload")
    if name == "profile-experiments":
        entries = read_json(checked(config.workspace, inputs["measurement_manifest"]))
        expected = {f"measurement_{i}" for i in range(len(entries))}
        if (
            not entries
            or {key for key in inputs if re.fullmatch(r"measurement_[0-9]+", key)} != expected
        ):
            raise ValueError("Incomplete profile measurement lineage")
        for i, entry in enumerate(entries):
            measurement = parents[f"measurement_{i}"]
            if (
                measurement["inputs"]["run"]
                != _reference(config, workspace_path(config.workspace, entry["run"]))
                or measurement["options"]["round"] != entry["round"]
            ):
                raise ValueError("Profile measurement manifest mismatch")
        _prepared_registry(config, value, load_parent, checked)
        matrix = read_json(artifact(config, parents["matrix"], "cases.json"))
        covered = set(summary["prepared_cases"])
        if (
            not covered
            or summary["covered_cases"] != sorted(covered)
            or set(summary["projections"]) != covered
            or summary["uncovered_cases"] != sorted(set(matrix["cases"]) - covered)
            or covered - set(matrix["cases"])
        ):
            raise ValueError("Profile case coverage mismatch")
    if name == "summarize-experiments":
        registry = read_json(checked(config.workspace, inputs["registry"]))
        matrix = read_json(artifact(config, parents["matrix"], "cases.json"))
        if (
            type(registry) is not dict
            or set(registry) - set(matrix["cases"])
            or set(inputs) != {"matrix", "registry", *registry}
        ):
            raise ValueError("Summary registry lineage mismatch")
        report = read_json(artifact(config, value, "development.json"))
        for key, path in registry.items():
            parent = parents[key]
            if (
                inputs[key] != _reference(config, workspace_path(config.workspace, path))
                or parent["summary"]["case_id"] != key
                or parent["summary"]["case"] != matrix["cases"][key]
                or report["results"][key]["run"] != inputs[key]
            ):
                raise ValueError("Summary case input mismatch")
        missing = sorted(set(matrix["cases"]) - set(registry))
        failed = sorted(
            key
            for key in registry
            if parents[key]["summary"]["correctness"] != "PASS"
            or parents[key]["summary"]["attack_coverage"] != "PASS"
        )
        if (
            report["missing_cases"] != missing
            or sorted(report["failed_cases"]) != failed
            or summary["completed"] != len(registry) - len(failed)
            or summary["required"] != len(matrix["cases"])
            or summary["status"] != ("INCOMPLETE" if missing or failed else "COMPLETE")
            or summary["final_test_evaluated"] is not False
        ):
            raise ValueError("Summary coverage differs from executed inputs")
    if name == "review-experiments":
        _batch(config, value, load_parent, checked)
    if name == "validate-phase-g":
        _acceptance(config, value, parents, checked, artifact)
    if name == "export-phase-h-handoff":
        accepted = parents["acceptance"]
        if accepted["summary"]["status"] != "PASS_SCOPED":
            raise ValueError("Incomplete experiment scope cannot publish checkpoint eligibility")
        rows = read_json(artifact(config, value, "eligible_checkpoints.json"))
        expected = []
        for key, ref in sorted(accepted["summary"]["accepted_runs"].items()):
            run = load_parent(checked(config.workspace, ref), "run-experiment")
            expected.append(
                {
                    "case_id": key,
                    "case": run["summary"]["case"],
                    "run": ref,
                    "checkpoint": run["summary"]["best"]["reference"],
                    "selection": run["summary"]["best"],
                    "gate": run["gate"],
                    "prepared": run["inputs"]["prepared"],
                }
            )
        if (
            rows != expected
            or summary["eligible"] != len(rows)
            or summary["phase_h_freeze_performed"] is not False
            or summary["final_test_evaluated"] is not False
            or summary["deferred"] != accepted["summary"]["deferred"]
        ):
            raise ValueError("Checkpoint handoff differs from accepted runs")


def _reference(config, path):
    from edgefl.learning.storage import reference

    return reference(config.workspace, path)


def _prepared_registry(config, value, load_parent, checked):
    from edgefl.config import workspace_path

    bindings = read_json(checked(config.workspace, value["inputs"]["bindings"]))
    for key, ref in value["summary"]["prepared_cases"].items():
        prepared = load_parent(checked(config.workspace, ref), "prepare-experiment")
        if (
            key not in bindings
            or ref != _reference(config, workspace_path(config.workspace, bindings[key]))
            or prepared["inputs"]["matrix"] != value["inputs"]["matrix"]
            or prepared["summary"]["case_id"] != key
            or prepared["summary"]["status"] != "READY"
        ):
            raise ValueError("Profile prepared case scope mismatch")


def _batch(config, value, load_parent, checked):
    from edgefl.config import workspace_path
    from edgefl.contracts.phase_d import LearningReview

    entries = read_json(checked(config.workspace, value["inputs"]["manifest"]))
    if type(entries) is not list or not entries:
        raise ValueError("Explicit batch review manifest required")
    allowed = {"subject", "disposition", "rationale", "limitations", "config"}
    if any(
        type(entry) is not dict
        or not {"subject", "disposition", "rationale"} <= set(entry)
        or set(entry) - allowed
        for entry in entries
    ):
        raise ValueError("Invalid batch review manifest entry")
    subjects = [workspace_path(config.workspace, entry["subject"]) for entry in entries]
    if len(subjects) != len(set(subjects)):
        raise ValueError("Duplicate batch review subject")
    expected_inputs, decisions = {"manifest"}, []
    for i, entry in enumerate(entries):
        LearningReview(entry["disposition"], entry["rationale"], entry.get("limitations", ""))
        subject_path = workspace_path(config.workspace, entry["subject"])
        expected_inputs.update((f"subject_{i}", f"review_{i}"))
        subject_ref, review_ref = value["inputs"][f"subject_{i}"], value["inputs"][f"review_{i}"]
        if _reference(config, subject_path) != subject_ref:
            raise ValueError("Batch review subject manifest mismatch")
        version = read_json(subject_path).get("schema_version")
        if version == "phase-g.v1":
            load_parent(subject_path)
            review = load_parent(checked(config.workspace, review_ref), "review-experiment")
        else:
            expected_inputs.add(f"configuration_{i}")
            configuration_path = workspace_path(config.workspace, entry["config"])
            if value["inputs"][f"configuration_{i}"] != _reference(config, configuration_path):
                raise ValueError("Batch review configuration mismatch")
            domains = {
                "phase-d.v1": ("learning", "review-learning"),
                "phase-e.v1": ("trust", "review-phase-e"),
                "phase-f.v1": ("optimization", "review-phase-f"),
            }
            if version not in domains:
                raise ValueError("Unknown upstream batch review phase")
            from importlib import import_module

            domain, target = domains[version]
            upstream_config = import_module(f"edgefl.{domain}.config").load(
                configuration_path, config.workspace
            )
            upstream = {}
            loader = import_module(f"edgefl.{domain}.storage").load_stage
            loader(upstream_config, subject_path, memo=upstream)
            review = loader(
                upstream_config, checked(config.workspace, review_ref), target, memo=upstream
            )
        subject_key = "run" if version == "phase-d.v1" else "subject"
        if review["inputs"][subject_key] != subject_ref or review["summary"]["decision"] != {
            "disposition": entry["disposition"],
            "rationale": entry["rationale"],
            "limitations": entry.get("limitations", ""),
        }:
            raise ValueError("Batch decision differs from reviewed subject")
        decisions.append(
            {"subject": subject_ref, "review": review_ref, "disposition": entry["disposition"]}
        )
    if (
        set(value["inputs"]) != expected_inputs
        or value["summary"]["subjects"] != decisions
        or value["summary"]["status"]
        != (
            "UNRESOLVED" if any(d["disposition"] == "unresolved" for d in decisions) else "REVIEWED"
        )
    ):
        raise ValueError("Batch review coverage mismatch")


def _acceptance(config, value, parents, checked, artifact):
    from edgefl.config import workspace_path
    from edgefl.contracts.phase_d import LearningReview

    inputs, summary = value["inputs"], value["summary"]
    matrix = read_json(artifact(config, parents["matrix"], "cases.json"))
    report = read_json(artifact(config, parents["summary"], "development.json"))
    paths = read_json(checked(config.workspace, inputs["reviews"]))
    if type(paths) is not list or set(inputs) != {
        "matrix",
        "summary",
        "reviews",
        "test_report",
        *(f"review_{i}" for i in range(len(paths))),
    }:
        raise ValueError("Acceptance review coverage mismatch")
    accepted = {}
    for i, raw in enumerate(paths):
        ref = inputs[f"review_{i}"]
        if ref != _reference(config, workspace_path(config.workspace, raw)):
            raise ValueError("Acceptance review manifest mismatch")
        review = parents[f"review_{i}"]
        decision = LearningReview(**review["summary"]["decision"])
        subject = review["inputs"]["subject"]
        matches = [key for key, record in report["results"].items() if record["run"] == subject]
        if (
            review["summary"]["subject_stage"] != "run-experiment"
            or len(matches) != 1
            or decision.disposition == "unresolved"
        ):
            raise ValueError("Acceptance requires a reviewed, reported run")
        key = matches[0]
        if key in accepted or key in report["failed_cases"]:
            raise ValueError("Duplicate or unsuccessful accepted run")
        accepted[key] = subject
    missing = sorted(set(matrix["cases"]) - set(accepted))
    complete = (
        not missing and not report["failed_cases"] and not matrix["capture_folds_unregistered"]
    )
    if (
        parents["summary"]["inputs"]["matrix"] != inputs["matrix"]
        or summary["accepted_runs"] != accepted
        or summary["missing_reviews"] != missing
        or summary["status"] != ("PASS_SCOPED" if complete else "INCOMPLETE")
        or summary["software_evidence"] != inputs["test_report"]
        or summary["software"] != "PASS"
        or summary["capture_folds_unregistered"] != matrix["capture_folds_unregistered"]
        or summary["deferred"] != matrix["deferred"]
        or summary["research_completion"]
        != (complete and config.values["evidence_kind"] == "research")
        or summary["whole_phase_g_complete"] is not False
        or summary["final_test_evaluated"] is not False
    ):
        raise ValueError("Acceptance disagrees with verified coverage")
