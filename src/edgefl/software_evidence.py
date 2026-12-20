"""Current, complete software evidence, independent of scientific review wording."""

import hashlib
import importlib
import importlib.metadata
import json
import platform
import re
import sys
import unittest
from pathlib import Path

from edgefl.config import canonical_json, workspace_path
from edgefl.data.storage import read_json, sha256

ROOT = Path(__file__).resolve().parents[2]
PHASES = ("d", "e", "f", "g")
DOMAINS = dict(zip(PHASES, ("learning", "trust", "optimization", "experiments")))
CUDA_TESTS = frozenset(
    (
        "test_ids_stage4.Stage4.test_cuda_training_reload",
        "test_ids_training_equivalence.DiagnosticEquivalence.test_cuda_trajectory_is_identical",
        "test_ids_training_equivalence.DiagnosticEquivalence.test_fused_adam_retains_float32_update_accuracy",
        "test_phase_d_pipeline.PipelineTests.test_cuda_execution_and_resume",
        "test_phase_e_pipeline.TaskAndDeviceTests.test_cuda_phase_e_exact_resume",
        "test_phase_f_pipeline.PipelineTests.test_cuda_engine_boundary_resume_with_evolution_session",
        "test_phase_f_pipeline.TaskDeviceTests.test_cuda_search_replay",
        "test_phase_g_policies.PolicyTests.test_cuda_random_mask_replay",
    )
)


def modules(phase):
    if phase not in PHASES:
        raise ValueError("Unknown software evidence phase")
    result = []
    auxiliary = {
        "test_ids": "d",
        "test_ids_array_safety": "d",
        "test_ids_csv_preparation": "d",
        "test_ids_manifest": "d",
        "test_ids_model_repairs": "d",
        "test_ids_preprocessing": "d",
        "test_ids_rare_features": "d",
        "test_ids_recovery": "d",
        "test_ids_safety": "d",
        "test_ids_split": "d",
        "test_ids_stage4": "d",
        "test_ids_stage5": "d",
        "test_ids_training_equivalence": "d",
        "test_ids_weighted_preprocessing": "d",
        "test_stabilization": "c",
        "test_software_evidence": "d",
        "test_source_release": "a",
        "test_stage_lifecycle": "d",
        "test_configuration_numbers": "d",
        "test_fingerprints": "d",
    }
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        match = re.match(r"test_phase_([a-g])(?:_|$)", path.stem)
        owner = match.group(1) if match else auxiliary.get(path.stem)
        if owner is None:
            raise ValueError("Test module has no declared release scope: " + path.stem)
        if owner <= phase:
            result.append(path.stem)
    return result


def _ids(suite):
    for test in suite:
        if isinstance(test, unittest.TestSuite):
            yield from _ids(test)
        else:
            yield test.id()


def inventory(phase, profile):
    if profile not in ("cpu", "cpu+cuda"):
        raise ValueError("Explicit cpu or cpu+cuda software profile required")
    paths = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
    for path in reversed(paths):
        if path not in sys.path:
            sys.path.insert(0, path)
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(modules(phase))
    if loader.errors:
        raise ValueError("Software test discovery failed: " + "\n".join(loader.errors))
    discovered = sorted(_ids(suite))
    if not discovered or len(discovered) != len(set(discovered)):
        raise ValueError("Empty or duplicate software test inventory")
    excluded = sorted(set(discovered) & CUDA_TESTS) if profile == "cpu" else []
    return {"required": [name for name in discovered if name not in excluded], "excluded": excluded}


def _hash_files(paths):
    return hashlib.sha256(
        canonical_json(
            [(p.relative_to(ROOT).as_posix(), sha256(p)) for p in sorted(set(paths))]
        ).encode()
    ).hexdigest()


def regression_hash():
    return _hash_files([*(ROOT / "tests").glob("*.py"), *(ROOT / "scripts").glob("*.py")])


def source_hash():
    paths = [
        *(ROOT / "src").rglob("*.py"),
        *(ROOT / "src/edgefl/schemas").glob("*.json"),
        *(ROOT / "configs").glob("*.json"),
        *(ROOT / "scripts").glob("*.py"),
        *(ROOT / "tests").glob("*.py"),
        *ROOT.glob("requirements*.lock"),
        ROOT / "pyproject.toml",
        ROOT / "docs/research_protocol.md",
    ]
    return _hash_files(paths)


def implementation_hash(phase):
    return importlib.import_module(f"edgefl.{DOMAINS[phase]}.storage").implementation_hash()


def environment():
    import torch

    packages = sorted(
        (d.metadata["Name"].lower(), d.version) for d in importlib.metadata.distributions()
    )
    available = torch.cuda.is_available()
    return {
        "python": sys.version,
        "executable": str(Path(sys.executable).resolve()),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "cuda_available": available,
        "torch_cuda": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if available
        else [],
    }


def reference(path):
    return {"path": path.resolve().relative_to(ROOT.resolve()).as_posix(), "sha256": sha256(path)}


def _read_reference(ref):
    if type(ref) is not dict or set(ref) != {"path", "sha256"}:
        raise ValueError("Invalid software execution reference")
    path = workspace_path(ROOT, ref["path"])
    if not path.is_file() or sha256(path) != ref["sha256"]:
        raise ValueError("Software execution reference changed or is absent")
    return read_json(path)


def _unique_ids(value):
    return (
        type(value) is list
        and all(type(item) is str for item in value)
        and len(value) == len(set(value))
    )


def validate(
    path,
    phase,
    *,
    implementation_sha256=None,
    regression_sha256=None,
    required_device="cpu",
    memo=None,
):
    """A caller cannot replace complete execution evidence with a passing count.

    Files and processes are recorded by the repository supervisor. This is a
    reproducibility contract, not authentication against an owner forging files.
    """
    memo = {} if memo is None else memo
    value = read_json(path)
    error = f"Current complete Phase {phase.upper()} software evidence required"
    try:
        if (
            value["schema_version"] != f"phase-{phase}.tests.v2"
            or value["evidence_kind"] != "completed_subprocess_regression"
            or value["successful"] is not True
            or value["suite_completed"] is not True
            or any(
                type(value[key]) is not int or value[key] != 0
                for key in ("failures", "errors", "skipped")
            )
        ):
            raise ValueError(error)
        profile = value["profile"]
        if profile not in ("cpu", "cpu+cuda") or required_device not in ("cpu", "cuda"):
            raise ValueError(error)
        if required_device == "cuda" and profile != "cpu+cuda":
            raise ValueError(error + ": CPU evidence cannot authorize CUDA")
        implementation_sha256 = implementation_sha256 or implementation_hash(phase)
        regression_sha256 = regression_sha256 or regression_hash()
        source_key = ("software-source",)
        if source_key not in memo:
            memo[source_key] = source_hash()
        if (
            value["implementation_sha256"] != implementation_sha256
            or value["regression_sha256"] != regression_sha256
            or value["source_sha256"] != memo[source_key]
        ):
            raise ValueError(error + ": source, tests or runner changed")
        environment_key = ("software-environment",)
        if environment_key not in memo:
            memo[environment_key] = json.loads(canonical_json(environment()))
        if value["environment"] != memo[environment_key] or (
            profile == "cpu+cuda" and not value["environment"]["cuda_available"]
        ):
            raise ValueError(error + ": environment mismatch")
        inventory_key = ("software-inventory", phase, profile, regression_sha256)
        if inventory_key not in memo:
            memo[inventory_key] = inventory(phase, profile)
        expected = memo[inventory_key]
        for key in (
            "required_test_ids",
            "executed_test_ids",
            "passed_test_ids",
            "excluded_test_ids",
        ):
            if not _unique_ids(value[key]):
                raise ValueError(error + ": duplicate or malformed test identities")
        if (
            value["required_test_ids"] != expected["required"]
            or value["excluded_test_ids"] != expected["excluded"]
            or sorted(value["executed_test_ids"]) != expected["required"]
            or sorted(value["passed_test_ids"]) != expected["required"]
            or type(value["tests"]) is not int
            or value["tests"] != len(expected["required"])
            or value["modules"] != modules(phase)
        ):
            raise ValueError(error + ": incomplete required test identities")
        groups = PHASES[: PHASES.index(phase) + 1]
        if type(value["processes"]) is not list or [p["group"] for p in value["processes"]] != list(
            groups
        ):
            raise ValueError(error + ": incomplete process coverage")
        observed, passed = [], []
        previous = set()
        for group, process in zip(groups, value["processes"]):
            group_inventory = inventory(group, profile)["required"]
            required = sorted(set(group_inventory) - previous)
            previous.update(group_inventory)
            manifest = _read_reference(process["manifest"])
            result = _read_reference(process["result"])
            if (
                type(process["exit_code"]) is not int
                or process["exit_code"] != 0
                or type(process["pid"]) is not int
                or process["pid"] <= 0
                or not process["command"]
                or type(process["launcher_pid"]) is not int
                or process["launcher_pid"] <= 0
                or manifest["group"] != group
                or manifest["required_test_ids"] != required
                or manifest["profile"] != profile
                or manifest["source_sha256"] != value["source_sha256"]
                or manifest["environment"] != value["environment"]
                or result["manifest"] != process["manifest"]
                or result["pid"] != process["pid"]
                or result["completed"] is not True
                or result["successful"] is not True
                or result["source_sha256_before"] != value["source_sha256"]
                or result["source_sha256_after"] != value["source_sha256"]
                or result["environment_before"] != value["environment"]
                or result["environment_after"] != value["environment"]
                or any(
                    type(result[key]) is not int or result[key] != 0
                    for key in ("failures", "errors", "skipped")
                )
                or not _unique_ids(result["executed_test_ids"])
                or not _unique_ids(result["passed_test_ids"])
                or sorted(result["executed_test_ids"]) != required
                or sorted(result["passed_test_ids"]) != required
            ):
                raise ValueError(error + ": aborted, failed or incomplete subprocess")
            observed.extend(result["executed_test_ids"])
            passed.extend(result["passed_test_ids"])
        if (
            observed != value["executed_test_ids"]
            or passed != value["passed_test_ids"]
            or len(observed) != len(set(observed))
        ):
            raise ValueError(error + ": execution manifest mismatch")
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError(error + ": missing or malformed execution evidence") from exc
    return value
