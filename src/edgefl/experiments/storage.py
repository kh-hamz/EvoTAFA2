"""Immutable experiment attempts, recursively checked references, no ledger authority."""

import re
import uuid
from contextlib import contextmanager
from pathlib import Path

from edgefl.config import workspace_path
from edgefl.contracts.phase_g import VERSION, digest
from edgefl.data.storage import read_json, sha256, write_json
from edgefl.learning.storage import checked as checked_upstream
from edgefl.learning.storage import reference
from edgefl.stage_lifecycle import finish_once, initialize


def checked(root, ref):
    if (
        type(ref) is not dict
        or set(ref) != {"path", "sha256"}
        or type(ref["path"]) is not str
        or type(ref["sha256"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])
    ):
        raise ValueError("Invalid experiment artifact reference")
    return checked_upstream(root, ref)


def implementation_hash():
    package = Path(__file__).parents[1]
    root = package.parents[1]
    files = sorted(
        [
            *package.rglob("*.py"),
            *package.joinpath("schemas").glob("*.json"),
            *root.glob("requirements*.lock"),
            root / "pyproject.toml",
            root / "scripts/edgefl.py",
            root / "docs/research_protocol.md",
        ]
    )
    return digest([(p.relative_to(root).as_posix(), sha256(p)) for p in files])


def regression_hash():
    from edgefl.software_evidence import regression_hash as current

    return current()


class Stage:
    def __init__(
        self,
        config,
        name,
        inputs,
        options=None,
        identity=None,
        gate=None,
        matrix_id="unbound",
        case_id="shared",
    ):
        initialize(self)
        self.config, self.name, self.options = config, name, options or {}
        self.identity, self.gate = identity, gate
        self.inputs = {k: reference(config.workspace, p) for k, p in inputs.items()}
        base = workspace_path(config.workspace, config.values["output"])
        self.directory = base / matrix_id / "attempts" / case_id / (name + "-" + uuid.uuid4().hex)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.fingerprint = implementation_hash()

    @finish_once
    def finish(self, summary):
        destination = self.directory / "completion.json"
        if destination.exists():
            raise ValueError("Experiment attempt already completed")
        artifacts = {
            p.relative_to(self.directory).as_posix(): reference(self.config.workspace, p)
            for p in sorted(self.directory.rglob("*"))
            if p.is_file() and "_work" not in p.parts and not p.name.endswith(".partial")
        }
        write_json(
            destination,
            {
                "schema_version": VERSION,
                "stage": self.name,
                "status": "complete",
                "configuration_sha256": self.config.sha256,
                "implementation_sha256": self.fingerprint,
                "evidence_kind": self.config.values["evidence_kind"],
                "identity": self.identity,
                "gate": self.gate,
                "inputs": self.inputs,
                "options": self.options,
                "artifacts": artifacts,
                "summary": summary,
            },
        )
        return destination


@contextmanager
def stage(*args, **kwargs):
    attempt = Stage(*args, **kwargs)
    try:
        yield attempt
    except BaseException as exc:
        if not (attempt.directory / "completion.json").exists():
            write_json(
                attempt.directory / "failure.json",
                {"status": "incomplete", "type": type(exc).__name__, "error": str(exc)},
            )
        raise


def load_stage(config, path, expected=None, memo=None, active=None):
    memo = {} if memo is None else memo
    scope = ("g", config.sha256)
    active = memo.setdefault((*scope, "active"), set()) if active is None else active
    path = path.resolve()
    if not path.is_relative_to(config.workspace) or path in active:
        raise ValueError("Invalid/cyclic experiment lineage")
    key = (*scope, path)
    if key in memo:
        result = memo[key]
        if expected and result["stage"] != expected:
            raise ValueError("Experiment stage mismatch")
        return result
    value = read_json(path)
    required = {
        "schema_version",
        "stage",
        "status",
        "configuration_sha256",
        "implementation_sha256",
        "evidence_kind",
        "identity",
        "gate",
        "inputs",
        "options",
        "artifacts",
        "summary",
    }
    if (
        type(value) is not dict
        or set(value) != required
        or value["schema_version"] != VERSION
        or value["status"] != "complete"
    ):
        raise ValueError("Invalid experiment completion")
    from edgefl.experiments.lineage import shape, validate

    shape(value)
    fingerprint = (*scope, "implementation")
    if fingerprint not in memo:
        memo[fingerprint] = implementation_hash()
    if (
        value["configuration_sha256"] != config.sha256
        or value["implementation_sha256"] != memo[fingerprint]
        or value["evidence_kind"] != config.values["evidence_kind"]
    ):
        raise ValueError("Stale experiment configuration, implementation or evidence kind")
    if expected and value["stage"] != expected:
        raise ValueError("Experiment stage mismatch")
    active.add(path)
    try:
        return _load_contents(config, path, value, memo, active, key, fingerprint, validate)
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Malformed experiment dependency or payload: " + str(exc)) from exc
    finally:
        active.remove(path)


def _load_contents(config, path, value, memo, active, key, fingerprint, validate):
    for name, ref in value["artifacts"].items():
        target = checked(config.workspace, ref)
        if target != workspace_path(path.parent, name) or target == path:
            raise ValueError("Experiment artifact path does not match its published name")
    for ref in value["inputs"].values():
        checked(config.workspace, ref)
    if value["gate"]:
        checked(config.workspace, value["gate"])
    for name in ("final_checkpoint", "software_evidence"):
        if value["summary"].get(name):
            checked(config.workspace, value["summary"][name])
    if value["summary"].get("best"):
        if type(value["summary"]["best"]) is not dict:
            raise ValueError("Invalid experiment checkpoint selection")
        checked(config.workspace, value["summary"]["best"]["reference"])
    if value["stage"] == "prepare-experiment":
        from edgefl.experiments.preparation import verify_binding

        verify_binding(config, value, memo)
    if value["stage"] == "compile-experiments":
        from edgefl.experiments.matrix import compile_matrix

        expected_matrix = compile_matrix(config.values)
        expected_matrix["definition_id"] = expected_matrix["matrix_id"]
        expected_matrix["matrix_id"] = digest(
            {
                "definition": expected_matrix["definition_id"],
                "configuration": config.sha256,
                "implementation": memo[fingerprint],
            }
        )
        if (
            read_json(checked(config.workspace, value["artifacts"]["cases.json"]))
            != expected_matrix
        ):
            raise ValueError("Compiled matrix differs from the frozen specification")
        if read_json(artifact(config, value, "specification.json")) != config.values:
            raise ValueError("Compiled specification differs from configuration")
        if any(
            value["summary"][name] != expected_matrix[name]
            for name in (
                "matrix_id",
                "counts",
                "unique_cases",
                "capture_folds_unregistered",
                "deferred",
            )
        ):
            raise ValueError("Compiled matrix summary mismatch")
    if value["stage"] == "validate-phase-g":
        software_evidence(
            checked(config.workspace, value["summary"]["software_evidence"]),
            config.search.learning.values["device"],
            memo,
        )
    if "round_index.json" in value["artifacts"]:
        index = read_json(checked(config.workspace, value["artifacts"]["round_index.json"]))
        expected_rounds = {str(i) for i in range(1, value["summary"]["completed_steps"] + 1)}
        if (
            set(index) != {"schema_version", "rounds"}
            or index["schema_version"] != "phase-g.round-index.v1"
            or set(index["rounds"]) != expected_rounds
        ):
            raise ValueError("Incomplete experiment round lineage")
        for refs in index["rounds"].values():
            expected_refs = {"assessment", "simulator", "reputation"}
            if value["summary"]["method"] in ("nsga2", "random"):
                expected_refs.add("search")
            if set(refs) != expected_refs:
                raise ValueError("Invalid experiment round artifact roles")
            for ref in refs.values():
                checked(config.workspace, ref)
    validate(
        config,
        value,
        lambda parent, expected=None: load_stage(config, parent, expected, memo, active),
        checked,
        artifact,
        memo,
    )
    if value["stage"] in ("run-experiment", "run-experiment-pilot"):
        from edgefl.learning.resume import validate_completed

        validate_completed(config, value, "phase-g")
    memo[key] = value
    return value


def artifact(config, completion, name):
    return checked(config.workspace, completion["artifacts"][name])


def software_evidence(path, required_device="cpu", memo=None):
    from edgefl import software_evidence as current

    return current.validate(
        path,
        "g",
        implementation_sha256=implementation_hash(),
        regression_sha256=regression_hash(),
        required_device=required_device,
        memo=memo,
    )
