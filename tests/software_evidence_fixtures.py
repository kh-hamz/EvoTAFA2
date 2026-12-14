"""Explicit test-only software-authority mocks, never a production fixture bypass.

Small synthetic learning tests isolate data/model orchestration from the full
software suite. They mock exactly the software-evidence boundary and retain the
old one-test declaration as a visibly synthetic input. Production rejects it.
The supervised G worker test requires genuine, already completed A-F reports.
"""

import os
import shutil
from pathlib import Path
from unittest.mock import patch

from edgefl import software_evidence as evidence
from edgefl.data.storage import read_json, write_json


def install(owner):
    original = evidence.validate

    def isolated(
        path,
        phase,
        *,
        implementation_sha256=None,
        regression_sha256=None,
        required_device="cpu",
        memo=None,
    ):
        value = read_json(path)
        if value.get("evidence_kind") != "synthetic_validator_fixture":
            return original(
                path,
                phase,
                implementation_sha256=implementation_sha256,
                regression_sha256=regression_sha256,
                required_device=required_device,
                memo=memo,
            )
        implementation = implementation_sha256 or evidence.implementation_hash(phase)
        regression = regression_sha256 or evidence.regression_hash()
        if (
            value.get("schema_version") != f"phase-{phase}.tests.v1"
            or value.get("successful") is not True
            or any(value.get(key, 0) != 0 for key in ("failures", "errors", "skipped"))
            or value.get("implementation_sha256") != implementation
            or (phase != "d" and value.get("regression_sha256") != regression)
        ):
            raise ValueError("Invalid synthetic software evidence at the mocked test boundary")
        return value

    mock = patch("edgefl.software_evidence.validate", side_effect=isolated)
    mock.start()
    owner(mock.stop)


def write_report(path, value):
    phase = value["schema_version"].split("-")[1].split(".")[0]
    actual = evidence.ROOT / f"reports/generated/phase_{phase}_tests.json"
    if actual.is_file():
        try:
            evidence.validate(actual, phase)
        except (ValueError, OSError):
            pass
        else:
            path.write_bytes(actual.read_bytes())
            return
    write_json(path, value)


def require_upstream_reports():
    for phase in ("d", "e", "f"):
        try:
            evidence.validate(evidence.ROOT / f"reports/generated/phase_{phase}_tests.json", phase)
        except (ValueError, OSError) as exc:
            raise ValueError(
                "The G subprocess integration requires current completed A-F software reports. Run scripts/check_phase_g.py --profile cpu (or cpu+cuda)."
            ) from exc


def export_smoke_fixture(fixture):
    destination = os.environ.get("EDGEFL_SOFTWARE_SMOKE_DIRECTORY")
    if not destination:
        return
    target = Path(destination).resolve()
    if not target.is_relative_to((evidence.ROOT / "reports/generated/test_runs").resolve()):
        raise ValueError("Software smoke export must remain inside test_runs")
    workspace = target / "workspace"
    shutil.copytree(fixture.root, workspace)
    write_json(
        target / "fixture.json",
        {
            "workspace": workspace.relative_to(evidence.ROOT).as_posix(),
            "config": "configs/phase_g.json",
            "matrix": fixture.g_matrix.relative_to(fixture.root).as_posix(),
            "runs": "g-runs.json",
            "reviews": "g-reviews.json",
        },
    )
