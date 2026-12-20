"""Supervise phase-scoped unittest subprocesses and publish complete evidence."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
import unittest
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
from edgefl import software_evidence as evidence  # noqa: E402
from edgefl.data.storage import read_json, write_json  # noqa: E402


def publish(path, report):
    if path.exists():
        previous = path.read_bytes()
        import hashlib

        history = (
            path.parent
            / "history"
            / (path.stem + "-" + hashlib.sha256(previous).hexdigest() + ".json")
        )
        if not history.exists():
            history.parent.mkdir(parents=True, exist_ok=True)
            history.write_bytes(previous)
    write_json(path, report)


def child(manifest_path, result_path):
    manifest = read_json(manifest_path)
    before = evidence.source_hash()
    environment_before = json.loads(json.dumps(evidence.environment()))
    if before != manifest["source_sha256"] or environment_before != manifest["environment"]:
        raise ValueError("Source or environment changed before child startup")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromNames(manifest["required_test_ids"])
    if loader.errors:
        raise ValueError("Test discovery failed: " + "\n".join(loader.errors))
    stop = threading.Event()

    def sample():
        while not stop.wait(60):
            print("PYTHON STACK SAMPLE", time.time(), file=sys.stderr, flush=True)
            frames = sys._current_frames()
            for ident, frame in frames.items():
                print("Thread", ident, file=sys.stderr)
                traceback.print_stack(frame, limit=40, file=sys.stderr)
            del frames, frame
            sys.stderr.flush()

    class Result(unittest.TextTestResult):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.started, self.passed = [], []

        def startTest(self, test):
            self.started.append(test.id())
            super().startTest(test)

        def addSuccess(self, test):
            self.passed.append(test.id())
            super().addSuccess(test)

    print(
        json.dumps(
            {
                "event": "suite_started",
                "pid": os.getpid(),
                "required_tests": len(manifest["required_test_ids"]),
            }
        ),
        flush=True,
    )
    watchdog = threading.Thread(target=sample, daemon=True)
    watchdog.start()
    started = time.perf_counter()
    try:
        result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout, resultclass=Result).run(
            suite
        )
    finally:
        stop.set()
        watchdog.join()
    after = evidence.source_hash()
    environment_after = json.loads(json.dumps(evidence.environment()))
    passed = (
        result.wasSuccessful()
        and not result.skipped
        and before == after
        and environment_before == environment_after
        and sorted(result.started) == manifest["required_test_ids"]
        and sorted(result.passed) == manifest["required_test_ids"]
    )
    write_json(
        result_path,
        {
            "manifest": evidence.reference(manifest_path),
            "pid": os.getpid(),
            "completed": True,
            "successful": passed,
            "executed_test_ids": result.started,
            "passed_test_ids": result.passed,
            "failures": len(result.failures),
            "errors": len(result.errors),
            "skipped": len(result.skipped),
            "source_sha256_before": before,
            "source_sha256_after": after,
            "seconds": time.perf_counter() - started,
            "environment_before": environment_before,
            "environment_after": environment_after,
            "failure_details": [
                (str(test), message) for test, message in result.failures + result.errors
            ],
        },
    )
    return int(not passed)


def run(phase, profile):
    environment = json.loads(json.dumps(evidence.environment()))
    if profile == "cpu+cuda" and not environment["cuda_available"]:
        raise ValueError("CUDA profile requested but CUDA is unavailable")
    source = evidence.source_hash()
    directory = ROOT / "reports/generated/test_runs" / uuid.uuid4().hex
    directory.mkdir(parents=True)
    groups = evidence.PHASES[: evidence.PHASES.index(phase) + 1]
    processes, executed, successes, previous = [], [], [], set()
    for group in groups:
        inventory = evidence.inventory(group, profile)
        required = sorted(set(inventory["required"]) - previous)
        previous.update(inventory["required"])
        manifest_path, result_path = (
            directory / f"{group}-manifest.json",
            directory / f"{group}-result.json",
        )
        write_json(
            manifest_path,
            {
                "group": group,
                "profile": profile,
                "required_test_ids": required,
                "source_sha256": source,
                "environment": environment,
            },
        )
        command = [
            sys.executable,
            "-u",
            "-X",
            "faulthandler",
            str(ROOT / "scripts/check_software.py"),
            "--child",
            str(manifest_path),
            "--result",
            str(result_path),
        ]
        runtime = dict(os.environ, PYTHONFAULTHANDLER="1", PYTHONUNBUFFERED="1")
        if group == "g":
            runtime["EDGEFL_SOFTWARE_SMOKE_DIRECTORY"] = str(directory / "g-acceptance-smoke")
        stdout_path, stderr_path = (
            directory / f"{group}-stdout.log",
            directory / f"{group}-stderr.log",
        )
        print(
            json.dumps(
                {
                    "event": "launching",
                    "group": group,
                    "log": str(stdout_path),
                    "required_tests": len(required),
                }
            ),
            flush=True,
        )
        with (
            stdout_path.open("w", encoding="utf-8") as stdout,
            stderr_path.open("w", encoding="utf-8") as stderr,
        ):
            worker = subprocess.Popen(
                command,
                cwd=ROOT,
                env=runtime,
                stdout=stdout,
                stderr=stderr,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                code = worker.wait()
            except BaseException:
                worker.terminate()
                worker.wait()
                raise
        result = read_json(result_path) if result_path.exists() else {}
        process = {
            "group": group,
            "pid": result.get("pid", worker.pid),
            "launcher_pid": worker.pid,
            "command": command,
            "exit_code": code,
            "manifest": evidence.reference(manifest_path),
            "result": evidence.reference(result_path) if result_path.exists() else None,
            "stdout": evidence.reference(stdout_path),
            "stderr": evidence.reference(stderr_path),
        }
        processes.append(process)
        executed.extend(result.get("executed_test_ids", []))
        successes.extend(result.get("passed_test_ids", []))
        complete = (
            code == 0
            and result.get("completed") is True
            and result.get("successful") is True
            and evidence.source_hash() == source
        )
        report = {
            "schema_version": f"phase-{group}.tests.v2",
            "evidence_kind": "completed_subprocess_regression",
            "suite_completed": complete,
            "successful": complete,
            "profile": profile,
            "modules": evidence.modules(group),
            "required_test_ids": inventory["required"],
            "excluded_test_ids": inventory["excluded"],
            "executed_test_ids": list(executed),
            "passed_test_ids": list(successes),
            "tests": len(executed),
            "failures": sum(
                read_json(ROOT / p["result"]["path"])["failures"] for p in processes if p["result"]
            ),
            "errors": sum(
                read_json(ROOT / p["result"]["path"])["errors"] for p in processes if p["result"]
            )
            + int(not result),
            "skipped": sum(
                read_json(ROOT / p["result"]["path"])["skipped"] for p in processes if p["result"]
            ),
            "implementation_sha256": evidence.implementation_hash(group),
            "regression_sha256": evidence.regression_hash(),
            "source_sha256": source,
            "environment": environment,
            "processes": list(processes),
        }
        if group in ("f", "g"):
            from edgefl.optimization.diagnostics import environment as search_environment

            report["search_environment"] = search_environment()
        output = ROOT / f"reports/generated/phase_{group}_tests.json"
        publish(output, report)
        if complete:
            evidence.validate(output, group)
        print(
            json.dumps(
                {
                    "event": "group_finished",
                    "group": group,
                    "exit_code": code,
                    "complete": complete,
                    "report": str(output),
                }
            ),
            flush=True,
        )
        if not complete:
            return 1
    if phase == "g":
        post_suite_smoke(directory / "g-acceptance-smoke")
    return 0


def post_suite_smoke(directory):
    """Consume completed evidence in a fresh, unmocked acceptance operation."""
    from edgefl.experiments.config import load
    from edgefl.experiments.handoff import export, validate
    from edgefl.experiments.reporting import summarize
    from edgefl.experiments.storage import load_stage

    specification = read_json(directory / "fixture.json")
    workspace = ROOT / specification["workspace"]
    config = load(workspace / specification["config"], workspace)
    if config.values["evidence_kind"] != "fixture":
        raise ValueError("Post-suite software smoke must remain synthetic")
    report = workspace / "completed-g-software.json"
    report.write_bytes((ROOT / "reports/generated/phase_g_tests.json").read_bytes())
    matrix = workspace / specification["matrix"]
    summary = summarize(config, matrix, workspace / specification["runs"])
    acceptance = validate(config, matrix, summary, workspace / specification["reviews"], report)
    accepted = load_stage(config, acceptance, "validate-phase-g")
    if (
        accepted["summary"]["status"] != "PASS_SCOPED"
        or accepted["summary"]["research_completion"] is not False
    ):
        raise ValueError("Unmocked post-suite acceptance failed or claimed research")
    handoff = export(config, acceptance)
    write_json(
        directory / "result.json",
        {
            "status": "PASS",
            "scope": "unmocked_synthetic_acceptance",
            "software_evidence": evidence.reference(report),
            "acceptance": evidence.reference(acceptance),
            "handoff": evidence.reference(handoff),
            "research_completion": False,
        },
    )
    print(
        json.dumps(
            {"event": "unmocked_acceptance_smoke_passed", "result": str(directory / "result.json")}
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=evidence.PHASES, default="g")
    parser.add_argument("--profile", choices=("cpu", "cpu+cuda"), default="cpu")
    parser.add_argument("--child", type=Path)
    parser.add_argument("--result", type=Path)
    args = parser.parse_args()
    return child(args.child, args.result) if args.child else run(args.phase, args.profile)


if __name__ == "__main__":
    raise SystemExit(main())
