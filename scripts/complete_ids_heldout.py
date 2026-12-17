"""Complete held-out evaluation after successful training and bundle verification."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from edgefl.ids.contracts import digest, read, reference  # noqa: E402
from edgefl.ids.preparation import write  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()
    run = (ROOT / args.run).resolve()
    run.relative_to(ROOT)
    previous = read(run / "execution.json")
    successful = {stage["stage"] for stage in previous["stages"] if stage["exit_code"] == 0}
    if not {"train", "verify"} <= successful:
        raise ValueError("Training and independent verification must have succeeded")
    archive = run / f"execution-before-evaluation-recovery-{digest(previous)}.json"
    if not archive.exists():
        write(archive, previous)
    model = (run / "model/bundle.json").relative_to(ROOT).as_posix()
    evaluation = run / ("evaluation-streamed" if args.streaming else "evaluation")
    report = evaluation / "test-report.json"
    commands = []
    if not report.exists():
        commands.append(
            (
                "evaluate",
                [
                    "scripts/edgefl.py",
                    "evaluate-ids",
                    "--split",
                    "data/ids/split-mitm-repaired-v2/split.json",
                    "--checkpoint",
                    model,
                    "--output",
                    evaluation.relative_to(ROOT).as_posix(),
                    *(["--streaming"] if args.streaming else ["--retry-incomplete"]),
                ],
            )
        )
    if not (report.parent / "test-report-verification.json").exists():
        commands.append(
            (
                "report_verification",
                [
                    "scripts/check_ids_test_report.py",
                    "--report",
                    report.relative_to(ROOT).as_posix(),
                ],
            )
        )
    record = {
        "status": "RUNNING",
        "recovery_of": reference(ROOT, archive),
        "stages": [stage for stage in previous["stages"] if stage["exit_code"] == 0],
    }
    for name, command in commands:
        log = run / f"{name}-recovery-{time.time_ns()}.log"
        record.update(active_stage=name, active_log=log.relative_to(ROOT).as_posix())
        write(run / "execution.json", record, overwrite=True)
        with log.open("x", encoding="utf-8") as stream:
            result = subprocess.run(
                [sys.executable, "-u", *command], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT
            )
        record["stages"].append(
            {
                "stage": name,
                "command": command,
                "exit_code": result.returncode,
                "log": record["active_log"],
            }
        )
        if result.returncode:
            record["status"] = "FAILED"
            write(run / "execution.json", record, overwrite=True)
            raise SystemExit(result.returncode)
    record["status"] = "COMPLETE"
    write(run / "execution.json", record, overwrite=True)
    print(record)


if __name__ == "__main__":
    main()
