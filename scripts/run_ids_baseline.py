"""Run baseline, independent verification and test evaluation with retained exits."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from edgefl.ids.preparation import write  # noqa: E402


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--array-cache", help="Checked completed array manifest")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    output.relative_to(ROOT)
    if args.retry_incomplete:
        from edgefl.ids.contracts import digest, read

        previous = read(output / "execution.json")
        if previous.get("status") != "FAILED" or previous.get("active_stage") != "train":
            raise ValueError("Supervisor retry requires a recorded training failure")
        archive = output / f"execution-failure-{digest(previous)}.json"
        if not archive.exists():
            write(archive, previous)
    else:
        output.mkdir(parents=True, exist_ok=False)
    split = "data/ids/split-mitm-repaired-v2/split.json"
    model = output / "model"
    stages = [
        (
            "train",
            [
                "scripts/edgefl.py",
                "train-ids",
                "--split",
                split,
                "--config",
                "configs/ids_training.json",
                "--output",
                model.relative_to(ROOT).as_posix(),
            ],
        ),
        (
            "verify",
            [
                "scripts/check_ids_bundle.py",
                "--bundle",
                (model / "bundle.json").relative_to(ROOT).as_posix(),
            ],
        ),
        (
            "evaluate",
            [
                "scripts/edgefl.py",
                "evaluate-ids",
                "--split",
                split,
                "--checkpoint",
                (model / "bundle.json").relative_to(ROOT).as_posix(),
                "--output",
                (output / "evaluation").relative_to(ROOT).as_posix(),
            ],
        ),
    ]
    record = {"status": "RUNNING", "stages": []}
    if args.retry_incomplete:
        stages[0][1].append("--retry-incomplete")
    if args.array_cache:
        stages[0][1].extend(["--array-cache", args.array_cache])
    for name, command in stages:
        record["active_stage"] = name
        write(output / "execution.json", record, overwrite=True)
        log_path = output / (f"{name}-retry.log" if args.retry_incomplete else f"{name}.log")
        with log_path.open("x", encoding="utf-8") as log:
            result = subprocess.run(
                [sys.executable, "-u", *command], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
        record["stages"].append({"stage": name, "command": command, "exit_code": result.returncode})
        if result.returncode:
            record["status"] = "FAILED"
            write(output / "execution.json", record, overwrite=True)
            raise SystemExit(result.returncode)
    record["status"] = "COMPLETE"
    write(output / "execution.json", record, overwrite=True)
    print(json.dumps(record))


if __name__ == "__main__":
    main()
