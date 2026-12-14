"""Run the supported source-release checks and archive actual child exits.

Default: full A-G CPU software evidence and the unmocked synthetic acceptance smoke.
--static-only checks maintenance requirements without claiming software acceptance.
"""

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def syntax_and_direction():
    problems = []
    paths = sorted(
        p for folder in ("src", "scripts", "tests") for p in (ROOT / folder).rglob("*.py")
    )
    for path in paths:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        if (
            path.is_relative_to(ROOT / "src/edgefl")
            and not path.is_relative_to(ROOT / "src/edgefl/pipelines")
            and path.name != "cli.py"
        ):
            for node in ast.walk(tree):
                names = (
                    [node.module or ""]
                    if isinstance(node, ast.ImportFrom)
                    else [a.name for a in node.names]
                    if isinstance(node, ast.Import)
                    else []
                )
                if any(n == "edgefl.pipelines" or n.startswith("edgefl.pipelines.") for n in names):
                    problems.append(
                        f"{path.relative_to(ROOT)}:{node.lineno}: domain imports pipeline"
                    )
    if problems:
        raise ValueError("\n".join(problems))
    return len(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("cpu", "cpu+cuda"), default="cpu")
    parser.add_argument("--static-only", action="store_true")
    parser.add_argument(
        "--skip-index-export", action="store_true", help="For an already exported source tree only"
    )
    args = parser.parse_args()
    output = ROOT / "reports/generated/release_checks" / uuid.uuid4().hex
    output.mkdir(parents=True)
    report = {
        "status": "FAIL",
        "scope": "static_only" if args.static_only else "complete_source_release",
        "profile": args.profile,
        "steps": [],
    }
    code = 1
    try:
        report["parsed_python_files"] = syntax_and_direction()
        commands = [
            ("dependencies", [sys.executable, "-m", "pip", "check"]),
            ("lint", [sys.executable, "-m", "ruff", "check", "src", "scripts", "tests"]),
            (
                "format",
                [sys.executable, "-m", "ruff", "format", "--check", "src", "scripts", "tests"],
            ),
            ("documentation", [sys.executable, "scripts/check_documentation.py"]),
            (
                "source_smoke",
                [
                    sys.executable,
                    "-I",
                    "-B",
                    "scripts/check_source_release.py",
                    "--smoke-root",
                    str(ROOT),
                ],
            ),
        ]
        if not args.skip_index_export:
            commands.append(
                ("staged_export", [sys.executable, "scripts/check_source_release.py", "--index"])
            )
        elif (ROOT / ".git").exists():
            raise ValueError("Do not skip the staged export check in a Git checkout")
        if not args.static_only:
            commands.append(
                (
                    "software",
                    [
                        sys.executable,
                        "-u",
                        "-X",
                        "faulthandler",
                        "scripts/check_software.py",
                        "--phase",
                        "g",
                        "--profile",
                        args.profile,
                    ],
                )
            )
        for name, command in commands:
            log = output / f"{name}.log"
            print(f"Running {name}: {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                result = subprocess.run(
                    command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False
                )
            report["steps"].append(
                {
                    "name": name,
                    "command": command,
                    "exit_code": result.returncode,
                    "log": log.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(log.read_bytes()).hexdigest(),
                }
            )
            if result.returncode:
                raise ValueError(f"{name} exited {result.returncode}, see {log}")
        report["status"], code = "PASS", 0
    except (OSError, ValueError, SyntaxError) as exc:
        report["error"] = str(exc)
    finally:
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": report["status"],
                    "report": str(output / "result.json"),
                    "error": report.get("error"),
                }
            )
        )
    return code


if __name__ == "__main__":
    raise SystemExit(main())
