"""Check an isolated Git index or revision export without using local-only source files.

This is a distribution smoke check, not software acceptance or training evidence.
Run with the project's environment: python scripts/check_source_release.py --index.
"""

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path


def git(root, *arguments):
    return subprocess.run(
        ["git", "-c", f"safe.directory={root.as_posix()}", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
    ).stdout


def smoke(root):
    # -I on the child interpreter excludes PYTHONPATH, the current directory and
    # user site-packages. Only this exported source and tests are added here.
    sys.path[:0] = [str(root), str(root / "src"), str(root / "tests")]
    from edgefl.cli import main
    from edgefl.client_data.config import load as load_c
    from edgefl.config import load_config
    from edgefl.data.config import load as load_b
    from edgefl.experiments.config import load as load_g
    from edgefl.learning.config import load as load_d
    from edgefl.optimization.config import load as load_f
    from edgefl.trust.config import load as load_e

    configurations = {}
    for phase, loader in zip(
        "abcdefg", (load_config, load_b, load_c, load_d, load_e, load_f, load_g)
    ):
        config = loader(root / f"configs/phase_{phase}.json", root)
        configurations[phase] = config.sha256

    modules = []
    for path in sorted((root / "src/edgefl").rglob("*.py")):
        if path.name == "__main__.py":
            continue
        parts = path.relative_to(root / "src").with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(root / "src"):
            raise ValueError(f"Import escaped exported source: {name}")
        modules.append(name)

    commands = ["validate-config", "pipelines", "init-run"]
    for phase in "BCDEFG":
        module = importlib.import_module(f"edgefl.pipelines.phase{phase}.phase_{phase.lower()}_cli")
        commands.extend(module.COMMANDS)
    for command in commands:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                main([command, "--help"])
            except SystemExit as exc:
                if exc.code != 0:
                    raise
            else:
                raise ValueError(f"Command did not expose help: {command}")

    from edgefl.client_data.storage import implementation_hash as c_hash
    from edgefl.data.storage import implementation_hash as b_hash

    fingerprints = {}
    for phase, stages, function in (
        (
            "b",
            (
                "audit",
                "provenance",
                "verify-captures",
                "diagnose-captures",
                "group",
                "global-split",
                "trusted-panel",
                "validate-phase-b",
            ),
            b_hash,
        ),
        ("c", ("assign-clients", "local-split", "fit-preprocessing", "validate-phase-c"), c_hash),
    ):
        fingerprints[phase] = {stage: function(stage) for stage in stages}
    for phase, domain in (
        ("d", "learning"),
        ("e", "trust"),
        ("f", "optimization"),
        ("g", "experiments"),
    ):
        fingerprints[phase] = importlib.import_module(
            f"edgefl.{domain}.storage"
        ).implementation_hash()

    loader = unittest.TestLoader()
    suite = loader.discover(str(root / "tests"))
    if loader.errors:
        raise ValueError("Test discovery failed: " + "\n".join(loader.errors))
    focused = loader.loadTestsFromNames(
        ["test_phase_a", "test_phase_g_matrix", "test_phase_g_dependencies"]
    )
    result = unittest.TextTestRunner(stream=sys.stderr, verbosity=2).run(focused)
    if not result.wasSuccessful() or result.skipped:
        raise ValueError("Exported source smoke regressions failed or skipped")
    documentation = subprocess.run(
        [sys.executable, "-I", "-B", str(root / "scripts/check_documentation.py")],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    if documentation.returncode:
        raise ValueError(
            "Exported documentation check failed: " + documentation.stdout + documentation.stderr
        )
    return {
        "configuration_sha256": configurations,
        "imported_modules": modules,
        "commands": commands,
        "implementation_sha256": fingerprints,
        "discovered_tests": suite.countTestCases(),
        "smoke_tests": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "documentation": json.loads(documentation.stdout),
    }


def check(root, revision):
    with tempfile.TemporaryDirectory(
        prefix="source-release-", dir=root / "reports/generated"
    ) as temporary:
        exported = Path(temporary)
        if revision is None:
            entries = git(root, "ls-files", "--stage", "-z").split(b"\0")
            if any(entry and entry.split(b"\t", 1)[0].split()[-1] != b"0" for entry in entries):
                raise ValueError("Unmerged index cannot be released")
            git(root, "checkout-index", "--all", f"--prefix={exported.as_posix()}/")
        else:
            archive = git(root, "archive", "--format=zip", revision)
            with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
                for entry in bundle.infolist():
                    if not (exported / entry.filename).resolve().is_relative_to(exported):
                        raise ValueError("Unsafe export path")
                bundle.extractall(exported)
        required = ["src/edgefl/schemas/phase_f.schema.json", "scripts/check_source_release.py"]
        required += [f"src/edgefl/pipelines/phase{phase}/__init__.py" for phase in "BCDEFG"]
        missing = [path for path in required if not (exported / path).is_file()]
        if missing:
            raise ValueError("Release is missing required files: " + ", ".join(missing))
        obsolete = [p.name for p in (exported / "src/edgefl/pipelines").glob("phase_[bcd]_*.py")]
        if obsolete:
            raise ValueError("Incomplete pipeline relocation: " + ", ".join(obsolete))
        manifest = {
            p.relative_to(exported).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(exported.rglob("*"))
            if p.is_file()
        }
        environment = dict(os.environ)
        environment.pop("PYTHONPATH", None)
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                str(exported / "scripts/check_source_release.py"),
                "--smoke-root",
                str(exported),
            ],
            cwd=exported,
            env=environment,
            capture_output=True,
            text=True,
        )
        print(completed.stderr, file=sys.stderr, end="")
        if completed.returncode != 0:
            raise ValueError(f"Export smoke exited {completed.returncode}: {completed.stdout}")
        return {
            "status": "PASS",
            "scope": "isolated_source_distribution_smoke",
            "source": "index" if revision is None else revision,
            "manifest_sha256": hashlib.sha256(
                json.dumps(manifest, sort_keys=True).encode()
            ).hexdigest(),
            "files": manifest,
            "checks": json.loads(completed.stdout),
            "child_exit_code": completed.returncode,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--index", action="store_true", help="Check the staged tree (default)")
    source.add_argument("--revision", help="Check a committed Git revision")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--smoke-root", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.smoke_root:
        print(json.dumps(smoke(args.smoke_root.resolve())))
        return 0
    root = Path(__file__).resolve().parents[1]
    (root / "reports/generated").mkdir(parents=True, exist_ok=True)
    try:
        report = check(root, args.revision)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        report = {
            "status": "FAIL",
            "scope": "isolated_source_distribution_smoke",
            "error": str(exc),
        }
    if args.report:
        destination = args.report.resolve()
        if not destination.is_relative_to(root / "reports/generated"):
            parser.error("Report must be under reports/generated")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2))
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
