"""Run G integration diagnostics without the native timed faulthandler watchdog.

Fatal exception handling remains enabled with -X faulthandler. Periodic samples
use ordinary Python frame objects instead of traversing live interpreter state
from a native watchdog thread. This does not publish software acceptance.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import traceback
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]


def identities(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from identities(item)
        else:
            yield item.id()


def source_identity():
    paths = [
        *ROOT.joinpath("src").rglob("*.py"),
        *ROOT.joinpath("src").rglob("*.json"),
        *ROOT.joinpath("tests").glob("*.py"),
        *ROOT.joinpath("scripts").glob("*.py"),
        *ROOT.glob("requirements*.lock"),
        ROOT / "pyproject.toml",
    ]
    records = [
        (p.relative_to(ROOT).as_posix(), hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(set(paths))
    ]
    return hashlib.sha256(json.dumps(records).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--sample-seconds", type=float, default=60)
    args = parser.parse_args()
    if args.sample_seconds <= 0:
        parser.error("sample-seconds must be positive")
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromName("test_phase_g_pipeline")
    if loader.errors:
        raise ValueError("G integration test discovery failed: " + "\n".join(loader.errors))
    expected = sorted(identities(suite))
    before = source_identity()
    stop = threading.Event()

    def sample():
        while not stop.wait(args.sample_seconds):
            print("PYTHON STACK SAMPLE", time.time(), file=sys.stderr, flush=True)
            frames = sys._current_frames()
            for thread_id, frame in frames.items():
                print("Thread", thread_id, file=sys.stderr)
                traceback.print_stack(frame, limit=40, file=sys.stderr)
            del frames, frame
            sys.stderr.flush()

    class Result(unittest.TextTestResult):
        def __init__(self, *arguments, **kwargs):
            super().__init__(*arguments, **kwargs)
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
                "kind": "diagnostic_only",
                "pid": os.getpid(),
                "source_sha256": before,
                "expected_test_ids": expected,
            }
        ),
        flush=True,
    )
    watchdog = threading.Thread(target=sample, name="python-stack-sampler", daemon=True)
    watchdog.start()
    started = time.perf_counter()
    try:
        result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout, resultclass=Result).run(
            suite
        )
    finally:
        stop.set()
        watchdog.join()
    after = source_identity()
    successful = (
        result.wasSuccessful()
        and not result.skipped
        and sorted(result.started) == expected
        and sorted(result.passed) == expected
        and len(set(result.started)) == len(expected)
        and before == after
    )
    report = {
        "kind": "diagnostic_only",
        "completed": True,
        "successful": successful,
        "source_sha256_before": before,
        "source_sha256_after": after,
        "expected_test_ids": expected,
        "executed_test_ids": result.started,
        "passed_test_ids": result.passed,
        "tests": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "seconds": time.perf_counter() - started,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return int(not successful)


if __name__ == "__main__":
    raise SystemExit(main())
