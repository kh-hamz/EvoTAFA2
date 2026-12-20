"""Real spawned contenders and orphan workers, without training or dataset access."""

import json
import multiprocessing
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import psutil

from edgefl.experiments.ownership import SCHEMA, alive, identity, scheduler_lock

ROOT = Path(__file__).resolve().parents[1]


def stale(path, **changes):
    owner = {
        "schema_version": SCHEMA,
        "pid": 2147483647,
        "created": 0,
        "generation": "stale",
        "state": "idle",
        "child": None,
        "launcher": None,
        "launch_token": None,
    }
    owner.update(changes)
    path.write_text(json.dumps(owner), encoding="utf-8")


def contender(path, barrier, release, results):
    barrier.wait(timeout=20)
    try:
        with scheduler_lock(Path(path), recover=True):
            results.put("entered")
            release.wait(timeout=30)
    except ValueError as exc:
        results.put("blocked:" + str(exc))


def owner_process(path, mode, results):
    with scheduler_lock(Path(path)) as lease:
        if mode == "idle":
            results.put({"state": "idle"})
        elif mode == "ambiguous":
            lease.begin_launch()
            results.put({"state": "launching"})
        else:
            environment = lease.begin_launch()
            environment["PYTHONPATH"] = str(ROOT / "src")
            worker = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from edgefl.experiments.ownership import register_worker; register_worker(); import time; time.sleep(90)",
                ],
                env=environment,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            lease(worker)
            results.put(
                {
                    "state": "running",
                    "worker": lease.owner["child"],
                    "launcher": lease.owner["launcher"],
                }
            )
        # The parent test kills this process to emulate abrupt scheduler death.
        multiprocessing.Event().wait(timeout=90)


class OwnershipTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "scheduler.lock"
        self.context = multiprocessing.get_context("spawn")

    def start_owner(self, mode):
        results = self.context.Queue()
        process = self.context.Process(target=owner_process, args=(str(self.path), mode, results))
        process.start()
        self.addCleanup(self.stop, process)
        return process, results.get(timeout=30)

    @staticmethod
    def stop(process):
        if process.is_alive():
            process.terminate()
        process.join(timeout=15)
        if process.is_alive():
            process.kill()
            process.join(timeout=10)

    def test_two_real_processes_racing_to_recover_have_exactly_one_owner(self):
        stale(self.path)
        barrier, release, results = (
            self.context.Barrier(3),
            self.context.Event(),
            self.context.Queue(),
        )
        processes = [
            self.context.Process(target=contender, args=(str(self.path), barrier, release, results))
            for _ in range(2)
        ]
        for process in processes:
            process.start()
            self.addCleanup(self.stop, process)
        barrier.wait(timeout=20)
        try:
            outcomes = [results.get(timeout=30) for _ in processes]
            self.assertEqual(outcomes.count("entered"), 1, outcomes)
            self.assertEqual(sum(o.startswith("blocked:") for o in outcomes), 1, outcomes)
        finally:
            release.set()
        for process in processes:
            process.join(timeout=15)
            self.assertEqual(process.exitcode, 0)
        self.assertFalse(self.path.exists())
        self.assertTrue(Path(str(self.path) + ".native").exists())

    def test_owner_death_idle_requires_explicit_recovery(self):
        process, _ = self.start_owner("idle")
        with self.assertRaisesRegex(ValueError, "still active"):
            with scheduler_lock(self.path, recover=True):
                self.fail("live owner admitted")
        self.stop(process)
        with self.assertRaisesRegex(ValueError, "explicit recovery"):
            with scheduler_lock(self.path):
                self.fail("implicit recovery admitted")
        with scheduler_lock(self.path, recover=True):
            self.assertTrue(self.path.exists())

    def test_parent_death_before_worker_registration_blocks_ambiguous_launch(self):
        process, _ = self.start_owner("ambiguous")
        self.stop(process)
        original = self.path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Ambiguous worker launch"):
            with scheduler_lock(self.path, recover=True):
                self.fail("ambiguous startup admitted")
        self.assertEqual(self.path.read_bytes(), original)

    def test_live_actual_worker_is_protected_after_parent_and_launcher_death(self):
        parent, startup = self.start_owner("running")
        worker, launcher = startup["worker"], startup["launcher"]
        self.assertTrue(alive(worker))
        owned = [worker] + ([launcher] if launcher != worker else [])

        def cleanup():
            for value in owned:
                if value and alive(value):
                    process = psutil.Process(value["pid"])
                    process.kill()
                    try:
                        process.wait(timeout=15)
                    except psutil.TimeoutExpired:
                        pass

        self.addCleanup(cleanup)
        self.stop(parent)
        self.assertTrue(alive(worker))
        with self.assertRaisesRegex(ValueError, "still active"):
            with scheduler_lock(self.path, recover=True):
                self.fail("orphan worker admitted duplicate scheduler")
        if launcher and launcher != worker and alive(launcher):
            process = psutil.Process(launcher["pid"])
            process.kill()
            process.wait(timeout=15)
        # Windows can finish terminating the worker during lock acquisition.
        # Check for overlap while the replacement scheduler actually owns the lock.
        try:
            with scheduler_lock(self.path, recover=True):
                self.assertFalse(alive(worker), "surviving worker admitted duplicate scheduler")
        except ValueError as exc:
            self.assertRegex(str(exc), "still active")
        cleanup()
        with scheduler_lock(self.path, recover=True):
            self.assertTrue(self.path.exists())

    def test_pid_reuse_create_time_mismatch_is_stale_and_native_file_persists(self):
        stale(self.path, pid=os.getpid(), created=identity()["created"] - 1)
        with scheduler_lock(self.path, recover=True):
            inode = Path(str(self.path) + ".native").stat().st_ino
        with scheduler_lock(self.path):
            self.assertEqual(Path(str(self.path) + ".native").stat().st_ino, inode)

    def test_unknown_process_access_and_legacy_metadata_block(self):
        with mock.patch(
            "edgefl.experiments.ownership.psutil.Process", side_effect=psutil.AccessDenied(123)
        ):
            with self.assertRaisesRegex(ValueError, "cannot be inspected"):
                alive({"pid": 123, "created": 1})
        self.path.write_text(
            json.dumps({"pid": 2147483647, "created": 0, "child": None}), encoding="utf-8"
        )
        with self.assertRaisesRegex(ValueError, "Legacy ambiguous"):
            with scheduler_lock(self.path, recover=True):
                self.fail("legacy startup gap admitted")

    def test_nonfinite_live_worker_identity_is_malformed_not_stale(self):
        for created in (float("nan"), float("inf"), -1):
            with self.subTest(created=created), self.assertRaises(ValueError):
                alive({"pid": os.getpid(), "created": created})
        token = "a" * 32
        stale(self.path, state="launching", launch_token=token)
        directory = self.path.parent / "worker_handshakes"
        directory.mkdir()
        (directory / f"{token}.json").write_text(
            json.dumps(
                {
                    "schema_version": "phase-g.worker-start.v1",
                    "token": token,
                    "worker": {"pid": os.getpid(), "created": float("nan")},
                    "launcher": None,
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(ValueError):
            with scheduler_lock(self.path, recover=True):
                self.fail("malformed identity admitted a replacement scheduler")

    def test_duplicate_owner_json_keys_block_recovery(self):
        self.path.write_text(
            '{"pid": 2147483647, "created": 0, "pid": 2147483646}', encoding="utf-8"
        )
        with self.assertRaises(ValueError):
            with scheduler_lock(self.path, recover=True):
                self.fail("ambiguous duplicate owner fields admitted recovery")

    def test_known_unspawned_failure_can_clear_launch_but_unknown_start_cannot(self):
        with scheduler_lock(self.path) as lease:
            lease.begin_launch()
            lease.cancel_unspawned_launch()
        self.assertFalse(self.path.exists())
        with scheduler_lock(self.path) as lease:
            lease.begin_launch()
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                lease(None)
        self.assertTrue(self.path.exists())
