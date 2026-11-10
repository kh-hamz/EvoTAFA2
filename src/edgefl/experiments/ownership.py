"""Native scheduler exclusion plus durable, conservative worker ownership.

The native lock file is persistent. Owner metadata is replaced only while holding
that lock. A launch without a valid worker handshake is deliberately ambiguous.
"""

import json
import math
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import psutil
from filelock import Timeout, UnixFileLock, WindowsFileLock

from edgefl.data.storage import read_json

SCHEMA = "phase-g.scheduler-owner.v2"
HANDSHAKE = "phase-g.worker-start.v1"
OWNER_ENV = "EDGEFL_WORKER_OWNER"
TOKEN_ENV = "EDGEFL_WORKER_TOKEN"


def identity(pid=None):
    process = psutil.Process(pid)
    return {"pid": process.pid, "created": process.create_time()}


def alive(value):
    if not isinstance(value, dict) or set(value) != {"pid", "created"}:
        raise ValueError("Malformed process ownership; recovery blocked")
    if (
        type(value["pid"]) is not int
        or value["pid"] <= 0
        or type(value["created"]) not in (int, float)
    ):
        raise ValueError("Malformed process ownership; recovery blocked")
    try:
        if not math.isfinite(value["created"]) or value["created"] < 0:
            raise ValueError("Malformed process ownership; recovery blocked")
        process = psutil.Process(value["pid"])
        return (
            process.create_time() == value["created"] and process.status() != psutil.STATUS_ZOMBIE
        )
    except psutil.NoSuchProcess:
        return False
    except psutil.AccessDenied as exc:
        raise ValueError("Process ownership cannot be inspected; recovery blocked") from exc


def native_lock(path):
    backend = WindowsFileLock if os.name == "nt" else UnixFileLock
    return backend(
        str(path) + ".native", timeout=0, preserve_lock_file=True, fallback_to_soft=False
    )


def publish(path, value):
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def handshake_path(path, owner):
    token = owner.get("launch_token")
    if (
        not isinstance(token, str)
        or len(token) != 32
        or any(c not in "0123456789abcdef" for c in token)
    ):
        raise ValueError("Ambiguous worker launch token; recovery blocked")
    return path.parent / "worker_handshakes" / f"{token}.json"


def read_handshake(path, owner):
    try:
        value = read_json(handshake_path(path, owner))
        if value["schema_version"] != HANDSHAKE or value["token"] != owner["launch_token"]:
            raise ValueError("Worker startup handshake mismatch")
        alive(value["worker"])
        if value["launcher"] is not None:
            alive(value["launcher"])
        return value
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError(
            "Ambiguous worker launch, missing/invalid handshake; recovery blocked"
        ) from exc


def register_worker():
    """Called by the actual CLI interpreter before executing any training command."""
    source, token = os.environ.get(OWNER_ENV), os.environ.get(TOKEN_ENV)
    if not source and not token:
        return
    if not source or not token:
        raise ValueError("Incomplete scheduler worker launch environment")
    path = Path(source).resolve()
    owner = read_json(path)
    if (
        owner.get("schema_version") != SCHEMA
        or owner.get("state") != "launching"
        or owner.get("launch_token") != token
    ):
        raise ValueError("Worker launch no longer owns its scheduler generation")
    parent = identity(os.getppid())
    value = {
        "schema_version": HANDSHAKE,
        "token": token,
        "worker": identity(),
        "launcher": None
        if parent == {"pid": owner["pid"], "created": owner["created"]}
        else parent,
    }
    destination = handshake_path(path, owner)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Unique launch tokens forbid a second interpreter from claiming this launch.
    temporary = destination.with_name(destination.name + "." + uuid.uuid4().hex + ".partial")
    with temporary.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        # Publish a complete file without replacing another worker's handshake.
        os.link(temporary, destination)
    finally:
        temporary.unlink()


class SchedulerLease:
    def __init__(self, path):
        self.path = path
        self.owner = {
            "schema_version": SCHEMA,
            **identity(),
            "generation": uuid.uuid4().hex,
            "state": "idle",
            "child": None,
            "launcher": None,
            "launch_token": None,
        }
        publish(path, self.owner)

    def begin_launch(self):
        if self.owner["state"] != "idle":
            raise ValueError("Previous worker has not been confirmed stopped")
        self.owner.update(
            state="launching", launch_token=uuid.uuid4().hex, child=None, launcher=None
        )
        publish(self.path, self.owner)
        environment = dict(os.environ)
        environment[OWNER_ENV], environment[TOKEN_ENV] = (
            str(self.path.resolve()),
            self.owner["launch_token"],
        )
        return environment

    def cancel_unspawned_launch(self):
        """Only for Popen raising before returning a process handle."""
        if self.owner["state"] != "launching" or handshake_path(self.path, self.owner).exists():
            raise ValueError("Cannot cancel a possibly active worker")
        self.owner.update(state="idle", launch_token=None)
        publish(self.path, self.owner)

    def __call__(self, worker):
        if worker is None:
            if self.owner["state"] == "idle":
                return
            startup = read_handshake(self.path, self.owner)
            if any(
                alive(p)
                for p in (startup["worker"], startup["launcher"], self.owner["launcher"])
                if p is not None
            ):
                raise ValueError("An experiment worker is still active; ownership retained")
            self.owner.update(state="idle", child=None, launcher=None, launch_token=None)
            publish(self.path, self.owner)
            return
        if self.owner["state"] != "launching":
            raise ValueError("A durable launch record must precede Popen")
        try:
            self.owner["launcher"] = identity(worker.pid)
        except psutil.NoSuchProcess:
            self.owner["launcher"] = None
        publish(self.path, self.owner)
        deadline = time.monotonic() + 30
        while not handshake_path(self.path, self.owner).exists():
            if worker.poll() is not None or time.monotonic() >= deadline:
                raise ValueError("Ambiguous worker startup; ownership retained for investigation")
            time.sleep(0.01)
        startup = read_handshake(self.path, self.owner)
        self.owner.update(state="running", child=startup["worker"])
        publish(self.path, self.owner)


def check_stale(path, owner):
    try:
        if alive({"pid": owner["pid"], "created": owner["created"]}):
            raise ValueError("An experiment scheduler or its worker is still active")
        for value in (owner.get("child"), owner.get("launcher")):
            if value is not None and alive(value):
                raise ValueError("An experiment scheduler or its worker is still active")
        if owner.get("schema_version") != SCHEMA:
            raise ValueError(
                "Legacy ambiguous launch ownership; recovery blocked for investigation"
            )
        if owner["state"] in ("launching", "running"):
            startup = read_handshake(path, owner)
            if any(alive(p) for p in (startup["worker"], startup["launcher"]) if p is not None):
                raise ValueError("An experiment scheduler or its worker is still active")
        elif (
            owner["state"] != "idle"
            or owner.get("launch_token") is not None
            or owner.get("child") is not None
            or owner.get("launcher") is not None
        ):
            raise ValueError("Ambiguous scheduler ownership; recovery blocked")
    except (KeyError, TypeError) as exc:
        raise ValueError("Malformed scheduler ownership; recovery blocked") from exc


@contextmanager
def scheduler_lock(path, recover=False):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    guard = native_lock(path)
    try:
        guard.acquire()
    except Timeout as exc:
        raise ValueError("An experiment scheduler or its worker is still active") from exc
    try:
        if path.exists():
            try:
                owner = read_json(path)
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError("Unreadable scheduler ownership; recovery blocked") from exc
            check_stale(path, owner)
            if not recover:
                raise ValueError("Stale scheduler ownership requires explicit recovery")
        lease = SchedulerLease(path)
        try:
            yield lease
        finally:
            # Unconfirmed or live launches remain durable even on exceptions.
            if lease.owner["state"] == "idle":
                current = read_json(path)
                if current.get("generation") == lease.owner["generation"]:
                    path.unlink()
    finally:
        guard.release()
