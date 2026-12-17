"""Validate manual handoffs and freeze group memberships before fitting."""

import json
import math
import os
import sqlite3
import tempfile
import time
from collections import Counter, deque
from pathlib import Path

from edgefl.config import canonical_json
from edgefl.ids.contracts import (
    DatasetProfile,
    checked,
    digest,
    feature_encoding,
    load_preparation,
    observations,
    read,
    reference,
)

ROLES = ("train", "local_validation", "trusted", "selection_validation", "test")
REPAIR_WINDOW = 64
REPAIR_STATE_BUDGET = 100000


def write(path, value, *, overwrite=False):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            for attempt in range(20):
                try:
                    os.replace(temporary, path)
                    break
                except PermissionError:
                    if attempt == 19:
                        raise
                    time.sleep(0.05)
        else:
            # A hard link publishes the complete artifact atomically and refuses overwrite.
            os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def index(root, prepared, destination, progress=None):
    value, profile, manifest = load_preparation(root, prepared)
    db = sqlite3.connect(destination)
    try:
        db.execute("PRAGMA temp_store=FILE")
        db.execute("PRAGMA cache_size=-65536")
        db.execute(
            "CREATE TABLE observations(oid TEXT PRIMARY KEY, source TEXT, capture TEXT, label TEXT, gid TEXT, features TEXT, role TEXT)"
        )
        sources = {s["sha256"]: s for s in manifest["sources"]}
        counts = Counter()
        observed = 0
        for oid, row, features, group in observations(root, value, profile):
            source = sources.get(row["source_sha256"])
            expected = source["expected_label"] if source else None
            if (
                source is None
                or row["capture_id"] != source["capture_id"]
                or row["label"] != expected
            ):
                raise ValueError(
                    f"Prepared row source or label disagrees with manifest: "
                    f"capture {row['capture_id']}, record {row['record']}"
                )
            try:
                db.execute(
                    "INSERT INTO observations VALUES(?,?,?,?,?,?,NULL)",
                    (
                        oid,
                        row["source_sha256"],
                        row["capture_id"],
                        row["label"],
                        group,
                        feature_encoding(features)[0],
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"Duplicate observation identity: capture {row['capture_id']}, record {row['record']}"
                ) from exc
            counts[source["capture_id"]] += 1
            observed += 1
            if observed % 10000 == 0:
                db.commit()
            if progress is not None and observed % 100000 == 0:
                progress({"phase": "indexing", "rows": observed})
        if set(value["counts"]) != {s["capture_id"] for s in manifest["sources"]}:
            raise ValueError("Preparation counts must cover every included source")
        for capture, count in value["counts"].items():
            if set(count) != {"input", "retained", "excluded", "invalid_cells"}:
                raise ValueError("Invalid source count record")
            for number in [
                count["input"],
                count["retained"],
                *count["excluded"].values(),
                *count["invalid_cells"].values(),
            ]:
                if type(number) is not int or number < 0:
                    raise ValueError("Preparation counts must be nonnegative integers")
            if count["retained"] != counts[capture] or count["input"] != count["retained"] + sum(
                count["excluded"].values()
            ):
                raise ValueError(
                    f"Preparation counts do not reconcile: {capture}; "
                    f"retained declared {count['retained']}, observed {counts[capture]}; "
                    f"input {count['input']}, accounted {count['retained'] + sum(count['excluded'].values())}"
                )
        if progress is not None:
            progress({"phase": "building_group_index", "rows": observed})
        db.execute("CREATE INDEX group_members ON observations(gid)")
        db.commit()
        return db, value, profile, manifest
    except BaseException:
        # Interruptions must release SQLite before TemporaryDirectory removes it.
        db.close()
        raise


def validate_preparation(root, prepared):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as temporary:
        db, value, profile, manifest = index(root, prepared, Path(temporary) / "audit.sqlite")
        try:
            return {
                "status": "PASS",
                "sources": len(manifest["sources"]),
                "rows": db.execute("SELECT count(*) FROM observations").fetchone()[0],
                "groups": db.execute("SELECT count(DISTINCT gid) FROM observations").fetchone()[0],
            }
        finally:
            db.close()


def _allocation_candidates(support, assigned, remaining, required_roles):
    candidates = set(ROLES)
    for label in support:
        missing = {role for role in required_roles[label] if not assigned[role][label]}
        if remaining[label] < len(missing):
            return set()
        if remaining[label] == len(missing):
            candidates &= missing
    return candidates


def _allocation_cost(role, support, assigned, totals, ratios):
    ratio = ratios[ROLES.index(role)]
    return sum(
        (
            (assigned[role][label] + n - totals[label] * ratio) ** 2
            - (assigned[role][label] - totals[label] * ratio) ** 2
        )
        / max(totals[label] * ratio, 1)
        for label, n in support.items()
    )


def _repair_allocation(
    history, group, support, assigned, remaining, required_roles, totals, ratios
):
    """Reopen a bounded suffix, retaining all earlier whole-group placements."""
    working = {role: counts.copy() for role, counts in assigned.items()}
    available = remaining.copy()
    window = [*history, (group, support, None)]
    for _, counts, role in history:
        working[role].subtract(counts)
        working[role] += Counter()
        available.update(counts.keys())
    placements = []
    states = 0

    def search(index):
        nonlocal states
        if index == len(window):
            return True
        identity, counts, _ = window[index]
        candidates = _allocation_candidates(counts, working, available, required_roles)
        ordered = sorted(
            candidates,
            key=lambda role: (
                _allocation_cost(role, counts, working, totals, ratios),
                ROLES.index(role),
            ),
        )
        for role in ordered:
            if states >= REPAIR_STATE_BUDGET:
                raise ValueError(
                    "Group allocation repair search budget exhausted; "
                    f"group={group}; group_labels={sorted(support)}; "
                    f"window_groups={len(window)}; states={states}; "
                    f"state_budget={REPAIR_STATE_BUDGET}; feasibility remains unresolved"
                )
            states += 1
            working[role].update(counts)
            available.subtract(counts.keys())
            placements.append((identity, counts, role))
            if search(index + 1):
                return True
            placements.pop()
            available.update(counts.keys())
            working[role].subtract(counts)
            working[role] += Counter()
        return False

    if not search(0):
        raise ValueError(
            "Group allocation bounded repair found no assignment in its window; "
            f"group={group}; group_labels={sorted(support)}; "
            f"window_groups={len(window)}; states={states}; "
            "feasibility outside the repair window remains unresolved"
        )
    assigned.clear()
    assigned.update(working)
    remaining.clear()
    remaining.update(available)
    return placements, states


def split(root, prepared, output, seed, allocation=None):
    existed = output.exists()
    try:
        return _split(root, prepared, output, seed, allocation)
    except BaseException as exc:
        if not existed and output.is_dir():
            try:
                previous = (
                    read(output / "progress.json") if (output / "progress.json").is_file() else {}
                )
                write(
                    output / "progress.json",
                    {
                        **previous,
                        "phase": "failed",
                        "failed_phase": previous.get("phase"),
                        "error_type": type(exc).__name__,
                        "description": str(exc),
                    },
                    overwrite=True,
                )
            except OSError as progress_error:
                exc.add_note(f"Could not save failed split progress: {progress_error}")
        raise


def _split(root, prepared, output, seed, allocation=None):
    if allocation is None:
        allocation = {
            "client_pool": 0.7,
            "trusted": 0.075,
            "selection_validation": 0.075,
            "test": 0.15,
            "local_validation_fraction": 0.2,
        }
    expected = {
        "client_pool",
        "trusted",
        "selection_validation",
        "test",
        "local_validation_fraction",
    }
    if set(allocation) - {"coverage_exceptions"} != expected or any(
        type(allocation[k]) not in (int, float)
        or not math.isfinite(allocation[k])
        or not 0 < allocation[k] < 1
        for k in expected
    ):
        raise ValueError("Invalid shared split configuration")
    exceptions = allocation.get("coverage_exceptions", {})
    central_roles = {"train", "selection_validation", "test"}
    if not isinstance(exceptions, dict) or any(
        not isinstance(label, str)
        or not isinstance(roles, list)
        or any(not isinstance(role, str) for role in roles)
        or len(roles) != len(set(roles))
        or not central_roles <= set(roles) <= set(ROLES)
        for label, roles in exceptions.items()
    ):
        raise ValueError(
            "Invalid coverage exceptions; require unique known roles including train, selection_validation and test"
        )
    total = math.fsum(allocation[k] for k in expected - {"local_validation_fraction"})
    if not math.isclose(total, 1.0, abs_tol=1e-12):
        raise ValueError("Global role proportions must sum to one")
    local = allocation["client_pool"] * allocation["local_validation_fraction"]
    ratios = (
        allocation["client_pool"] - local,
        local,
        allocation["trusted"],
        allocation["selection_validation"],
        allocation["test"],
    )
    try:
        profile_reference = read(prepared)["profile"]
        profile = DatasetProfile.load(checked(root, profile_reference))
    except (KeyError, TypeError) as exc:
        raise ValueError("Preparation schema error at profile: invalid artifact reference") from exc
    unknown = set(exceptions) - set(profile.values["labels"])
    if unknown:
        raise ValueError(f"Coverage exceptions name unknown classes: {sorted(unknown)}")
    output.mkdir(parents=True, exist_ok=False)

    def progress(event):
        write(output / "progress.json", event, overwrite=True)

    progress({"phase": "validating_inputs", "rows": 0})
    db, value, profile, manifest = index(root, prepared, output / "membership.sqlite", progress)
    try:
        required_roles = {
            label: [role for role in ROLES if role in exceptions.get(label, ROLES)]
            for label in profile.values["labels"]
        }
        progress({"phase": "summarizing_groups"})
        db.execute(
            "CREATE TABLE groups(gid TEXT PRIMARY KEY, n INTEGER, counts TEXT, tie TEXT, role TEXT)"
        )
        current, counts = None, Counter()
        mixed_groups, largest_group = 0, 0
        largest_by_label = Counter()
        for group, label, n in db.execute(
            "SELECT gid,label,count(*) FROM observations GROUP BY gid,label ORDER BY gid,label"
        ):
            if current is not None and current != group:
                mixed_groups += len(counts) > 1
                largest_group = max(largest_group, sum(counts.values()))
                for name, size in counts.items():
                    largest_by_label[name] = max(largest_by_label[name], size)
                db.execute(
                    "INSERT INTO groups VALUES(?,?,?,?,NULL)",
                    (
                        current,
                        sum(counts.values()),
                        canonical_json(counts),
                        digest([seed, current]),
                    ),
                )
                counts.clear()
            current = group
            counts[label] = n
        if current is not None:
            mixed_groups += len(counts) > 1
            largest_group = max(largest_group, sum(counts.values()))
            for name, size in counts.items():
                largest_by_label[name] = max(largest_by_label[name], size)
            db.execute(
                "INSERT INTO groups VALUES(?,?,?,?,NULL)",
                (current, sum(counts.values()), canonical_json(counts), digest([seed, current])),
            )
        totals = dict(db.execute("SELECT label,count(*) FROM observations GROUP BY label"))
        if set(totals) != set(profile.values["labels"]):
            raise ValueError(
                "Prepared dataset class coverage mismatch; "
                f"missing={sorted(set(profile.values['labels']) - set(totals))}; "
                f"unexpected={sorted(set(totals) - set(profile.values['labels']))}; "
                f"observed_rows={totals}"
            )
        independent = dict(
            db.execute("SELECT label,count(DISTINCT gid) FROM observations GROUP BY label")
        )
        required_groups = {label: len(roles) for label, roles in required_roles.items()}
        insufficient = {
            label: count for label, count in independent.items() if count < required_groups[label]
        }
        if insufficient:
            raise ValueError(
                "Insufficient independent predictor groups for intended roles; "
                f"required_groups_per_class={required_groups}; actual_groups={insufficient}; "
                f"rows_per_class={totals}; roles={list(ROLES)}"
            )
        assigned = {role: Counter() for role in ROLES}
        remaining = Counter(independent)
        allocated = 0
        history = deque(maxlen=REPAIR_WINDOW - 1)
        repair_count, repair_states = 0, 0
        progress({"phase": "allocating_groups", "groups": 0})
        for group, encoded in db.execute("SELECT gid,counts FROM groups ORDER BY n DESC,tie,gid"):
            support = json.loads(encoded)
            candidates = _allocation_candidates(support, assigned, remaining, required_roles)
            if not candidates:
                progress({"phase": "repairing_allocation", "groups": allocated, "group": group})
                placements, states = _repair_allocation(
                    history, group, support, assigned, remaining, required_roles, totals, ratios
                )
                repair_count += 1
                repair_states += states
                db.executemany(
                    "UPDATE groups SET role=? WHERE gid=?",
                    [(role, identity) for identity, _, role in placements],
                )
                history.clear()
                history.extend(placements)
            else:
                role = min(
                    (role for role in ROLES if role in candidates),
                    key=lambda role: _allocation_cost(role, support, assigned, totals, ratios),
                )
                assigned[role].update(support)
                remaining.subtract(support.keys())
                db.execute("UPDATE groups SET role=? WHERE gid=?", (role, group))
                history.append((group, support, role))
            allocated += 1
            if allocated % 100000 == 0:
                progress({"phase": "allocating_groups", "groups": allocated})
        unsupported = {role: sorted(set(totals) - set(counts)) for role, counts in assigned.items()}
        missing = {
            role: [label for label in labels if role in required_roles[label]]
            for role, labels in unsupported.items()
        }
        missing = {role: labels for role, labels in missing.items() if labels}
        if missing:
            raise ValueError(
                f"Group allocation left unsupported roles: {missing}; independent_groups={independent}"
            )
        progress({"phase": "freezing_roles", "groups": allocated})
        # Committed rowid batches bound rollback-journal size on the full corpus.
        for lower in range(0, sum(totals.values()), 100000):
            db.execute(
                "UPDATE observations SET role=(SELECT role FROM groups WHERE groups.gid=observations.gid) "
                "WHERE rowid>? AND rowid<=?",
                (lower, lower + 100000),
            )
            db.commit()
            progress(
                {
                    "phase": "freezing_roles",
                    "groups": allocated,
                    "rows": min(lower + 100000, sum(totals.values())),
                }
            )
        unassigned = db.execute("SELECT count(*) FROM observations WHERE role IS NULL").fetchone()[
            0
        ]
        crossing = db.execute(
            "SELECT count(*) FROM (SELECT gid FROM observations GROUP BY gid HAVING count(DISTINCT role)>1)"
        ).fetchone()[0]
        if unassigned or crossing:
            raise ValueError(
                f"Split integrity failure; unassigned_rows={unassigned}; crossing_groups={crossing}"
            )
        progress({"phase": "building_training_index", "groups": allocated})
        db.execute("CREATE INDEX role_groups ON observations(role,gid,label)")
        db.commit()
        group_counts = {
            role: dict(
                db.execute(
                    "SELECT label,count(DISTINCT gid) FROM observations WHERE role=? GROUP BY label",
                    (role,),
                )
            )
            for role in ROLES
        }
        role_groups = dict(db.execute("SELECT role,count(*) FROM groups GROUP BY role"))
        per_source = [
            dict(zip(("capture_id", "label", "role", "rows", "groups"), row))
            for row in db.execute(
                "SELECT capture,label,role,count(*),count(DISTINCT gid) FROM observations "
                "GROUP BY capture,label,role ORDER BY capture,role"
            )
        ]
    finally:
        db.close()
    artifact = {
        "schema_version": "ids.split.v1",
        "preparation": reference(root, prepared),
        "manifest": value["manifest"],
        "profile": value["profile"],
        "membership": reference(root, output / "membership.sqlite"),
        "seed": seed,
        "allocation": allocation,
        "allocation_search": {
            "method": "greedy_with_bounded_repair",
            "window_groups": REPAIR_WINDOW,
            "state_budget": REPAIR_STATE_BUDGET,
            "repairs": repair_count,
            "states": repair_states,
        },
        "coverage_policy": {
            "schema_version": "ids.class-coverage.v1",
            "required_roles_by_class": required_roles,
            "unsupported_classes_by_role": unsupported,
        },
        "ratios": dict(zip(ROLES, ratios)),
        "counts": assigned,
        "group_counts": group_counts,
        "role_groups": role_groups,
        "independent_groups": independent,
        "mixed_label_groups": mixed_groups,
        "largest_group_rows": largest_group,
        "largest_group_fraction_by_class": {
            label: largest_by_label[label] / total for label, total in totals.items()
        },
        "ratio_deviations": {
            role: {label: assigned[role][label] / total - ratio for label, total in totals.items()}
            for role, ratio in zip(ROLES, ratios)
        },
        "integrity": {"unassigned_rows": unassigned, "crossing_groups": crossing},
        "source_counts": per_source,
    }
    write(output / "split.json", artifact)
    progress({"phase": "complete", "groups": allocated, "rows": sum(totals.values())})
    return artifact
