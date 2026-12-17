"""Explicit commands for manual CSV handoffs and shared IDS learning."""

import sqlite3

from edgefl.config import workspace_path
from edgefl.ids.contracts import DatasetProfile, read, validate_manifest

COMMANDS = (
    "repair-ids-csv",
    "validate-ids-manifest",
    "validate-ids-preparation",
    "split-ids-data",
    "fit-ids-preprocessing",
    "train-ids",
    "evaluate-ids",
    "compare-ids-runs",
)


def add_commands(sub):
    for command in COMMANDS:
        parser = sub.add_parser(command, help="Profile-driven IDS: " + command)
        if command == "repair-ids-csv":
            parser.add_argument("--manifest", default="reports/EDGEIIOT_RAW_CSV_MANIFEST_V1.json")
            parser.add_argument("--profile", default="configs/ids_edge.json")
            parser.add_argument("--capture-id", default="MITM_attack")
            parser.add_argument(
                "--audit", default="reports/generated/mitm_csv_layout_audit_2026-12-11.json"
            )
            parser.add_argument("--pcap", required=True)
            parser.add_argument("--tshark", default="C:/Program Files/Wireshark/tshark.exe")
            parser.add_argument("--output", required=True)
        elif command == "compare-ids-runs":
            parser.add_argument("--reference", required=True, help="Unweighted model bundle JSON")
            parser.add_argument("--weighted", required=True, help="Weighted model bundle JSON")
            parser.add_argument("--output", required=True, help="New paired validation report JSON")
        elif command == "validate-ids-manifest":
            parser.add_argument("--manifest", required=True)
            parser.add_argument("--profile", default="data/ids/recovery/mitm-v1/profile.json")
        elif command in ("validate-ids-preparation", "split-ids-data"):
            parser.add_argument("--prepared", required=True)
            if command == "validate-ids-preparation":
                parser.add_argument("--report", help="Save PASS or FAIL details to a new JSON file")
            if command == "split-ids-data":
                parser.add_argument("--output", required=True)
                parser.add_argument("--seed", type=int, default=11)
                parser.add_argument("--config", default="configs/ids_split.json")
        elif command == "fit-ids-preprocessing":
            parser.add_argument("--split", required=True)
            parser.add_argument("--output", required=True)
        else:
            parser.add_argument("--split", required=True)
            parser.add_argument("--output", required=True)
            if command == "train-ids":
                parser.add_argument("--config", default="configs/ids_training.json")
                parser.add_argument(
                    "--preprocessing", help="Frozen preprocessing artifact from Step 3"
                )
                parser.add_argument(
                    "--retry-incomplete",
                    action="store_true",
                    help="Rebuild stopped failed array preparation in place",
                )
                parser.add_argument(
                    "--array-cache", help="Checked completed training-array manifest"
                )
            else:
                parser.add_argument("--checkpoint", required=True, help="Model bundle JSON")
                parser.add_argument(
                    "--retry-incomplete",
                    action="store_true",
                    help="Rebuild failed test arrays without overwriting a report",
                )
                parser.add_argument(
                    "--streaming",
                    action="store_true",
                    help="Score all test observations without materialized arrays",
                )


def execute(args):
    root = args.workspace.resolve()

    def path(value):
        return workspace_path(root, value)

    if args.command == "repair-ids-csv":
        from pathlib import Path

        from edgefl.ids.recovery import recover

        return recover(
            root,
            path(args.manifest),
            path(args.profile),
            args.capture_id,
            path(args.pcap),
            Path(args.tshark),
            path(args.output),
            path(args.audit),
        )
    if args.command == "compare-ids-runs":
        from edgefl.ids.comparison import compare

        return compare(root, path(args.reference), path(args.weighted), path(args.output))

    if args.command == "validate-ids-manifest":
        profile = DatasetProfile.load(path(args.profile))
        manifest = validate_manifest(root, path(args.manifest), profile)
        return {
            "status": "PASS",
            "dataset_version": manifest["dataset_version"],
            "sources": len(manifest["sources"]),
        }
    if args.command == "validate-ids-preparation":
        from edgefl.ids.preparation import validate_preparation, write

        report = path(args.report) if getattr(args, "report", None) else None
        if report is not None:
            if report.exists():
                raise ValueError(f"Review report already exists; choose a new path: {args.report}")
            report.parent.mkdir(parents=True, exist_ok=True)
        record = {"schema_version": "ids.preparation-check.v1", "prepared": args.prepared}
        try:
            result = validate_preparation(root, path(args.prepared))
        except (OSError, ValueError, RuntimeError, sqlite3.Error, KeyboardInterrupt) as exc:
            if report is not None:
                description = (
                    "Validation interrupted before completion."
                    if isinstance(exc, KeyboardInterrupt)
                    else " ".join(str(exc).split())[:320]
                    or "Validation failed without an error message."
                )
                write(
                    report,
                    {
                        **record,
                        "status": "FAIL",
                        "description": description,
                        "error_type": type(exc).__name__,
                    },
                )
            raise
        if report is not None:
            write(
                report,
                {
                    **record,
                    "status": "PASS",
                    "description": "Prepared CSV validation passed.",
                    "summary": result,
                },
            )
        return result
    if args.command == "split-ids-data":
        from edgefl.ids.preparation import split

        return split(
            root, path(args.prepared), path(args.output), args.seed, read(path(args.config))
        )
    if args.command == "fit-ids-preprocessing":
        from edgefl.ids.preprocessing import fit

        return fit(root, path(args.split), path(args.output))
    from edgefl.ids.learning import evaluate, train

    if args.command == "train-ids":
        return train(
            root,
            path(args.split),
            path(args.config),
            path(args.output),
            path(args.preprocessing) if args.preprocessing else None,
            getattr(args, "retry_incomplete", False),
            path(args.array_cache) if getattr(args, "array_cache", None) else None,
        )
    return evaluate(
        root,
        path(args.checkpoint),
        path(args.split),
        path(args.output),
        getattr(args, "retry_incomplete", False),
        getattr(args, "streaming", False),
    )
