"""Public migration behavior and retained historical federation interfaces."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from edgefl.cli import main
from edgefl.pipelines.catalog import IDS_PIPELINES, describe_pipelines
from edgefl.pipelines.phaseD import phase_d_federated


class PublicMigration(unittest.TestCase):
    def invoke(self, arguments):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                status = main(arguments)
            except SystemExit as exc:
                status = exc.code
        return status, stdout.getvalue(), stderr.getvalue()

    def test_retired_command_reaches_guidance_with_or_without_old_arguments(self):
        for arguments in (
            ["train-centralized"],
            [
                "train-centralized",
                "--config",
                "missing.json",
                "--prepared",
                "missing.json",
                "--initialization",
                "missing.json",
                "--method",
                "mlp",
                "--seed",
                "11",
            ],
        ):
            with (
                self.subTest(arguments=arguments),
                patch(
                    "edgefl.pipelines.phaseD.phase_d_cli.load",
                    side_effect=AssertionError("Retired invocation loaded legacy data"),
                ),
            ):
                status, _, error = self.invoke(arguments)
                self.assertEqual(status, 2)
                message = json.loads(error)["error"]
                self.assertIn("train-ids --split", message)
                self.assertIn("fit-ids-preprocessing", message)

    def test_new_command_requires_split_and_output(self):
        status, _, error = self.invoke(["train-ids"])
        self.assertEqual(status, 2)
        self.assertIn("--split", error)
        self.assertIn("--output", error)

    def test_invalid_new_input_cannot_fall_back_to_legacy(self):
        with (
            tempfile.TemporaryDirectory() as temporary,
            patch(
                "edgefl.pipelines.phaseD.phase_d_cli.load",
                side_effect=AssertionError("New command fell back to legacy configuration"),
            ),
        ):
            status, _, error = self.invoke(
                [
                    "--workspace",
                    temporary,
                    "train-ids",
                    "--split",
                    "missing-split.json",
                    "--config",
                    "missing-config.json",
                    "--output",
                    "new-run",
                ]
            )
            self.assertEqual(status, 2)
            self.assertIn("error", json.loads(error))
            self.assertFalse((Path(temporary) / "new-run").exists())

    def test_catalog_exposes_ordered_ids_stages_and_retired_public_status(self):
        status, output, _ = self.invoke(["pipelines"])
        self.assertEqual(status, 0)
        stages = json.loads(output)
        self.assertTrue(
            all("requires" in stage and "dependencies" not in stage for stage in stages)
        )
        catalog = {stage["name"]: stage for stage in stages}
        self.assertEqual(catalog["train_centralized"]["status"], "retired_public")
        known = set()
        for stage in IDS_PIPELINES:
            self.assertTrue(set(stage.requires) <= known)
            known.add(stage.name)
        self.assertEqual(catalog["train_ids"]["requires"], ["fit_ids_preprocessing"])
        self.assertEqual(catalog["evaluate_ids"]["requires"], ["train_ids"])
        self.assertEqual(len(describe_pipelines()), len(stages))

    def test_internal_federated_executor_keeps_historical_signature(self):
        with patch.object(
            phase_d_federated, "_execute", return_value={"status": "complete"}
        ) as run:
            result = phase_d_federated.execute(
                "config", "prepared", "initial", "fedavg", 11, ("review",), "resume"
            )
        self.assertEqual(result["status"], "complete")
        run.assert_called_once_with(
            "config", "prepared", "initial", "fedavg", 11, ("review",), "resume"
        )


if __name__ == "__main__":
    unittest.main()
