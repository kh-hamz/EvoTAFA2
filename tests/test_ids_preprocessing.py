"""Step 3 freezes a training-only transformer and rejects stale handoffs."""

import json
import sqlite3
import unittest
from contextlib import closing

from edgefl.ids.contracts import digest, read, reference
from edgefl.ids.preparation import split, write
from edgefl.ids.preprocessing import fit, load_frozen, open_membership
from tests import test_ids


class FrozenIDSPreprocessing(unittest.TestCase):
    def setUp(self):
        self.fixture = test_ids.StandaloneIDS()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.root = self.fixture.root
        split(self.root, self.fixture.prepared, self.root / "split", 11)
        self.split_path = self.root / "split/split.json"
        self.output = self.root / "split/preprocessing"
        self.frozen_path = self.output / "preprocessing.json"

    def load(self, artifact_path=None):
        artifact, profile, db = open_membership(self.root, self.split_path)
        try:
            return load_frozen(
                self.root, artifact_path or self.frozen_path, self.split_path, artifact, profile
            )
        finally:
            db.close()

    def test_fit_records_train_only_features_and_label_order(self):
        artifact = fit(self.root, self.split_path, self.output)
        split_artifact = read(self.split_path)
        self.assertEqual(artifact["fitting_role"], "train")
        self.assertEqual(
            artifact["fitting_observations"], sum(split_artifact["counts"]["train"].values())
        )
        self.assertEqual(artifact["feature_order_sha256"], digest(artifact["feature_order"]))
        self.assertEqual(artifact["label_order_sha256"], digest(["Normal", "Attack"]))
        _, transformer = self.load()
        self.assertEqual(transformer.names, self.fixture.profile.predictors)
        self.assertTrue(transformer.transform(transformer.names, ("1", "tcp")))
        self.assertFalse((self.output / "test.x.npy").exists())
        self.assertEqual(read(self.output / "progress.json")["status"], "COMPLETE")

    def test_heldout_feature_poison_does_not_change_fit(self):
        fit(self.root, self.split_path, self.output)
        baseline = read(self.output / "transformer.json")
        membership = self.root / "split/membership.sqlite"
        with closing(sqlite3.connect(membership)) as db:
            identities = [
                row[0]
                for row in db.execute(
                    "SELECT oid FROM observations WHERE role!='train' ORDER BY oid"
                )
            ]
            for i, identity in enumerate(identities):
                features = [str(99999999 + i), "heldout-only-category"]
                db.execute(
                    "UPDATE observations SET features=?,gid=? WHERE oid=?",
                    (json.dumps(features), digest(features), identity),
                )
            db.commit()
        split_artifact = read(self.split_path)
        split_artifact["membership"] = reference(self.root, membership)
        self.split_path.write_text(json.dumps(split_artifact))
        fit(self.root, self.split_path, self.root / "poisoned-fit")
        self.assertEqual(baseline, read(self.root / "poisoned-fit/transformer.json"))

    def test_stale_split_or_profile_is_rejected(self):
        fit(self.root, self.split_path, self.output)
        artifact = read(self.frozen_path)
        artifact["profile"] = {"path": "profile.json", "sha256": "0" * 64}
        write(self.root / "stale-profile.json", artifact)
        with self.assertRaisesRegex(ValueError, "profile identity"):
            self.load(self.root / "stale-profile.json")
        split_artifact = read(self.split_path)
        split_artifact["seed"] = 999
        self.split_path.write_text(json.dumps(split_artifact))
        with self.assertRaisesRegex(ValueError, "split identity"):
            self.load()

    def test_corrupt_transformer_is_rejected(self):
        fit(self.root, self.split_path, self.output)
        transformer_path = self.output / "transformer.json"
        with transformer_path.open("a") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Artifact hash mismatch"):
            self.load()

    def test_training_requires_frozen_preprocessing_without_refitting(self):
        from edgefl.ids.learning import train

        configuration = {
            "schema_version": "ids.training.v1",
            "device": "cpu",
            "threads": 1,
            "seed": 11,
            "learning_rate": 0.001,
            "batch_size": 32,
            "epochs": 1,
        }
        write(self.root / "training.json", configuration)
        with self.assertRaisesRegex(ValueError, "fit-ids-preprocessing"):
            train(self.root, self.split_path, self.root / "training.json", self.root / "model")
        self.assertFalse((self.root / "model").exists())
