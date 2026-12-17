"""Reject float32 overflow while preserving supported missing-value handling."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from edgefl.client_data.preprocessing import FrozenPreprocessor, PreprocessorTrainer
from edgefl.ids.contracts import DatasetProfile
from edgefl.ids.learning import ArrayRows, arrays


class ArraySafety(unittest.TestCase):
    def test_vectorized_batches_preserve_shuffled_rows_and_partial_batch(self):
        x = np.arange(33, dtype=np.float32).reshape(11, 3)
        y = np.arange(11, dtype=np.int64) % 2
        fast = ArrayRows(x, y)

        class Reference(Dataset):
            def __len__(self):
                return len(y)

            def __getitem__(self, index):
                return torch.tensor(x[index]), torch.tensor(int(y[index]))

        reference = DataLoader(
            Reference(), batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(11)
        )
        batched = DataLoader(
            fast,
            batch_size=4,
            shuffle=True,
            generator=torch.Generator().manual_seed(11),
            collate_fn=fast.collate_batch,
        )
        actual = list(batched)
        expected = list(reference)
        self.assertEqual(len(actual), 3)
        for (ax, ay), (ex, ey) in zip(actual, expected):
            self.assertTrue(torch.equal(ax, ex))
            self.assertTrue(torch.equal(ay, ey))

    def test_float32_overflow_is_rejected_with_observation_context(self):
        self.check_array("1e100", reject=True)

    def test_valid_zero_and_missing_values_remain_finite(self):
        for value in ("0", ""):
            with self.subTest(value=value):
                self.check_array(value, reject=False)

    def check_array(self, value, reject):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            profile = DatasetProfile(
                {
                    "fields": {"signal": "numeric"},
                    "excluded_fields": [],
                    "labels": ["Normal", "Attack"],
                }
            )
            trainer = PreprocessorTrainer(
                ("signal",), set(), set(), 128, root / "categories.sqlite", profile.values["fields"]
            )
            try:
                trainer.observe(("0",), "Normal")
                trainer.observe(("2",), "Attack")
                transformer = FrozenPreprocessor(trainer.finish())
            finally:
                trainer.close()
            self.assertTrue(np.isfinite(transformer.transform(("signal",), (value,))).all())
            with closing(sqlite3.connect(":memory:")) as db:
                db.execute(
                    "CREATE TABLE observations(oid TEXT PRIMARY KEY,role TEXT,features TEXT,label TEXT)"
                )
                db.execute(
                    "INSERT INTO observations VALUES(?,?,?,?)",
                    ("source:7", "test", json.dumps([value]), "Normal"),
                )
                if reject:
                    with self.assertRaisesRegex(ValueError, "role=test, observation=source:7"):
                        arrays(db, "test", profile, transformer, root)
                else:
                    result = arrays(db, "test", profile, transformer, root)
                    self.assertTrue(np.isfinite(result.x).all())
                    self.assertEqual(len(result), 1)
                    result.x._mmap.close()
                    result.y._mmap.close()


if __name__ == "__main__":
    unittest.main()
