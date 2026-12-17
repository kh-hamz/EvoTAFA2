"""Batch diagnostic transfers preserve the original Adam parameter trajectory."""

import copy
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from edgefl.ids.learning import ArrayRows
from edgefl.learning import models, training
from edgefl.reproducibility import derive_seed


class DiagnosticEquivalence(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA requires an available device")
    def test_fused_adam_retains_float32_update_accuracy(self):
        values = {
            "device": "cuda",
            "threads": 1,
            "seed": 11,
            "batch_size": 4,
            "learning_rate": 0.001,
        }
        models.configure(values)
        standard = models.initialized(3, 2, 11).cuda()
        fused = copy.deepcopy(standard)
        x = torch.arange(12, dtype=torch.float32, device="cuda").reshape(4, 3) / 20
        y = torch.arange(4, device="cuda") % 2
        old_optimizer = training.adam(standard, values)
        new_optimizer = training.adam(fused, {**values, "adam_backend": "fused_cuda"})
        for model, optimizer in ((standard, old_optimizer), (fused, new_optimizer)):
            torch.nn.functional.cross_entropy(model(x), y).backward()
            optimizer.step()
        for a, b in zip(standard.parameters(), fused.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)

    def check_device(self, device):
        values = {
            "device": device,
            "threads": 1,
            "seed": 11,
            "batch_size": 4,
            "learning_rate": 0.001,
        }
        models.configure(values)
        model = models.initialized(3, 2, 11).to(device)
        original = copy.deepcopy(model)
        data = ArrayRows(
            np.arange(33, dtype=np.float32).reshape(11, 3) / 20, np.arange(11, dtype=np.int64) % 2
        )
        actual = training.train_epochs(
            model, data, training.adam(model, values), values, 11, "centralized", 1, 1
        )
        loader = DataLoader(
            data,
            batch_size=4,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(
                derive_seed(11, "minibatch", client="centralized", round_id=1)
            ),
            collate_fn=data.collate_batch,
        )
        optimizer = training.adam(original, values)
        total, count = 0.0, 0
        original.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(original(x), y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in original.parameters()))
            optimizer.step()
            total += float(loss.detach()) * len(y)
            count += len(y)
        self.assertEqual(actual["training_objective"], total / count)
        for key, tensor in model.state_dict().items():
            self.assertTrue(torch.equal(tensor, original.state_dict()[key]), key)

    def test_cpu_trajectory_is_identical(self):
        self.check_device("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA requires an available device")
    def test_cuda_trajectory_is_identical(self):
        self.check_device("cuda")


if __name__ == "__main__":
    unittest.main()
