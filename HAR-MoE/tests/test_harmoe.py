import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from harmoe.data import TaskBatchSampler, samples
from harmoe.evaluation import classification_scores, mask_scores, summarize
from harmoe.model import HARMoE, MOE_BLOCKS, task_loss
from harmoe.routing import AffinityMoE, Router, RoutingConfig, VARIANTS
from harmoe.tasks import ORGANS, TASKS
from prepare_data import make_split


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_candidates_mask_and_gate_mass(self):
        router = Router(8, RoutingConfig(experts=4, k1=3, k2=2, temperature=2)).eval()
        with torch.no_grad():
            for p in router.parameters():
                p.zero_()
            router.task_affinity[0].copy_(torch.tensor([0, 3, 2, 1]))
            router.organ_affinity[1].copy_(torch.tensor([100, 0, 2, 4]))
        route = router(torch.randn(2, 5, 8), 0, 1)
        self.assertEqual(route.candidates.tolist(), [[1, 2, 3]] * 2)
        self.assertEqual(route.indices.tolist(), [[3, 2]] * 2)
        expected = torch.tensor([2.0, 1.0, 0.0]).softmax(0)[:2]
        torch.testing.assert_close(route.gates, expected.expand(2, -1))
        self.assertLess(route.gates[0].sum().item(), 1)

    def test_sparse_dispatch_and_gradients(self):
        moe = AffinityMoE(8, RoutingConfig(experts=4, k1=3, k2=2)).eval()
        x = torch.randn(3, 7, 8)
        route = moe.router(x, 1, 2)
        y, aux = moe(x, 1, 2)
        dense = torch.stack([expert(x) for expert in moe.experts], dim=1)
        gates = torch.zeros(3, 4).scatter(1, route.indices, route.gates)
        torch.testing.assert_close(y, (dense * gates[:, :, None, None]).sum(1))
        (y.square().mean() + 0.01 * aux).backward()
        for affinity, index in [(moe.router.task_affinity, 1), (moe.router.organ_affinity, 2)]:
            self.assertGreater(affinity.grad[index].norm().item(), 0)
            self.assertEqual(affinity.grad[0].norm().item(), 0)

    def test_ablations(self):
        for name in VARIANTS:
            if name == "vit":
                continue
            router = Router(8, RoutingConfig(variant=name))
            self.assertEqual(
                router.task_affinity is not None, name in ("full", "task", "flat-affinity")
            )
            self.assertEqual(
                router.organ_affinity is not None, name in ("full", "organ", "flat-affinity")
            )
            route = router(torch.randn(3, 7, 8), 0, 1)
            self.assertEqual(route.candidates.shape[1], 16 if name.startswith("flat") else 8)
            self.assertEqual(route.indices.shape, (3, 4))
        for m in (8, 16, 32, 64):
            route = Router(8, RoutingConfig("full", m, m // 2, m // 4))(torch.randn(2, 7, 8), 0, 1)
            self.assertTrue(
                (route.indices[:, :, None] == route.candidates[:, None, :]).any(2).all()
            )
        with self.assertRaises(ValueError):
            RoutingConfig(k1=2, k2=3)

    def test_paper_architecture(self):
        # Meta tensors check the full model without allocating 491M parameters.
        with torch.device("meta"):
            model = HARMoE()
            baseline = HARMoE(RoutingConfig("vit"))
        self.assertEqual(sum(p.numel() for p in model.parameters()), 491185193)
        self.assertEqual(len(ORGANS), 7)
        self.assertEqual(len(model.heads), 18)
        self.assertFalse(any(isinstance(m, AffinityMoE) for m in baseline.modules()))
        self.assertEqual(MOE_BLOCKS, (5, 8, 11))
        for i, block in enumerate(model.backbone.blocks):
            self.assertEqual(isinstance(block.mlp, AffinityMoE), i in MOE_BLOCKS)
            if i in MOE_BLOCKS:
                self.assertEqual(block.mlp.router.task_affinity.shape, (2, 16))
                self.assertEqual(block.mlp.router.organ_affinity.shape, (7, 16))


class DataTests(unittest.TestCase):
    def test_homogeneous_batches(self):
        sampler = TaskBatchSampler([2, 7], 4, True, steps=20)
        first = list(sampler)
        self.assertEqual(first, list(sampler))
        for batch in first:
            self.assertEqual(len(batch), 4)
            self.assertTrue(max(batch) < 2 or min(batch) >= 2)
        sampler.epoch += 1
        self.assertNotEqual(first, list(sampler))
        evaluation = TaskBatchSampler([2, 7], 4, False)
        self.assertEqual(list(evaluation), [[0, 1], [2, 3, 4, 5], [6, 7, 8]])

    def test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "original"
            output = Path(tmp) / "split"
            keys = ["seg_BUSI", "cls_BUSI"]
            for key in keys:
                task = TASKS[key]
                for split, n in [("train", 8), ("val", 2)]:
                    for sub in ("0", "1") if task.classes else ("imgs", "masks"):
                        folder = source / task.folder / task.name / split / sub
                        folder.mkdir(parents=True)
                        for i in range(n):
                            (folder / f"{i}.png").touch()
            make_split(source, output, keys, 42)
            for key in keys:
                task = TASKS[key]
                folder = output / task.folder / task.name
                train, val, test = [
                    {p.resolve() for p, _ in samples(folder / split, task)}
                    for split in ("train", "val", "test")
                ]
                self.assertEqual(len(train), 7 * len(val))
                self.assertFalse(train & val)
                self.assertTrue(all(p.parent.parent.name == "val" for p in test))

    def test_losses_and_metrics(self):
        labels = torch.tensor([0, 1])
        logits = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
        torch.testing.assert_close(task_loss(logits, labels), F.cross_entropy(logits, labels))
        masks = torch.zeros(2, 1, 3, 3)
        masks[0, :, 0] = 1
        prediction = 40 * masks - 20
        self.assertLess(task_loss(prediction, masks).item(), 1e-6)
        torch.testing.assert_close(mask_scores(prediction, masks), torch.ones(2, 2))
        binary = classification_scores(labels.numpy(), logits.softmax(1).numpy())
        subtype = classification_scores(np.arange(4), np.eye(4))
        groups = summarize({"cls_BUSI": binary, "cls_Breast_luminal": subtype})
        self.assertEqual(groups["binary"]["auc"], 1)
        self.assertEqual(groups["subtype"]["f1"], 1)


if __name__ == "__main__":
    unittest.main()
