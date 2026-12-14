"""Checks for the benchmark protocol, independent of the image files."""

import unittest

import torch

from spur_moe.config import Experiment
from spur_moe.data.cohorts import COHORTS, ORGANS
from spur_moe.data.sampler import DistributedMultiTaskLoader
from spur_moe.evaluation import box_iou, landmark_metrics, mask_metrics, summarize


class ProtocolTests(unittest.TestCase):
    def test_paper_setup(self):
        cfg = Experiment.load()
        self.assertEqual((len(COHORTS), len(ORGANS)), (23, 9))
        self.assertEqual([sum(c.counts[i] for c in COHORTS) for i in range(3)], [13200, 1884, 3801])
        self.assertEqual(cfg.moe_blocks, [6, 9, 12])
        self.assertEqual(
            (cfg.seed, cfg.epochs, cfg.global_batch_size, cfg.image_size), (42, 100, 24, 224)
        )
        self.assertEqual(
            (cfg.uter.warmup_steps, cfg.uter.decay, cfg.uter.threshold), (2000, 0.99, 0.02)
        )

    def test_round_robin_is_synchronized(self):
        data = {"a": range(8), "b": range(2), "c": range(4)}

        def schedule(rank):
            loader = DistributedMultiTaskLoader(data, 2, rank, 2, num_workers=0)
            loader.set_epoch(1)
            return list(loader.loader.batch_sampler)

        first, second = schedule(0), schedule(1)
        self.assertEqual(len(first), 6)
        for start in (0, 3):
            self.assertEqual({batch[0][0] for batch in first[start : start + 3]}, set(data))
        for left, right in zip(first, second, strict=True):
            self.assertEqual(len({name for name, _ in left + right}), 1)
            self.assertTrue(set(left).isdisjoint(right))

    def test_image_metrics(self):
        logits = torch.tensor([[2.0, 2.0, 2.0], [-2.0, -2.0, -2.0]])
        truth = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
        for metric in mask_metrics(logits, truth).values():
            self.assertAlmostEqual(float(metric.mean()), 0.5, places=5)
        box = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        self.assertAlmostEqual(float(box_iou(box, box)), 1, places=5)
        points = torch.tensor([[0.0, 0.0, 3.0, 4.0]])
        self.assertAlmostEqual(float(landmark_metrics(points, points * 0, 1)["mre"]), 2.5)

    def test_subtype_excluded_from_binary_mean(self):
        result = summarize(
            {"cls_BUSI": {"f1": 0.7}, "cls_Liver": {"f1": 0.9}, "cls_Breast_luminal": {"f1": 0.4}}
        )
        self.assertEqual(result, {"binary": {"f1": 0.8}, "four_class": {"f1": 0.4}})
