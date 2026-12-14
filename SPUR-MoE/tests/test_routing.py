"""Equation-level checks that use small CPU tensors and no external weights."""

import math
import unittest

import torch

from spur_moe.config import UTER, Routing
from spur_moe.models.routing import AffinityBranches, Route, TaskBoundedRouter
from spur_moe.models.uter import UsageTracker, routing_loss


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.branches = AffinityBranches(8, 4, 9, Routing())
        self.router = TaskBoundedRouter(8, self.branches).eval()

    def test_candidate_support_and_mass(self):
        tasks = torch.arange(4)
        route = self.router(torch.randn(4, 5, 8), tasks, tasks)
        self.assertTrue(torch.equal(route.candidates[:, :2], torch.arange(8, 16).reshape(4, 2)))
        shared = route.branch_logp[:, :8]
        self.assertTrue(torch.equal(route.candidates[:, 2:], shared.topk(6).indices))
        self.assertTrue(torch.equal(route.branch_logp.isfinite(), self.branches.allowed))
        self.assertTrue(torch.equal(self.branches.allowed.sum(1), torch.full((4,), 10)))
        prior = route.log_prior.exp()
        torch.testing.assert_close(prior[:, :2].sum(1, True), route.alpha)
        torch.testing.assert_close(prior[:, 2:].sum(1, True), 1 - route.alpha)
        scores, positions = route.scores.topk(4)
        self.assertTrue(torch.equal(route.selected, route.candidates.gather(1, positions)))
        torch.testing.assert_close(route.gates, scores.softmax(-1))

    @torch.no_grad()
    def test_prior_changes_execution_without_private_slots(self):
        for parameter in self.router.parameters():
            parameter.zero_()
        tokens = torch.ones(1, 5, 8)
        ids = torch.zeros(1, dtype=torch.long)
        with torch.no_grad():
            for bias, private in [(-8.0, 0), (8.0, 2)]:
                self.router.mix.bias.fill_(bias)
                route = self.router(tokens, ids, ids)
                self.assertEqual(int((route.selected >= 8).sum()), private)

    def test_invalid_budgets(self):
        for k1, k2 in [(2, 1), (11, 4), (8, 8), (8, 0)]:
            with self.assertRaises(ValueError):
                Routing(k1=k1, k2=k2)


class ReactivationTests(unittest.TestCase):
    def test_historical_eligibility_and_ema(self):
        tracker = UsageTracker(2, 4, 1, UTER(decay=0.5, threshold=0.13))
        allowed = torch.tensor([[True, True, True, False], [True, True, False, True]])
        tracker.record(torch.tensor([0, 0]), torch.tensor([[1], [1]]))
        self.assertFalse(tracker.underused(allowed).any())
        tracker.update()
        torch.testing.assert_close(tracker.rates[0], torch.tensor([0.125, 0.625, 0.125, 0.125]))
        torch.testing.assert_close(tracker.rates[1], torch.full((4,), 0.25))
        self.assertEqual(tracker.underused(allowed).tolist(), [False, False, True, False])
        tracker.record(torch.tensor([1]), torch.tensor([[3]]))
        tracker.update()
        self.assertEqual(tracker.underused(allowed).tolist(), [True, False, True, False])

    def test_floor_and_detached_ranking_cutoff(self):
        cfg = UTER(warmup_steps=1, floor=0.1)
        tracker = UsageTracker(1, 4, 1, cfg)
        tracker.rates.zero_()
        tracker.seen.fill_(True)
        # Expert 3 never reached the candidate set. Only the floor can reach it.
        logp = torch.tensor([[0.5, 0.3, 0.19, 0.01]]).log().requires_grad_()
        scores = torch.tensor([[4.0, 3.0, 1.0]], requires_grad=True)
        route = Route(
            torch.tensor([[0, 1, 2]]),
            torch.tensor([[0]]),
            torch.ones(1, 1),
            logp[:, :3],
            scores,
            logp,
            torch.ones(1, 1),
        )
        tasks = torch.tensor([0])
        allowed = torch.ones(1, 4, dtype=torch.bool)
        self.assertFalse(tracker.feedback(tasks, allowed, route).any())
        tracker.steps.fill_(1)
        terms = tracker.feedback(tasks, allowed, route)
        torch.testing.assert_close(terms, torch.tensor([math.log(10), 4.0, 4.0, 2.0]))
        terms[:2].sum().backward()
        torch.testing.assert_close(scores.grad, torch.tensor([[0.0, -1.0, -1.0]]))
        torch.testing.assert_close(logp.grad, torch.tensor([[0.0, 0.0, 0.0, -1.0]]))

    def test_only_positive_layers_contribute(self):
        terms = torch.tensor([[2.0, 0.0, 2.0, 0.0], [0.0, 0.0, 4.0, 0.0], [0.0, 6.0, 0.0, 2.0]])
        cfg = UTER(lambda_floor=0.02, lambda_rank=0.03)
        self.assertAlmostEqual(routing_loss(terms, cfg).item(), (0.02 + 0.09) / 2)
        self.assertEqual(routing_loss(terms * 0, cfg).item(), 0)


class SparseLayerTests(unittest.TestCase):
    def test_dispatch_matches_weighted_residual_and_inference_keeps_history(self):
        from spur_moe.config import Experiment
        from spur_moe.models.model import SparseMoE

        torch.manual_seed(42)
        layer = SparseMoE(8, 16, Experiment.load()).eval()
        images = torch.randn(2, 5, 8)
        ids = torch.tensor([0, 3])
        output, terms = layer(images, ids, ids)
        self.assertIsNone(terms)
        self.assertEqual(layer.usage.pending.sum().item(), 0)

        tokens = layer.layer_norm(images)
        route = layer.router(tokens, ids, ids)
        expected = images.clone()
        for row in range(len(images)):
            for expert, weight in zip(route.selected[row], route.gates[row], strict=True):
                expected[row] += weight * layer.expert_pool.experts[expert](tokens[row])
        torch.testing.assert_close(output, expected)

    def test_rank_feedback_reaches_gate_and_refinement(self):
        branches = AffinityBranches(8, 4, 9, Routing())
        router = TaskBoundedRouter(8, branches)
        tasks = torch.tensor([0])
        route = router(torch.rand(1, 5, 8), tasks, tasks)
        tracker = UsageTracker(4, 16, 4, UTER(warmup_steps=0))
        tracker.seen.fill_(True)
        # Isolate one missed candidate so the two branches cannot cancel.
        missed = route.candidates[~torch.isin(route.candidates, route.selected)][0]
        tracker.rates[:, missed] = 0
        terms = tracker.feedback(tasks, branches.allowed, route)
        terms[1].backward()
        self.assertGreater(router.mix.weight.grad.abs().sum().item(), 0)
        self.assertGreater(router.refine[-1].weight.grad.abs().sum().item(), 0)
