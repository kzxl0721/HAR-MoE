"""Usage-triggered expert reactivation (UTER), Sections 3.3–3.4."""

import math

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import UTER
from .routing import Route


class UsageTracker(nn.Module):
    """One task-by-expert execution history per MoE layer."""

    def __init__(self, tasks: int, experts: int, k2: int, config: UTER):
        super().__init__()
        self.config = config
        self.register_buffer("rates", torch.full((tasks, experts), k2 / experts))
        self.register_buffer("seen", torch.zeros(tasks, dtype=torch.bool))
        self.register_buffer("steps", torch.zeros((), dtype=torch.long))
        # The last column counts images. Pending events belong to the current step only.
        self.register_buffer("pending", torch.zeros(tasks, experts + 1), persistent=False)

    @torch.no_grad()
    def record(self, tasks: Tensor, selected: Tensor):
        """Queue binary execution events, independent of the aggregation weights."""
        n_tasks, experts = self.rates.shape
        rows = F.one_hot(tasks, n_tasks).float()
        executions = F.one_hot(selected, experts).sum(1).float()
        self.pending[:, :-1] += rows.T @ executions
        self.pending[:, -1] += rows.sum(0)

    @torch.no_grad()
    def update(self):
        """Eq. 7. Commit after the optimizer step, updating only tasks present."""
        if dist.is_initialized():
            dist.all_reduce(self.pending)
        counts = self.pending[:, -1:]
        present = counts.squeeze(1) > 0
        rates = self.pending[:, :-1] / counts.clamp_min(1)
        decay = self.config.decay
        self.rates[present] = decay * self.rates[present] + (1 - decay) * rates[present]
        self.seen |= present
        self.steps += 1
        self.pending.zero_()

    def underused(self, allowed: Tensor) -> Tensor:
        """Eq. 8. A shared expert needs evidence from every eligible task."""
        ready = (self.seen[:, None] | ~allowed).all(0)
        maximum = self.rates.masked_fill(~allowed, -torch.inf).amax(0)
        return ready & (maximum < self.config.threshold)

    def feedback(self, tasks: Tensor, allowed: Tensor, route: Route) -> Tensor:
        """Return the two hinge sums and their respective pair counts."""
        if self.steps < self.config.warmup_steps:
            return self.rates.new_zeros(4)
        targets = allowed[tasks] & self.underused(allowed)
        # Eq. 10 includes shared experts that missed the candidate cut.
        floor = F.relu(math.log(self.config.floor) - route.branch_logp[targets])
        # Eq. 11 uses the lowest executed score as a detached, zero-margin boundary.
        executed = (route.candidates[:, :, None] == route.selected[:, None, :]).any(-1)
        missed = targets.gather(1, route.candidates) & ~executed
        cutoff = route.scores.masked_fill(~executed, torch.inf).amin(-1, keepdim=True).detach()
        rank = F.relu((cutoff - route.scores)[missed])
        return torch.stack([floor.sum(), rank.sum(), targets.sum(), missed.sum()])


def routing_loss(terms: Tensor, config: UTER) -> Tensor:
    """Eq. 13. Average over layers with positive combined feedback.

    Each row holds floor sum, rank sum, floor count and rank count. Under DDP
    the denominators and active layers must refer to the global mini-batch.
    """
    if dist.is_initialized():
        total = terms.detach().clone()
        dist.all_reduce(total)
        # DDP averages parameter gradients across ranks. Restore the sum of
        # local numerator gradients while using global values in the forward pass.
        terms = total + dist.get_world_size() * (terms - terms.detach())
    means = terms[:, :2] / terms[:, 2:].clamp_min(1)
    losses = config.lambda_floor * means[:, 0] + config.lambda_rank * means[:, 1]
    active = losses > 0
    return losses[active].sum() / active.sum().clamp_min(1)
