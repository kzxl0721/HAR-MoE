"""Image-level gating from Eqs. (3)–(6) and routing ablations in Table 4."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import ORGANS

VARIANTS = ("vit", "flat", "flat-affinity", "hierarchical", "task", "organ", "full")


@dataclass(frozen=True)
class RoutingConfig:
    variant: str = "full"
    experts: int = 16
    k1: int = 8
    k2: int = 4
    temperature: float = 1.0

    def __post_init__(self):
        if self.variant not in VARIANTS:
            raise ValueError(f"Unknown variant {self.variant}")
        if not 1 <= self.k2 <= self.k1 <= self.experts:
            raise ValueError("Require 1 <= K2 <= K1 <= M")
        if not self.temperature > 0:
            raise ValueError("Temperature must be positive")


class Route(NamedTuple):
    candidates: torch.Tensor
    indices: torch.Tensor
    gates: torch.Tensor
    auxiliary: torch.Tensor


def router_mlp(dim, experts):
    return nn.Sequential(
        nn.Linear(dim, 512),
        nn.LayerNorm(512),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(512, 256),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(256, experts),
    )


def balance(probabilities, indices):
    """M times the dot product of dispatch frequencies and mean probabilities."""
    selected = torch.zeros_like(probabilities).scatter_(1, indices, 1)
    frequency = selected.mean(0) / indices.size(1)
    return probabilities.size(1) * (frequency * probabilities.mean(0)).sum()


class Router(nn.Module):
    def __init__(self, dim, config):
        super().__init__()
        self.config = config
        m = config.experts
        self.coarse = None if config.variant.startswith("flat") else router_mlp(dim, m)
        self.fine = router_mlp(dim, m)
        self.task_affinity = self.organ_affinity = None
        if config.variant in ("full", "task", "flat-affinity"):
            self.task_affinity = nn.Parameter(torch.randn(2, m))
        if config.variant in ("full", "organ", "flat-affinity"):
            self.organ_affinity = nn.Parameter(torch.randn(len(ORGANS), m))

    def forward(self, tokens, task_id, organ_id):
        cfg = self.config
        pooled = tokens.mean(dim=1)
        if self.coarse is not None:
            coarse = self.coarse(pooled)
            if self.task_affinity is not None:
                coarse = coarse + self.task_affinity[task_id]
            candidates = coarse.topk(cfg.k1, dim=1).indices
            # Hard top-k indices have no gradient. Train stage 1 via its own
            # load-balancing term without modifying the forward gates in Eq. (5).
            coarse_loss = balance(coarse.softmax(1), candidates)
        else:
            candidates = torch.arange(cfg.experts, device=tokens.device).expand(len(tokens), -1)

        fine = self.fine(pooled)
        if self.organ_affinity is not None:
            fine = fine + self.organ_affinity[organ_id]
        if self.coarse is None and self.task_affinity is not None:
            fine = fine + self.task_affinity[task_id]

        # Gathering before softmax is equivalent to masking all non-candidates
        # to -inf, even when some candidate probabilities underflow to zero.
        local = (fine.gather(1, candidates) / cfg.temperature).softmax(1)
        gates, slots = local.topk(cfg.k2, dim=1)
        indices = candidates.gather(1, slots)
        probabilities = torch.zeros_like(fine).scatter(1, candidates, local)
        auxiliary = balance(probabilities, indices)
        if self.coarse is not None:
            auxiliary = (coarse_loss + auxiliary) / 2
        return Route(candidates, indices, gates, auxiliary)


class SwiGLUExpert(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden)
        self.w2 = nn.Linear(dim, hidden)
        self.w3 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.w3(self.dropout(F.silu(self.w1(x)) * self.w2(x)))


class AffinityMoE(nn.Module):
    """The enclosing pre-norm Transformer block adds the residual exactly once."""

    def __init__(self, dim, config):
        super().__init__()
        self.router = Router(dim, config)
        self.experts = nn.ModuleList(SwiGLUExpert(dim, 4 * dim) for _ in range(config.experts))

    def forward(self, x, task_id, organ_id):
        route = self.router(x, task_id, organ_id)
        output = torch.zeros_like(x)
        for expert_id, expert in enumerate(self.experts):
            rows, slots = torch.where(route.indices == expert_id)
            if rows.numel():
                weights = route.gates[rows, slots, None, None]
                output.index_add_(0, rows, weights * expert(x[rows]))
        return output, route.auxiliary
