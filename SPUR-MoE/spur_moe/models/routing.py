"""Task-bounded hierarchical expert routing (TBHR), Section 3.2."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import Routing


def score_network(dim: int, experts: int) -> nn.Sequential:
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


@dataclass
class Route:
    """Expert IDs are global. Priors and scores use candidate order, gates use execution order."""

    candidates: Tensor
    selected: Tensor
    gates: Tensor
    log_prior: Tensor
    scores: Tensor
    branch_logp: Tensor
    alpha: Tensor


class AffinityBranches(nn.Module):
    def __init__(self, dim: int, tasks: int, organs: int, config: Routing):
        super().__init__()
        self.config = config
        shared = config.shared_experts
        self.num_experts = shared + tasks * config.private_per_task
        private = torch.arange(shared, self.num_experts).reshape(tasks, -1)
        self.register_buffer("private", private)
        allowed = torch.zeros(tasks, self.num_experts, dtype=torch.bool)
        allowed[:, :shared] = True
        self.register_buffer("allowed", allowed.scatter_(1, private, True))

        self.task_net = score_network(dim, self.num_experts)
        self.task_affinity = nn.Parameter(torch.randn(tasks, self.num_experts))
        self.organ_net = score_network(dim, self.num_experts)
        self.organ_affinity = nn.Parameter(torch.randn(organs, self.num_experts))

    def forward(self, h, tasks, organs):
        shared = self.config.shared_experts
        private = self.private[tasks]

        # Eqs. 2–3. Restrict each branch before normalizing. Keep every private candidate.
        task_logits = self.task_net(h) + self.task_affinity[tasks]
        organ_logits = self.organ_net(h) + self.organ_affinity[organs]
        private_logp = task_logits.gather(1, private).log_softmax(-1)
        shared_logp = organ_logits[:, :shared].log_softmax(-1)
        retained, common = shared_logp.topk(self.config.k1 - private.size(1), dim=-1)
        candidates = torch.cat([private, common], dim=-1)

        # Eq. 9 uses all accessible probabilities before truncation and gating.
        branch = torch.full_like(task_logits, -torch.inf)
        branch[:, :shared] = shared_logp
        branch.scatter_(1, private, private_logp)
        return candidates, private_logp, retained, branch


class TaskBoundedRouter(nn.Module):
    def __init__(self, dim: int, branches: AffinityBranches):
        super().__init__()
        self.branches = branches
        self.config = branches.config
        # Keep expert and head initialization independent of the conditioning networks.
        with torch.random.fork_rng(devices=[]):
            self.task_embedding = nn.Embedding(branches.task_affinity.size(0), 32)
            self.organ_embedding = nn.Embedding(branches.organ_affinity.size(0), 32)
            self.mix = nn.Linear(dim + 64, 1)
            self.refine = score_network(dim + 64, branches.num_experts)

    def forward(self, tokens: Tensor, tasks: Tensor, organs: Tensor) -> Route:
        h = tokens.mean(dim=1)
        candidates, private_logp, retained, branch = self.branches(h, tasks, organs)
        context = torch.cat([h, self.task_embedding(tasks), self.organ_embedding(organs)], dim=-1)
        # Eq. 4. The gate allocates total mass to each branch after shared Top-K.
        mix = self.mix(context)
        retained = retained - retained.logsumexp(-1, keepdim=True)
        log_prior = torch.cat(
            [
                F.logsigmoid(mix) + private_logp,
                F.logsigmoid(-mix) + retained,
            ],
            dim=-1,
        )

        # Eqs. 5–6. Both selection and aggregation use the refined log-prior.
        scores = log_prior + self.refine(context).gather(1, candidates)
        top_scores, positions = scores.topk(self.config.k2, dim=-1)
        selected = candidates.gather(1, positions)
        gates = top_scores.softmax(-1)

        return Route(candidates, selected, gates, log_prior, scores, branch, mix.sigmoid())
