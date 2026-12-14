"""Sparse image-level dispatch. All tokens of an image share its routing decision."""

import torch
from torch import nn


class GLUExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(input_dim, hidden_dim)
        self.w2 = nn.Linear(input_dim, hidden_dim)
        self.w3 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x):
        gate = self.act(self.w1(x))
        value = self.w2(x)
        return self.w3(self.dropout(gate * value))


class ExpertPool(nn.Module):
    def __init__(self, dim: int, hidden: int, count: int):
        super().__init__()
        self.experts = nn.ModuleList(GLUExpert(dim, hidden, dim) for _ in range(count))

    def forward(self, tokens, selected, gates):
        output = torch.zeros_like(tokens)
        for index, expert in enumerate(self.experts):
            matches = selected == index
            rows = matches.any(dim=-1)
            if rows.any():
                weights = (gates[rows] * matches[rows]).sum(-1)
                output[rows] += weights[:, None, None] * expert(tokens[rows])
        return output
