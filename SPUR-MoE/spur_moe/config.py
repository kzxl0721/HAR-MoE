"""Experiment settings. Block numbers follow the one-based convention in Fig. 2."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

# Keep configuration portable even when invoked from outside the repository.
PROJECT = Path(os.path.relpath(Path(__file__).parent.parent))


@dataclass(frozen=True)
class Routing:
    shared_experts: int = 8
    private_per_task: int = 2
    k1: int = 8
    k2: int = 4

    def __post_init__(self):
        if not 0 < self.private_per_task < self.k1 <= self.shared_experts + self.private_per_task:
            raise ValueError("K1 must retain every private expert and at least one shared expert")
        if not 1 <= self.k2 < self.k1:
            raise ValueError("Expected 1 <= K2 < K1")


@dataclass(frozen=True)
class UTER:
    warmup_steps: int = 2000
    decay: float = 0.99
    threshold: float = 0.02
    floor: float = 0.0625
    lambda_floor: float = 0.01
    lambda_rank: float = 0.01

    def __post_init__(self):
        if self.warmup_steps < 0 or not 0 <= self.decay < 1:
            raise ValueError("Invalid UTER warm-up or decay")
        if not 0 <= self.threshold <= 1 or not 0 < self.floor < 1:
            raise ValueError("Invalid UTER threshold or probability floor")
        if min(self.lambda_floor, self.lambda_rank) < 0:
            raise ValueError("Loss coefficients must be nonnegative")


@dataclass(frozen=True)
class Experiment:
    data_root: str
    pretrained: str
    output_dir: str
    seed: int
    image_size: int
    epochs: int
    global_batch_size: int
    workers: int
    learning_rate: float
    min_learning_rate: float
    moe_blocks: list[int]
    routing: Routing
    uter: UTER
    label_smoothing: float
    dice_weight: float

    def __post_init__(self):
        for path in (self.data_root, self.pretrained, self.output_dir):
            if Path(path).is_absolute():
                raise ValueError(f"Use a relative path for {path}")
        if self.image_size <= 0 or self.image_size % 16:
            raise ValueError("Image size must be a positive multiple of 16")
        if min(self.epochs, self.global_batch_size) < 1 or self.workers < 0:
            raise ValueError("Invalid epochs, batch size or worker count")
        if not self.moe_blocks or not set(self.moe_blocks) <= set(range(1, 13)):
            raise ValueError("Choose MoE blocks from 1 to 12")
        if not 0 <= self.dice_weight <= 1 or not 0 <= self.label_smoothing <= 1:
            raise ValueError("Loss mixing and smoothing coefficients must be in [0, 1]")

    @classmethod
    def load(cls, path=None):
        if path is None:
            path = PROJECT / "configs" / "paper.json"
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, settings):
        options = dict(settings)
        options["routing"] = Routing(**options["routing"])
        options["uter"] = UTER(**options["uter"])
        return cls(**options)
