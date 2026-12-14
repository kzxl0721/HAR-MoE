"""Deterministic round-robin batches with one cohort per step on every rank."""

import math
import random
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, DistributedSampler


def seed_dataset_transforms(dataset, seed):
    """Albumentations 2.x owns RNGs independent of Python/NumPy global seeds."""
    if isinstance(dataset, TaskDataset):
        for index, child in enumerate(dataset.datasets.values()):
            seed_dataset_transforms(child, (seed + index) % (2**32))
    else:
        transform = getattr(dataset, "transform", None)
        if hasattr(transform, "set_random_seed"):
            transform.set_random_seed(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    worker = torch.utils.data.get_worker_info()
    if worker is not None:
        seed_dataset_transforms(worker.dataset, seed)


class TaskDataset(Dataset):
    """Resolve (dataset_name, sample_index) inside one shared worker pool."""

    def __init__(self, datasets):
        self.datasets = datasets

    def __len__(self):
        return sum(len(ds) for ds in self.datasets.values())

    def __getitem__(self, key):
        name, index = key
        return self.datasets[name][index]


class TaskBatchSampler:
    """Change CPU indices at task boundaries while worker processes stay alive."""

    def __init__(self, owner):
        self.owner = owner

    def __len__(self):
        return len(self.owner)

    def __iter__(self):
        owner = self.owner
        rng = random.Random(owner.seed + owner.epoch)
        cursors = defaultdict(int)
        batches = {}
        step = 0
        for _ in range(owner.rounds):
            names = list(owner.datasets)
            rng.shuffle(names)
            for name in names:
                if step >= len(self):
                    return
                cycle, offset = divmod(cursors[name], owner.batch_counts[name])
                if offset == 0:
                    sampler = owner.samplers[name]
                    sampler.set_epoch(owner.epoch * 1_000_003 + cycle)
                    batches[name] = iter(BatchSampler(sampler, owner.batch_size, drop_last=False))
                yield [(name, index) for index in next(batches[name])]
                cursors[name] += 1
                step += 1


class DistributedMultiTaskLoader:
    """Balanced task schedule with rank-sharded data and one persistent worker pool.

    DistributedSampler pads small datasets so every rank takes equally sized steps.
    New sampling cycles reshuffle data without creating or destroying worker pools.
    The schedule uses its own RNG, independent of augmentation/model randomness.
    """

    def __init__(
        self,
        datasets,
        batch_size,
        rank=0,
        world_size=1,
        seed=42,
        num_workers=2,
        max_steps=0,
        loader_timeout=120,
    ):
        self.datasets = {k: v for k, v in datasets.items() if len(v)}
        if not self.datasets:
            raise ValueError("No nonempty training datasets. Check roots and dataset names.")
        self.batch_size = batch_size
        self.rank, self.world_size = rank, world_size
        self.seed, self.num_workers = seed, num_workers
        self.samplers = {
            name: DistributedSampler(
                ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed, drop_last=False
            )
            for name, ds in self.datasets.items()
        }
        self.batch_counts = {k: math.ceil(len(v) / batch_size) for k, v in self.samplers.items()}
        self.rounds = max(self.batch_counts.values())
        self.total_steps = self.rounds * len(self.datasets)
        if max_steps:
            self.total_steps = min(max_steps, self.total_steps)
        self.epoch = 0
        kwargs = dict(
            batch_sampler=TaskBatchSampler(self),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(seed + rank),
        )
        if num_workers:
            kwargs.update(
                prefetch_factor=2,
                multiprocessing_context="spawn",
                persistent_workers=True,
                timeout=loader_timeout,
            )
        self.loader = DataLoader(TaskDataset(self.datasets), **kwargs)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.total_steps

    def __iter__(self):
        return iter(self.loader)
