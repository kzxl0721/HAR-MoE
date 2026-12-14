"""Joint training, checkpoint selection and evaluation on the held-out split."""

import json
import random
from dataclasses import asdict
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .config import PROJECT
from .data.cohorts import COHORTS
from .data.datasets import build_split
from .data.sampler import DistributedMultiTaskLoader, TaskDataset, seed_dataset_transforms
from .evaluation import evaluate, move_batch, selection_score, summarize, write_report
from .models.model import SPURMoE


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def train_epoch(model, loader, optimizer, device, epoch, rank):
    model.train()
    loader.set_epoch(epoch)
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    for step, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        _, loss, aux = model(move_batch(batch, device))
        finite = torch.isfinite(loss.detach()).int()
        if dist.is_initialized():
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        raw.update_usage()
        if rank == 0 and (step == 1 or step % 100 == 0 or step == len(loader)):
            print(
                f"Epoch {epoch} | {step}/{len(loader)} | {batch['dataset'][0]} | "
                f"loss {loss.item():.5f} | UTER {aux.item():.5f}",
                flush=True,
            )


def save_best(model, directory, row):
    pending = directory / "best.pending.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "epoch": row["epoch"],
            "score": row["score"],
            "config": asdict(model.config),
        },
        pending,
    )
    pending.replace(directory / "best.pt")


def train(config, device, rank, world_size, smoke=False):
    if config.global_batch_size % world_size:
        raise ValueError("Global batch size must be divisible by the world size")
    batch_size = config.global_batch_size // world_size
    seed_everything(config.seed + rank)
    datasets = build_split(config, "train")
    seed_dataset_transforms(TaskDataset(datasets), (config.seed + rank) % (2**32))
    loader = DistributedMultiTaskLoader(
        datasets,
        batch_size,
        rank,
        world_size,
        config.seed,
        config.workers,
        max_steps=len(COHORTS) if smoke else 0,
    )
    raw = SPURMoE(config).to(device)
    model = raw
    if world_size > 1:
        model = DistributedDataParallel(
            raw,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.min_learning_rate
    )
    if rank == 0:
        validation = build_split(config, "val")
        directory = PROJECT / config.output_dir / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        if not smoke:
            directory.mkdir(parents=True)
            (directory / "config.json").write_text(json.dumps(asdict(config), indent=2))
            print(f"Output directory {directory}")
        print(
            f"World size {world_size} | per-rank batch {batch_size} | {len(loader)} steps per epoch"
        )
        best_score = -float("inf")
    for epoch in range(1, config.epochs + 1):
        train_epoch(model, loader, optimizer, device, epoch, rank)
        scheduler.step()
        if rank == 0:
            results = evaluate(raw, validation, device, batch_size, max_batches=1 if smoke else 0)
            if smoke:
                print(f"Smoke test completed for {len(results)} cohorts. No weights saved.")
            else:
                score = selection_score(results)
                row = dict(epoch=epoch, score=score, summary=summarize(results), cohorts=results)
                with (directory / "validation.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(f"Validation {epoch} | score {score:.5f} | {row['summary']}", flush=True)
                if score > best_score:
                    save_best(raw, directory, row)
                    best_score = score
        if world_size > 1:
            dist.barrier()

    if rank == 0 and not smoke:
        checkpoint = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
        raw.load_state_dict(checkpoint["model"])
        print(f"Testing validation-selected epoch {checkpoint['epoch']}")
        write_report(raw, build_split(config, "test"), device, batch_size, directory / "test.json")
    if world_size > 1:
        dist.barrier()
