"""Train HAR-MoE. Test data are only read by evaluate.py."""

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from harmoe.data import make_loader
from harmoe.evaluation import evaluate, selection_score
from harmoe.model import HARMoE, task_loss
from harmoe.routing import RoutingConfig, VARIANTS
from harmoe.tasks import TASKS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, help="Local timm ViT-B/16 state dict")
    parser.add_argument("--output", type=Path, default=Path("runs/full"))
    parser.add_argument("--datasets", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--variant", choices=VARIANTS, default="full")
    parser.add_argument(
        "--experts",
        type=int,
        choices=(8, 16, 32, 64),
        default=16,
        help="Table 5 sets K1=M/2 and K2=M/4",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--aux-weight", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--steps", type=int, help="Override training steps per epoch")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.steps if args.steps is not None else 1) < 1:
        parser.error("Epochs, batch size and steps must be positive")
    if len(args.datasets) != len(set(args.datasets)):
        parser.error("Duplicate datasets")
    if args.workers < 0 or args.aux_weight < 0 or args.lr <= 0:
        parser.error("Require workers >= 0, aux weight >= 0 and lr > 0")
    return args


def train_epoch(model, loader, optimizer, args, epoch):
    loader.batch_sampler.epoch = epoch
    model.train()
    total = 0.0
    for step, (images, targets, keys) in enumerate(loader, 1):
        optimizer.zero_grad(set_to_none=True)
        logits, aux = model(images.to(args.device), keys[0])
        loss = task_loss(logits, targets.to(args.device)) + args.aux_weight * aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item()
        if step % 50 == 0 or step == len(loader):
            print(
                f"Epoch {epoch} | {step}/{len(loader)} | mean loss {total / step:.5f}", flush=True
            )
    return total / len(loader)


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    config = RoutingConfig(
        args.variant, args.experts, args.experts // 2, args.experts // 4, args.temperature
    )
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ("best.pt", "metrics.jsonl", "config.json")):
        raise FileExistsError(f"Choose a new run directory with --output. Found a run in {output}")
    train = make_loader(
        args.data, args.datasets, "train", args.batch_size, args.workers, args.seed, args.steps
    )
    val = make_loader(args.data, args.datasets, "val", args.batch_size, args.workers)
    if not args.weights:
        print("No --weights supplied. Initializing ViT-B/16 from scratch.")
    model = HARMoE(config, args.datasets, args.weights).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()):,} parameters | {len(train)} steps/epoch")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )
    metadata = {
        "routing": asdict(config),
        "datasets": args.datasets,
        "training": {
            k: v
            for k, v in vars(args).items()
            if k not in ("output", "data", "weights", "datasets")
        },
        "weights": args.weights.name if args.weights else None,
        "steps_per_epoch": len(train),
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    best = -float("inf")
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train, optimizer, args, epoch)
        report = evaluate(model, val, args.device)
        score = selection_score(report["datasets"])
        print(f"Validation {score:.5f} | {report['groups']}", flush=True)
        entry = {"epoch": epoch, "train_loss": loss, "score": score, "validation": report}
        with (output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(entry, allow_nan=False) + "\n")
        if score > best:
            best = score
            checkpoint = {**metadata, "epoch": epoch, "score": score, "model": model.state_dict()}
            torch.save(checkpoint, output / "best.tmp")
            (output / "best.tmp").replace(output / "best.pt")
        scheduler.step()


if __name__ == "__main__":
    main(parse_args())
