"""Train SPUR-MoE or check the prepared ultrasound benchmark."""

import argparse
import os
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.distributed as dist

from spur_moe.config import Experiment
from spur_moe.data.datasets import check_data
from spur_moe.training import train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="Experiment JSON (default configs/paper.json)")
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-data", action="store_true", help="Check all cohort splits without loading weights"
    )
    mode.add_argument(
        "--smoke",
        action="store_true",
        help="Train and validate one batch per cohort without saving",
    )
    args = parser.parse_args()
    config = Experiment.load(args.config)
    if args.check_data:
        check_data(config)
        return
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local = int(os.environ.get("LOCAL_RANK", 0))
    if args.smoke:
        config = replace(config, epochs=1, global_batch_size=world, workers=0)
    device = torch.device("cuda", local) if args.device == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend, timeout=timedelta(minutes=120))
    try:
        train(config, device, rank, world, smoke=args.smoke)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
