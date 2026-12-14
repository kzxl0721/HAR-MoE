"""Evaluate a validation-selected SPUR-MoE checkpoint on a complete split."""

import argparse
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from spur_moe.config import Experiment
from spur_moe.data.datasets import build_split
from spur_moe.evaluation import write_report
from spur_moe.models.model import SPURMoE
from spur_moe.training import seed_everything


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--data-root", type=str)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = Experiment.from_dict(checkpoint["config"])
    if args.data_root:
        config = replace(config, data_root=args.data_root)
    seed_everything(config.seed)
    device = torch.device(args.device)
    model = SPURMoE(config, pretrained=False)
    model.load_state_dict(checkpoint["model"])
    del checkpoint
    datasets = build_split(config, args.split)
    destination = args.checkpoint.with_suffix(f".{args.split}.json")
    write_report(model.to(device), datasets, device, args.batch_size, destination)


if __name__ == "__main__":
    main()
