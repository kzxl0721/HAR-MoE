"""Evaluate the validation-selected checkpoint on a held-out split."""

import argparse
import json
from pathlib import Path

import torch

from harmoe.data import make_loader
from harmoe.evaluation import evaluate
from harmoe.model import HARMoE
from harmoe.routing import RoutingConfig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--routing", action="store_true", help="Report expert selection rates")
    parser.add_argument("--output", type=Path, help="Optional JSON report")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    config = RoutingConfig(**checkpoint["routing"])
    keys = checkpoint["datasets"]
    model = HARMoE(config, keys)
    model.load_state_dict(checkpoint.pop("model"))
    loader = make_loader(args.data, keys, args.split, args.batch_size, args.workers)
    report = evaluate(model.to(args.device), loader, args.device, routing=args.routing)
    report.update(epoch=checkpoint["epoch"], split=args.split)
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result + "\n")


if __name__ == "__main__":
    main()
