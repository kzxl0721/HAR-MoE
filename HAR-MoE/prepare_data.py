"""Audit existing splits or link official train/val folders into a new split."""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from harmoe.data import samples
from harmoe.tasks import TASKS

TABLE_1 = {
    ("binary", "Breast"): 2672,
    ("subtype", "Breast"): 236,
    ("binary", "Appendix"): 1042,
    ("binary", "Liver"): 550,
    ("segmentation", "Breast"): 3470,
    ("segmentation", "Cardiac"): 576,
    ("segmentation", "Fetal"): 1120,
    ("segmentation", "Kidney"): 554,
    ("segmentation", "Thyroid"): 894,
}


def audit(root, keys):
    totals = Counter()
    print(f"{'Dataset':28} {'Train':>6} {'Val':>6} {'Test':>6} {'Total':>6}")
    for key in keys:
        task = TASKS[key]
        folder = root / task.folder / task.name
        sizes = []
        for split in ("train", "val", "test"):
            items = samples(folder / split, task)
            sizes.append(len(items))
        totals[task.group, task.organ] += sum(sizes)
        print(f"{key:28}", *(f"{n:6}" for n in (*sizes, sum(sizes))))
    if set(keys) == set(TASKS):
        for group, expected in TABLE_1.items():
            if totals[group] != expected:
                print(f"WARNING {group} has {totals[group]} images. Table 1 lists {expected}.")


def make_split(source, output, keys, seed):
    """Hold out 1/8 of the original training images per dataset and class."""
    if output.exists():
        raise FileExistsError(f"Use a new directory for the links. Found {output}")
    for key in keys:
        task = TASKS[key]
        base = Path(task.folder) / task.name
        train = samples(source / base / "train", task)
        test = samples(source / base / "val", task)
        groups = defaultdict(list)
        for item in train:
            groups[item[1] if task.classes else 0].append(item)
        splits = {"train": [], "val": [], "test": test}
        for label, rows in groups.items():
            random.Random(f"{seed}/{key}/{label}").shuffle(rows)
            count = min(len(rows) - 1, max(1, round(len(rows) / 8)))
            splits["val"].extend(rows[:count])
            splits["train"].extend(rows[count:])
        if not splits["val"]:
            raise ValueError(f"Insufficient training examples to split {key}")
        for split, items in splits.items():
            dest = output / base / split
            folders = list(map(str, range(task.classes))) if task.classes else ["imgs", "masks"]
            for folder in folders:
                (dest / folder).mkdir(parents=True)
            for path, target in items:
                if task.classes:
                    (dest / str(target) / path.name).symlink_to(path.resolve())
                else:
                    (dest / "imgs" / path.name).symlink_to(path.resolve())
                    (dest / "masks" / target.name).symlink_to(target.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--split-to", type=Path, help="New split directory for official train/val input"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--datasets", nargs="+", choices=TASKS, default=list(TASKS))
    args = parser.parse_args()
    if args.split_to:
        make_split(args.data, args.split_to, args.datasets, args.seed)
    audit(args.split_to or args.data, args.datasets)


if __name__ == "__main__":
    main()
