"""Read pre-split UUSIC25 data and sample single-dataset batches."""

import os
import random
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .tasks import TASKS

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def image_files(folder):
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS)


def samples(folder, task):
    """Keep numeric labels fixed across splits, including when a class is absent."""
    if task.classes:
        directories = sorted(p.name for p in folder.iterdir() if p.is_dir())
        if directories != [str(i) for i in range(task.classes)]:
            raise ValueError(f"{folder} needs class directories 0 through {task.classes - 1}")
        items = [(p, int(label)) for label in directories for p in image_files(folder / label)]
    else:
        items = [(p, folder / "masks" / p.name) for p in image_files(folder / "imgs")]
        masks = {p.name for p in image_files(folder / "masks")}
        missing = {p.name for p, _ in items} - masks
        if missing:
            raise ValueError(f"{folder} has {len(missing)} missing masks")
    if not items:
        raise ValueError(f"No images in {folder}")
    return items


def transforms(training, segmentation, seed):
    ops = [A.Resize(224, 224)]
    if training:
        ops.append(A.HorizontalFlip(p=0.5))
        if segmentation:
            ops.append(A.VerticalFlip(p=0.3))
        ops.extend(
            [
                A.Rotate(limit=15 if segmentation else 20, border_mode=cv2.BORDER_CONSTANT, p=0.5),
                A.RandomBrightnessContrast(p=0.5 if segmentation else 0.6),
                A.GaussianBlur(
                    blur_limit=(3, 5 if segmentation else 7), p=0.3 if segmentation else 0.4
                ),
            ]
        )
    ops.extend([A.Normalize(), ToTensorV2()])
    return A.Compose(ops, seed=seed)


def read(path, flag):
    array = cv2.imread(str(path), flag)
    if array is None:
        raise OSError(f"Cannot decode {path}")
    return array


class UltrasoundDataset(Dataset):
    def __init__(self, root, key, split, seed=42):
        self.task = TASKS[key]
        folder = Path(root) / self.task.folder / self.task.name / split
        self.items = samples(folder, self.task)
        self.transform = transforms(split == "train", not self.task.classes, seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, target = self.items[index]
        if self.task.classes:
            image = cv2.cvtColor(read(path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            x = self.transform(image=image)["image"]
        else:
            image = read(path, cv2.IMREAD_GRAYSCALE)
            mask = read(target, cv2.IMREAD_GRAYSCALE)
            transformed = self.transform(image=image, mask=mask)
            x = transformed["image"].repeat(3, 1, 1)
            target = (transformed["mask"] > 0).float().unsqueeze(0)
        return x, target, self.task.key


class TaskBatchSampler:
    """Index a ConcatDataset. Training reshuffles each source when it runs out."""

    def __init__(self, sizes, batch_size, training, seed=42, steps=None):
        self.sizes = sizes
        self.batch_size = batch_size
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.steps = steps or max(1, max(sizes) // batch_size) * len(sizes)
        self.ranges = []
        offset = 0
        for size in sizes:
            self.ranges.append(range(offset, offset + size))
            offset += size

    def __len__(self):
        if self.training:
            return self.steps
        return sum((n + self.batch_size - 1) // self.batch_size for n in self.sizes)

    def __iter__(self):
        if not self.training:
            for indices in self.ranges:
                for start in range(0, len(indices), self.batch_size):
                    yield list(indices[start : start + self.batch_size])
            return

        rng = random.Random(self.seed + self.epoch)
        queues = [[] for _ in self.sizes]
        schedule = rng.choices(
            range(len(self.sizes)), weights=[n**0.5 for n in self.sizes], k=self.steps
        )
        for source in schedule:
            queue = queues[source]
            while len(queue) < self.batch_size:
                new_indices = list(self.ranges[source])
                rng.shuffle(new_indices)
                queue.extend(new_indices)
            yield queue[: self.batch_size]
            del queue[: self.batch_size]


def seed_worker(worker_id):
    cv2.setNumThreads(0)
    for i, ds in enumerate(torch.utils.data.get_worker_info().dataset.datasets):
        ds.transform.set_random_seed((torch.initial_seed() + i * 1009) % 2**32)


def make_loader(root, keys, split, batch_size, workers, seed=42, steps=None):
    datasets = [UltrasoundDataset(root, key, split, seed + i) for i, key in enumerate(keys)]
    sampler = TaskBatchSampler(
        [len(d) for d in datasets], batch_size, split == "train", seed, steps
    )
    return DataLoader(
        ConcatDataset(datasets),
        batch_sampler=sampler,
        num_workers=workers,
        worker_init_fn=seed_worker,
        pin_memory=torch.cuda.is_available(),
    )
