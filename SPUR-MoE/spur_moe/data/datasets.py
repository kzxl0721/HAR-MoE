"""Load the prepared train, validation and test partitions without resplitting."""

import csv
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from ..config import PROJECT
from .cohorts import COHORTS, ORGANS, SPLITS, TASKS, Cohort
from .transforms import build_transform

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def read_image(path, grayscale=False):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Unreadable image {path}")
    return image if grayscale else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class UltrasoundDataset(Dataset):
    def __init__(self, root: Path, cohort: Cohort, split: str, image_size: int):
        self.cohort = cohort
        self.directory = root / cohort.task / cohort.folder / split
        self.training = split == "train"
        self.transform = build_transform(cohort.task, image_size, self.training)
        self.samples = list(self.index_samples())
        if not self.samples:
            raise ValueError(f"No samples in {self.directory}")
        self.metadata = dict(
            dataset=cohort.name,
            task_type=cohort.task,
            task_id=TASKS.index(cohort.task),
            organ_id=ORGANS.index(cohort.organ),
            dataset_id=COHORTS.index(cohort),
        )

    def index_samples(self):
        raise NotImplementedError

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.transform(image=read_image(path))["image"]
        return dict(self.metadata, image=image, target=target)


class SegmentationDataset(UltrasoundDataset):
    def index_samples(self):
        for path in sorted((self.directory / "imgs").iterdir()):
            mask = self.directory / "masks" / path.name
            if mask.is_file():
                yield path, mask

    def __getitem__(self, index):
        path, mask = self.samples[index]
        sample = self.transform(image=read_image(path, True), mask=read_image(mask, True))
        target = (sample["mask"] > 0.5).float().unsqueeze(0)
        return dict(self.metadata, image=sample["image"], target=target)


class ClassificationDataset(UltrasoundDataset):
    def index_samples(self):
        classes = sorted(path for path in self.directory.iterdir() if path.is_dir())
        self.classes = tuple(path.name for path in classes)
        if len(classes) != self.cohort.targets:
            raise ValueError(f"Unexpected classes under {self.directory} {self.classes}")
        for label, folder in enumerate(classes):
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() in IMAGE_EXTENSIONS:
                    yield path, label


class DetectionDataset(UltrasoundDataset):
    def index_samples(self):
        for path in sorted((self.directory / "images").iterdir()):
            annotation = self.directory / "annotations" / (path.stem + ".xml")
            if path.suffix.lower() in IMAGE_EXTENSIONS and annotation.is_file():
                yield path, annotation

    @staticmethod
    def _parse_xml(xml_path, img_w, img_h):
        """Return (cx, cy, w, h) FloatTensor for the largest box, or zeros if no box."""
        try:
            root = ET.parse(xml_path).getroot()
        except ET.ParseError:
            return torch.zeros(4)
        best_box, best_area = None, -1
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            if bb is None:
                continue
            xmin = float(bb.find("xmin").text)
            ymin = float(bb.find("ymin").text)
            xmax = float(bb.find("xmax").text)
            ymax = float(bb.find("ymax").text)
            area = max(xmax - xmin, 0) * max(ymax - ymin, 0)
            if area > best_area:
                best_area, best_box = area, (xmin, ymin, xmax, ymax)
        if best_box is None:
            return torch.zeros(4)
        xmin, ymin, xmax, ymax = best_box
        cx = ((xmin + xmax) / 2) / img_w
        cy = ((ymin + ymax) / 2) / img_h
        w = (xmax - xmin) / img_w
        h = (ymax - ymin) / img_h
        return torch.tensor([cx, cy, w, h], dtype=torch.float32)

    def __getitem__(self, index):
        path, xml = self.samples[index]
        image = read_image(path)
        height, width = image.shape[:2]
        box = self._parse_xml(xml, width, height)
        if not self.training:
            sample = self.transform(image=image)
        else:
            valid = bool((box[2:] > 0).all())
            # An affine shift can move a valid annotation outside the image.
            for _ in range(5):
                sample = self.transform(
                    image=image, bboxes=[box.tolist()] if valid else [], labels=[0] if valid else []
                )
                if not valid:
                    break
                if len(sample["bboxes"]):
                    box = torch.as_tensor(sample["bboxes"][0][:4], dtype=torch.float32)
                    break
            else:
                box = torch.zeros(4)
        return dict(self.metadata, image=sample["image"], target=box)


class LandmarkDataset(UltrasoundDataset):
    def index_samples(self):
        with (self.directory / "labels.csv").open(newline="") as stream:
            labels = {
                row["filename"]: [float(v) for k, v in row.items() if k != "filename"]
                for row in csv.DictReader(stream)
            }
        for path in sorted((self.directory / "imgs").iterdir()):
            if path.name in labels and path.suffix.lower() in IMAGE_EXTENSIONS:
                points = labels[path.name]
                if len(points) != self.cohort.targets * 2:
                    raise ValueError(f"Incorrect coordinate count for {path}")
                yield path, torch.tensor(points, dtype=torch.float32)


DATASETS = dict(
    segmentation=SegmentationDataset,
    classification=ClassificationDataset,
    detection=DetectionDataset,
    regression=LandmarkDataset,
)


def build_split(config, split):
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split}")
    return {
        c.name: DATASETS[c.task](PROJECT / config.data_root, c, split, config.image_size)
        for c in COHORTS
    }


def check_data(config):
    """Check counts, class ordering and one decoded sample per cohort and split."""
    classes = {}
    for i, split in enumerate(SPLITS):
        datasets = build_split(config, split)
        for name, dataset in datasets.items():
            expected = dataset.cohort.counts[i]
            if len(dataset) != expected:
                raise ValueError(
                    f"{split}/{name} expected {expected} samples, found {len(dataset)}"
                )
            if isinstance(dataset, ClassificationDataset):
                if classes.setdefault(name, dataset.classes) != dataset.classes:
                    raise ValueError(f"Inconsistent class order for {name}")
            dataset[0]
        print(f"{split}  {len(datasets)} cohorts  {sum(map(len, datasets.values()))} samples")
