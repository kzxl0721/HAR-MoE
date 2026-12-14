"""Paired spatial transforms and task-specific intensity augmentation."""

import albumentations as A
import cv2
import numpy as np
from albumentations.pytorch import ToTensorV2


class RoundedGamma(A.ImageOnlyTransform):
    """Apply a rounded uint8 lookup table so unit gamma preserves every pixel."""

    def __init__(self, gamma_limit=(0.8, 1.2), p=0.5):
        super().__init__(p=p)
        self.gamma_limit = gamma_limit

    def get_params(self):
        return {"gamma": self.py_random.uniform(*self.gamma_limit)}

    def apply(self, img, gamma=1.0, **params):
        assert img.dtype == np.uint8, "RoundedGamma expects uint8 grey values (before Normalize)"
        table = np.clip(np.round((np.arange(256) / 255.0) ** gamma * 255.0), 0, 255).astype(
            np.uint8
        )
        return cv2.LUT(img, table)

    def get_transform_init_args_names(self):
        return ("gamma_limit",)


def build_transform(task, size, training):
    resize = A.Resize(size, size)
    normalize = A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    if not training:
        return A.Compose([resize, normalize, ToTensorV2()])

    spatial = [resize]
    kwargs = {}
    if task == "segmentation":
        spatial += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.Rotate(limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
            A.Affine(
                scale=(0.85, 1.20),
                translate_percent=(-0.08, 0.08),
                rotate=0,
                shear=0,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                mask_interpolation=cv2.INTER_NEAREST,
                p=0.8,
            ),
            RoundedGamma(p=0.5),
        ]
    elif task == "classification":
        spatial += [
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=20, p=0.5),
            A.Affine(
                scale=(0.9, 1.1),
                translate_percent=(-0.05, 0.05),
                rotate=0,
                shear=0,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                p=0.5,
            ),
        ]
    elif task == "detection":
        spatial = [
            A.RandomSizedBBoxSafeCrop(size, size, erosion_rate=0.0, p=0.5),
            resize,
            A.Affine(scale=(0.85, 1.15), translate_percent=(-0.05, 0.05), rotate=0, p=0.5),
            A.HorizontalFlip(p=0.5),
        ]
        kwargs["bbox_params"] = A.BboxParams(format="yolo", label_fields=["labels"], clip=True)
    # Landmark order is anatomical. Avoid flips that would require relabelling.
    classification = task == "classification"
    return A.Compose(
        [
            *spatial,
            A.RandomBrightnessContrast(p=0.6 if classification else 0.5),
            A.GaussianBlur(
                blur_limit=(3, 7 if classification else 5), p=0.4 if classification else 0.3
            ),
            normalize,
            ToTensorV2(),
        ],
        **kwargs,
    )
