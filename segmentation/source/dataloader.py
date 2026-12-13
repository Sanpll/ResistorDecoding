from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

from config import SEED


class SegmentationDataset(Dataset):
    def __init__(
            self,
            dataset_path: str | Path,
            transform: A.Compose | None = None
    ):
        dataset_path = Path(dataset_path)

        self.image_dir = dataset_path / "images"
        self.mask_dir = dataset_path / "masks"
        self.transform = transform

        self.image_paths = sorted(self.image_dir.glob("*.jpg"))
        for image_path in self.image_paths:
            mask_path = self.mask_dir / f"{image_path.stem}.png"

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        mask_path = self.mask_dir / f"{image_path.stem}.png"

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed["image"]
            mask = transformed["mask"]

        mask = torch.as_tensor(np.asarray(mask).copy(), dtype=torch.long)
        return image, mask


def get_train_transform(image_size, seed: int = SEED) -> A.Compose:
    return A.Compose([
        # Resize and padding
        A.LongestMaxSize(
            max_size=image_size,
            interpolation=cv2.INTER_LINEAR,
            p=1.0
        ),
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=cv2.BORDER_CONSTANT,
            fill=(0, 0, 0),
            fill_mask=0,
            p=1.0
        ),

        # Geometric transformations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(
            limit=45,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            fill=(0, 0, 0),
            fill_mask=0,
            p=0.35
        ),
        A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(-0.05, 0.05),
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST,
            border_mode=cv2.BORDER_CONSTANT,
            fill=(0, 0, 0),
            fill_mask=0,
            p=0.25
        ),

        # Photometric transformations
        A.RandomBrightnessContrast(
            brightness_limit=0.15,
            contrast_limit=0.15,
            p=0.3
        ),
        A.RandomGamma(
            gamma_limit=(90, 110),
            p=0.2
        ),
        A.HueSaturationValue(
            hue_shift_limit=5,
            sat_shift_limit=8,
            val_shift_limit=8,
            p=0.15
        ),
        A.CLAHE(
            clip_limit=(1.0, 2.0),
            p=0.1
        ),
        A.OneOf(
            [
                A.GaussNoise(std_range=(0.01, 0.03), p=1.0),
                A.GaussianBlur(blur_limit=(3, 5), p=1.0)
            ],
            p=0.15
        ),

        # Эвристические значения нормализации для модели, обученной на ImageNet
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ],
        seed=seed
    )


def get_val_transform(image_size) -> A.Compose:
    return A.Compose([
        A.LongestMaxSize(
            max_size=image_size,
            interpolation=cv2.INTER_LINEAR,
            p=1.0
        ),
        A.PadIfNeeded(
            min_height=image_size,
            min_width=image_size,
            border_mode=cv2.BORDER_CONSTANT,
            fill=(0, 0, 0),
            fill_mask=0,
            p=1.0
        ),
        A.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2()
    ])
