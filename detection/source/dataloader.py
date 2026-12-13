import json
from pathlib import Path

import albumentations as A
import cv2
import torch
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset


# By default COCO bboxes type - "XYWH"
def parse_json(dataset_path: Path):
    json_path = dataset_path / "_annotations.coco.json"
    with open(json_path, "r", encoding="utf-8") as f:
        json_data = json.load(f)

    images = {
        image["id"]: image["file_name"]
        for image in json_data["images"]
    }

    annotations = {}
    for annotation in json_data["annotations"]:
        image_id = annotation["image_id"]
        if annotations.get(image_id) is None:
            annotations[image_id] = [annotation["bbox"]]
        else:
            annotations[image_id].append(annotation["bbox"])

    return images, annotations


class DetectionDataset(Dataset):
    def __init__(
            self,
            dataset_path: Path | str,
            transform: A.Compose | None = None,
    ):
        dataset_path = Path(dataset_path)

        self.dataset_path = dataset_path
        self.transform = transform

        self.images, self.bboxes = parse_json(dataset_path)
        self.image_ids = sorted(self.images.keys())

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_path = self.dataset_path / self.images[image_id]
        raw_image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if raw_image is None:
            raise FileNotFoundError(f"Image not found: {image_path}")
        raw_image = cv2.cvtColor(raw_image, cv2.COLOR_BGR2RGB)

        # Copy bboxes to avoid modifying the original annotations
        raw_bboxes = [
            list(bbox)
            for bbox in self.bboxes.get(image_id, [])
        ]

        if self.transform is not None:
            transformed = self.transform(image=raw_image, bboxes=raw_bboxes)
            image = transformed["image"]
            bboxes = transformed["bboxes"]
        else:
            image = ToTensorV2()(image=raw_image)["image"]
            bboxes = raw_bboxes

        image = image.float() / 255.0
        bboxes = torch.as_tensor(bboxes, dtype=torch.float32).reshape(-1, 4)
        bboxes[:, 2] += bboxes[:, 0]
        bboxes[:, 3] += bboxes[:, 1]

        target = {
            "boxes": bboxes,
            "labels": torch.ones(len(bboxes), dtype=torch.int64)
        }
        return image, target


def get_train_transform(seed: int) -> A.Compose:
    return A.Compose(
        [
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.2,
                rotate_limit=20,
                border_mode=cv2.BORDER_CONSTANT,
                p=0.5
            ),

            # Color space transformations
            A.RandomBrightnessContrast(p=0.3),
            A.HueSaturationValue(
                hue_shift_limit=5,
                sat_shift_limit=15,
                val_shift_limit=10,
                p=0.2
            ),
            A.CLAHE(clip_limit=2.0, p=0.2),
            A.RandomGamma(p=0.2),
            A.OneOf(
                [
                    A.GaussNoise(std_range=(0.02, 0.08)),
                    A.GaussianBlur(blur_limit=(3, 5)),
                    A.MotionBlur(blur_limit=3),
                ],
                p=0.3
            ),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(0.02, 0.06),
                hole_width_range=(0.02, 0.06),
                p=0.1
            ),

            ToTensorV2()
        ],
        bbox_params=A.BboxParams(
            format="coco",
            clip=True,
            filter_invalid_bboxes=True
        ),
        seed=seed
    )


def collate_fn(batch):
    return tuple(zip(*batch))
