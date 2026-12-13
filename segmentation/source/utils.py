from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

from config import SEGMENTATION_CLASSES, SEGMENTATION_PALETTE, NUM_SEGMENTATION_CLASSES
from segmentation.source.dataloader import get_val_transform
from segmentation.source.loss import CombinedLoss
from segmentation.source.model import MyUNetPlusPlus


def _safe_mean(values: torch.Tensor):
    values = values[~torch.isnan(values)]
    if len(values) == 0:
        return 0.0
    return values.mean().item()


def calculate_metrics(
        confusion_matrix: torch.Tensor,
        class_names: dict[int, str] = SEGMENTATION_CLASSES
):
    conf = confusion_matrix.to(dtype=torch.float64, device="cpu")
    tp = conf.diag()
    target_count = conf.sum(dim=1)
    pred_count = conf.sum(dim=0)

    union = target_count + pred_count - tp
    dice_denominator = target_count + pred_count

    iou = torch.full_like(tp, float("nan"))
    dice = torch.full_like(tp, float("nan"))

    valid_iou = union > 0
    valid_dice = dice_denominator > 0

    iou[valid_iou] = tp[valid_iou] / union[valid_iou]
    dice[valid_dice] = (2.0 * tp[valid_dice] / dice_denominator[valid_dice])

    total_pixels = conf.sum().item()
    pixel_accuracy = (
        tp.sum().item() / total_pixels
        if total_pixels > 0 else 0.0
    )
    foreground_pixels = target_count[1:].sum().item()
    foreground_accuracy = (
        tp[1:].sum().item() / foreground_pixels
        if foreground_pixels > 0 else 0.0
    )

    return {
        "miou": _safe_mean(iou[1:]),
        "mean_dice": _safe_mean(dice[1:]),
        "miou_all": _safe_mean(iou),
        "mean_dice_all": _safe_mean(dice),
        "pixel_accuracy": pixel_accuracy,
        "foreground_accuracy": foreground_accuracy,
        "class_iou": {
            name: (
                iou[idx].item()
                if not torch.isnan(iou[idx]) else None
            )
            for idx, name in class_names.items()
        },
        "class_dice": {
            name: (
                dice[idx].item()
                if not torch.isnan(dice[idx]) else None
            )
            for idx, name in class_names.items()
        }
    }


@torch.no_grad()
def evaluate(
        model,
        loader,
        device: torch.device,
        criterion: CombinedLoss,
        num_classes: int = NUM_SEGMENTATION_CLASSES
):
    model.eval()

    confusion_matrix = torch.zeros(
        (num_classes, num_classes),
        dtype=torch.int64,
        device=device
    )

    loss_sum = 0.0
    samples_seen = 0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(
            device,
            dtype=torch.long,
            non_blocking=True
        )

        logits = model(images)
        loss = criterion(logits, masks)
        loss_sum += loss.item() * len(images)

        predictions = logits.argmax(dim=1)
        encoded = (
                masks.reshape(-1) * num_classes +
                predictions.reshape(-1)
        )
        batch_confusion = torch.bincount(
            encoded,
            minlength=num_classes ** 2
        ).reshape(num_classes, num_classes)
        confusion_matrix += batch_confusion
        samples_seen += len(images)

    metrics = calculate_metrics(confusion_matrix)
    return metrics



@torch.inference_mode()
def save_segmentation_predictions(
        model: MyUNetPlusPlus,
        image_paths: Iterable[str | Path],
        output_dir: str | Path,
        device: torch.device,
        image_size : int = 512
):
    output_dir = Path(output_dir)
    comparisons_dir = output_dir / "comparisons"
    masks_dir = output_dir / "masks"
    comparisons_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    transform = get_val_transform(image_size)

    model.eval()

    mask_paths = []
    for image_path in image_paths:
        image_path = Path(image_path)
        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")
        original_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        height, width = original_rgb.shape[:2]
        valid_region = np.ones((height, width), dtype=np.uint8)
        transformed = transform(
            image=original_rgb,
            mask=valid_region
        )
        image_tensor = transformed["image"]
        valid_region = transformed["mask"]

        if torch.is_tensor(valid_region):
            valid_region = valid_region.cpu().numpy()

        y, x = np.where(valid_region > 0)
        if len(y) == 0 or len(x) == 0:
            raise ValueError(f"Invalid transformed image: {image_path}")

        # Run U-Net++
        logits = model(image_tensor.unsqueeze(0).to(device))
        prediction = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        prediction = prediction[
            y.min():y.max() + 1,
            x.min():x.max() + 1
        ]

        # Restore the original image size
        prediction = cv2.resize(
            prediction,
            (width, height),
            interpolation=cv2.INTER_NEAREST
        )

        # Save the mask with original class IDs.
        mask_path = masks_dir / f"{image_path.stem}.png"
        cv2.imwrite(str(mask_path), prediction)
        color_mask = SEGMENTATION_PALETTE[prediction]

        # Left: original image. Right: predicted class mask.
        comparison = np.concatenate(
            (original_rgb, color_mask),
            axis=1
        )
        comparison_path = comparisons_dir / f"{image_path.stem}.png"
        cv2.imwrite(
            str(comparison_path),
            cv2.cvtColor(comparison, cv2.COLOR_RGB2BGR)
        )
        mask_paths.append(mask_path)

    return mask_paths
