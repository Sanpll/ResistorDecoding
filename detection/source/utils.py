from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt
from torchmetrics.detection import MeanAveragePrecision
from torchvision.ops import box_iou

from detection.source.dataloader import DetectionDataset
from detection.source.model import MyFasterRCNN


def calculate_metrics(
        all_predictions,
        all_targets,
        iou_threshold=0.5,
        score_threshold=0.5
):
    predictions = []
    targets = []
    for pred, target in zip(all_predictions, all_targets):
        predictions.append({
            "boxes": pred["boxes"].to(dtype=torch.float32).reshape(-1, 4),
            "labels": pred["labels"].to(dtype=torch.int64).reshape(-1),
            "scores": pred["scores"].to(dtype=torch.float32).reshape(-1)
        })
        targets.append({
            "boxes": target["boxes"].to(dtype=torch.float32).reshape(-1, 4),
            "labels": target["labels"].to(dtype=torch.int64).reshape(-1)
        })

    TP = 0
    FP = 0
    FN = 0
    matched_ious = []

    # Calculate TP, FP, FN and matched IoU
    for pred, target in zip(predictions, targets):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]

        target_boxes = target["boxes"]
        target_labels = target["labels"]

        classes = torch.unique(torch.cat((pred_labels, target_labels)))

        for class_id in classes:
            # Select predictions with sufficient confidence
            pred_indices = torch.where(
                (pred_labels == class_id) &
                (pred_scores >= score_threshold)
            )[0]
            target_indices = torch.where(target_labels == class_id)[0]

            if len(target_indices) == 0:
                FP += len(pred_indices)
                continue

            if len(pred_indices) == 0:
                FN += len(target_indices)
                continue

            # Sort predictions by confidence
            order = torch.argsort(pred_scores[pred_indices], descending=True)
            pred_indices = pred_indices[order]

            # Calculate IoU matrix
            ious = box_iou(pred_boxes[pred_indices], target_boxes[target_indices])
            available_targets = torch.ones(len(target_indices), dtype=torch.bool)

            # Greedy matching
            for i in range(len(pred_indices)):
                current_ious = ious[i].masked_fill(~available_targets, -1.0)
                best_iou, best_target = current_ious.max(dim=0)
                if best_iou >= iou_threshold:
                    TP += 1
                    available_targets[best_target] = False
                    matched_ious.append(float(best_iou))
                else:
                    FP += 1

            FN += int(available_targets.sum())

    # Precision, Recall and mean IoU
    eps = 1e-7
    precision = TP / (TP + FP + eps)
    recall = TP / (TP + FN + eps)
    mean_iou = (
        sum(matched_ious) / len(matched_ious)
        if matched_ious else 0.0
    )

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    metric.update(predictions, targets)
    map_results = metric.compute()

    return {
        "iou": mean_iou,
        "precision": precision,
        "recall": recall,
        "map": map_results["map"].item(),
        "map_50": map_results["map_50"].item(),
        "map_75": map_results["map_75"].item()
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    all_predictions = []
    all_targets = []
    for images, targets in loader:
        images = [image.to(device, non_blocking=True) for image in images]
        predictions = model(images)

        all_predictions.extend([
            {key: value.cpu() for key, value in prediction.items()}
            for prediction in predictions
        ])
        all_targets.extend(targets)

    return calculate_metrics(all_predictions, all_targets)


@torch.inference_mode()
def save_predictions(
        model: MyFasterRCNN,
        device: torch.device,
        dataset: DetectionDataset,
        save_path: Path | str,
        score_threshold: float = 0.5,
        draw_targets: bool = True
):
    model.eval()

    save_dir = Path(save_path)
    save_dir.mkdir(parents=True, exist_ok=True)

    for idx in range(len(dataset)):
        image, target = dataset[idx]
        prediction = model([image.to(device)])[0]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(image.permute(1, 2, 0).cpu().numpy())

        # Ground truth bboxes
        if draw_targets:
            for box in target["boxes"]:
                x1, y1, x2, y2 = box.tolist()

                rect = plt.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2,
                    edgecolor="lime",
                    facecolor="none",
                    linestyle="--"
                )
                ax.add_patch(rect)

        # Predicted bboxes
        for box, score in zip(
                prediction["boxes"].cpu(),
                prediction["scores"].cpu()
        ):
            if score < score_threshold:
                continue

            x1, y1, x2, y2 = box.tolist()
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2,
                edgecolor="red",
                facecolor="none"
            )
            ax.add_patch(rect)
            ax.text(
                x1, y1 - 5,
                f"{score:.2f}",
                color="white",
                fontsize=10,
                bbox=dict(facecolor="red", alpha=0.7)
            )

        ax.axis("off")

        # Get original image filename
        image_id = dataset.image_ids[idx]
        image_name = Path(dataset.images[image_id]).stem
        output_path = save_dir / f"{idx:04d}_{image_name}.jpg"

        fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)



@torch.inference_mode()
def save_detection_predictions(
        model: MyFasterRCNN,
        image_paths: Iterable[str | Path],
        device: torch.device,
        output_dir: Path | str,
        score_threshold: float = 0.5,
        crop_padding: float = 0.05
):
    output_dir = Path(output_dir)
    bboxes_dir = output_dir / "bboxes"
    cropped_dir = output_dir / "cropped"

    bboxes_dir.mkdir(parents=True, exist_ok=True)
    cropped_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    cropped_paths = []

    for image_path in image_paths:
        image_path = Path(image_path)

        image_bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Could not read image: {image_path}")

        height, width = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        # Convert image to a tensor in [0, 1].
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image_rgb)
        ).permute(2, 0, 1).float() / 255.0

        # Run Faster R-CNN
        prediction = model([image_tensor.to(device)])[0]
        boxes = prediction["boxes"].cpu().numpy()
        scores = prediction["scores"].cpu().numpy()

        # Keep detections above the confidence threshold.
        valid_indices = np.where(scores >= score_threshold)[0]
        valid_indices = valid_indices[
            np.argsort(scores[valid_indices])[::-1]
        ]

        bbox_image = image_bgr.copy()

        for detection_idx, idx in enumerate(valid_indices):
            x1, y1, x2, y2 = boxes[idx]

            # Convert coordinates to integers and clip them to the image.
            x1 = max(0, int(np.floor(x1)))
            y1 = max(0, int(np.floor(y1)))
            x2 = min(width, int(np.ceil(x2)))
            y2 = min(height, int(np.ceil(y2)))

            if x2 <= x1 or y2 <= y1:
                continue

            score = float(scores[idx])

            # Draw predicted bounding box.
            cv2.rectangle(
                bbox_image,
                (x1, y1),
                (x2 - 1, y2 - 1),
                (0, 0, 255),
                2
            )
            cv2.putText(
                bbox_image,
                f"{score:.2f}",
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            # Add padding around the predicted bounding box.
            pad_x = int((x2 - x1) * crop_padding)
            pad_y = int((y2 - y1) * crop_padding)

            crop_x1 = max(0, x1 - pad_x)
            crop_y1 = max(0, y1 - pad_y)
            crop_x2 = min(width, x2 + pad_x)
            crop_y2 = min(height, y2 + pad_y)

            crop = image_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

            # Save the cropped image.
            crop_path = cropped_dir / (
                f"{image_path.stem}_det{detection_idx:02d}.png"
            )
            cv2.imwrite(str(crop_path), crop)
            cropped_paths.append(crop_path)

        # Save original image with all predicted bounding boxes.
        bbox_path = bboxes_dir / f"{image_path.stem}.png"
        cv2.imwrite(str(bbox_path), bbox_image)

    return cropped_paths
