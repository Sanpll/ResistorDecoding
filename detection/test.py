import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import SEED, TEST_DETECTION_PATH, DEVICE, NUM_DETECTION_CLASSES, seed_everything
from detection.source.dataloader import DetectionDataset, collate_fn
from detection.source.model import MyFasterRCNN
from detection.source.utils import evaluate, save_predictions


def main(weights_path, output_dir, process_images, batch_size):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    seed_everything(SEED)

    test_dataset = DetectionDataset(TEST_DETECTION_PATH)
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    model = MyFasterRCNN(num_classes=NUM_DETECTION_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(
        Path(weights_path),
        map_location=DEVICE,
        weights_only=True)
    )

    # Get metrics on test data
    with open(output_path / "metrics.json", mode="w", encoding="utf-8") as f:
        metrics = evaluate(model, test_dataloader, DEVICE)
        print(metrics)
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    # Save resistor bboxes for test data
    if process_images:
        save_predictions(model, DEVICE, test_dataset, output_path / "images")
        print(f"Saved predictions for {len(test_dataset)} images to {output_path.absolute()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_path", type=str, default="./checkpoints/test_detection.pth")
    parser.add_argument("--output_dir", type=str, default="./output/test_detection/")
    parser.add_argument("--process_images", action="store_true", default=True)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    main(args.weights_path, args.output_dir, args.process_images, args.batch_size)