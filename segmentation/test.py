import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import SEED, seed_everything, NUM_SEGMENTATION_CLASSES, DEVICE, TEST_SEGMENTATION_PATH
from segmentation.source.dataloader import SegmentationDataset, get_val_transform
from segmentation.source.loss import CombinedLoss
from segmentation.source.model import MyUNetPlusPlus
from segmentation.source.utils import evaluate, save_segmentation_predictions


def main(weights_path, output_dir, process_masks, image_size, batch_size):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    seed_everything(SEED)

    test_dataset = SegmentationDataset(
        TEST_SEGMENTATION_PATH,
        transform=get_val_transform(image_size)
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    model = MyUNetPlusPlus(num_classes=NUM_SEGMENTATION_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(
        Path(weights_path),
        map_location=DEVICE,
        weights_only=True)
    )
    criterion = CombinedLoss(num_classes=NUM_SEGMENTATION_CLASSES)

    # Get metrics on test data
    with open(output_path / "metrics.json", mode="w", encoding="utf-8") as f:
        metrics = evaluate(model, test_dataloader, DEVICE, criterion)
        print(metrics)
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    # Save colorbands masks for test data
    if process_masks:
        save_segmentation_predictions(model, test_dataset.image_paths, output_path, DEVICE,
                                      image_size)
        print(f"Saved predictions for {len(test_dataset)} images to {output_path.absolute()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_path", type=str, default="./checkpoints/test_segmentation.pth")
    parser.add_argument("--output_dir", type=str, default="./output/test_segmentation/")
    parser.add_argument("--process_masks", action="store_true", default=True)
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    main(args.weights_path, args.output_dir, args.process_masks, args.image_size, args.batch_size)
