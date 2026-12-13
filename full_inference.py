import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from config import DEVICE
from decoding.color_decoder import decode_resistor
from decoding.geometry import get_main_component, get_band_profile, extract_bands, plot_bands
from detection.source.model import MyFasterRCNN
from detection.source.utils import save_detection_predictions
from segmentation.source.model import MyUNetPlusPlus
from segmentation.source.utils import save_segmentation_predictions


def get_input_images(images_path: Path):
    if not images_path.is_dir():
        raise NotADirectoryError(images_path)

    supported_formats = {".png", ".jpg", ".jpeg"}
    image_paths = sorted(
        path for path in images_path.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_formats
    )

    if not image_paths:
        raise ValueError(f"No supported images found in {images_path}")

    return image_paths


def save_json(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data, file,
            ensure_ascii=False,
            indent=4,
            default=lambda value: value.item()
            if isinstance(value, np.generic)
            else str(value)
        )


def main(
        images: Path | str,
        detection_weights: Path | str,
        segmentation_weights: Path | str,
        output: Path | str,
        detection_threshold: float = 0.5
):
    # Setting paths and directories
    images_path = Path(images)
    detection_weights_path = Path(detection_weights)
    segmentation_weights_path = Path(segmentation_weights)
    output_path = Path(output)

    image_paths = get_input_images(images_path)

    detection_output = output_path / "detection"
    segmentation_output = output_path / "segmentation"
    decoding_output = output_path / "decoding"
    rle_dir = decoding_output / "rle"
    results_dir = decoding_output / "results"

    rle_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Create models
    detection_model = MyFasterRCNN().to(DEVICE)
    detection_model.load_state_dict(torch.load(
        detection_weights_path,
        map_location=DEVICE,
        weights_only=True
    ))
    detection_model.eval()
    segmentation_model = MyUNetPlusPlus().to(DEVICE)
    segmentation_model.load_state_dict(torch.load(
        segmentation_weights_path,
        map_location=DEVICE,
        weights_only=True
    ))
    segmentation_model.eval()

    # Detection
    cropped_paths = save_detection_predictions(detection_model, image_paths, DEVICE,
                                               output_dir=detection_output,
                                               score_threshold=detection_threshold)
    print(f"Detected {len(cropped_paths)} resistor crops.")
    if not cropped_paths:
        print("No resistors detected.")
        return

    # Segmentation
    mask_paths = save_segmentation_predictions(segmentation_model, cropped_paths,
                                               segmentation_output, DEVICE)

    # Decoding
    for crop_path, mask_path in zip(cropped_paths, mask_paths):
        image_bgr = cv2.imread(str(crop_path), cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

        bands = []

        try:
            pca, transformed = get_main_component(mask)
            profile = get_band_profile(pca, mask, transformed)
            bands = extract_bands(profile)
            decoding = decode_resistor(bands)
            plot_bands(
                image, pca, profile, bands, decoding,
                save_path=rle_dir / f"{crop_path.stem}.png"
            )
        except (ValueError, KeyError, IndexError) as error:
            decoding = {
                "status": "failure",
                "reason": str(error)
            }

        # Save individual decoding result
        result_data = {
            "image": crop_path.name,
            "mask": mask_path.name,
            "bands": bands if bands else [],
            "decoding": decoding
        }
        result_path = results_dir / f"{crop_path.stem}.json"
        save_json(result_data, result_path)

    print(f"Results saved to: {output_path.absolute()}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=str,
                        default="D:\\Datasets\\ResistorIdentity\\detection\\test")
    parser.add_argument("--detection_weights", type=str,
                        default="./detection/checkpoints/test_detection.pth")
    parser.add_argument("--segmentation_weights", type=str,
                        default="./segmentation/checkpoints/test_segmentation.pth")
    parser.add_argument("--output", type=str,
                        default="D:\\Datasets\\ResistorIdentity\\output")
    parser.add_argument("--detection_threshold", type=float, default=0.7)
    args = parser.parse_args()

    main(
        images=args.images,
        detection_weights=args.detection_weights,
        segmentation_weights=args.segmentation_weights,
        output=args.output,
        detection_threshold=args.detection_threshold
    )
