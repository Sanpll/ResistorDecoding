import argparse
from pathlib import Path

import cv2
import numpy as np

from decoding.geometry import get_main_component, get_band_profile, extract_bands, plot_bands

COLOR_TO_DIGIT = {
    "black": 0,
    "brown": 1,
    "red": 2,
    "orange": 3,
    "yellow": 4,
    "green": 5,
    "blue": 6,
    "violet": 7,
    "grey": 8,
    "white": 9
}
COLOR_TO_MULTIPLIER = {
    "silver": 0.01,
    "gold": 0.1,
    "black": 1,
    "brown": 10,
    "red": 100,
    "orange": 1_000,
    "yellow": 10_000,
    "green": 100_000,
    "blue": 1_000_000,
    "violet": 10_000_000,
    "grey": 100_000_000,
    "white": 1_000_000_000
}
COLOR_TO_TOLERANCE = {
    "grey": 0.01,
    "yellow": 0.02,
    "orange": 0.05,
    "violet": 0.1,
    "blue": 0.25,
    "green": 0.5,
    "brown": 1.0,
    "red": 2.0,
    "gold": 5.0,
    "silver": 10.0
}
DEFAULT_TOLERANCE = 20.0
COLOR_TO_TCR = {
    "grey": 1,
    "violet": 5,
    "blue": 10,
    "orange": 15,
    "green": 20,
    "yellow": 25,
    "red": 50,
    "brown": 100,
    "black": 250
}


def decode_three_band_resistor(bands: list[dict]):
    try:
        D1 = COLOR_TO_DIGIT[bands[0]["color"]]
        if D1 == 0:
            return None
        D2 = COLOR_TO_DIGIT[bands[1]["color"]]
        M = COLOR_TO_MULTIPLIER[bands[2]["color"]]
        return {
            "status": "success",
            "num_bands": 3,
            "resistance": (10 * D1 + D2) * M,
            "tolerance": DEFAULT_TOLERANCE
        }
    except KeyError:
        return None


def decode_four_band_resistor(bands: list[dict]):
    try:
        D1 = COLOR_TO_DIGIT[bands[0]["color"]]
        if D1 == 0:
            return None
        D2 = COLOR_TO_DIGIT[bands[1]["color"]]
        M = COLOR_TO_MULTIPLIER[bands[2]["color"]]
        T = COLOR_TO_TOLERANCE[bands[3]["color"]]
        return {
            "status": "success",
            "num_bands": 4,
            "resistance": (10 * D1 + D2) * M,
            "tolerance": T
        }
    except KeyError:
        return None


def decode_five_band_resistor(bands: list[dict]):
    try:
        D1 = COLOR_TO_DIGIT[bands[0]["color"]]
        if D1 == 0:
            return None
        D2 = COLOR_TO_DIGIT[bands[1]["color"]]
        D3 = COLOR_TO_DIGIT[bands[2]["color"]]
        M = COLOR_TO_MULTIPLIER[bands[3]["color"]]
        T = COLOR_TO_TOLERANCE[bands[4]["color"]]
        return {
            "status": "success",
            "num_bands": 5,
            "resistance": (100 * D1 + 10 * D2 + D3) * M,
            "tolerance": T
        }
    except KeyError:
        return None


def decode_six_band_resistor(bands: list[dict]):
    try:
        D1 = COLOR_TO_DIGIT[bands[0]["color"]]
        if D1 == 0:
            return None
        D2 = COLOR_TO_DIGIT[bands[1]["color"]]
        D3 = COLOR_TO_DIGIT[bands[2]["color"]]
        M = COLOR_TO_MULTIPLIER[bands[3]["color"]]
        T = COLOR_TO_TOLERANCE[bands[4]["color"]]
        TCR = COLOR_TO_TCR[bands[5]["color"]]
        return {
            "status": "success",
            "num_bands": 6,
            "resistance": (100 * D1 + 10 * D2 + D3) * M,
            "tolerance": T,
            "TCR": TCR
        }
    except KeyError:
        return None


def decode_bands_selector(bands: list[dict]):
    num_bands = len(bands)
    if num_bands == 3:
        return decode_three_band_resistor(bands)
    if num_bands == 4:
        return decode_four_band_resistor(bands)
    if num_bands == 5:
        return decode_five_band_resistor(bands)
    if num_bands == 6:
        return decode_six_band_resistor(bands)
    return None


def _delete_smallest_band(bands: list[dict]):
    min_idx = min(
        range(len(bands)),
        key=lambda i: bands[i]["area"]
    )
    return [
        band for i, band in enumerate(bands)
        if i != min_idx
    ]


def _choose_direction_by_centroids(
        bands: list[dict],
        ratio_threshold: float = 1.5
):
    num_bands = len(bands)
    if num_bands not in (4, 5):
        return None

    centroids = [
        band["position"] + band["length"] / 2
        for band in bands
    ]
    distances = [
        max(0, centroids[i + 1] - centroids[i])
        for i in range(num_bands - 1)
    ]
    median_distance = np.median(distances)
    min_distance = ratio_threshold * median_distance

    if distances[0] >= min_distance and distances[num_bands - 2] >= min_distance:
        if distances[0] > distances[num_bands - 2]:
            return "reverse"
        else:
            return "forward"
    if distances[0] >= min_distance:
        return "reverse"
    if distances[num_bands - 2] >= min_distance:
        return "forward"
    return None


def _choose_direction_by_widths(
        bands: list[dict],
        ratio_threshold: float = 1.5
):
    num_bands = len(bands)
    if num_bands not in (4, 5, 6):
        return None

    widths = [band["length"] for band in bands]

    if num_bands in (4, 5):
        forward_idx = num_bands - 1
        reverse_idx = 0
    else:
        # У 6-полосного резистора увеличенная полоса находится на предпоследней позиции
        forward_idx = 4
        reverse_idx = 1

    def get_width_ratio(idx):
        other_widths = np.delete(widths, idx)
        median_width = np.median(other_widths)
        if median_width <= 1e-6:
            return 0.0
        return widths[idx] / median_width

    forward_ratio = get_width_ratio(forward_idx)
    reverse_ratio = get_width_ratio(reverse_idx)
    forward_is_wide = forward_ratio >= ratio_threshold
    reverse_is_wide = reverse_ratio >= ratio_threshold

    if forward_is_wide and not reverse_is_wide:
        return "forward"
    if reverse_is_wide and not forward_is_wide:
        return "reverse"
    return None


def _choose_direction_by_end_margin(
        bands: list[dict],
        ratio_threshold: float = 1.5
):
    left_margin = bands[0]["position"]
    right_margin = 1.0 - bands[-1]["position"] - bands[-1]["length"]

    if left_margin < 0 or right_margin < 0:
        return None
    if left_margin * ratio_threshold < right_margin:
        return "forward"
    if right_margin * ratio_threshold < left_margin:
        return "reverse"
    return None


def determine_direction(bands: list[dict]):
    if len(bands) not in (3, 4, 5, 6):
        return None

    centroids_direction = _choose_direction_by_centroids(bands)
    width_direction = _choose_direction_by_widths(bands)

    directions = [
        direction
        for direction in (centroids_direction, width_direction)
        if direction is not None
    ]
    if len(set(directions)) > 1:
        return None
    if directions:
        return directions[0]

    # Этот признак имеет наименьший приоритет, т.к. отсупы
    # считаются не от границ резистора, а от границ изображения
    return _choose_direction_by_end_margin(bands)


def decode_resistor(bands: list[dict]):
    num_bands = len(bands)
    if num_bands < 3:
        return {"status": "failure"}
    if num_bands > 6:
        # (Подумать насколько корректно такое удаление полосы)
        min_area = min(
            band["area"]
            for band in bands
        )
        reduced_bands = _delete_smallest_band(bands)
        median_areas = [band["area"] for band in reduced_bands]
        if min_area < 0.4 * np.median(median_areas):
            return decode_resistor(reduced_bands)
        return {"status": "failure"}

    # Считаем возможные номиналы резистора с обоих сторон
    decode_forward = decode_bands_selector(bands)
    decode_reverse = decode_bands_selector(list(reversed(bands)))

    if decode_forward is None and decode_reverse is None:
        return {"status": "failure"}
    if decode_forward is None:
        decode_reverse["direction"] = "reverse"
        return decode_reverse
    if decode_reverse is None:
        decode_forward["direction"] = "forward"
        return decode_forward

    # Если оба направления имеют место быть, то пытаемся определить
    # корректное направление по геометрическим признакам
    direction = determine_direction(bands)
    if direction == "forward":
        decode_forward["direction"] = "forward"
        return decode_forward
    if direction == "reverse":
        decode_reverse["direction"] = "reverse"
        return decode_reverse

    # Если так и не получилось определить направление, то сдаёмся и возвращаем оба результата
    return {
        "status": "ambiguous",
        "candidates": [
            {
                **decode_forward,
                "direction": "forward"
            },
            {
                **decode_reverse,
                "direction": "reverse"
            }
        ]
    }


def main(base_path, image_name):
    base_path = Path(base_path)
    mask_path = base_path / "masks" / f"{image_name}.png"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    pca, transformed = get_main_component(mask)
    profile = get_band_profile(pca, mask, transformed)
    bands = extract_bands(profile)
    decoding = decode_resistor(bands)

    try:
        image_path = base_path / "images" / f"{image_name}.jpg"
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plot_bands(image, pca, profile, bands, decoding)
    except cv2.error:
        image_path = base_path / "images" / f"{image_name}.png"
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plot_bands(image, pca, profile, bands, decoding)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", type=str,
                        default="D:\\Datasets\\ResistorIdentity\\segmentation\\train")
    parser.add_argument("--image_name", type=str,
                        default="IMG_4513_jpeg.rf.RZ1iQ0BfzDzzSFZ2AP2z_crop_0")
    args = parser.parse_args()

    main(args.base_path, args.image_name)
