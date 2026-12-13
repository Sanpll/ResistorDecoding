import argparse
from pathlib import Path

import cv2
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import patheffects as path_effects
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA

from config import NUM_SEGMENTATION_CLASSES, SEGMENTATION_PALETTE, SEGMENTATION_CLASSES


def get_main_component(
        mask: np.ndarray,
        background_id: int = 0
):
    # Получаем координаты всех цветовых полосок
    ys, xs = np.where(mask != background_id)
    points = np.column_stack((xs, ys))

    # Применяем PCA
    pca = PCA(n_components=2)
    transformed = pca.fit_transform(points)

    # Приводим направление главной компоненты к единому виду
    component = pca.components_[0]
    dominant_axis = np.argmax(np.abs(component))
    if component[dominant_axis] < 0:
        pca.components_[0] *= -1
        transformed[:, 0] *= -1

    return pca, transformed


def _get_crop_projection_bounds(
        pca: PCA,
        image_shape: tuple[int, int]
):
    height, width = image_shape[:2]
    cx, cy = pca.mean_
    vx, vy = pca.components_[0]
    intersections = []
    eps = 1e-9

    # Находим пересечения главной компоненты с вертикальными границами изображения
    if abs(vx) > eps:
        for x in (0, width - 1):
            t = (x - cx) / vx
            y = cy + t * vy
            if -eps <= y <= height - 1 + eps:
                intersections.append(t)
    # Находим пересечения главной компоненты с горизонтальными границами изображения
    if abs(vy) > eps:
        for y in (0, height - 1):
            t = (y - cy) / vy
            x = cx + t * vx
            if -eps <= x <= width - 1 + eps:
                intersections.append(t)
    if len(intersections) < 2:
        raise ValueError("PCA axis does not cross the image.")

    # Возвращаем границы изображения в новых координатах
    return min(intersections), max(intersections)


def get_band_profile(
        pca: PCA,
        mask: np.ndarray,
        transformed: np.ndarray,
        num_bins: int = 200,
        sigma: float = 2.5,
        background_id: int = 0,
        num_classes: int = NUM_SEGMENTATION_CLASSES
):
    ys, xs = np.where(mask != background_id)
    labels = mask[ys, xs].astype(np.int32)

    # Получаем границы изображения на главной компоненте
    s = transformed[:, 0]
    s_min, s_max = _get_crop_projection_bounds(pca, mask.shape)

    # Делим проекцию на num_bins равных интервалов
    bin_edges = np.linspace(s_min, s_max, num_bins + 1)
    # Отображаем каждое значение из s в свой интервал
    bin_indices = np.searchsorted(bin_edges, s, side="right") - 1
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)
    # Для каждого интервала считаем кол-во классов, которые в них опадают
    raw_counts = np.zeros((num_bins, num_classes), dtype=np.int32)
    np.add.at(raw_counts, (bin_indices, labels), 1)

    # Сглаживаем полученные значения отдельно для каждого класса,
    # чтобы учитывать кол-во пикселей из соседних интервалов
    smoothed_counts = raw_counts.astype(np.float64)
    if sigma > 0:
        smoothed_counts = gaussian_filter1d(
            smoothed_counts,
            sigma=sigma,
            axis=0,
            mode="constant"
        )

    # Если есть интервалы, в которых нет цветных пикселей, то запоминаем их
    # и считаем, что такие интервалы - промежутки между цветными полосами
    empty_bins = raw_counts.sum(axis=1) == 0
    smoothed_counts[empty_bins] = 0

    # Считаем самый частовтречаемый класс для каждого интервала (кроме фона)
    class_ids = np.array([
        class_id for class_id in range(num_classes)
        if class_id != background_id
    ])
    foreground_counts = smoothed_counts[:, class_ids]
    best_indices = foreground_counts.argmax(axis=1)
    dominant_classes = class_ids[best_indices]
    dominant_classes[empty_bins] = background_id

    return {
        "bin_edges": bin_edges,
        "raw_counts": raw_counts,
        "dominant_classes": dominant_classes
    }


def extract_bands(
        profile: dict,
        min_band_bins: int = 4,
        min_band_area: int = 40,
        background_id: int = 0
):
    dominant = profile["dominant_classes"]
    bin_edges = profile["bin_edges"]
    raw_counts = profile["raw_counts"]

    s_min = bin_edges[0]
    image_length = bin_edges[-1] - s_min
    if image_length <= 0:
        raise ValueError("Invalid crop projection length.")

    # Формируем индексы, в которых меняется класс интервала
    boundaries = np.flatnonzero(np.r_[True, dominant[1:] != dominant[:-1], True])

    bands = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        # Если полоса состоит только из фона, то она игнорируется
        class_id = dominant[start]
        if class_id == background_id:
            continue
        # Если полоса занимает слишком мало последовательных интервалов, то она игнорируется
        band_bins = end - start
        if band_bins < min_band_bins:
            continue
        # Если сумма пикселей этого класса в полосе меньше минимальной, то она игнорируется
        area = int(raw_counts[start:end, class_id].sum())
        if area < min_band_area:
            continue

        s_start = bin_edges[start]
        s_end = bin_edges[end]
        position = (s_start - s_min) / image_length
        length = (s_end - s_start) / image_length

        bands.append({
            "class_id": class_id,
            "color": SEGMENTATION_CLASSES[class_id],
            "position": position,
            "length": length,
            "area": area
        })

    return bands


def _format_resistance(resistance: float):
    if resistance >= 1_000_000:
        return f"{resistance / 1_000_000:g} MΩ"
    if resistance >= 1_000:
        return f"{resistance / 1_000:g} kΩ"
    return f"{resistance:g} Ω"


def plot_bands(
        image: np.ndarray,
        pca: PCA,
        profile: dict,
        bands: list[dict],
        decoding: dict = None,
        save_path: str | Path = None
):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(image)

    s_min = profile["bin_edges"][0]
    crop_length = profile["bin_edges"][-1] - s_min
    center = pca.mean_
    direction_main = pca.components_[0]

    # Отображаем главную компоненту
    plt.axline(
        center,
        center + direction_main,
        color="white",
        linewidth=4
    )

    for idx, band in enumerate(bands):
        # Получаем границы полосы в PCA-координатах
        s_start = s_min + band["position"] * crop_length
        s_end = s_min + (band["position"] + band["length"]) * crop_length

        # Обратно переходим в исходные координаты
        point_start = center + s_start * direction_main
        point_end = center + s_end * direction_main

        # Получаем цвет полосы
        color = np.asarray(
            SEGMENTATION_PALETTE[band["class_id"]],
            dtype=np.float64
        )
        if color.max() > 1:
            color /= 255.0

        # Отображаем цветовую полосу
        ax.plot(
            [point_start[0], point_end[0]],
            [point_start[1], point_end[1]],
            color=color,
            linewidth=10,
            solid_capstyle="butt"
        )
        center_point = (point_start + point_end) / 2
        text = ax.text(
            center_point[0],
            center_point[1] - 10,
            str(SEGMENTATION_CLASSES[band["class_id"]]),
            color="white",
            fontsize=12,
            ha="center"
        )
        text.set_path_effects([path_effects.withStroke(linewidth=2, foreground='black')])

    if decoding is None:
        ax.axis("off")
        plt.tight_layout()
        plt.show()
    else:
        status = decoding.get("status")

        if status == "success":
            resistance = _format_resistance(decoding["resistance"])
            tolerance = decoding["tolerance"]
            result_text = f"{resistance} ±{tolerance:g}%"
            if decoding.get("TCR") is not None:
                result_text += f"\nTCR: {decoding['TCR']} ppm/K"
        elif status == "ambiguous":
            result_text = "Ambiguous:\n"
            for candidate in decoding["candidates"]:
                resistance = _format_resistance(candidate["resistance"])
                tolerance = candidate["tolerance"]
                result_text += f"{resistance} ±{tolerance:g}%\n"
        else:
            result_text = "Nominal could not be decoded"

        ax.text(
            0.02,
            0.98,
            result_text,
            transform=ax.transAxes,
            verticalalignment="top",
            color="white",
            fontsize=12,
            bbox=dict(facecolor="black", alpha=0.75)
        )

        ax.axis("off")
        plt.tight_layout()
        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                save_path,
                dpi=150,
                bbox_inches="tight",
                pad_inches=0.05
            )
            plt.close(fig)
        else:
            plt.show()


def main(base_path, image_name):
    base_path = Path(base_path)
    mask_path = base_path / "masks" / f"{image_name}.png"
    mask = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)

    pca, transformed = get_main_component(mask)
    profile = get_band_profile(pca, mask, transformed)
    bands = extract_bands(profile)

    try:
        image_path = base_path / "images" / f"{image_name}.jpg"
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plot_bands(image, pca, profile, bands)
    except cv2.error:
        image_path = base_path / "images" / f"{image_name}.png"
        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        plot_bands(image, pca, profile, bands)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", type=str,
                        default="D:\\Datasets\\ResistorIdentity\\segmentation\\train")
    parser.add_argument("--image_name", type=str,
                        default="5B-1R-T1-9_jpg.rf.et9432b2eFkdHGvenHil")
    args = parser.parse_args()

    main(args.base_path, args.image_name)