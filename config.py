import random
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_PATH = Path("D:/Datasets/ResistorIdentity")
TRAIN_DETECTION_PATH = DATASET_PATH / "detection" / "train"
VAL_DETECTION_PATH = DATASET_PATH / "detection" / "valid"
TEST_DETECTION_PATH = DATASET_PATH / "detection" / "test"
TRAIN_SEGMENTATION_PATH = DATASET_PATH / "segmentation" / "train"
TEST_SEGMENTATION_PATH = DATASET_PATH / "segmentation" / "val"

# Class '0' - background
# Class '1' - resistor
NUM_DETECTION_CLASSES = 2

SEGMENTATION_CLASSES = {
    0: "background",
    1: "black",
    2: "blue",
    3: "brown",
    4: "gold",
    5: "green",
    6: "grey",
    7: "orange",
    8: "violet",
    9: "red",
    10: "silver",
    11: "white",
    12: "yellow"
}
NUM_SEGMENTATION_CLASSES = len(SEGMENTATION_CLASSES)

SEGMENTATION_PALETTE = np.array([
    (255, 205, 210),  # 0:  background (розовенький~)
    (0, 0, 0),        # 1:  black
    (0, 74, 173),     # 2:  blue
    (94, 56, 49),     # 3:  brown
    (235, 191, 124),  # 4:  gold
    (0, 191, 99),     # 5:  green
    (88, 90, 89),     # 6:  grey
    (255, 145, 77),   # 7:  orange
    (94, 23, 235),    # 8:  violet
    (228, 50, 50),    # 9:  red
    (205, 205, 205),  # 10: silver
    (255, 255, 255),  # 11: white
    (244, 203, 36),   # 12: yellow
], dtype=np.uint8)
