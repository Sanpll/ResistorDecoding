import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from config import SEED, DEVICE, TRAIN_SEGMENTATION_PATH, NUM_SEGMENTATION_CLASSES, seed_everything
from segmentation.source.dataloader import SegmentationDataset, get_train_transform, \
    get_val_transform
from segmentation.source.loss import CombinedLoss
from segmentation.source.model import MyUNetPlusPlus
from segmentation.source.utils import evaluate


def train(
        model, criterion, optimizer, scheduler, device,
        train_loader, val_loader, epochs,
        log_path: Path | str,
        save_path: Path | str,
        n_early_stopping: int = 7,
        verbose: bool = True
):
    if log_path is not None:
        log_path = Path(log_path)
    if save_path is not None:
        save_path = Path(save_path)

    epochs_no_improve = 0
    best_val_miou = -1.0
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_miou": [],
        "val_mean_dice": [],
        "val_pixel_accuracy": [],
        "lr": []
    }

    pbar = tqdm(range(epochs), desc="Training")
    for epoch in pbar:
        model.train()

        time_train_start = time.perf_counter()
        train_loss_sum = torch.zeros((), device=device)
        train_seen = 0

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, dtype=torch.long, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            batch_size = len(images)
            train_loss_sum += loss.detach() * batch_size
            train_seen += batch_size

        train_loss = (train_loss_sum / train_seen).item()
        train_time = time.perf_counter() - time_train_start

        time_val_start = time.perf_counter()
        val_metrics = evaluate(model, val_loader, device, criterion)
        val_time = time.perf_counter() - time_val_start

        val_miou = val_metrics["miou"]
        val_mean_dice = val_metrics["mean_dice"]
        val_pixel_accuracy = val_metrics["pixel_accuracy"]

        scheduler.step(val_miou)

        history["train_loss"].append(train_loss)
        history["val_miou"].append(val_miou)
        history["val_mean_dice"].append(val_mean_dice)
        history["val_pixel_accuracy"].append(val_pixel_accuracy)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if verbose:
            pbar.set_postfix({
                "loss": f"{train_loss:.4f}",
                "mIoU": f"{val_miou:.4f}",
                "Dice": f"{val_mean_dice:.4f}",
                "pixel_acc": f"{val_pixel_accuracy:.4f}",
                "train_time": f"{train_time:.0f}s",
                "val_time": f"{val_time:.0f}s"
            })

        # Early stopping
        if val_miou > best_val_miou:
            best_val_miou = val_miou
            epochs_no_improve = 0
            if save_path is not None:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), save_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= n_early_stopping:
                if verbose:
                    print(
                        f"early stop on epoch {epoch + 1}, "
                        f"best_val_miou={best_val_miou:.4f}"
                    )
                break

    # Модель получает лучшие веса за всё обучение
    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        if verbose:
            print(f"loaded best state (best_val_miou={best_val_miou:.4f})")

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        df_history = pd.DataFrame(history)
        df_history.index = range(1, len(df_history) + 1)
        df_history.to_csv(log_path, index_label="epoch")


def main(save_path, log_path, image_size, lr, batch_size, weight_decay, epochs, n_early_stopping):
    seed_everything(SEED)

    full_train_dataset = SegmentationDataset(
        TRAIN_SEGMENTATION_PATH,
        transform=get_train_transform(image_size)
    )
    full_val_dataset = SegmentationDataset(
        TRAIN_SEGMENTATION_PATH,
        transform=get_val_transform(image_size)
    )

    indices = np.arange(len(full_train_dataset))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=SEED,
        shuffle=True
    )

    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available()
    )

    model = MyUNetPlusPlus(num_classes=NUM_SEGMENTATION_CLASSES).to(DEVICE)
    criterion = CombinedLoss(num_classes=NUM_SEGMENTATION_CLASSES)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=5e-7
    )

    train(
        model, criterion, optimizer, scheduler, DEVICE,
        train_loader, val_loader, epochs,
        save_path=save_path,
        log_path=log_path,
        n_early_stopping=n_early_stopping,
        verbose=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", type=str, default="./checkpoints/segmentation.pth")
    parser.add_argument("--log_path", type=str, default="./log/segmentation.csv")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--n_early_stopping", type=int, default=10)
    args = parser.parse_args()

    main(
        args.save_path, args.log_path, args.image_size,
        args.lr, args.batch_size, args.weight_decay,
        args.epochs, args.n_early_stopping
    )
