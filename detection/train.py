import argparse
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import SEED, TRAIN_DETECTION_PATH, VAL_DETECTION_PATH, DEVICE, seed_everything
from detection.source.dataloader import DetectionDataset, collate_fn, get_train_transform
from detection.source.model import MyFasterRCNN
from detection.source.utils import evaluate


def train(
        model, optimizer, scheduler, device,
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
    best_val_map = -1.0
    history = {
        "train_loss": [],
        "val_iou": [],
        "val_precision": [],
        "val_recall": [],
        "val_map": [],
        "val_map_50": [],
        "val_map_75": [],
        "lr": []
    }

    pbar = tqdm(range(epochs), desc="Training")
    for epoch in pbar:
        model.train()

        time_train_start = time.perf_counter()
        train_loss_sum = torch.zeros((), device=device)
        train_seen = 0

        for images, targets in train_loader:
            images = [
                image.to(device, non_blocking=True)
                for image in images
            ]
            targets = [
                {
                    key: value.to(device, non_blocking=True)
                    for key, value in target.items()
                }
                for target in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            loss.backward()
            optimizer.step()

            batch_size = len(images)
            train_loss_sum += loss.detach() * batch_size
            train_seen += batch_size

        train_loss = (train_loss_sum / train_seen).item()
        train_time = time.perf_counter() - time_train_start
        time_val_start = time.perf_counter()
        val_metrics = evaluate(model, val_loader, device)
        val_time = time.perf_counter() - time_val_start

        val_iou = val_metrics["iou"]
        val_precision = val_metrics["precision"]
        val_recall = val_metrics["recall"]
        val_map = val_metrics["map"]
        val_map_50 = val_metrics["map_50"]
        val_map_75 = val_metrics["map_75"]

        scheduler.step(val_map)

        history["train_loss"].append(train_loss)
        history["val_iou"].append(val_iou)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)
        history["val_map"].append(val_map)
        history["val_map_50"].append(val_map_50)
        history["val_map_75"].append(val_map_75)
        history["lr"].append(optimizer.param_groups[0]["lr"])

        if verbose:
            pbar.set_postfix({
                "loss": f"{train_loss:.4f}",
                "precision": f"{val_precision:.4f}",
                "recall": f"{val_recall:.4f}",
                "IoU": f"{val_iou:.4f}",
                "mAP": f"{val_map:.4f} ",
                "mAP@0.5": f"{val_map_50:.4f}",
                "mAP@0.75": f"{val_map_75:.4f}",
                "train_time": f"{train_time:.0f}s",
                "val_time": f"{val_time:.0f}s"
            })

        # Early stopping
        if val_map > best_val_map:
            best_val_map = val_map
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
                        f"best_val_map={best_val_map:.4f}"
                    )
                break

    # Model gets best weights throughout the entire training
    if save_path is not None and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
        if verbose:
            print(f"loaded best state (best_val_map={best_val_map:.4f})")

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        df_history = pd.DataFrame(history)
        df_history.index = range(1, len(df_history) + 1)
        df_history.to_csv(log_path, index_label="epoch")


def main(save_path, log_path, lr, batch_size, weight_decay, epochs, n_early_stopping):
    seed_everything(SEED)

    train_dataset = DetectionDataset(
        TRAIN_DETECTION_PATH,
        transform=get_train_transform(SEED)
    )
    val_dataset = DetectionDataset(
        VAL_DETECTION_PATH,
        transform=None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available()
    )

    model = MyFasterRCNN().to(DEVICE)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=1e-6
    )

    train(
        model, optimizer, scheduler, DEVICE,
        train_loader, val_loader, epochs,
        save_path=save_path,
        log_path=log_path,
        n_early_stopping=n_early_stopping,
        verbose=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_path", type=str, default="./checkpoints/test_detection.pth")
    parser.add_argument("--log_path", type=str, default="./log/test_detection.csv")
    parser.add_argument("--lr", type=float, default=0.0004)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--n_early_stopping", type=int, default=10)
    args = parser.parse_args()

    main(args.save_path, args.log_path, args.lr, args.batch_size,
         args.weight_decay, args.epochs, args.n_early_stopping)
