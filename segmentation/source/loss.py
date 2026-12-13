import torch
import torch.nn as nn
import torch.nn.functional as F

from config import NUM_SEGMENTATION_CLASSES


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        return loss.mean()


class DiceLoss(nn.Module):
    def __init__(
            self,
            num_classes: int = NUM_SEGMENTATION_CLASSES,
            include_background: bool = False,
            smooth: float = 1.0
    ):
        super().__init__()
        self.num_classes = num_classes
        self.include_background = include_background
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(
            targets,
            num_classes=self.num_classes
        ).permute(0, 3, 1, 2).to(dtype=probs.dtype)

        if not self.include_background:
            probs = probs[:, 1:]
            targets_one_hot = targets_one_hot[:, 1:]

        intersection = (probs * targets_one_hot).sum(dim=(0, 2, 3))
        denominator = (probs + targets_one_hot).sum(dim=(0, 2, 3))
        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)

        # Ignore classes absent from the current batch targets
        present_classes = targets_one_hot.sum(dim=(0, 2, 3)) > 0

        if not present_classes.any():
            return logits.sum() * 0.0

        return 1.0 - dice[present_classes].mean()


class CombinedLoss(nn.Module):
    def __init__(
            self,
            num_classes: int = NUM_SEGMENTATION_CLASSES,
            dice_weight: float = 0.5,
            focal_weight: float = 0.5,
            gamma: float = 2.0
    ):
        super().__init__()

        self.dice_weight = dice_weight
        self.focal_weight = focal_weight
        self.dice_loss = DiceLoss(
            num_classes=num_classes,
            include_background=False
        )
        self.focal_loss = FocalLoss(gamma=gamma)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dice = self.dice_loss(logits, targets)
        focal = self.focal_loss(logits, targets)
        return self.dice_weight * dice + self.focal_weight * focal
