import segmentation_models_pytorch as smp
import torch.nn as nn

from config import NUM_SEGMENTATION_CLASSES


class MyUNetPlusPlus(nn.Module):
    def __init__(self, num_classes=NUM_SEGMENTATION_CLASSES):
        super().__init__()

        self.model = smp.UnetPlusPlus(
            encoder_name="timm-efficientnet-b2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=num_classes,
            activation=None
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    model = MyUNetPlusPlus()
    for module in model.modules():
        print(module)
