from torch import nn

from torchvision.models import ResNet18_Weights
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FasterRCNN

from config import NUM_DETECTION_CLASSES


class MyFasterRCNN(nn.Module):
    def __init__(
            self,
            num_classes=NUM_DETECTION_CLASSES,
            min_fasterrcnn_size=640,
            max_fasterrcnn_size=960
    ):
        super().__init__()

        backbone = resnet_fpn_backbone(
            backbone_name='resnet18',
            weights=ResNet18_Weights.DEFAULT,
            trainable_layers=1
        )
        self.model = FasterRCNN(
            backbone=backbone,
            num_classes=num_classes,
            min_size=min_fasterrcnn_size,
            max_size=max_fasterrcnn_size,
            box_nms_thresh=0.25
        )

    def forward(self, images, targets=None):
        return self.model(images, targets)


if __name__ == "__main__":
    model = MyFasterRCNN()
    for module in model.modules():
        print(module)
