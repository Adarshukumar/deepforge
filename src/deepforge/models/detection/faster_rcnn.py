"""Faster R-CNN (simplified RPN + ROI head). Owner: Adarsh Kumar."""
import torch, torch.nn as nn

class FasterRCNN(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.num_classes = num_classes
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.rpn = nn.Sequential(
            nn.Conv2d(256, 256, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, (4 + 2) * 9, 1),
        )
        self.roi = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),
            nn.Flatten(),
            nn.Linear(256 * 7 * 7, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.box_head = nn.Linear(1024, 4 * num_classes)
        self.cls_head = nn.Linear(1024, num_classes)

    def forward(self, x):
        feat = self.backbone(x)
        rpn_out = self.rpn(feat)
        pooled = self.roi(feat)
        return self.box_head(pooled), self.cls_head(pooled), rpn_out
