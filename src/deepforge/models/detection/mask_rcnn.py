"""Mask R-CNN (simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from .faster_rcnn import FasterRCNN
class MaskRCNN(FasterRCNN):
    def __init__(self, num_classes=21):
        super().__init__(num_classes)
        self.mask = nn.Sequential(nn.Conv2d(256,256,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(256, num_classes*28*28, 1))
    def forward(self, x):
        box, cls, rpn = super().forward(x)
        feat = self.backbone(x); mask = self.mask(feat)
        return box, cls, mask, rpn
