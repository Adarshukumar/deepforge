"""Panoptic segmentation head. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class PanopticHead(nn.Module):
    def __init__(self, in_ch=256, num_classes=21):
        super().__init__(); self.sem = nn.Conv2d(in_ch, num_classes, 1); self.center = nn.Conv2d(in_ch, 1, 1); self.offset = nn.Conv2d(in_ch, 2, 1)
    def forward(self, x): return self.sem(x), self.center(x), self.offset(x)
