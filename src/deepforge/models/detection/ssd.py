"""SSD detector (simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class SSD(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__(); self.num_classes = num_classes
        self.backbone = nn.Sequential(nn.Conv2d(3,64,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(64,64,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(128,128,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128,256,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(256,256,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(256,512,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(512,512,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2))
        self.extra = nn.Sequential(nn.Conv2d(512,256,3,2,1), nn.ReLU(inplace=True), nn.Conv2d(256,256,3,2,1), nn.ReLU(inplace=True))
        self.loc = nn.Conv2d(256, 4*4, 3, 1, 1); self.conf = nn.Conv2d(256, num_classes*4, 3, 1, 1)
    def forward(self, x):
        x = self.backbone(x); x = self.extra(x)
        return self.loc(x).view(x.size(0), -1, 4), self.conf(x).view(x.size(0), -1, self.num_classes)
