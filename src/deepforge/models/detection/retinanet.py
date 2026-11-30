"""RetinaNet (focal loss detector, simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class RetinaNet(nn.Module):
    def __init__(self, num_classes=20):
        super().__init__(); self.num_classes = num_classes
        self.backbone = nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64,256,3,2,1,bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.Conv2d(256,512,3,2,1,bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True))
        self.cls = nn.Sequential(nn.Conv2d(512,256,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(256, num_classes*9, 3,1,1))
        self.box = nn.Sequential(nn.Conv2d(512,256,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(256, 4*9, 3,1,1))
    def forward(self, x):
        f = self.backbone(x); return self.cls(f).view(x.size(0), -1, self.num_classes), self.box(f).view(x.size(0), -1, 4)
def focal_loss(pred, target, alpha=0.25, gamma=2.0):
    ce = nn.functional.cross_entropy(pred, target, reduction="none")
    pt = torch.exp(-ce); return (alpha * (1-pt)**gamma * ce).mean()
