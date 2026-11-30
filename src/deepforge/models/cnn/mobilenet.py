"""MobileNetV2 (inverted residuals). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class InvertedResidual(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand):
        super().__init__(); hidden = in_ch * expand
        self.use_res = (stride == 1 and in_ch == out_ch)
        layers = []
        if expand != 1: layers += [nn.Conv2d(in_ch, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)]
        layers += [nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True), nn.Conv2d(hidden, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch)]
        self.net = nn.Sequential(*layers)
    def forward(self, x): return x + self.net(x) if self.use_res else self.net(x)
class MobileNetV2(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU6(inplace=True))
        cfgs = [(16,1,1,1),(24,2,6,1),(24,1,6,1),(32,2,6,1),(32,1,6,1),(32,1,6,1),(64,2,6,1),(64,1,6,1),(64,1,6,1),(64,1,6,1),(96,1,6,1),(96,1,6,1),(96,1,6,1),(160,2,6,1),(160,1,6,1),(160,1,6,1),(320,1,6,1)]
        layers, in_ch = [], 32
        for out_ch, stride, expand, _ in cfgs:
            layers.append(InvertedResidual(in_ch, out_ch, stride, expand)); in_ch = out_ch
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Conv2d(in_ch, 1280, 1, bias=False), nn.BatchNorm2d(1280), nn.ReLU6(inplace=True), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1280, num_classes))
    def forward(self, x): return self.head(self.features(self.stem(x)))
def mobilenet_v2(num_classes=1000): return MobileNetV2(num_classes)
