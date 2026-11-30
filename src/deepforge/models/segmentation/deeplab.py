"""DeepLabV3 with ASPP. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch=256):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, 1, 6, dilation=6, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, 1, 12, dilation=12, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)),
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, 1, 18, dilation=18, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)),
        ])
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
        self.proj = nn.Sequential(nn.Conv2d(out_ch*5, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True), nn.Dropout(0.5))
    def forward(self, x):
        size = x.shape[2:]
        outs = [b(x) for b in self.branches] + [nn.functional.interpolate(self.pool(x), size=size, mode='bilinear', align_corners=False)]
        return self.proj(torch.cat(outs, 1))
class DeepLabV3(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3,2,1),
            nn.Conv2d(64,256,3,1,1,bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256,512,3,1,1,bias=False), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512,1024,3,1,1,bias=False), nn.BatchNorm2d(1024), nn.ReLU(inplace=True))
        self.aspp = ASPP(1024); self.classifier = nn.Conv2d(256, num_classes, 1)
    def forward(self, x): return self.classifier(self.aspp(self.backbone(x)))
