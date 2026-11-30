"""ResNeXt (grouped convolutions). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class ResNeXtBlock(nn.Module):
    def __init__(self, in_ch, out_ch, cardinality=32, stride=1):
        super().__init__(); mid = out_ch * cardinality // 32
        self.conv1 = nn.Conv2d(in_ch, mid, 1, bias=False); self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride, 1, groups=cardinality, bias=False); self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out_ch*2, 1, bias=False); self.bn3 = nn.BatchNorm2d(out_ch*2)
        self.relu = nn.ReLU(inplace=True)
        self.down = nn.Identity() if (stride==1 and in_ch==out_ch*2) else nn.Sequential(nn.Conv2d(in_ch, out_ch*2, 1, stride, bias=False), nn.BatchNorm2d(out_ch*2))
    def forward(self, x):
        i = x; x = self.relu(self.bn1(self.conv1(x))); x = self.relu(self.bn2(self.conv2(x))); x = self.bn3(self.conv3(x)); return self.relu(x + self.down(i))
class ResNeXt(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3,2,1))
        self.l1 = nn.Sequential(ResNeXtBlock(64,64), ResNeXtBlock(128,64), ResNeXtBlock(128,64))
        self.l2 = nn.Sequential(ResNeXtBlock(128,128,32,2), ResNeXtBlock(256,128), ResNeXtBlock(256,128))
        self.l3 = nn.Sequential(ResNeXtBlock(256,256,32,2), ResNeXtBlock(512,256), ResNeXtBlock(512,256), ResNeXtBlock(512,256), ResNeXtBlock(512,256), ResNeXtBlock(512,256))
        self.l4 = nn.Sequential(ResNeXtBlock(512,512,32,2), ResNeXtBlock(1024,512), ResNeXtBlock(1024,512))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1024, num_classes))
    def forward(self, x): return self.head(self.l4(self.l3(self.l2(self.l1(self.stem(x))))))
def resnext50(num_classes=1000): return ResNeXt(num_classes)
