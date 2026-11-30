"""DenseNet. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class DenseBlock(nn.Module):
    def __init__(self, in_ch, growth=32, layers=4):
        super().__init__(); self.layers = nn.ModuleList()
        ch = in_ch
        for _ in range(layers):
            self.layers.append(nn.Sequential(nn.BatchNorm2d(ch), nn.ReLU(inplace=True), nn.Conv2d(ch, growth*4, 1, bias=False), nn.BatchNorm2d(growth*4), nn.ReLU(inplace=True), nn.Conv2d(growth*4, growth, 3, 1, 1, bias=False)))
            ch += growth
        self.out_ch = ch
    def forward(self, x):
        for layer in self.layers: x = torch.cat([x, layer(x)], dim=1)
        return x
class Transition(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__(); self.net = nn.Sequential(nn.BatchNorm2d(in_ch), nn.ReLU(inplace=True), nn.Conv2d(in_ch, out_ch, 1, bias=False), nn.AvgPool2d(2))
    def forward(self, x): return self.net(x)
class DenseNet(nn.Module):
    def __init__(self, num_classes=1000, growth=32):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 7, 2, 3, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1))
        self.d1 = DenseBlock(64, growth, 6); self.t1 = Transition(self.d1.out_ch, self.d1.out_ch//2)
        self.d2 = DenseBlock(self.d1.out_ch//2, growth, 12); self.t2 = Transition(self.d2.out_ch, self.d2.out_ch//2)
        self.d3 = DenseBlock(self.d2.out_ch//2, growth, 24); self.t3 = Transition(self.d3.out_ch, self.d3.out_ch//2)
        self.d4 = DenseBlock(self.d3.out_ch//2, growth, 16)
        self.head = nn.Sequential(nn.BatchNorm2d(self.d4.out_ch), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(self.d4.out_ch, num_classes))
    def forward(self, x):
        x = self.stem(x); x = self.t1(self.d1(x)); x = self.t2(self.d2(x)); x = self.t3(self.d3(x)); x = self.d4(x); return self.head(x)
def densenet121(num_classes=1000): return DenseNet(num_classes)
