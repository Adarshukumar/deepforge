"""ResNet. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Identity() if (stride==1 and in_ch==out_ch) else nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm2d(out_ch))
    def forward(self, x):
        identity = x; out = self.relu(self.bn1(self.conv1(x))); out = self.bn2(self.conv2(out)); out += self.downsample(identity); return self.relu(out)
class Bottleneck(nn.Module):
    expansion = 4
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 1, bias=False); self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride, 1, bias=False); self.bn2 = nn.BatchNorm2d(out_ch)
        self.conv3 = nn.Conv2d(out_ch, out_ch*4, 1, bias=False); self.bn3 = nn.BatchNorm2d(out_ch*4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = nn.Identity() if (stride==1 and in_ch==out_ch*4) else nn.Sequential(nn.Conv2d(in_ch, out_ch*4, 1, stride, bias=False), nn.BatchNorm2d(out_ch*4))
    def forward(self, x):
        identity = x; out = self.relu(self.bn1(self.conv1(x))); out = self.relu(self.bn2(self.conv2(out))); out = self.bn3(self.conv3(out)); out += self.downsample(identity); return self.relu(out)
class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000):
        super().__init__(); self.in_ch = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False); self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True); self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make(block, 64, layers[0]); self.layer2 = self._make(block, 128, layers[1], 2)
        self.layer3 = self._make(block, 256, layers[2], 2); self.layer4 = self._make(block, 512, layers[3], 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1,1)); self.fc = nn.Linear(512*block.expansion, num_classes)
    def _make(self, block, out_ch, blocks, stride=1):
        layers = [block(self.in_ch, out_ch, stride)]; self.in_ch = out_ch*block.expansion
        for _ in range(1, blocks): layers.append(block(self.in_ch, out_ch))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x))); x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x); x = self.layer3(x); x = self.layer4(x)
        return self.fc(torch.flatten(self.avgpool(x), 1))
def resnet18(num_classes=1000): return ResNet(BasicBlock, [2,2,2,2], num_classes)
def resnet34(num_classes=1000): return ResNet(BasicBlock, [3,4,6,3], num_classes)
def resnet50(num_classes=1000): return ResNet(Bottleneck, [3,4,6,3], num_classes)
