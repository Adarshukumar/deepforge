"""SqueezeNet (fire modules). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class Fire(nn.Module):
    def __init__(self, in_ch, squeeze, expand):
        super().__init__(); self.squeeze = nn.Conv2d(in_ch, squeeze, 1); self.expand1 = nn.Conv2d(squeeze, expand, 1); self.expand3 = nn.Conv2d(squeeze, expand, 3, 1, 1)
    def forward(self, x):
        x = torch.relu(self.squeeze(x)); return torch.cat([self.expand1(x), self.expand3(x)], 1)
def squeezenet(num_classes=1000):
    return nn.Sequential(nn.Conv2d(3,96,7,2,0), nn.ReLU(inplace=True), nn.MaxPool2d(3,2,1),
        Fire(96,16,64), Fire(128,16,64), Fire(128,32,128), nn.MaxPool2d(3,2,1),
        Fire(256,32,128), Fire(256,48,192), Fire(384,48,192), Fire(384,64,256), nn.MaxPool2d(3,2,1),
        Fire(512,64,256), nn.Conv2d(512, num_classes, 1), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1), nn.Flatten())
