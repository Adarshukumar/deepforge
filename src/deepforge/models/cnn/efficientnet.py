"""EfficientNet (MBConv + SE). Owner: Adarsh Kumar."""
import torch, torch.nn as nn

class MBConv(nn.Module):
    def __init__(self, in_ch, out_ch, stride, expand_ratio):
        super().__init__()
        hidden = int(in_ch * expand_ratio)
        layers = []
        if expand_ratio != 1:
            layers += [
                nn.Conv2d(in_ch, hidden, 1, bias=False),
                nn.BatchNorm2d(hidden),
                nn.SiLU(inplace=True),
            ]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        ]
        self.expand_depthwise = nn.Sequential(*layers)
        layers = [
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hidden, max(8, hidden // 4), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(8, hidden // 4), hidden, 1),
            nn.Sigmoid(),
        ]
        self.se = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.use_res = stride == 1 and in_ch == out_ch

    def forward(self, x):
        identity = x
        out = self.expand_depthwise(x)
        out = self.proj(out * self.se(out))
        return out + identity if self.use_res else out


class EfficientNet(nn.Module):
    def __init__(self, width_mult=1.0, depth_mult=1.0, num_classes=1000):
        super().__init__()

        def c(ch):
            return max(8, int(ch * width_mult))

        self.stem = nn.Sequential(
            nn.Conv2d(3, c(32), 3, 2, 1, bias=False),
            nn.BatchNorm2d(c(32)),
            nn.SiLU(inplace=True),
        )
        stages = [
            (32, 16, 1, 1, 1), (16, 24, 2, 6, 1),
            (24, 24, 1, 6, 1), (24, 40, 2, 6, 1),
            (40, 40, 1, 6, 1), (40, 80, 3, 6, 1),
            (80, 80, 1, 6, 1), (80, 112, 2, 6, 1),
            (112, 112, 1, 6, 1), (112, 192, 2, 6, 1),
            (192, 192, 1, 6, 1), (192, 320, 1, 6, 1),
        ]
        layers, in_ch = [], c(32)
        for out_ch, _, stride, expand, _ in stages:
            layers.append(MBConv(in_ch, c(out_ch), stride, expand))
            in_ch = c(out_ch)
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, c(1280), 1, bias=False),
            nn.BatchNorm2d(c(1280)),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(c(1280), num_classes),
        )

    def forward(self, x):
        return self.head(self.features(self.stem(x)))


def efficientnet_b0(num_classes=1000):
    return EfficientNet(1.0, 1.0, num_classes)


def efficientnet_b3(num_classes=1000):
    return EfficientNet(1.2, 1.4, num_classes)
