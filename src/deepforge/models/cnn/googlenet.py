"""GoogLeNet (Inception). Owner: Adarsh Kumar."""
import torch, torch.nn as nn

class Inception(nn.Module):
    def __init__(self, in_ch, c1, c2, c3, c4):
        super().__init__()
        self.p1 = nn.Conv2d(in_ch, c1, 1)
        self.p2 = nn.Sequential(
            nn.Conv2d(in_ch, c2, 1),
            nn.Conv2d(c2, c2, 3, 1, 1),
        )
        self.p3 = nn.Sequential(
            nn.Conv2d(in_ch, c3, 1),
            nn.Conv2d(c3, c3, 5, 1, 2),
        )
        self.p4 = nn.Sequential(
            nn.MaxPool2d(3, 1, 1),
            nn.Conv2d(in_ch, c4, 1),
        )

    def forward(self, x):
        return torch.cat(
            [self.p1(x), self.p2(x), self.p3(x), self.p4(x)],
            dim=1,
        )


def googlenet(num_classes=1000):
    return nn.Sequential(
        nn.Conv2d(3, 64, 7, 2, 3),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(3, 2, 1),
        nn.Conv2d(64, 64, 1),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 192, 3, 1, 1),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(3, 2, 1),
        Inception(192, 64, 96, 128, 32),
        Inception(320, 128, 128, 192, 64),
        nn.MaxPool2d(3, 2, 1),
        Inception(512, 192, 96, 208, 64),
        Inception(560, 160, 112, 224, 64),
        Inception(560, 128, 128, 256, 64),
        Inception(576, 112, 144, 288, 64),
        Inception(608, 160, 176, 320, 64),
        nn.MaxPool2d(3, 2, 1),
        Inception(720, 256, 160, 320, 128),
        Inception(864, 256, 160, 320, 128),
        Inception(864, 384, 192, 384, 128),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Dropout(0.4),
        nn.Linear(1088, num_classes),
    )
