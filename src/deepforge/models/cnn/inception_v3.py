"""InceptionV3. Owner: Adarsh Kumar."""
import torch, torch.nn as nn

class InceptionA(nn.Module):
    def __init__(self, in_ch, c1, c2, c3, c4):
        super().__init__()
        self.b1 = nn.Conv2d(in_ch, c1, 1)
        self.b2 = nn.Sequential(
            nn.Conv2d(in_ch, c2, 1),
            nn.Conv2d(c2, c2, 3, 1, 1),
        )
        self.b3 = nn.Sequential(
            nn.Conv2d(in_ch, c3, 1),
            nn.Conv2d(c3, c3, 5, 1, 2),
        )
        self.b4 = nn.Sequential(
            nn.MaxPool2d(3, 1, 1),
            nn.Conv2d(in_ch, c4, 1),
        )

    def forward(self, x):
        return torch.cat(
            [self.b1(x), self.b2(x), self.b3(x), self.b4(x)],
            1,
        )


class InceptionV3(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, 2, 0),
            nn.Conv2d(32, 32, 3, 1, 0),
            nn.Conv2d(32, 64, 3, 1, 1),
            nn.MaxPool2d(3, 2, 1),
            InceptionA(64, 64, 96, 128, 32),
            InceptionA(320, 128, 128, 192, 64),
            InceptionA(512, 128, 128, 192, 64),
            nn.MaxPool2d(3, 2, 1),
            InceptionA(512, 192, 96, 208, 64),
            InceptionA(560, 160, 112, 224, 64),
            InceptionA(560, 160, 112, 224, 64),
            InceptionA(560, 160, 112, 224, 64),
            InceptionA(560, 160, 112, 224, 64),
            nn.MaxPool2d(3, 2, 1),
            InceptionA(560, 192, 128, 256, 128),
            InceptionA(704, 192, 160, 320, 128),
            InceptionA(800, 256, 192, 384, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(960, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def inception_v3(num_classes=1000):
    return InceptionV3(num_classes)
