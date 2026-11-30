"""ShuffleNetV2. Owner: Adarsh Kumar."""
import torch, torch.nn as nn

class ShuffleBlock(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.stride = stride
        if stride == 2:
            self.main = nn.Sequential(
                nn.Conv2d(in_ch, out_ch // 2, 1),
                nn.BatchNorm2d(out_ch // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch // 2, out_ch // 2, 3, 2, 1,
                    groups=out_ch // 2,
                ),
                nn.BatchNorm2d(out_ch // 2),
                nn.Conv2d(out_ch // 2, out_ch // 2, 1),
                nn.BatchNorm2d(out_ch // 2),
                nn.ReLU(inplace=True),
            )
            self.short = nn.Sequential(
                nn.Conv2d(in_ch, in_ch, 3, 2, 1, groups=in_ch),
                nn.BatchNorm2d(in_ch),
                nn.Conv2d(in_ch, out_ch // 2, 1),
                nn.BatchNorm2d(out_ch // 2),
                nn.ReLU(inplace=True),
            )
        else:
            self.main = nn.Sequential(
                nn.Conv2d(in_ch // 2, out_ch // 2, 1),
                nn.BatchNorm2d(out_ch // 2),
                nn.Conv2d(
                    out_ch // 2, out_ch // 2, 3, 1, 1,
                    groups=out_ch // 2,
                ),
                nn.BatchNorm2d(out_ch // 2),
                nn.Conv2d(out_ch // 2, out_ch // 2, 1),
                nn.BatchNorm2d(out_ch // 2),
            )
            self.short = nn.Identity()

    def forward(self, x):
        if self.stride == 2:
            out = torch.cat([self.main(x), self.short(x)], 1)
        else:
            x1, x2 = x.chunk(2, 1)
            out = torch.cat([x1, self.main(x2)], 1)
        batch, channels, height, width = out.shape
        return (
            out.reshape(batch, 2, channels // 2, height, width)
            .transpose(1, 2)
            .contiguous()
            .reshape(batch, channels, height, width)
        )


class ShuffleNetV2(nn.Module):
    def __init__(self, num_classes=1000):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )
        self.s1 = nn.Sequential(
            ShuffleBlock(24, 116, 2),
            ShuffleBlock(116, 116),
            ShuffleBlock(116, 116),
            ShuffleBlock(116, 116),
        )
        self.s2 = nn.Sequential(
            ShuffleBlock(116, 232, 2),
            ShuffleBlock(232, 232),
            ShuffleBlock(232, 232),
            ShuffleBlock(232, 232),
        )
        self.s3 = nn.Sequential(
            ShuffleBlock(232, 464, 2),
            ShuffleBlock(464, 464),
            ShuffleBlock(464, 464),
            ShuffleBlock(464, 464),
        )
        self.head = nn.Sequential(
            nn.Conv2d(464, 1024, 1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        return self.head(self.s3(self.s2(self.s1(self.stem(x)))))


def shufflenet_v2(num_classes=1000):
    return ShuffleNetV2(num_classes)
