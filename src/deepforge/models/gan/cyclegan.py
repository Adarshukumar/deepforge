"""CycleGAN (two generators + two discriminators). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from .pix2pix import Pix2PixGenerator, Pix2PixDiscriminator
class CycleGAN(nn.Module):
    def __init__(self, channels=3):
        super().__init__(); self.G_XY, self.G_YX = Pix2PixGenerator(channels, channels), Pix2PixGenerator(channels, channels)
        self.D_X, self.D_Y = Pix2PixDiscriminator(channels*2), Pix2PixDiscriminator(channels*2)
    def forward(self, x, y):
        fake_y = self.G_XY(x); fake_x = self.G_YX(y)
        rec_x = self.G_YX(fake_y); rec_y = self.G_XY(fake_x)
        return fake_y, fake_x, rec_x, rec_y
