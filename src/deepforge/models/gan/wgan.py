"""WGAN-GP (simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from .dcgan import Generator, Discriminator
class WGAN(nn.Module):
    def __init__(self, latent=100, channels=3):
        super().__init__(); self.G = Generator(latent, channels); self.D = Discriminator(channels)
        # remove sigmoid for critic
        self.D.net = nn.Sequential(*list(self.D.net.children())[:-1])
    def forward(self, z): return self.G(z)
