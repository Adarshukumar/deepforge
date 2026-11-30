"""StyleGAN (simplified style mixing). Owner: Adarsh Kumar."""
import torch, torch.nn as nn

class StyleGAN(nn.Module):
    def __init__(self, latent=512, channels=3):
        super().__init__()
        self.mapping = nn.Sequential(
            nn.Linear(latent, latent),
            nn.ReLU(),
            nn.Linear(latent, latent),
        )
        self.synth = nn.Sequential(
            nn.ConvTranspose2d(latent, 256, 4, 1, 0),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, channels, 4, 2, 1),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.synth(self.mapping(z).view(-1, z.size(1), 1, 1))
