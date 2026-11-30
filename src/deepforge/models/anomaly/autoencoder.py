"""Autoencoder anomaly detector. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class Autoencoder(nn.Module):
    def __init__(self, input_dim=784, latent=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(input_dim, 256), nn.ReLU(), nn.Linear(256, latent), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(latent, 256), nn.ReLU(), nn.Linear(256, input_dim), nn.Sigmoid())
    def forward(self, x): return self.dec(self.enc(x))
    def anomaly_score(self, x):
        with torch.no_grad(): return ((x - self.forward(x))**2).mean(1)
