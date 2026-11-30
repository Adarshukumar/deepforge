"""DeepFM. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class DeepFM(nn.Module):
    def __init__(self, num_features, dim=16):
        super().__init__(); self.emb = nn.Embedding(num_features, dim)
        self.deep = nn.Sequential(nn.Linear(dim*4, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(self, x):
        e = self.emb(x); fm = 0.5*((e.sum(1)**2) - (e**2).sum(1)).sum(1)
        return fm + self.deep(e.view(x.size(0), -1)).squeeze(1)
