"""Neural Collaborative Filtering. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class NeuralCF(nn.Module):
    def __init__(self, num_users, num_items, dim=32):
        super().__init__(); self.u = nn.Embedding(num_users, dim); self.i = nn.Embedding(num_items, dim)
        self.net = nn.Sequential(nn.Linear(dim*2, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, u, i): return self.net(torch.cat([self.u(u), self.i(i)], 1)).squeeze(1)
