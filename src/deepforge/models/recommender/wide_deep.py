"""Wide & Deep recommender. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class WideDeep(nn.Module):
    def __init__(self, num_users, num_items, dim=32):
        super().__init__(); self.u = nn.Embedding(num_users, dim); self.i = nn.Embedding(num_items, dim)
        self.wide = nn.Linear(dim*2, 1)
        self.deep = nn.Sequential(nn.Linear(dim*2, 128), nn.ReLU(), nn.Linear(128, 1))
    def forward(self, u, i):
        x = torch.cat([self.u(u), self.i(i)], 1); return (self.wide(x) + self.deep(x)).squeeze(1)
