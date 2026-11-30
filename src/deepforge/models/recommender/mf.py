"""Matrix Factorization. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class MatrixFactorization(nn.Module):
    def __init__(self, num_users, num_items, dim=32):
        super().__init__(); self.u = nn.Embedding(num_users, dim); self.i = nn.Embedding(num_items, dim)
        self.ub = nn.Embedding(num_users, 1); self.ib = nn.Embedding(num_items, 1)
    def forward(self, u, i): return (self.u(u)*self.i(i)).sum(1) + self.ub(u).squeeze(1) + self.ib(i).squeeze(1)
