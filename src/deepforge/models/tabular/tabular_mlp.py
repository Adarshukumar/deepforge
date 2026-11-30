"""Tabular MLP. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class TabularMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2, hidden=128):
        super().__init__(); self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.3), nn.Linear(hidden, num_classes))
    def forward(self, x): return self.net(x)
