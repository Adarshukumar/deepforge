"""N-BEATS forecaster. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class NBEATSBlock(nn.Module):
    def __init__(self, input_size, horizon, hidden=256):
        super().__init__(); self.fc = nn.Sequential(nn.Linear(input_size, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, horizon))
    def forward(self, x): return self.fc(x)
class NBEATS(nn.Module):
    def __init__(self, input_size=24, horizon=1, stacks=3):
        super().__init__(); self.blocks = nn.ModuleList([NBEATSBlock(input_size, horizon) for _ in range(stacks)])
    def forward(self, x):
        out = 0
        for b in self.blocks: out = out + b(x)
        return out
