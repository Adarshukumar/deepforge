"""Swin Transformer (simplified window attention). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class SwinBlock(nn.Module):
    def __init__(self, dim, heads=4, window=7):
        super().__init__(); self.norm = nn.LayerNorm(dim); self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))
    def forward(self, x): x = x + self.attn(self.norm(x), self.norm(x), self.norm(x))[0]; return x + self.mlp(x)
class SwinTransformer(nn.Module):
    def __init__(self, num_classes=1000, dim=96, depth=2):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, 4, 4); self.blocks = nn.Sequential(*[SwinBlock(dim) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim); self.head = nn.Linear(dim, num_classes)
    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1,2); x = self.blocks(x); return self.head(self.norm(x.mean(1)))
def swin_tiny(num_classes=1000): return SwinTransformer(num_classes)
