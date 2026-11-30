"""Vision Transformer. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch=16, in_ch=3, dim=768):
        super().__init__(); self.proj = nn.Conv2d(in_ch, dim, patch, patch); self.num_patches = (img_size//patch)**2
    def forward(self, x): return self.proj(x).flatten(2).transpose(1,2)
class MHA(nn.Module):
    def __init__(self, dim, heads=12):
        super().__init__(); self.heads, self.head_dim = heads, dim//heads
        self.qkv = nn.Linear(dim, dim*3); self.proj = nn.Linear(dim, dim)
    def forward(self, x):
        B,N,C = x.shape
        qkv = self.qkv(x).reshape(B,N,3,self.heads,self.head_dim).permute(2,0,3,1,4)
        q,k,v = qkv[0],qkv[1],qkv[2]
        attn = (q @ k.transpose(-2,-1)) * (self.head_dim**-0.5); attn = attn.softmax(-1)
        return self.proj((attn @ v).transpose(1,2).reshape(B,N,C))
class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__(); self.n1 = nn.LayerNorm(dim); self.attn = MHA(dim, heads); self.n2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Linear(dim*4, dim))
    def forward(self, x): x = x + self.attn(self.n1(x)); return x + self.mlp(self.n2(x))
class VisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch=16, num_classes=1000, dim=768, depth=12, heads=12):
        super().__init__(); self.patch_embed = PatchEmbed(img_size, patch, 3, dim)
        self.cls = nn.Parameter(torch.zeros(1,1,dim)); self.pos = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches+1, dim))
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim); self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos, std=0.02); nn.init.trunc_normal_(self.cls, std=0.02)
    def forward(self, x):
        x = self.patch_embed(x); x = torch.cat([self.cls.expand(x.shape[0],-1,-1), x], 1); x = x + self.pos
        return self.head(self.norm(self.blocks(x))[:,0])
def vit_small(num_classes=1000): return VisionTransformer(dim=384, depth=12, heads=6, num_classes=num_classes)
def vit_base(num_classes=1000): return VisionTransformer(dim=768, depth=12, heads=12, num_classes=num_classes)
