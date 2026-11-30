"""Denoising Diffusion (DDPM simplified). Owner: Adarsh Kumar."""
import math, torch, torch.nn as nn
class DiffusionUNet(nn.Module):
    def __init__(self, in_ch=3, base=64):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(base, base*4), nn.SiLU(), nn.Linear(base*4, base*4))
        self.down1 = nn.Conv2d(in_ch, base, 3, 1, 1); self.down2 = nn.Conv2d(base, base*2, 3, 2, 1)
        self.down3 = nn.Conv2d(base*2, base*4, 3, 2, 1); self.mid = nn.Conv2d(base*4, base*4, 3, 1, 1)
        self.up3 = nn.ConvTranspose2d(base*4, base*2, 4, 2, 1); self.up2 = nn.ConvTranspose2d(base*2, base, 4, 2, 1)
        self.out = nn.Conv2d(base, in_ch, 3, 1, 1)
    def forward(self, x, t):
        emb = torch.sin(t.float().unsqueeze(1) * torch.exp(torch.arange(0,64,2).float().to(x.device) * -math.log(10000)/64))
        h = self.down1(x); h = self.down2(h); h = self.down3(h); h = self.mid(h)
        h = self.up3(h); h = self.up2(h); return self.out(h)
class DiffusionModel(nn.Module):
    def __init__(self, timesteps=1000):
        super().__init__(); self.timesteps = timesteps; self.unet = DiffusionUNet()
        self.betas = torch.linspace(1e-4, 0.02, timesteps); self.alphas = 1-self.betas; self.acp = torch.cumprod(self.alphas, 0)
    def forward(self, x, t): return self.unet(x, t)
    def q_sample(self, x0, t, noise=None):
        noise = noise or torch.randn_like(x0); acp = self.acp.to(x0.device)[t].view(-1,1,1,1)
        return torch.sqrt(acp)*x0 + torch.sqrt(1-acp)*noise, noise
