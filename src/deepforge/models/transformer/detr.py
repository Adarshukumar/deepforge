"""DETR (detection transformer, simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class DETR(nn.Module):
    def __init__(self, num_classes=20, hidden=256, nhead=8, layers=3):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.Conv2d(64,256,3,2,1,bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True))
        self.proj = nn.Conv2d(256, hidden, 1); self.query = nn.Parameter(torch.randn(1,100,hidden)*0.02)
        enc = nn.TransformerEncoderLayer(hidden, nhead, hidden*4, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        dec = nn.TransformerDecoderLayer(hidden, nhead, hidden*4, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec, layers)
        self.box = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 4), nn.Sigmoid())
        self.cls = nn.Linear(hidden, num_classes)
    def forward(self, x):
        feat = self.proj(self.backbone(x)); B,C,H,W = feat.shape
        mem = self.encoder(feat.flatten(2).transpose(1,2))
        q = self.query.expand(B,-1,-1); out = self.decoder(q, mem)
        return self.box(out), self.cls(out)
