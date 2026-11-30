"""Question Answering (span extraction). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class QA(nn.Module):
    def __init__(self, vocab=30000, hidden=256):
        super().__init__(); self.embed = nn.Embedding(vocab, hidden); self.pos = nn.Embedding(512, hidden)
        enc = nn.TransformerEncoderLayer(hidden, 8, hidden*4, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, 4); self.start = nn.Linear(hidden, 1); self.end = nn.Linear(hidden, 1)
    def forward(self, x):
        pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
        h = self.enc(self.embed(x)+self.pos(pos)); return self.start(h).squeeze(-1), self.end(h).squeeze(-1)
