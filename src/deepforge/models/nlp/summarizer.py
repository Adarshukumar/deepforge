"""Extractive summarizer. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class Summarizer(nn.Module):
    def __init__(self, vocab=30000, hidden=256):
        super().__init__(); self.embed = nn.Embedding(vocab, hidden)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True, bidirectional=True)
        self.score = nn.Linear(hidden*2, 1)
    def forward(self, x):
        out,_ = self.lstm(self.embed(x)); return self.score(out).squeeze(-1)
