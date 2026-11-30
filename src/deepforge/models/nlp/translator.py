"""Seq2Seq translator (Transformer). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class Translator(nn.Module):
    def __init__(self, src_vocab=30000, tgt_vocab=30000, hidden=256, nhead=8, layers=3):
        super().__init__()
        self.src = nn.Embedding(src_vocab, hidden); self.tgt = nn.Embedding(tgt_vocab, hidden)
        self.transformer = nn.Transformer(hidden, nhead, layers, layers, hidden*4, dropout=0.1, batch_first=True)
        self.out = nn.Linear(hidden, tgt_vocab)
    def forward(self, src, tgt_in):
        mask = nn.Transformer.generate_square_subsequent_mask(tgt_in.size(1))
        h = self.transformer(self.src(src), self.tgt(tgt_in), tgt_mask=mask)
        return self.out(h)
