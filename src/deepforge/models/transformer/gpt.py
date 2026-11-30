"""GPT-style decoder (language model). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class GPT(nn.Module):
    def __init__(self, vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768):
        super().__init__(); self.block_size = block_size
        self.tok = nn.Embedding(vocab_size, n_embd); self.pos = nn.Embedding(block_size, n_embd)
        dec = nn.TransformerEncoderLayer(n_embd, n_head, n_embd*4, batch_first=True, dropout=0.1)
        self.blocks = nn.TransformerEncoder(dec, n_layer); self.ln = nn.LayerNorm(n_embd); self.head = nn.Linear(n_embd, vocab_size, bias=False)
        self.head.weight = self.tok.weight
    def forward(self, idx, targets=None):
        B,T = idx.shape; pos = torch.arange(T, device=idx.device).unsqueeze(0)
        x = self.tok(idx) + self.pos(pos)
        mask = torch.triu(torch.ones(T,T,device=idx.device), diagonal=1).bool()
        x = self.blocks(x, mask=mask); logits = self.head(self.ln(x))
        loss = nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss
    @torch.no_grad()
    def generate(self, idx, max_new=50):
        for _ in range(max_new):
            idx = idx[:, -self.block_size:]; logits,_ = self(idx)
            nxt = torch.multinomial(torch.softmax(logits[:,-1]/0.8, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
