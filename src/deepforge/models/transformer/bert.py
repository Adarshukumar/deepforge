"""BERT-style encoder classifier. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class BertClassifier(nn.Module):
    def __init__(self, vocab_size=30522, num_classes=2, hidden=768, layers=12, heads=12):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden); self.pos = nn.Embedding(512, hidden)
        enc = nn.TransformerEncoderLayer(hidden, heads, hidden*4, batch_first=True, dropout=0.1)
        self.encoder = nn.TransformerEncoder(enc, layers); self.pooler = nn.Linear(hidden, hidden)
        self.classifier = nn.Linear(hidden, num_classes)
    def forward(self, input_ids, attention_mask=None):
        pos = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.embed(input_ids) + self.pos(pos)
        x = self.encoder(x, src_key_padding_mask=(attention_mask==0) if attention_mask is not None else None)
        return self.classifier(torch.tanh(self.pooler(x[:,0])))
