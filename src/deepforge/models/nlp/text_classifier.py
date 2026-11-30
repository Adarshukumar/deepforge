"""Text classification (TextCNN + fastText-style). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class TextCNN(nn.Module):
    def __init__(self, vocab=30000, embed=200, num_classes=10):
        super().__init__(); self.embed = nn.Embedding(vocab, embed, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed, 256, k, padding=k//2) for k in (2,3,4,5)])
        self.drop = nn.Dropout(0.5); self.fc = nn.Linear(256*4, num_classes)
    def forward(self, x):
        x = self.embed(x).transpose(1,2)
        feats = [torch.relu(c(x)).max(2).values for c in self.convs]
        return self.fc(self.drop(torch.cat(feats, 1)))
