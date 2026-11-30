"""Sentiment analysis models. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class SentimentLSTM(nn.Module):
    def __init__(self, vocab=20000, embed=128, hidden=128, num_classes=2):
        super().__init__(); self.embed = nn.Embedding(vocab, embed, padding_idx=0)
        self.lstm = nn.LSTM(embed, hidden, batch_first=True, bidirectional=True)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden*2, num_classes))
    def forward(self, x, lengths=None):
        x = self.embed(x); out,_ = self.lstm(x); return self.fc(out[:,-1])
class SentimentCNN(nn.Module):
    def __init__(self, vocab=20000, embed=128, num_classes=2):
        super().__init__(); self.embed = nn.Embedding(vocab, embed, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embed, 128, k, padding=k//2) for k in (3,4,5)])
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(128*3, num_classes))
    def forward(self, x):
        x = self.embed(x).transpose(1,2)
        feats = [torch.relu(c(x)).max(2).values for c in self.convs]
        return self.fc(torch.cat(feats, 1))
