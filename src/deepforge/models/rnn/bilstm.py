"""Bidirectional LSTM. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class BiLSTM(nn.Module):
    def __init__(self, input_size=10, hidden=128, num_classes=10):
        super().__init__(); self.lstm = nn.LSTM(input_size, hidden, 2, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden*2, num_classes))
    def forward(self, x):
        out,_ = self.lstm(x); return self.fc(out[:,-1])
