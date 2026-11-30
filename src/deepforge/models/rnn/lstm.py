"""LSTM classifier. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class LSTMClassifier(nn.Module):
    def __init__(self, input_size=10, hidden=128, num_layers=2, num_classes=10):
        super().__init__(); self.lstm = nn.LSTM(input_size, hidden, num_layers, batch_first=True, dropout=0.3 if num_layers>1 else 0)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, num_classes))
    def forward(self, x):
        out,_ = self.lstm(x); return self.fc(out[:,-1])
