"""Neural forecasters. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden=128, horizon=1):
        super().__init__(); self.lstm = nn.LSTM(input_size, hidden, 2, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, horizon)
    def forward(self, x):
        out,_ = self.lstm(x); return self.fc(out[:,-1])
class TransformerForecaster(nn.Module):
    def __init__(self, input_size=1, d_model=128, horizon=1, nhead=4, layers=3):
        super().__init__(); self.proj = nn.Linear(input_size, d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, d_model*4, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers); self.fc = nn.Linear(d_model, horizon)
    def forward(self, x): return self.fc(self.enc(self.proj(x))[:,-1])
