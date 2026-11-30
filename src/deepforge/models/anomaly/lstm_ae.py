"""LSTM autoencoder for sequences. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class LSTMAutoencoder(nn.Module):
    def __init__(self, input_size=10, hidden=64, latent=32):
        super().__init__()
        self.enc = nn.LSTM(input_size, hidden, batch_first=True); self.dec = nn.LSTM(latent, hidden, batch_first=True)
        self.out = nn.Linear(hidden, input_size)
    def forward(self, x):
        _, (h,_) = self.enc(x); z = h[-1].unsqueeze(1).repeat(x.size(1),1,1).transpose(0,1)
        out,_ = self.dec(z); return self.out(out)
