"""Time series data. Owner: Adarsh Kumar."""
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
def get_sine_wave(n=1000, seed=42):
    np.random.seed(seed); t = np.linspace(0, 20*np.pi, n); return (np.sin(t) + 0.3*np.sin(3*t) + np.random.randn(n)*0.1).astype(np.float32)
def get_stock_like(n=1000, seed=42):
    np.random.seed(seed); steps = np.random.randn(n)*0.02; return np.cumsum(steps).astype(np.float32)
class TimeSeriesDataset(Dataset):
    def __init__(self, series, window=24, horizon=1):
        self.X, self.y = [], []
        for i in range(len(series) - window - horizon + 1):
            self.X.append(series[i:i+window]); self.y.append(series[i+window:i+window+horizon])
        self.X, self.y = np.array(self.X), np.array(self.y)
    def __len__(self):
        return len(self.X)
    def __getitem__(self, i):
        return torch.tensor(self.X[i]).unsqueeze(-1), torch.tensor(self.y[i])
def get_timeseries_loader(series, window=24, batch=32):
    return DataLoader(TimeSeriesDataset(series, window), batch_size=batch, shuffle=True)
