"""Audio dataset (synthetic spectrograms). Owner: Adarsh Kumar."""
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset
class AudioDataset(Dataset):
    def __init__(self, n=1000, n_classes=10, seed=42):
        np.random.seed(seed); self.X = torch.randn(n, 1, 64, 64); self.y = torch.randint(0, n_classes, (n,))
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]
def get_audio_loader(batch=32): return DataLoader(AudioDataset(), batch_size=batch, shuffle=True)
