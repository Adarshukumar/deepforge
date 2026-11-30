"""Video dataset (synthetic clips). Owner: Adarsh Kumar."""
import torch
from torch.utils.data import DataLoader, Dataset
class VideoDataset(Dataset):
    def __init__(self, n=500, n_classes=10, frames=16, seed=42):
        torch.manual_seed(seed); self.X = torch.randn(n, 3, frames, 64, 64); self.y = torch.randint(0, n_classes, (n,))
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]
def get_video_loader(batch=16): return DataLoader(VideoDataset(), batch_size=batch, shuffle=True)
