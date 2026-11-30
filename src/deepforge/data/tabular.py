"""Tabular data. Owner: Adarsh Kumar."""
import numpy as np, torch
from torch.utils.data import DataLoader, Dataset, random_split
from sklearn.datasets import make_classification
def get_synthetic_tabular(n=5000, n_features=20, n_classes=2, seed=42):
    X, y = make_classification(n_samples=n, n_features=n_features, n_informative=15, n_classes=n_classes, random_state=seed)
    return X.astype(np.float32), y.astype(np.int64)
class TabularDataset(Dataset):
    def __init__(self, X, y): self.X, self.y = torch.tensor(X), torch.tensor(y)
    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]
def get_tabular_loader(X, y, batch=64, val_ratio=0.2, seed=42):
    ds = TabularDataset(X, y); n_val = int(len(ds)*val_ratio)
    train_ds, val_ds = random_split(ds, [len(ds)-n_val, n_val], generator=torch.Generator().manual_seed(seed))
    return DataLoader(train_ds, batch_size=batch, shuffle=True), DataLoader(val_ds, batch_size=batch)
