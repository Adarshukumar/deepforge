"""Universal Trainer. Owner: Adarsh Kumar."""
from __future__ import annotations
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from .checkpoint import save_checkpoint
from .early_stopping import EarlyStopping
class Trainer:
    def __init__(self, model, optimizer, criterion, device="auto", checkpoint_dir="checkpoints", use_amp=True):
        self.model = model; self.optimizer = optimizer; self.criterion = criterion
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
        self.model.to(self.device); self.dir = Path(checkpoint_dir); self.dir.mkdir(parents=True, exist_ok=True)
        self.use_amp = use_amp and self.device=="cuda"; self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.best = 0.0
    def train_epoch(self, loader):
        self.model.train(); total = 0.0
        for x, y in tqdm(loader, desc="train", leave=False):
            x, y = x.to(self.device), y.to(self.device); self.optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=self.use_amp): loss = self.criterion(self.model(x), y)
            self.scaler.scale(loss).backward(); self.scaler.step(self.optimizer); self.scaler.update(); total += loss.item()*len(x)
        return total/len(loader.dataset)
    @torch.no_grad()
    def evaluate(self, loader):
        self.model.eval(); total, correct, n = 0.0, 0, 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device); logits = self.model(x)
            total += self.criterion(logits, y).item()*len(x); correct += (logits.argmax(1)==y).sum().item(); n += len(x)
        return total/n, correct/n
    def fit(self, train_loader, val_loader, epochs=10, patience=3):
        es = EarlyStopping(patience)
        for epoch in range(1, epochs+1):
            tl = self.train_epoch(train_loader); vl, va = self.evaluate(val_loader)
            print(f"Epoch {epoch:02d} | train={tl:.4f} val={vl:.4f} acc={va:.4f}")
            if va > self.best: self.best = va; save_checkpoint(self.model, str(self.dir/"best.pth"), va)
            if es(va): print("Early stopping."); break
        return self.best
