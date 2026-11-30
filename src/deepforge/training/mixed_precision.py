"""Mixed precision helpers. Owner: Adarsh Kumar."""
import torch
def autocast(enabled=True): return torch.amp.autocast("cuda", enabled=enabled)
def get_scaler(enabled=True): return torch.amp.GradScaler("cuda", enabled=enabled)
