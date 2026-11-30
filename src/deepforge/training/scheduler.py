"""LR schedulers. Owner: Adarsh Kumar."""
import torch
def get_scheduler(optimizer, name="cosine", epochs=10):
    if name == "cosine": return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "step": return torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs//3, gamma=0.5)
    if name == "plateau": return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=2)
    return None
