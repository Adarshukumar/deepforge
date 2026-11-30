"""Gradient utilities. Owner: Adarsh Kumar."""
import torch
def clip_grad(model, max_norm=1.0): return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
def get_grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None: total += p.grad.norm().item()**2
    return total**0.5
