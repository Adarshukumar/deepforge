"""Pruning. Owner: Adarsh Kumar."""
import torch
def prune_model(model, sparsity=0.5):
    for name, param in model.named_parameters():
        if "weight" in name and param.dim() >= 2:
            flat = param.data.abs().flatten(); thresh = torch.quantile(flat, sparsity)
            param.data[flat < thresh] = 0
    return model
