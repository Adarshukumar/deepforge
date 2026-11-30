"""Quantization. Owner: Adarsh Kumar."""
import torch
def quantize_dynamic(model):
    return torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
