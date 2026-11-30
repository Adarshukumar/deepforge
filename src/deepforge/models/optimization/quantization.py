"""Quantization. Owner: Adarsh Kumar."""
import torch
def quantize_model(model, backend="qnnpack"):
    torch.backends.quantized.engine = backend
    return torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
