"""Optimization. Owner: Adarsh Kumar."""
from .pruning import prune_model
from .distillation import distill
from .quantization import quantize_model
__all__ = ["prune_model","distill","quantize_model"]
