"""Profile model. Owner: Adarsh Kumar."""
import torch
from deepforge.models.cnn import resnet50
from deepforge.utils import count_parameters, get_model_size_mb
m = resnet50(10); print(f"Params: {count_parameters(m):,} | Size: {get_model_size_mb(m):.1f} MB")
