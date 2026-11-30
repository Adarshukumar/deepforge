"""Helpers. Owner: Adarsh Kumar."""
def count_parameters(model): return sum(p.numel() for p in model.parameters() if p.requires_grad)
def get_model_size_mb(model): return count_parameters(model)*4/1024/1024
