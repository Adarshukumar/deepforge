"""Checkpointing. Owner: Adarsh Kumar."""
import torch
def save_checkpoint(model, path, metric=None):
    torch.save({"model": model.state_dict(), "metric": metric}, path)
def load_checkpoint(model, path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state.get("model", state)); return model
