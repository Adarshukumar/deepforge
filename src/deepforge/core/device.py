"""Device helper. Owner: Adarsh Kumar."""
import torch
def get_device(prefer: str = "auto") -> str:
    if prefer != "auto":
        return prefer
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
