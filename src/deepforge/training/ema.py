"""Exponential Moving Average. Owner: Adarsh Kumar."""
import torch, copy
class EMA:
    def __init__(self, model, decay=0.999): self.decay = decay; self.shadow = copy.deepcopy(model).eval()
    @torch.no_grad()
    def update(self, model):
        for s, m in zip(self.shadow.parameters(), model.parameters()): s.data.mul_(self.decay).add_(m.data, alpha=1-self.decay)
    def apply(self, model): model.load_state_dict(self.shadow.state_dict())
