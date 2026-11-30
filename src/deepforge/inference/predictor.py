"""Predictor. Owner: Adarsh Kumar."""
from pathlib import Path
import torch, torch.nn as nn
from PIL import Image
from ..data.vision import get_transforms
class Predictor:
    def __init__(self, model, checkpoint=None, class_names=None, device="auto"):
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
        self.model = model.to(self.device).eval()
        if checkpoint and Path(checkpoint).exists():
            state = torch.load(checkpoint, map_location=self.device, weights_only=False); self.model.load_state_dict(state.get("model", state))
        self.class_names = class_names or []; self.transform = get_transforms(False)
    @torch.no_grad()
    def predict_image(self, image, top_k=5):
        x = self.transform(image).unsqueeze(0).to(self.device); probs = torch.softmax(self.model(x), 1)[0]
        vals, idx = probs.topk(top_k)
        return [{"label": self.class_names[i] if self.class_names else str(i), "confidence": float(v)} for v,i in zip(vals, idx)]
    def predict_path(self, path, top_k=5): return self.predict_image(Image.open(path).convert("RGB"), top_k)
