"""Grad-CAM. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval(); self.layer = target_layer; self.grads = None; self.acts = None
        target_layer.register_forward_hook(lambda m,i,o: setattr(self, "acts", o))
        target_layer.register_backward_hook(lambda m,g,gi: setattr(self, "grads", gi[0]))
    def __call__(self, x, class_idx=None):
        out = self.model(x); loss = out[0, class_idx if class_idx is not None else int(out.argmax())]
        self.model.zero_grad(); loss.backward()
        weights = self.grads.mean(dim=(2,3), keepdim=True)
        cam = (weights * self.acts).sum(1, keepdim=True); cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        return cam.squeeze(0).squeeze(0).detach()
