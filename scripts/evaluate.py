"""Evaluate checkpoint. Owner: Adarsh Kumar."""
import argparse, torch, torch.nn as nn
from deepforge.data import get_cifar10
from deepforge.models.cnn import resnet50
from deepforge.training import Trainer
def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoint", default="checkpoints/best.pth"); args = p.parse_args()
    model = resnet50(10); trainer = Trainer(model, torch.optim.AdamW(model.parameters()), nn.CrossEntropyLoss())
    trainer.model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=False)["model"])
    _, _, test_loader = get_cifar10(); loss, acc = trainer.evaluate(test_loader); print(f"Test loss={loss:.4f} acc={acc:.4f}")
if __name__ == "__main__": main()
