"""Train classifier. Owner: Adarsh Kumar. Usage: python scripts/train_classification.py --config configs/resnet50.yaml"""
import argparse, torch, torch.nn as nn, yaml
from deepforge.data import get_cifar10
from deepforge.models.cnn import resnet18, resnet34, resnet50, efficientnet_b0, densenet121, mobilenet_v2
from deepforge.training import Trainer
MODELS = {"resnet18":resnet18,"resnet34":resnet34,"resnet50":resnet50,"efficientnet_b0":efficientnet_b0,"densenet121":densenet121,"mobilenet_v2":mobilenet_v2}
def main():
    p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/resnet50.yaml"); args = p.parse_args()
    cfg = yaml.safe_load(open(args.config))
    model = MODELS[cfg["model"]](num_classes=cfg.get("num_classes",10))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr",3e-4), weight_decay=cfg.get("weight_decay",0.05))
    train_loader, val_loader, _ = get_cifar10(batch=cfg.get("batch_size",64))
    best = Trainer(model, opt, nn.CrossEntropyLoss(label_smoothing=0.1)).fit(train_loader, val_loader, epochs=cfg.get("epochs",10))
    print(f"Best val accuracy: {best:.4f}")
if __name__ == "__main__": main()
