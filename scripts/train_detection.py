"""Train detector. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from deepforge.models.detection import YOLO
from deepforge.data import get_cifar10
def main():
    model = YOLO(10); opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    print("Detector ready. Train with your annotated dataset (VOC/COCO format).")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
if __name__ == "__main__": main()
