"""Train segmentation. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from deepforge.models.segmentation import UNet
def main():
    model = UNet(3, 21); print(f"U-Net parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("Train with PASCAL VOC / Cityscapes masks.")
if __name__ == "__main__": main()
