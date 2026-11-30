"""Train GAN. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from deepforge.models.gan import DCGAN
def main():
    gan = DCGAN(); print(f"Generator params: {sum(p.numel() for p in gan.G.parameters()):,}")
    print("Train on CIFAR-10 / CelebA. Alternating G/D updates in training loop.")
if __name__ == "__main__": main()
