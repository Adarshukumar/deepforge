"""CelebA loader. Owner: Adarsh Kumar."""
from torchvision import datasets
def get_celeba(root="data", train=True, transforms=None):
    return datasets.CelebA(root, split="train" if train else "valid", download=False, transform=transforms)
