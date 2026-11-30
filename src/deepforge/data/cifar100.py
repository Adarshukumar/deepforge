"""CIFAR-100 loader. Owner: Adarsh Kumar."""
from torchvision import datasets
from torch.utils.data import DataLoader
from .vision import get_transforms
def get_cifar100(root="data", batch=64):
    train = datasets.CIFAR100(root, train=True, download=True, transform=get_transforms(True,32))
    test = datasets.CIFAR100(root, train=False, download=True, transform=get_transforms(False,32))
    return DataLoader(train, batch_size=batch, shuffle=True), DataLoader(test, batch_size=batch)
