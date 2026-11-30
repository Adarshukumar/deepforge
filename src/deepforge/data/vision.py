"""Vision datasets. Owner: Adarsh Kumar."""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
def get_transforms(train=True, img_size=224):
    if train:
        return transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.RandomHorizontalFlip(), transforms.RandomRotation(15), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
    return transforms.Compose([transforms.Resize((img_size,img_size)), transforms.ToTensor(), transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])])
def _split(ds, batch, val_ratio=0.1, seed=42):
    n_val = int(len(ds)*val_ratio)
    train_ds, val_ds = random_split(ds, [len(ds)-n_val, n_val], generator=torch.Generator().manual_seed(seed))
    return DataLoader(train_ds, batch_size=batch, shuffle=True), DataLoader(val_ds, batch_size=batch)
def get_cifar10(root="data", batch=64, val_ratio=0.1):
    full = datasets.CIFAR10(root, train=True, download=True, transform=get_transforms(True,32))
    train_loader, val_loader = _split(full, batch, val_ratio)
    test = datasets.CIFAR10(root, train=False, download=True, transform=get_transforms(False,32))
    return train_loader, val_loader, DataLoader(test, batch_size=batch)
def get_mnist(root="data", batch=64, val_ratio=0.1):
    full = datasets.MNIST(root, train=True, download=True, transform=transforms.ToTensor())
    train_loader, val_loader = _split(full, batch, val_ratio)
    test = datasets.MNIST(root, train=False, download=True, transform=transforms.ToTensor())
    return train_loader, val_loader, DataLoader(test, batch_size=batch)
def get_imagenet(root="data", batch=64, val_ratio=0.1):
    full = datasets.ImageNet(root, split="train", download=False, transform=get_transforms(True))
    train_loader, val_loader = _split(full, batch, val_ratio)
    test = datasets.ImageNet(root, split="val", download=False, transform=get_transforms(False))
    return train_loader, val_loader, DataLoader(test, batch_size=batch)
