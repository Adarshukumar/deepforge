"""Fashion-MNIST loader. Owner: Adarsh Kumar."""
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
def get_fashion_mnist(root="data", batch=64):
    train = datasets.FashionMNIST(root, train=True, download=True, transform=transforms.ToTensor())
    test = datasets.FashionMNIST(root, train=False, download=True, transform=transforms.ToTensor())
    return DataLoader(train, batch_size=batch, shuffle=True), DataLoader(test, batch_size=batch)
