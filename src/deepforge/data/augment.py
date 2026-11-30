"""Augmentation pipelines. Owner: Adarsh Kumar."""
from torchvision import transforms
def get_augmentation_pipeline(img_size=224, strength="medium"):
    if strength == "light":
        return transforms.Compose([transforms.RandomHorizontalFlip(), transforms.ToTensor()])
    if strength == "heavy":
        return transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.RandomHorizontalFlip(), transforms.RandomRotation(30), transforms.ColorJitter(0.4,0.4,0.4,0.1), transforms.RandomAffine(0, translate=(0.1,0.1)), transforms.ToTensor(), transforms.RandomErasing(p=0.25)])
    return transforms.Compose([transforms.RandomResizedCrop(img_size), transforms.RandomHorizontalFlip(), transforms.RandomRotation(15), transforms.ColorJitter(0.2,0.2,0.2,0.05), transforms.ToTensor()])
