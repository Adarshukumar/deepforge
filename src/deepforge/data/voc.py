"""PASCAL VOC loader. Owner: Adarsh Kumar."""
from torchvision import datasets
def get_voc(root="data/voc", year="2012", train=True, transforms=None):
    return datasets.VOCDetection(root, year, image_set="train" if train else "val", download=False, transform=transforms)
