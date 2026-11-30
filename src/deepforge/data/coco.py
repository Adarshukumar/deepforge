"""COCO dataset loader. Owner: Adarsh Kumar."""
from torchvision import datasets
def get_coco(root="data/coco", train=True, transforms=None):
    return datasets.CocoDetection(root, "annotations/instances_train2017.json" if train else "annotations/instances_val2017.json", transforms=transforms)
