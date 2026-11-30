"""AlexNet. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
def alexnet(num_classes=1000):
    return nn.Sequential(
        nn.Conv2d(3,64,11,4,2), nn.ReLU(inplace=True), nn.MaxPool2d(3,2),
        nn.Conv2d(64,192,5,1,2), nn.ReLU(inplace=True), nn.MaxPool2d(3,2),
        nn.Conv2d(192,384,3,1,1), nn.ReLU(inplace=True),
        nn.Conv2d(384,384,3,1,1), nn.ReLU(inplace=True),
        nn.Conv2d(384,256,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(3,2),
        nn.AdaptiveAvgPool2d((6,6)), nn.Flatten(),
        nn.Linear(256*6*6,4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096,4096), nn.ReLU(inplace=True), nn.Dropout(0.5),
        nn.Linear(4096,num_classes))
