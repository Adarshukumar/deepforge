"""VGG16. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
def vgg16(num_classes=1000):
    cfg = [64,64,'M',128,128,'M',256,256,256,'M',512,512,512,'M',512,512,512,'M']
    layers, in_ch = [], 3
    for v in cfg:
        if v == 'M': layers.append(nn.MaxPool2d(2))
        else: layers += [nn.Conv2d(in_ch, v, 3, 1, 1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]; in_ch = v
    return nn.Sequential(*(layers + [nn.AdaptiveAvgPool2d((7,7)), nn.Flatten(), nn.Linear(512*7*7, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(4096, 4096), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Linear(4096, num_classes)]))
