"""FCN segmentation. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class FCN(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3,64,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(64,64,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(128,128,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128,256,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(256,256,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(256,256,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(256,512,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(512,512,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(512,512,3,1,1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(512,512,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(512,512,3,1,1), nn.ReLU(inplace=True), nn.Conv2d(512,512,3,1,1), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(nn.Conv2d(512,4096,7,1,3), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Conv2d(4096,4096,1), nn.ReLU(inplace=True), nn.Dropout(0.5), nn.Conv2d(4096,num_classes,1))
        self.up = nn.ConvTranspose2d(num_classes, num_classes, 16, 8, 4)
    def forward(self, x):
        x = self.features(x); x = self.classifier(x); return self.up(x)
