"""Video classifier (3D CNN). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class VideoCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(3,32,(3,3,3),1,1), nn.BatchNorm3d(32), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(32,64,(3,3,3),1,1), nn.BatchNorm3d(64), nn.ReLU(), nn.MaxPool3d(2),
            nn.Conv3d(64,128,(3,3,3),1,1), nn.BatchNorm3d(128), nn.ReLU(), nn.AdaptiveAvgPool3d(1), nn.Flatten(), nn.Linear(128, num_classes))
    def forward(self, x): return self.net(x)
