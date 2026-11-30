"""Action recognizer (CNN+LSTM). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class ActionRecognizer(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.cnn = nn.Sequential(nn.Conv2d(3,32,3,1,1), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(32,64,3,1,1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.lstm = nn.LSTM(64, 128, batch_first=True); self.fc = nn.Linear(128, num_classes)
    def forward(self, x):
        B,T,C,H,W = x.shape; feats = self.cnn(x.view(B*T,C,H,W)).view(B,T,-1)
        out,_ = self.lstm(feats); return self.fc(out[:,-1])
