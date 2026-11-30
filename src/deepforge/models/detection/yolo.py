"""YOLO-style detector. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class YOLO(nn.Module):
    def __init__(self, num_classes=20):
        super().__init__(); self.num_classes = num_classes
        self.backbone = nn.Sequential(nn.Conv2d(3,32,3,1,1), nn.BatchNorm2d(32), nn.LeakyReLU(0.1),
            nn.Conv2d(32,64,3,2,1), nn.BatchNorm2d(64), nn.LeakyReLU(0.1),
            nn.Conv2d(64,128,3,1,1), nn.BatchNorm2d(128), nn.LeakyReLU(0.1),
            nn.Conv2d(128,256,3,2,1), nn.BatchNorm2d(256), nn.LeakyReLU(0.1),
            nn.Conv2d(256,512,3,1,1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1),
            nn.Conv2d(512,1024,3,2,1), nn.BatchNorm2d(1024), nn.LeakyReLU(0.1))
        self.head = nn.Sequential(nn.Conv2d(1024,512,3,1,1), nn.BatchNorm2d(512), nn.LeakyReLU(0.1), nn.Conv2d(512, 5+num_classes, 1))
    def forward(self, x): return self.head(self.backbone(x)).permute(0,2,3,1)
    def decode(self, pred, conf_thresh=0.5):
        # pred: (B, H, W, 5+C) -> list of boxes per image
        B,H,W,_ = pred.shape; results = []
        for b in range(B):
            boxes = []
            for i in range(H):
                for j in range(W):
                    obj = torch.sigmoid(pred[b,i,j,0]).item()
                    if obj < conf_thresh: continue
                    cx, cy = (j + torch.sigmoid(pred[b,i,j,1]).item())/W, (i + torch.sigmoid(pred[b,i,j,2]).item())/H
                    w, h = torch.sigmoid(pred[b,i,j,3]).item(), torch.sigmoid(pred[b,i,j,4]).item()
                    cls = int(torch.argmax(pred[b,i,j,5:]).item())
                    boxes.append({"x":cx,"y":cy,"w":w,"h":h,"class":cls,"conf":obj})
            results.append(boxes)
        return results
