"""Pix2Pix (conditional GAN). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class Pix2PixGenerator(nn.Module):
    def __init__(self, in_ch=3, out_ch=3):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch,64,4,2,1), nn.LeakyReLU(0.2,True), nn.Conv2d(64,128,4,2,1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2,True), nn.Conv2d(128,256,4,2,1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2,True), nn.ConvTranspose2d(256,128,4,2,1), nn.BatchNorm2d(128), nn.ReLU(True), nn.ConvTranspose2d(128,64,4,2,1), nn.BatchNorm2d(64), nn.ReLU(True), nn.ConvTranspose2d(64,out_ch,4,2,1), nn.Tanh())
    def forward(self, x): return self.net(x)
class Pix2PixDiscriminator(nn.Module):
    def __init__(self, in_ch=6):
        super().__init__(); self.net = nn.Sequential(nn.Conv2d(in_ch,64,4,2,1), nn.LeakyReLU(0.2,True), nn.Conv2d(64,128,4,2,1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2,True), nn.Conv2d(128,256,4,1,1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2,True), nn.Conv2d(256,1,4,1,1), nn.Sigmoid())
    def forward(self, x, y): return self.net(torch.cat([x,y],1)).view(-1)
