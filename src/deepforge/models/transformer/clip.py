"""CLIP (image-text contrastive, simplified). Owner: Adarsh Kumar."""
import torch, torch.nn as nn
class CLIP(nn.Module):
    def __init__(self, vocab=1000, embed=512):
        super().__init__()
        self.image_enc = nn.Sequential(nn.Conv2d(3,64,7,2,3,bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, embed))
        self.text_enc = nn.Sequential(nn.Embedding(vocab, embed), nn.LSTM(embed, embed, batch_first=True))
        self.logit_scale = nn.Parameter(torch.tensor(2.6592))
    def encode_image(self, x): return self.image_enc(x)
    def encode_text(self, x):
        emb = self.text_enc[0](x); out,_ = self.text_enc[1](emb); return out[:,-1]
    def forward(self, image, text):
        i, t = self.encode_image(image), self.encode_text(text)
        return (i @ t.T) * self.logit_scale.exp()
