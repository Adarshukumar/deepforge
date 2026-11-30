"""New transformer tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.transformer.detr import DETR
from deepforge.models.transformer.clip import CLIP
def test_detr():
    box, cls = DETR(20).eval()(torch.randn(1,3,64,64)); assert box.shape[0]==1
def test_clip():
    m = CLIP(vocab=100).eval(); assert m(torch.randn(2,3,64,64), torch.randint(0,100,(2,8))).shape==(2,2)
