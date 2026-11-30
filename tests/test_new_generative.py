"""New generative tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.gan.pix2pix import Pix2PixGenerator
from deepforge.models.gan.cyclegan import CycleGAN
from deepforge.models.gan.stylegan import StyleGAN
def test_pix2pix(): assert Pix2PixGenerator().eval()(torch.randn(1,3,64,64)).shape==(1,3,64,64)
def test_cyclegan():
    out = CycleGAN().eval()(torch.randn(1,3,64,64), torch.randn(1,3,64,64)); assert len(out)==4
def test_stylegan(): assert StyleGAN().eval()(torch.randn(1,512)).shape==(1,3,64,64)
