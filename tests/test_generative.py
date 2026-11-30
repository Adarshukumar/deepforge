"""Generative tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.gan import DCGAN
from deepforge.models.vae import VAE
from deepforge.models.diffusion import DiffusionModel
def test_gan(): assert DCGAN().eval()(torch.randn(2,100)).shape==(2,3,64,64)
def test_vae():
    recon, mu, logvar, kld = VAE().eval()(torch.rand(2,3,64,64)); assert recon.shape==(2,3,64,64)
def test_diffusion(): assert DiffusionModel().eval()(torch.randn(1,3,32,32), torch.tensor([0])).shape==(1,3,32,32)
