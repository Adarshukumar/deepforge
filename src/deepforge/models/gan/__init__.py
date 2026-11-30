"""GAN models. Owner: Adarsh Kumar."""
from .dcgan import Generator, Discriminator, DCGAN
from .wgan import WGAN
__all__ = ["Generator","Discriminator","DCGAN","WGAN"]
