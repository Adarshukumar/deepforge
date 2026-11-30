"""Example 02 — All 10 systems smoke demo. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.cnn import resnet50
from deepforge.models.transformer import vit_small
from deepforge.models.segmentation import UNet
from deepforge.models.detection import YOLO
from deepforge.models.nlp import SentimentLSTM
from deepforge.models.timeseries import LSTMForecaster
from deepforge.models.gan import DCGAN
from deepforge.models.vae import VAE
from deepforge.models.rl import QNetwork
from deepforge.models.recommender import MatrixFactorization
from deepforge.models.anomaly import Autoencoder
from deepforge.models.tabular import TabularMLP
print("1 Classification:", resnet50(10).eval()(torch.randn(1,3,64,64)).shape)
print("2 ViT:", vit_small(10).eval()(torch.randn(1,3,224,224)).shape)
print("3 Segmentation:", UNet(3,21).eval()(torch.randn(1,3,64,64)).shape)
print("4 Detection:", YOLO(20).eval()(torch.randn(1,3,64,64)).shape)
print("5 NLP:", SentimentLSTM().eval()(torch.randint(0,1000,(1,20))).shape)
print("6 Forecast:", LSTMForecaster().eval()(torch.randn(1,24,1)).shape)
print("7 GAN:", DCGAN().eval()(torch.randn(1,100)).shape)
print("8 VAE:", VAE().eval()(torch.rand(1,3,64,64))[0].shape)
print("9 RL:", QNetwork(4,2).eval()(torch.randn(1,4)).shape)
print("10 Recommender:", MatrixFactorization(10,20)(torch.tensor([0]), torch.tensor([1])).shape)
print("11 Anomaly:", Autoencoder(20,8).eval()(torch.rand(1,20)).shape)
print("12 Tabular:", TabularMLP(20,2).eval()(torch.randn(1,20)).shape)
print("All 10 systems working!")
