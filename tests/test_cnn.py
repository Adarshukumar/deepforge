"""CNN tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.cnn import resnet18, efficientnet_b0, densenet121, mobilenet_v2, vgg16, alexnet, googlenet
def test_resnet18(): assert resnet18(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_efficientnet(): assert efficientnet_b0(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_densenet(): assert densenet121(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_mobilenet(): assert mobilenet_v2(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_vgg(): assert vgg16(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_alexnet(): assert alexnet(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_googlenet(): assert googlenet(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
