"""New CNN tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.cnn.inception_v3 import inception_v3
from deepforge.models.cnn.resnext import resnext50
from deepforge.models.cnn.shufflenet import shufflenet_v2
from deepforge.models.cnn.squeezenet import squeezenet
def test_inception(): assert inception_v3(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_resnext(): assert resnext50(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_shufflenet(): assert shufflenet_v2(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
def test_squeezenet(): assert squeezenet(10).eval()(torch.randn(1,3,64,64)).shape==(1,10)
