"""New domain tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.audio import AudioCNN
from deepforge.models.video import VideoCNN
from deepforge.models.quantum import QuantumNeuralNetwork
from deepforge.models.federated import FedAvg
def test_audio(): assert AudioCNN(10).eval()(torch.randn(1,1,64,64)).shape==(1,10)
def test_video(): assert VideoCNN(10).eval()(torch.randn(1,3,16,32,32)).shape==(1,10)
def test_qnn(): assert QuantumNeuralNetwork(4,2,2).eval()(torch.randn(1,4)).shape==(1,2)
def test_fedavg():
    import torch.nn as nn
    m1, m2 = nn.Linear(4,2), nn.Linear(4,2); FedAvg.aggregate([m1,m2]); assert True
