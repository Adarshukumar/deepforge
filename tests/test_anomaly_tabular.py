"""Anomaly + Tabular tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch, numpy as np
from deepforge.models.anomaly import Autoencoder, IsolationForest
from deepforge.models.tabular import TabularMLP
def test_autoencoder(): assert Autoencoder(20,8).eval()(torch.rand(2,20)).shape==(2,20)
def test_isolation():
    X = np.random.randn(100,5); m = IsolationForest().fit(X); assert len(m.predict(X))==100
def test_tabular_mlp(): assert TabularMLP(20,2).eval()(torch.randn(2,20)).shape==(2,2)
