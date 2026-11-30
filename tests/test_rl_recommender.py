"""RL + Recommender tests. Owner: Adarsh Kumar."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import torch
from deepforge.models.rl import QNetwork, DQNAgent
from deepforge.models.recommender import MatrixFactorization, NeuralCF
def test_qnetwork(): assert QNetwork(4,2).eval()(torch.randn(2,4)).shape==(2,2)
def test_dqn_act():
    agent = DQNAgent(4,2); assert agent.act([0.1,0.2,0.3,0.4]) in (0,1)
def test_mf(): assert MatrixFactorization(10,20)(torch.tensor([0,1]), torch.tensor([2,3])).shape==(2,)
def test_neuralcf(): assert NeuralCF(10,20)(torch.tensor([0,1]), torch.tensor([2,3])).shape==(2,)
