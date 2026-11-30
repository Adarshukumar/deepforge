"""Train recommender. Owner: Adarsh Kumar."""
import torch, torch.nn as nn
from deepforge.models.recommender import MatrixFactorization
model = MatrixFactorization(1000, 5000); opt = torch.optim.Adam(model.parameters(), lr=1e-3)
print("Recommender ready:", sum(p.numel() for p in model.parameters()), "params")
