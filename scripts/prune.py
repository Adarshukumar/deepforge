"""Prune model. Owner: Adarsh Kumar."""
from deepforge.models.cnn import resnet50
from deepforge.models.optimization import prune_model
print("Pruned:", prune_model(resnet50(10), 0.5))
