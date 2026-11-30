"""Benchmark models. Owner: Adarsh Kumar."""
from deepforge.models.cnn import resnet50
from deepforge.models.benchmark import benchmark_model
print(benchmark_model(resnet50(10)))
