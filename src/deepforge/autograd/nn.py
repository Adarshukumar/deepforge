"""Neural layers from scratch. Owner: Adarsh Kumar."""
from __future__ import annotations
import math, random
from typing import List
from .engine import Value

class Neuron:
    def __init__(self, nin: int, nonlin: str = "tanh"):
        self.w = [Value(random.uniform(-1, 1) / math.sqrt(nin)) for _ in range(nin)]
        self.b = Value(0.0); self.nonlin = nonlin
    def __call__(self, x: List[float]) -> Value:
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return {"tanh": act.tanh(), "relu": act.relu(), "sigmoid": act.sigmoid()}.get(self.nonlin, act)
    def parameters(self): return self.w + [self.b]

class Layer:
    def __init__(self, nin: int, nout: int, nonlin: str = "tanh"):
        self.neurons = [Neuron(nin, nonlin) for _ in range(nout)]
    def __call__(self, x): return [n(x) for n in self.neurons]
    def parameters(self): return [p for n in self.neurons for p in n.parameters()]

class MLP:
    def __init__(self, sizes: List[int]):
        self.layers = [Layer(sizes[i], sizes[i+1], "tanh" if i != len(sizes)-2 else "linear") for i in range(len(sizes)-1)]
    def __call__(self, x):
        for layer in self.layers: x = layer(x)
        return x
    def parameters(self): return [p for layer in self.layers for p in layer.parameters()]
    def zero_grad(self):
        for p in self.parameters(): p.grad = 0.0
