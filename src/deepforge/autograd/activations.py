"""Activations. Owner: Adarsh Kumar."""
import math
def relu(x: float) -> float: return max(0.0, x)
def sigmoid(x: float) -> float: return 1/(1+math.exp(-x))
def tanh(x: float) -> float: return math.tanh(x)
def softmax(xs):
    m = max(xs); exps = [math.exp(x-m) for x in xs]; s = sum(exps)
    return [e/s for e in exps]
