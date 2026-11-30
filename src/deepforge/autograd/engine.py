"""Autograd engine — reverse-mode autodiff from scratch. Owner: Adarsh Kumar."""
from __future__ import annotations
import math
from typing import Callable, List, Set

class Value:
    def __init__(self, data: float, _children=(), _op: str = "", label: str = ""):
        self.data = float(data); self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev: Set[Value] = set(_children); self._op = _op; self.label = label
    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += out.grad; other.grad += out.grad
        out._backward = _backward; return out
    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad; other.grad += self.data * out.grad
        out._backward = _backward; return out
    def __pow__(self, other):
        assert isinstance(other, (int, float))
        out = Value(self.data ** other, (self,), f"**{other}")
        def _backward(): self.grad += (other * self.data ** (other - 1)) * out.grad
        out._backward = _backward; return out
    def __truediv__(self, other): return self * (other ** -1)
    def __neg__(self): return self * -1
    def __sub__(self, other): return self + (-other)
    def __radd__(self, other): return self + other
    def __rmul__(self, other): return self * other
    def __rtruediv__(self, other): return other * self ** -1
    def tanh(self):
        t = math.tanh(self.data); out = Value(t, (self,), "tanh")
        def _backward(): self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward; return out
    def exp(self):
        out = Value(math.exp(self.data), (self,), "exp")
        def _backward(): self.grad += out.data * out.grad
        out._backward = _backward; return out
    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")
        def _backward(): self.grad += (out.data > 0) * out.grad
        out._backward = _backward; return out
    def sigmoid(self):
        s = 1 / (1 + math.exp(-self.data)); out = Value(s, (self,), "sigmoid")
        def _backward(): self.grad += s * (1 - s) * out.grad
        out._backward = _backward; return out
    def log(self):
        out = Value(math.log(self.data), (self,), "log")
        def _backward(): self.grad += (1.0 / self.data) * out.grad
        out._backward = _backward; return out
    def _topo_sort(self) -> List["Value"]:
        topo: List[Value] = []; visited: Set[int] = set()
        def build(v: Value):
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._prev: build(child)
                topo.append(v)
        build(self); return topo
    def backward(self):
        topo = self._topo_sort(); self.grad = 1.0
        for v in reversed(topo): v._backward()
    def zero_grad(self):
        for v in self._topo_sort(): v.grad = 0.0
    def __repr__(self): return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

def mse_loss(predictions, targets) -> Value:
    total = Value(0.0)
    for p, t in zip(predictions, targets): total = total + (p - t) ** 2
    return total * (1.0 / len(predictions))
