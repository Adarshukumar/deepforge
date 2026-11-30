"""Optimizers from scratch. Owner: Adarsh Kumar."""
import math
from .engine import Value
class SGD:
    def __init__(self, parameters, lr: float = 0.01): self.parameters, self.lr = parameters, lr
    def step(self):
        for p in self.parameters: p.data -= self.lr * p.grad
    def zero_grad(self):
        for p in self.parameters: p.grad = 0.0
class Adam:
    def __init__(self, parameters, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.parameters, self.lr, self.beta1, self.beta2, self.eps = parameters, lr, beta1, beta2, eps
        self.t = 0; self.m = {id(p): 0.0 for p in parameters}; self.v = {id(p): 0.0 for p in parameters}
    def step(self):
        self.t += 1
        for p in self.parameters:
            self.m[id(p)] = self.beta1*self.m[id(p)] + (1-self.beta1)*p.grad
            self.v[id(p)] = self.beta2*self.v[id(p)] + (1-self.beta2)*(p.grad**2)
            m_hat = self.m[id(p)]/(1-self.beta1**self.t); v_hat = self.v[id(p)]/(1-self.beta2**self.t)
            p.data -= self.lr * m_hat / (math.sqrt(v_hat) + self.eps)
    def zero_grad(self):
        for p in self.parameters: p.grad = 0.0
class AdamW(Adam):
    def __init__(self, parameters, lr: float = 1e-3, weight_decay: float = 0.01, **kw):
        super().__init__(parameters, lr=lr, **kw); self.weight_decay = weight_decay
    def step(self):
        for p in self.parameters: p.data -= self.lr * self.weight_decay * p.data
        super().step()
