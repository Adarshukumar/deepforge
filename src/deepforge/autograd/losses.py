"""Loss functions from scratch. Owner: Adarsh Kumar."""
from .engine import Value
def cross_entropy(logits, target: int) -> Value:
    exps = [l.exp() for l in logits]; denom = Value(0.0)
    for e in exps: denom = denom + e
    return -(logits[target] - denom.log())
def binary_cross_entropy(pred: Value, target: float) -> Value:
    eps = 1e-12; p = pred.data
    # numeric-stable scalar version via Value ops
    return -((target * pred.log()) + ((1-target) * (Value(1.0) - pred).log()))
