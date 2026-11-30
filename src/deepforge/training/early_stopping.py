"""Early stopping. Owner: Adarsh Kumar."""
class EarlyStopping:
    def __init__(self, patience=3, min_delta=0.0): self.patience, self.min_delta = patience, min_delta; self.best, self.count = -float("inf"), 0
    def __call__(self, score):
        if score > self.best + self.min_delta: self.best, self.count = score, 0; return False
        self.count += 1; return self.count >= self.patience
