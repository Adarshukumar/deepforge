"""Preprocessing utilities. Owner: Adarsh Kumar."""
import numpy as np
class StandardScaler:
    def fit(self, X): self.mean, self.std = X.mean(0), X.std(0)+1e-8; return self
    def transform(self, X): return (X-self.mean)/self.std
    def fit_transform(self, X): return self.fit(X).transform(X)
class MinMaxScaler:
    def fit(self, X): self.min, self.max = X.min(0), X.max(0); return self
    def transform(self, X): return (X-self.min)/(self.max-self.min+1e-8)
    def fit_transform(self, X): return self.fit(X).transform(X)
class LabelEncoder:
    def fit(self, y): self.classes_ = sorted(set(y)); self.map = {c:i for i,c in enumerate(self.classes_)}; return self
    def transform(self, y): return np.array([self.map[v] for v in y])
    def inverse_transform(self, y): return np.array([self.classes_[i] for i in y])
