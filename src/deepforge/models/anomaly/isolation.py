"""Isolation Forest wrapper. Owner: Adarsh Kumar."""
import numpy as np
from sklearn.ensemble import IsolationForest as SkIF
class IsolationForest:
    def __init__(self, n_estimators=100, contamination=0.1, random_state=42):
        self.model = SkIF(n_estimators=n_estimators, contamination=contamination, random_state=random_state)
    def fit(self, X): self.model.fit(X); return self
    def predict(self, X): return self.model.predict(X)  # 1 normal, -1 anomaly
    def score(self, X): return self.model.decision_function(X)
