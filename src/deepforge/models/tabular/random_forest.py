"""Random Forest wrapper. Owner: Adarsh Kumar."""
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
class RandomForestModel:
    def __init__(self, task="clf", **kw):
        self.model = RandomForestClassifier(**kw) if task=="clf" else RandomForestRegressor(**kw)
    def fit(self, X, y): self.model.fit(X, y); return self
    def predict(self, X): return self.model.predict(X)
