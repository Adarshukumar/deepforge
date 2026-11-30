"""CatBoost wrapper. Owner: Adarsh Kumar."""
from catboost import CatBoostClassifier, CatBoostRegressor
class CatBoostModel:
    def __init__(self, task="clf", **kw):
        self.model = CatBoostClassifier(**kw) if task=="clf" else CatBoostRegressor(**kw)
    def fit(self, X, y): self.model.fit(X, y, verbose=False); return self
    def predict(self, X): return self.model.predict(X)
