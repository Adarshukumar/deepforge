"""LightGBM wrapper. Owner: Adarsh Kumar."""
import lightgbm as lgb
class LightGBMModel:
    def __init__(self, task="clf", **kw):
        self.model = lgb.LGBMClassifier(**kw) if task=="clf" else lgb.LGBMRegressor(**kw)
    def fit(self, X, y): self.model.fit(X, y); return self
    def predict(self, X): return self.model.predict(X)
