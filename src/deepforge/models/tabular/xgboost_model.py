"""XGBoost wrapper. Owner: Adarsh Kumar."""
import xgboost as xgb
class XGBoostModel:
    def __init__(self, **kw): self.model = xgb.XGBClassifier(**kw) if kw.get("objective","multi:softmax")!="reg:squarederror" else xgb.XGBRegressor(**kw)
    def fit(self, X, y): self.model.fit(X, y); return self
    def predict(self, X): return self.model.predict(X)
    def predict_proba(self, X): return self.model.predict_proba(X)
