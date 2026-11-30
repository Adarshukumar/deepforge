"""LIME explainer (simplified). Owner: Adarsh Kumar."""
import numpy as np
class LIMEExplainer:
    def __init__(self, model, num_features=10): self.model, self.num_features = model, num_features
    def explain(self, x, num_samples=1000):
        # Simplified: local linear surrogate via random perturbations
        from sklearn.linear_model import Ridge
        perturbations = np.random.randn(num_samples, x.shape[0]) * 0.1 + x
        preds = np.array([self.model.predict(p.reshape(1,-1))[0] for p in perturbations])
        surrogate = Ridge().fit(perturbations, preds)
        return surrogate.coef_
