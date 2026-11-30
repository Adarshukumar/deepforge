"""SHAP explainer (simplified). Owner: Adarsh Kumar."""
import numpy as np
class SHAPExplainer:
    def __init__(self, model, background): self.model, self.background = model, background
    def explain(self, x, n_samples=100):
        # Simplified: permutation importance as SHAP proxy
        base = self.model.predict(self.background).mean(0)
        importances = []
        for j in range(x.shape[1]):
            xp = x.copy(); xp[:,j] = self.background[:,j]
            importances.append(np.abs(self.model.predict(xp).mean(0) - base).mean())
        return np.array(importances)
