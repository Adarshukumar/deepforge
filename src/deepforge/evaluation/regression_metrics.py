"""Regression metrics. Owner: Adarsh Kumar."""
import numpy as np
def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true-y_pred)**2); ss_tot = np.sum((y_true-y_true.mean())**2); return float(1-ss_res/ss_tot)
def mape(y_true, y_pred): return float(np.mean(np.abs((y_true-y_pred)/(y_true+1e-8)))*100)
