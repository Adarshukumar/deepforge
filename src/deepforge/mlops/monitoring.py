"""Model monitoring (drift). Owner: Adarsh Kumar."""
import numpy as np
def psi(expected, actual, buckets=10):
    # Population Stability Index
    e_perc = np.percentile(expected, np.linspace(0,100,buckets+1)); a_perc = np.percentile(actual, np.linspace(0,100,buckets+1))
    e_hist, _ = np.histogram(expected, bins=e_perc); a_hist, _ = np.histogram(actual, bins=e_perc)
    e_hist, a_hist = e_hist/len(expected), a_hist/len(actual)
    return float(np.sum((a_hist-e_hist)*np.log((a_hist+1e-8)/(e_hist+1e-8))))
def check_drift(expected, actual, threshold=0.2): return {"psi": psi(expected, actual), "drift": psi(expected, actual) > threshold}
