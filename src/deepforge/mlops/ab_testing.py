"""A/B testing. Owner: Adarsh Kumar."""
import numpy as np
from scipy import stats
def ab_test(control, treatment, alpha=0.05):
    t, p = stats.ttest_ind(control, treatment)
    return {"t_stat": float(t), "p_value": float(p), "significant": bool(p < alpha), "winner": "treatment" if np.mean(treatment) > np.mean(control) else "control"}
