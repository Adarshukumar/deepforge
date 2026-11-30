"""Detection metrics. Owner: Adarsh Kumar."""
import numpy as np
def compute_ap(recall, precision):
    # 11-point interpolated AP
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p = precision[recall >= t].max() if (recall >= t).any() else 0; ap += p/11
    return float(ap)
def compute_map(all_recalls, all_precisions): return float(np.mean([compute_ap(r,p) for r,p in zip(all_recalls, all_precisions)]))
