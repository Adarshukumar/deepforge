"""Segmentation metrics. Owner: Adarsh Kumar."""
import torch
def iou(pred, target, num_classes):
    ious = []
    for c in range(num_classes):
        p, t = (pred==c), (target==c); inter = (p&t).sum(); union = (p|t).sum()
        ious.append(float(inter/union) if union>0 else 1.0)
    return sum(ious)/len(ious)
def dice(pred, target, num_classes):
    scores = []
    for c in range(num_classes):
        p, t = (pred==c).float(), (target==c).float()
        scores.append(float(2*(p*t).sum()/(p.sum()+t.sum()+1e-8)))
    return sum(scores)/len(scores)
