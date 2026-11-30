"""Metrics. Owner: Adarsh Kumar."""
import numpy as np, torch
def accuracy(logits, targets): return (logits.argmax(1)==targets).float().mean().item()
def precision_recall_f1(y_true, y_pred, average="macro"):
    from sklearn.metrics import precision_recall_fscore_support
    p,r,f1,_ = precision_recall_fscore_support(y_true, y_pred, average=average, zero_division=0); return float(p), float(r), float(f1)
def confusion_matrix(y_true, y_pred, num_classes):
    from sklearn.metrics import confusion_matrix as cm; return cm(y_true, y_pred, labels=list(range(num_classes)))
def top_k_accuracy(logits, targets, k=5):
    topk = logits.topk(k, dim=1).indices; return sum(targets[i] in topk[i] for i in range(len(targets)))/len(targets)
def mse(a,b): return float(np.mean((np.array(a)-np.array(b))**2))
def mae(a,b): return float(np.mean(np.abs(np.array(a)-np.array(b))))
def rmse(a,b): return float(np.sqrt(mse(a,b)))
