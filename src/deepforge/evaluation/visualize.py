"""Visualization. Owner: Adarsh Kumar."""
import matplotlib.pyplot as plt
def plot_confusion(cm, save_path=None, class_names=None):
    plt.figure(figsize=(8,6)); plt.imshow(cm, cmap="Blues"); plt.colorbar(); plt.title("Confusion Matrix")
    if class_names: plt.xticks(range(len(class_names)), class_names, rotation=45); plt.yticks(range(len(class_names)), class_names)
    if save_path: plt.savefig(save_path)
    plt.close()
def plot_training_curves(train_losses, val_losses, save_path=None):
    plt.figure(); plt.plot(train_losses, label="train"); plt.plot(val_losses, label="val"); plt.legend(); plt.title("Loss Curves")
    if save_path: plt.savefig(save_path)
    plt.close()
def plot_roc(fpr, tpr, save_path=None):
    plt.figure(); plt.plot(fpr, tpr, label="ROC"); plt.plot([0,1],[0,1],"--"); plt.legend(); plt.title("ROC Curve")
    if save_path: plt.savefig(save_path)
    plt.close()
