"""Visualize utils. Owner: Adarsh Kumar."""
import matplotlib.pyplot as plt
def show_image_batch(images, labels=None, save_path=None):
    n = min(16, len(images)); fig, axes = plt.subplots(4,4, figsize=(8,8))
    for i, ax in enumerate(axes.flat):
        if i < n: ax.imshow(images[i].permute(1,2,0).cpu().numpy()); ax.set_title(str(labels[i]) if labels is not None else ""); ax.axis("off")
    plt.tight_layout()
    if save_path: plt.savefig(save_path)
    plt.close()
