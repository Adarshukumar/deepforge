"""Train audio model. Owner: Adarsh Kumar."""
from deepforge.models.audio import AudioCNN
print(f"AudioCNN params: {sum(p.numel() for p in AudioCNN(10).parameters()):,}")
