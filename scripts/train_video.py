"""Train video model. Owner: Adarsh Kumar."""
from deepforge.models.video import VideoCNN
print(f"VideoCNN params: {sum(p.numel() for p in VideoCNN(10).parameters()):,}")
